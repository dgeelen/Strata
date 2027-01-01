// src/prefill/gdn_by8.cu - see include/strata/prefill/gdn_by8.hpp for the arithmetic.
#include "strata/prefill/gdn_by8.hpp"

#include "strata/core/device_error_exit.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/gdn_pairing.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace strata::prefill {
namespace {

constexpr int S = strata::core::kCompiledGeometry.ssm_state_size, HK = strata::core::kCompiledGeometry.ssm_k_heads, HV = strata::core::kCompiledGeometry.ssm_v_heads,
              C = strata::core::kCompiledGeometry.ssm_conv_channels;   // a row of h: q [HK][S], k [HK][S], v [HV][S]
constexpr int G = kGdnBy8Tokens;
constexpr int PAIRS = 4, BLOCKS = S / 16 / PAIRS;   // two waves take 16 columns of a head; pairs a CUDA block, blocks a head
static_assert(S == 128 && HV % 8 == 0 && HV % HK == 0 && HV / HK * G <= 32 && C == (2 * HK + HV) * S);

// What the second kernel needs of a (group, head), in floats: M times c_8 / c_t a row, N / sqrt(S), c_t, c_t / sqrt(S)
constexpr int REC_M = 0, REC_N = G * G, REC_C = 2 * G * G, REC_CQ = REC_C + G, REC = REC_CQ + G;
constexpr int REC_ROW = HV / G;   // a group has 8 rows of y16, and each holds the records of this many heads
static_assert(REC_ROW * REC * 2 <= HV * S);
__device__ __forceinline__ size_t by8_record(int head, long long ld16) { return (size_t) (head / REC_ROW) * (ld16 / 2) + (size_t) (head % REC_ROW) * REC; }

// Four of h's values: a float4, or in FP16 a uint2
__device__ __forceinline__ float4 by8_four(float4 v) { return v; }
__device__ __forceinline__ float4 by8_four(uint2 v) {
    const auto f = [](uint32_t u) { return __half2float(__ushort_as_half((uint16_t) u)); };
    return make_float4(f(v.x), f(v.x >> 16), f(v.y), f(v.y >> 16));
}

// A wave takes one group and key head; its lanes share out the 128 values of a row.
template <class H4>
__global__ void gdn_by8_records_kernel(const H4* __restrict__ h, const float* __restrict__ gate, const float* __restrict__ beta, float* __restrict__ rec,
                                       long long ld16, int groups) {
    __shared__ float kk[8][G][G], qk[8][G][G];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, i = blockIdx.x * 8 + w;
    if (i >= groups * HK) return;
    const int b = i / HK, qh = i % HK;
    const H4* const ht = h + ((size_t) b * G * C + qh * S) / 4;
    float4 q[G], k[G];
#pragma unroll
    for (int t = 0; t < G; ++t) {
        q[t] = by8_four(ht[(size_t) t * C / 4 + lane]);
        k[t] = by8_four(ht[((size_t) t * C + HK * S) / 4 + lane]);
    }
    const auto dot = [](float4 a, float4 c) {
        float v = a.x * c.x + a.y * c.y + a.z * c.z + a.w * c.w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        return v;
    };
#pragma unroll
    for (int t = 0; t < G; ++t)
#pragma unroll
        for (int s = 0; s <= t; ++s) {
            const float a = dot(k[t], k[s]), c = dot(q[t], k[s]);
            if (lane == 0) { kk[w][t][s] = a; qk[w][t][s] = c; }
        }
    __syncwarp();
    if (lane >= HV / HK * G) return;   // from here a lane makes one column of M and N for one of the heads that share this key head
    const int col = lane % G;
    int head = 0;
    for (int n = 0, seen = 0; n < HV; ++n)
        if (STRATA_GDN_QH(n, HK, HV) == qh && seen++ == lane / G) { head = n; break; }
    float* const out = rec + (size_t) b * G * (ld16 / 2) + by8_record(head, ld16);
    const float rs = rsqrtf((float) S);
    float lg[G], x[G], to_here = 0.0f, to_end = 0.0f;   // lg: log g_t
#pragma unroll
    for (int t = 0; t < G; ++t) {
        lg[t] = gate[((size_t) b * G + t) * HV + head];
        if (t <= col) to_here += lg[t];
    }
#pragma unroll
    for (int t = 0; t < G; ++t) {
        // log(c_t / c_s) is added up from the gates between s and t: as a difference of two running sums, one large gate would cost the others their digits
        float a = t == col ? 1.0f : 0.0f, n = 0.0f, d = 0.0f;
#pragma unroll
        for (int s = t - 1; s >= 0; --s) {
            d += lg[s + 1];
            const float f = __expf(d) * x[s];
            a -= f * kk[w][t][s];
            n += f * qk[w][t][s];
        }
        x[t] = t < col ? 0.0f : a * beta[((size_t) b * G + t) * HV + head];
        out[REC_N + t * G + col] = (n + qk[w][t][t] * x[t]) * rs;
    }
#pragma unroll
    for (int t = G - 1; t >= 0; --t) {
        out[REC_M + t * G + col] = x[t] * __expf(to_end);
        to_end += lg[t];
    }
    out[REC_C + col] = __expf(to_here);
    out[REC_CQ + col] = __expf(to_here) * rs;
}

__device__ __forceinline__ void by8_get(float4 l, float (&v)[4]) { v[0] = l.x; v[1] = l.y; v[2] = l.z; v[3] = l.w; }

// A block takes 64 columns of one head, two waves every 16 of them: wave w of a pair has rows 64 w .. 64 w + 63, a lane 8 rows x 4 columns, which stay
// in its registers from the first group to the last.  Reading q and k from global memory costs far more than reading them from shared memory, so a block
// copies each group there once, one group ahead.  At 80 registers and 20 KB three blocks fit an SM of 64 KB and 2,048 registers a lane (Turing).
//
// What a barrier guards, in the order of a group:
//   1  stage[b & 1] is filled, and nobody reads the other half, or parts[][1], for the group before any more
//   2  parts[][0 and 1] hold wave 1's share of W'k and W'q
//   3  parts[][0] holds r; a lane of wave 0 has read wave 1's share there before writing
//   4  parts[][1] holds what the state's update needs
template <class H4>
__global__ void __launch_bounds__(64 * PAIRS, 3) gdn_by8_scan_kernel(float* __restrict__ state, const H4* __restrict__ h, const float* __restrict__ rec, long long ld16,
                                                                   float* __restrict__ y, int groups) {
    constexpr int NL = 2 * G * (S / 4) / (64 * PAIRS);   // 16-byte loads a thread copies of a group
    __shared__ float4 stage[2][2][G][S / 4];             // [group & 1][q, k][token]
    __shared__ float4 parts[PAIRS][2][G][4];
    const int lane = threadIdx.x & 31, w = (threadIdx.x >> 5) & 1, pair = threadIdx.x >> 6, g = lane >> 2, c4 = lane & 3;   // g: the lane's rows, and its token
    const int head = blockIdx.x / BLOCKS, col = 16 * (blockIdx.x % BLOCKS * PAIRS + pair) + 4 * c4, qh = STRATA_GDN_QH(head, HK, HV), row = 64 * w + 4 * g;
    float4 (&sum)[2][G][4] = parts[pair];
    float4 (&r)[G][4] = parts[pair][0];
    float4 (&d)[G][4] = parts[pair][1];
    const auto state_row = [&](int n) { return (float4*) (state + ((size_t) (row + n % 4 + 32 * (n / 4)) * HV + head) * S + col); };   // of the lane's row n
    float W[8][4];
#pragma unroll
    for (int n = 0; n < 8; ++n) by8_get(*state_row(n), W[n]);
    const H4* qk = h + qh * S / 4;   // q; k is HK * S further
    const H4* v = h + (2 * HK * S + head * S + col) / 4 + g * (C / 4);
    const float* rc = rec + by8_record(head, ld16);
    float4* out = (float4*) (y + ((size_t) g * HV + head) * S + col);
    const auto copy = [&](int to) {
#pragma unroll
        for (int n = 0; n < NL; ++n) {
            const int i = threadIdx.x + 64 * PAIRS * n, which = i / (G * S / 4), t = i / (S / 4) % G, at = i % (S / 4);
            stage[to][which][t][at] = by8_four(qk[which * (HK * S / 4) + t * (C / 4) + at]);
        }
        qk += G * C / 4;
    };
    copy(0);
#pragma unroll 1
    for (int b = 0; b < groups; ++b) {
        __syncthreads();   // 1
        if (b + 1 < groups) copy((b + 1) & 1);
        float4 own[2];   // W'k and W'q of token g over this wave's rows
#pragma unroll
        for (int part = 0; part < 4; ++part) {   // k with tokens 0-3 and 4-7, then q
            const int half = part & 1;
            const float4* const p = &stage[b & 1][part < 2 ? 1 : 0][4 * half][row / 4];
            float u[4][4];   // u[t]: token t ^ (g & 3) of the half
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                float f[2][4];
                by8_get(p[(t ^ (g & 3)) * (S / 4)], f[0]);
                by8_get(p[(t ^ (g & 3)) * (S / 4) + 8], f[1]);
#pragma unroll
                for (int c = 0; c < 4; ++c) u[t][c] = f[0][0] * W[0][c];
#pragma unroll
                for (int n = 1; n < 8; ++n)
#pragma unroll
                    for (int c = 0; c < 4; ++c) u[t][c] = fmaf(f[n >> 2][n & 3], W[n][c], u[t][c]);
            }
            // Summing over the wave's 8 sets of rows: a lane always passes on the upper half of what it has, because in its partner's order those are the
            // partner's lower half, and is left with its own token's sums in u[0].
#pragma unroll
            for (int n = 2; n > 0; n >>= 1)
#pragma unroll
                for (int t = 0; t < n; ++t)
#pragma unroll
                    for (int c = 0; c < 4; ++c) u[t][c] += __shfl_xor_sync(0xffffffffu, u[t + n][c], 4 * n);
#pragma unroll
            for (int c = 0; c < 4; ++c) u[0][c] += __shfl_xor_sync(0xffffffffu, u[0][c], 16);
            if ((g >> 2) == half) own[part >> 1] = make_float4(u[0][0], u[0][1], u[0][2], u[0][3]);
        }
        if (w == 1) { sum[0][g][c4] = own[0]; sum[1][g][c4] = own[1]; }
        __syncthreads();   // 2
        float a[4] = {0.0f, 0.0f, 0.0f, 0.0f}, x[4];
        if (w == 0) {
            const float4 k0 = own[0], k1 = sum[0][g][c4], q0 = own[1], q1 = sum[1][g][c4], v0 = by8_four(*v);
            const float c = rc[REC_C + g], cq = rc[REC_CQ + g];
            r[g][c4] = make_float4(v0.x - c * (k0.x + k1.x), v0.y - c * (k0.y + k1.y), v0.z - c * (k0.z + k1.z), v0.w - c * (k0.w + k1.w));
            by8_get(make_float4(cq * (q0.x + q1.x), cq * (q0.y + q1.y), cq * (q0.z + q1.z), cq * (q0.w + q1.w)), a);
        }
        __syncthreads();   // 3
        {                  // wave 0: o = c W'q + N r; wave 1: (c_8 / c) M r
            const float4* const m = (const float4*) (rc + (w == 0 ? REC_N : REC_M) + g * G);
            float f[2][4];
            by8_get(m[0], f[0]);
            by8_get(m[1], f[1]);
#pragma unroll
            for (int t = 0; t < G; ++t) {
                by8_get(r[t][c4], x);
#pragma unroll
                for (int c = 0; c < 4; ++c) a[c] = fmaf(f[t >> 2][t & 3], x[c], a[c]);
            }
            const float4 l = make_float4(a[0], a[1], a[2], a[3]);
            if (w == 0) *out = l; else d[g][c4] = l;
        }
        const float decay = rc[REC_C + G - 1];
        __syncthreads();   // 4
#pragma unroll
        for (int n = 0; n < 8; ++n)
#pragma unroll
            for (int c = 0; c < 4; ++c) W[n][c] *= decay;
        const float4* const p = &stage[b & 1][1][0][row / 4];
#pragma unroll
        for (int t = 0; t < G; ++t) {
            float f[2][4];
            by8_get(d[t][c4], x);
            by8_get(p[t * (S / 4)], f[0]);
            by8_get(p[t * (S / 4) + 8], f[1]);
#pragma unroll
            for (int n = 0; n < 8; ++n)
#pragma unroll
                for (int c = 0; c < 4; ++c) W[n][c] = fmaf(f[n >> 2][n & 3], x[c], W[n][c]);
        }
        v += G * C / 4;
        rc += G * (ld16 / 2);
        out += G * HV * S / 4;
    }
#pragma unroll
    for (int n = 0; n < 8; ++n) *state_row(n) = make_float4(W[n][0], W[n][1], W[n][2], W[n][3]);
}

}  // namespace

bool gdn_rec_by8(float* state, const void* h, const float* gate, const float* beta, float* y, uint16_t* y16, int64_t ld16, int64_t T, void* stream, bool h16) {
    if (T <= 0 || T % G || T / G > (INT32_MAX - 7) / HK || y16 == nullptr || ld16 < (int64_t) HV * S || ld16 % 8) return false;
    if ((((uintptr_t) state | (uintptr_t) h | (uintptr_t) y | (uintptr_t) y16) & 15u) != 0) return false;
    const cudaStream_t s = (cudaStream_t) stream;
    const int groups = (int) (T / G);
    float* const rec = (float*) y16;
    const auto run = [&](const auto* four) {
        gdn_by8_records_kernel<<<(unsigned) ((groups * HK + 7) / 8), 256, 0, s>>>(four, gate, beta, rec, ld16, groups);
        gdn_by8_scan_kernel<<<HV * BLOCKS, 64 * PAIRS, 0, s>>>(state, four, rec, ld16, y, groups);
    };
    if (h16) run((const uint2*) h); else run((const float4*) h);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) strata::core::exit_device_error("prefill gdn_rec_by8", cudaGetErrorString(e));
    return true;
}

}  // namespace strata::prefill
