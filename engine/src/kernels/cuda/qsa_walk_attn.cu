// src/kernels/cuda/qsa_walk_attn.cu - see include/strata/kernels/qsa_walk_attn.hpp.
#include "strata/kernels/qsa_walk_attn.hpp"

#include "strata/core/device_error_exit.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/kv_q8.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {
namespace {

constexpr int HD = 256;          // a head's dimensions
constexpr int G = 8;             // query heads a KV head
constexpr int CHUNK = 64;        // cells a step of the walk
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int CELLS = CHUNK / WARPS;   // cells a warp loads
constexpr int SG = HD / KV_Q8_GROUP;   // scales a row
constexpr bool kBuiltShape = core::kCompiledGeometry.head_dim == HD && core::kCompiledGeometry.n_head == G * core::kCompiledGeometry.n_head_kv && KV_Q8_GROUP == 64;

__device__ __forceinline__ float half_bits(uint16_t b) { return __half2float(__ushort_as_half(b)); }
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, o));
    return v;
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
    return v;
}
// 32768 + byte j of w: the byte lands in the mantissa of 2^15.  With the code's sign bit flipped that is 32896 + code, which
// saves the conversion instruction (a quarter of the rate of the others on Turing).
__device__ __forceinline__ float biased(uint32_t w, int j) { return __uint_as_float(__byte_perm(w, 0x47000000u, 0x7604u | ((uint32_t) j << 4))); }
constexpr uint32_t kFlip = 0x80808080u;
constexpr float kBias = 32896.0f;

__global__ void __launch_bounds__(THREADS, 2) walk_attn_kernel(const float* __restrict__ q, const int8_t* __restrict__ k_q, const int8_t* __restrict__ v_q,
                                                               const uint16_t* __restrict__ k_scale, const uint16_t* __restrict__ v_scale,
                                                               const int32_t* __restrict__ page_table, const int32_t* __restrict__ ids,
                                                               const int32_t* __restrict__ step, int n_kv_heads, int page_size, float scale,
                                                               float* __restrict__ attn, int cap) {
    __shared__ __align__(16) uint32_t sv[CHUNK / 4][HD];   // value codes: 4 cells of one dimension a word, sign bits flipped
    __shared__ __align__(16) float svs[SG][CHUNK];
    __shared__ __align__(16) float sw[CHUNK][G];           // scores, then weights
    __shared__ __align__(16) uint32_t sq[G][HD / 4];         // the query's codes
    __shared__ __align__(16) float sqs[SG][G];             // and their scales, times 1 / sqrt(HD)
    __shared__ __align__(16) float decay[G];
    __shared__ float total[G];
    __shared__ int srow[2][CHUNK];                         // the rows of this step's cells and of the next one's, -1 for none
    const int z = blockIdx.y, kvh = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    q += ((size_t) z * n_kv_heads + kvh) * G * HD;
    ids += (size_t) z * cap;
    const int n_ids = step[(size_t) z * kStepCount + kStepWidth];

    {   // the query to int8, a scale per head and 64 dimensions; warp w takes head w
        const float4* src = reinterpret_cast<const float4*>(q + warp * HD + lane * 8);
        const float4 a = src[0], b = src[1];
        float top = fmaxf(fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))), fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) top = fmaxf(top, __shfl_xor_sync(~0u, top, o));   // over 64 dimensions
        const float inv = top > 0.0f ? 127.0f / top : 0.0f;
        const auto code = [&](float v) { return __float_as_uint(fmaf(v, inv, 12582912.0f)) & 255u; };   // rounds to nearest: 1.5 * 2^23 leaves the whole number in the low bits
        *reinterpret_cast<uint2*>(&sq[warp][lane * 2]) = make_uint2(code(a.x) | code(a.y) << 8 | code(a.z) << 16 | code(a.w) << 24,
                                                                   code(b.x) | code(b.y) << 8 | code(b.z) << 16 | code(b.w) << 24);
        if (lane % 8 == 0) sqs[lane / 8][warp] = top * (1.0f / 127.0f) * scale;
    }

    const auto look_up = [&](int c) {   // the rows of cells c .. c + 63
        if (t >= CHUNK) return;
        int r = -1;
        if (c + t < n_ids) {
            const int cell = ids[c + t], page = page_table[cell / page_size];
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + cell % page_size;
        }
        srow[(c / CHUNK) & 1][t] = r;
    };
    const int cw = warp * CELLS, group = lane / 8;
    uint2 kc[CELLS], vc[CELLS];   // a lane's 8 dimensions of the warp's 8 cells
    uint16_t ks[CELLS / 2], vs = 0;   // vs: of cell cw + lane % 8
    const auto fetch = [&](int c) {
        const int* rows = srow[(c / CHUNK) & 1];
#pragma unroll
        for (int i = 0; i < CELLS; ++i) {
            const int row = rows[cw + i];
            const size_t r = (size_t) max(row, 0);   // a cell without a row reads row 0 and gets weight 0
            kc[i] = *reinterpret_cast<const uint2*>(k_q + r * HD + lane * 8);
            vc[i] = *reinterpret_cast<const uint2*>(v_q + r * HD + lane * 8);
        }
#pragma unroll
        for (int i = 0; i < CELLS / 2; ++i) ks[i] = k_scale[(size_t) max(rows[cw + (i >> 1) * 4 + (lane & 1) * 2 + (i & 1)], 0) * SG + group];
        vs = v_scale[(size_t) max(rows[cw + lane % 8], 0) * SG + group];
    };

    // M: the largest score so far, L: the sum of the weights relative to it (warp w: head w).
    // acc: 2 dimensions of 4 heads a thread, the values' sums relative to the same M.
    float M = -FLT_MAX, L = 0.0f, acc[2][4] = {};
    const int d0 = 2 * (t & 127), h0 = 4 * (t >> 7);
    look_up(0);
    __syncthreads();
    fetch(0);
#pragma unroll 1
    for (int c = 0; c < n_ids; c += CHUNK) {
        if (c > 0) __syncthreads();   // sv, svs and sw are still being read by the step before
        if (c + CHUNK < n_ids) look_up(c + CHUNK);
        svs[group][cw + lane % 8] = half_bits(vs);
#pragma unroll
        for (int g = 0; g < CELLS; g += 4)
#pragma unroll
            for (int w = 0; w < 2; ++w) {   // 4 cells x 4 dimensions, transposed
                const uint32_t a = w ? vc[g].y : vc[g].x, b = w ? vc[g + 1].y : vc[g + 1].x;
                const uint32_t e = w ? vc[g + 2].y : vc[g + 2].x, f = w ? vc[g + 3].y : vc[g + 3].x;
                const uint32_t ab0 = __byte_perm(a, b, 0x5140), ab1 = __byte_perm(a, b, 0x7362);
                const uint32_t ef0 = __byte_perm(e, f, 0x5140), ef1 = __byte_perm(e, f, 0x7362);
                *reinterpret_cast<uint4*>(&sv[(cw + g) / 4][lane * 8 + 4 * w]) =
                    make_uint4(__byte_perm(ab0, ef0, 0x5410) ^ kFlip, __byte_perm(ab0, ef0, 0x7632) ^ kFlip, __byte_perm(ab1, ef1, 0x5410) ^ kFlip, __byte_perm(ab1, ef1, 0x7632) ^ kFlip);
            }

        // Scores, 4 cells x 4 heads at a time.  Every lane holds its 16 partial sums in an order of its own (the heads
        // permuted by hx, the cells by `two` and `one`), so that in each step it passes on one half and keeps the other
        // without choosing: 16 sums over 32 lanes in 8 + 4 + 2 + 1 + 1 exchanges.
        const int hx = (lane >> 1) & 3, two = (lane & 1) * 2, one = (lane >> 3) & 1;
#pragma unroll
        for (int hh = 0; hh < G; hh += 4) {
            uint2 qi[4];
#pragma unroll
            for (int h = 0; h < 4; ++h) qi[h] = *reinterpret_cast<const uint2*>(&sq[hh + (h ^ hx)][lane * 2]);
            const float qs = sqs[group][hh + hx];
#pragma unroll
            for (int i = 0; i < CELLS; i += 4) {
                int part[16];   // [head][cell]
#pragma unroll
                for (int e = 0; e < 4; ++e)
#pragma unroll
                    for (int h = 0; h < 4; ++h) part[4 * h + e] = STRATA_DP4A((int) kc[i + e].y, (int) qi[h].y, STRATA_DP4A((int) kc[i + e].x, (int) qi[h].x, 0));
                // over the 8 lanes that share a scale (64 dimensions): the sums stay whole numbers
#pragma unroll
                for (int n = 8, o = 4; n >= 4; n >>= 1, o >>= 1)
#pragma unroll
                    for (int j = 0; j < n; ++j) part[j] += __shfl_xor_sync(~0u, part[j + n], o);
                int a0 = part[0], a1 = part[1], b0 = part[2], b1 = part[3];
                if (two) { const int x0 = a0, x1 = a1; a0 = b0; a1 = b1; b0 = x0; b1 = x1; }
                a0 += __shfl_xor_sync(~0u, b0, 1);
                a1 += __shfl_xor_sync(~0u, b1, 1);
                const float s0 = half_bits(ks[i / 2]), s1 = half_bits(ks[i / 2 + 1]);
                // 1.5 * 2^23 + the sum, exactly: |sum| <= 64 * 127 * 128 < 2^22
                const float f0 = (__int_as_float(a0 + 0x4B400000) - 12582912.0f) * (s0 * qs);
                const float f1 = (__int_as_float(a1 + 0x4B400000) - 12582912.0f) * (s1 * qs);
                float v = (one ? f1 : f0) + __shfl_xor_sync(~0u, one ? f0 : f1, 8);
                v += __shfl_xor_sync(~0u, v, 16);
                const int e = i + two + one;
                if (lane < 16) sw[cw + e][hh + hx] = srow[(c / CHUNK) & 1][cw + e] >= 0 ? v : -FLT_MAX;
            }
        }
        __syncthreads();
        {   // warp w: head w; a lane has cells lane and lane + 32
            const float a = sw[lane][warp], b = sw[lane + 32][warp], top = fmaxf(M, warp_max(fmaxf(a, b)));
            const float wa = a > -FLT_MAX ? __expf(a - top) : 0.0f, wb = b > -FLT_MAX ? __expf(b - top) : 0.0f, down = __expf(M - top);
            sw[lane][warp] = wa;
            sw[lane + 32][warp] = wb;
            L = L * down + warp_sum(wa + wb);
            if (lane == 0) decay[warp] = down;
            M = top;
        }
        __syncthreads();
        if (c + CHUNK < n_ids) fetch(c + CHUNK);   // the loads run while the values are folded
        const float4 dn = *reinterpret_cast<const float4*>(&decay[h0]);
#pragma unroll
        for (int j = 0; j < 2; ++j) { acc[j][0] *= dn.x; acc[j][1] *= dn.y; acc[j][2] *= dn.z; acc[j][3] *= dn.w; }
#pragma unroll 4
        for (int g = 0; g < CHUNK / 4; ++g) {
            const uint2 codes = *reinterpret_cast<const uint2*>(&sv[g][d0]);
            const float4 s4 = *reinterpret_cast<const float4*>(&svs[d0 / KV_Q8_GROUP][4 * g]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float s = j == 0 ? s4.x : j == 1 ? s4.y : j == 2 ? s4.z : s4.w;
                const float v0 = fmaf(biased(codes.x, j), s, -kBias * s), v1 = fmaf(biased(codes.y, j), s, -kBias * s);   // exact: an fp16 scale has 11 bits
                const float4 w = *reinterpret_cast<const float4*>(&sw[4 * g + j][h0]);
                acc[0][0] = fmaf(w.x, v0, acc[0][0]); acc[0][1] = fmaf(w.y, v0, acc[0][1]); acc[0][2] = fmaf(w.z, v0, acc[0][2]); acc[0][3] = fmaf(w.w, v0, acc[0][3]);
                acc[1][0] = fmaf(w.x, v1, acc[1][0]); acc[1][1] = fmaf(w.y, v1, acc[1][1]); acc[1][2] = fmaf(w.z, v1, acc[1][2]); acc[1][3] = fmaf(w.w, v1, acc[1][3]);
            }
        }
    }
    if (lane == 0) total[warp] = L;
    __syncthreads();
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float s = total[h0 + h], inv = s > 0.0f ? 1.0f / s : 0.0f;
        *reinterpret_cast<float2*>(&attn[(((size_t) z * n_kv_heads + kvh) * G + h0 + h) * HD + d0]) = make_float2(acc[0][h] * inv, acc[1][h] * inv);
    }
}

}  // namespace

bool qsa_walk_attn_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_ATTN_WALK"); return v != nullptr && std::strcmp(v, "1") == 0; }();
    return on;
}

bool qsa_walk_attn_batch(const float* q, const QsaAttnPools& p, const int32_t* ids, const int32_t* steps, int64_t cap,
                         const QsaShapes& s, float* attn, int64_t n_q, void* stream) {
    if (!kBuiltShape || s.head_dim != HD || s.n_head != G * s.n_head_kv || n_q < kWalkAttnMin) return false;
    if (qsa_pools_fp8(p) || !p.k_q || !p.v_q || !p.k_scale || !p.v_scale || p.k_q4 || p.v_q4 || !p.page_table) return false;
    const dim3 grid((unsigned) s.n_head_kv, (unsigned) n_q);
    const float scale = 1.0f / sqrtf((float) HD);
    walk_attn_kernel<<<grid, THREADS, 0, (cudaStream_t) stream>>>(q, p.k_q, p.v_q, p.k_scale, p.v_scale, p.page_table, ids, steps, (int) s.n_head_kv,
                                                       (int) s.page_size, scale, attn, (int) cap);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) core::exit_device_error("the walking prompt attention kernel", cudaGetErrorString(e));
    return true;
}

}  // namespace strata::kernels
