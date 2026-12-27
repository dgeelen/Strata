// src/kernels/cuda/fused_gr_iq4xs.cu - the fused hyper-connection read on IQ4_XS or Q8_0 projections (fused_gr_iq4xs.hpp).
//
// The weights are cold on every call (each layer has its own), so the time goes into waiting for memory.  `down` and
// `up` therefore fit a 24-SM card in one wave (up to 4 tokens, the usual windows), issue a group of rows' weights before
// they need them (the first group ahead of the set-up work, each next group ahead of the current one's arithmetic), and
// read 256 values of a row with one or two aligned loads a lane plus the scale.  A lane multiplies the same columns in
// every row, so it keeps their activations in registers: read from shared memory row by row, they would take several times
// as long as the arithmetic.
#define STRATA_Q81_FASTMATH_DIV 1   // the q8_1 image divides as native_mmvq.cu (--use_fast_math) does, see q8_1_finite.hpp
#include "strata/core/geometry.hpp"
#include "strata/kernels/fused_gr_iq4xs.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

#include "s26_tsum.cuh"

namespace strata::kernels {
namespace {

using s26ts::pow2_ceil;
using s26ts::tsum;
using s26ts::tsum_lane;
using s26ts::tsum_token;

constexpr int N = strata::core::kCompiledGeometry.n_embd, HC = strata::core::kCompiledGeometry.hc;
constexpr int LR = strata::core::kCompiledGeometry.hc_lr, D = N * HC;
constexpr int QK = 256;                          // values in a block of IQ4_XS, or in 8 blocks of Q8_0: a "block" below
constexpr int THREADS = 256, WARPS = THREADS / 32;
// `down` splits the columns into chunks of KC.  Wide chunks keep the partial sums few.
constexpr int BPC = 1, KC = BPC * QK, CPS = N / KC, NKC = D / KC;   // blocks a chunk; chunks per stream, in all
constexpr int PR = LR + HC;                      // rows of partial sums per chunk: the projection's, then the injection's
constexpr int DOWN_GROUPS = 2 * BPC, DOWN_RPW = LR / (WARPS * DOWN_GROUPS);
constexpr int UP_COLS = 32, UP_BLOCKS = N / UP_COLS, UP_RPW = HC * UP_COLS / WARPS;
constexpr bool SHAPE_OK = LR == QK && N % KC == 0 && KC <= 4 * THREADS &&
                          NKC * (PR + 1) <= D + kFusedGrScratchPad;

struct Args { FusedGrArgs a[kFusedGrMaxT]; };
struct Q81 { half2 ds; int8_t qs[32]; };
static_assert(sizeof(Q81) == 36);

__host__ __device__ __forceinline__ bool has_inject(const FusedGrArgs& a) { return a.w_inject != nullptr || a.q8_inject != nullptr; }
__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + __expf(-x)); }

// A weight format says what a lane loads of a block (8 of its codes), and gives the codes as bytes 0 .. 255 that stand
// 128 above their values, their scale, and the activations they multiply in the same order.
// DOWN_AHEAD / UP_AHEAD: how many rows' weights are requested together, the fastest on a GTX 1660 Ti; more rows spill
// registers.
struct Act { float4 x, y; };
struct Iq4xs {
static constexpr int BLOCK = 136, DOWN_AHEAD = 4 / BPC;
template <int T> static constexpr int UP_AHEAD = 2;
struct Part { uint32_t code; uint2 head; };
__device__ static __forceinline__ Part load(const uint8_t* block, int lane) {
    return {__ldg(reinterpret_cast<const uint32_t*>(block + 8) + lane), __ldg(reinterpret_cast<const uint2*>(block))};
}
__device__ static __forceinline__ float scale(const Part& p, int lane) {
    const uint2 head = p.head;
    const int sub = lane >> 2;   // 32 values a scale, 8 a lane
    const int ls = (int) ((head.y >> (4 * sub)) & 0xfu) | (int) (((head.x >> (16 + 2 * sub)) & 3u) << 4);
    return __half2float(*reinterpret_cast<const __half*>(&head.x)) * (float) (ls - 32);
}
// Four codes (16 bits, one a nibble) -> their IQ4 values + 128, a byte each.  A byte permute picks from 8 table bytes
// by a nibble's low three bits, so both halves of the table are looked up and bit 3 chooses.
__device__ static __forceinline__ uint32_t values4(uint32_t c) {
    const uint32_t sel = c & 0x7777u;
    const uint32_t lo = __byte_perm(0x3f2d1801u, 0x766a5d4fu, sel), hi = __byte_perm(0xa6998d81u, 0xf1d9c5b5u, sel);
    const uint32_t up = __byte_perm(0x0000ff00u, 0u, (c >> 3) & 0x1111u);
    return (lo & ~up) | (hi & up);
}
__device__ static __forceinline__ uint2 values(const Part& p, int) { return make_uint2(values4(p.code & 0xffffu), values4(p.code >> 16)); }
// a byte holds the values j and j + 16 of its 32
__device__ static __forceinline__ Act act(const float* block, int lane) {
    const float* xs = block + (lane >> 2) * 32 + (lane & 3) * 4;
    const float4 lo = *reinterpret_cast<const float4*>(xs), hi = *reinterpret_cast<const float4*>(xs + 16);
    return {make_float4(lo.x, hi.x, lo.y, hi.y), make_float4(lo.z, hi.z, lo.w, hi.w)};
}
};
// Q8_0: 34 bytes a 32 values, an FP16 scale and then the codes.  A lane's 8 codes start 2, 4, 6 or 0 bytes into an 8-byte
// word, by its 32 values' place in the block, so it loads that word and, unless they start it, the next: that one could
// lie behind the end of the matrix.
struct Q8_0 {
static constexpr int BLOCK = 272, DOWN_AHEAD = 2;
template <int T> static constexpr int UP_AHEAD = T == 1 ? 2 : 1;
struct Part { uint2 a, b; uint16_t d; };
__device__ static __forceinline__ Part load(const uint8_t* block, int lane) {
    const int head = (lane >> 2) * 34, codes = head + 2 + (lane & 3) * 8;
    const uint2* w = reinterpret_cast<const uint2*>(block) + (codes >> 3);
    return {__ldg(w), __ldg(w + ((codes & 7) != 0)), __ldg(reinterpret_cast<const uint16_t*>(block + head))};
}
__device__ static __forceinline__ float scale(const Part& p, int) { return __half2float(*reinterpret_cast<const __half*>(&p.d)); }
__device__ static __forceinline__ uint2 values(const Part& p, int lane) {
    const int at = ((lane >> 2) * 2 + 2) & 7;   // 0, 2, 4 or 6
    const bool odd = at & 4;
    const uint32_t x = odd ? p.a.y : p.a.x, y = odd ? p.b.x : p.a.y, z = odd ? p.b.y : p.b.x;
    const int bits = (at & 2) * 8;
    return make_uint2(__funnelshift_r(x, y, bits) ^ 0x80808080u, __funnelshift_r(y, z, bits) ^ 0x80808080u);
}
__device__ static __forceinline__ Act act(const float* block, int lane) {
    const float4* xs = reinterpret_cast<const float4*>(block) + 2 * lane;
    return {xs[0], xs[1]};
}
};
// Byte i of `v` (0 .. 255) minus 128 as a float, exactly: the byte becomes the mantissa's low end of 2^23.
template <int I> __device__ __forceinline__ float value(uint32_t v) {
    return __uint_as_float(__byte_perm(v, 0x4b000000u, 0x7440u | I)) - 8388736.0f;
}
template <int T, int P>
__device__ __forceinline__ void dot8(uint2 values, float scale, const Act* act, float (&acc)[P]) {
    const uint32_t a = values.x, b = values.y;
    const float w0 = value<0>(a), w1 = value<1>(a), w2 = value<2>(a), w3 = value<3>(a);
    const float w4 = value<0>(b), w5 = value<1>(b), w6 = value<2>(b), w7 = value<3>(b);
#pragma unroll
    for (int k = 0; k < T; ++k) {
        const float4 x = act[k].x, y = act[k].y;
        float s = w0 * x.x;
        s = fmaf(w1, x.y, s); s = fmaf(w2, x.z, s); s = fmaf(w3, x.w, s);
        s = fmaf(w4, y.x, s); s = fmaf(w5, y.y, s); s = fmaf(w6, y.z, s); s = fmaf(w7, y.w, s);
        acc[k] = fmaf(s, scale, acc[k]);
    }
}

// Block (g, kc): the rows of group g (or, g = DOWN_GROUPS, the injection's) against the columns of chunk kc.
template <class F, int T>
__global__ void __launch_bounds__(THREADS, T <= 4 ? 4 : 2) down_kernel(const Args m, float* __restrict__ part, float* __restrict__ ssg) {
    constexpr int DOWN_AHEAD = F::DOWN_AHEAD, BLOCK = F::BLOCK;
    static_assert(DOWN_RPW % DOWN_AHEAD == 0);
    constexpr int P = pow2_ceil(T);
    __shared__ __align__(16) float xs[T][KC];
    __shared__ float red[WARPS][T];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, g = blockIdx.x, kc = blockIdx.y, c = kc / CPS;
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T, inject = g == DOWN_GROUPS;
    const int row0 = (g * WARPS + warp) * DOWN_RPW;
    const uint8_t* w = m.a[0].q8_down + ((size_t) row0 * NKC + kc) * BPC * BLOCK;
    typename F::Part next[DOWN_AHEAD][BPC];
    uint4 wi[BPC];             // the injection's row: BF16,
    Q8_0::Part qi[BPC];        // or Q8_0 where the caller has it
    const bool q8_inject = m.a[0].q8_inject != nullptr;
    auto request = [&](int r) {
#pragma unroll
        for (int i = 0; i < DOWN_AHEAD; ++i)
#pragma unroll
            for (int b = 0; b < BPC; ++b) next[i][b] = F::load(w + ((size_t) (r + i) * NKC * BPC + b) * BLOCK, lane);
    };
    if (!inject) {
        request(0);
    } else if (warp < HC && q8_inject) {
#pragma unroll
        for (int b = 0; b < BPC; ++b) qi[b] = Q8_0::load(m.a[0].q8_inject + (((size_t) warp * NKC + kc) * BPC + b) * Q8_0::BLOCK, lane);
    } else if (warp < HC && m.a[0].w_inject != nullptr) {
#pragma unroll
        for (int b = 0; b < BPC; ++b)
            wi[b] = __ldg(reinterpret_cast<const uint4*>(m.a[0].w_inject + (size_t) warp * D + kc * KC + b * QK) + lane);
    }
    float ss[P];
#pragma unroll
    for (int k = 0; k < P; ++k) ss[k] = 0.0f;
    if (t < KC / 4) {
        const int col = kc * KC + 4 * t;
        const float4 n = __ldg(reinterpret_cast<const float4*>(m.a[0].w_norm + col));
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const FusedGrArgs& a = m.a[k];
            float4 r = *reinterpret_cast<const float4*>(a.R + col);
            if (a.apply) {
                const float gw = 2.0f * sigmoid(a.inj_prev[c] / (float) HC);
                const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + (col - c * N));
                r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y); r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
            }
            ss[k] = r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
            *reinterpret_cast<float4*>(&xs[k][4 * t]) = make_float4(r.x * n.x, r.y * n.y, r.z * n.z, r.w * n.w);
        }
    }
    if (g == 0 && t < KC / 4) {
        const float v = tsum<P>(ss, lane);
        if (owner) red[warp][tk] = v;
    }
    __syncthreads();
    if (g == 0 && t < T) {
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < KC / 4 / 32; ++i) s += red[i][t];
        ssg[t * NKC + kc] = s;
    }
    if (inject) {
        if (warp >= HC || !has_inject(m.a[0])) return;
        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int b = 0; b < BPC; ++b) {
            if (q8_inject) {
                Act act[T];
#pragma unroll
                for (int k = 0; k < T; ++k) act[k] = Q8_0::act(&xs[k][b * QK], lane);
                dot8<T>(Q8_0::values(qi[b], lane), Q8_0::scale(qi[b], lane), act, acc);
                continue;
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4 x = *reinterpret_cast<const float4*>(&xs[k][b * QK + 8 * lane]);
                const float4 y = *reinterpret_cast<const float4*>(&xs[k][b * QK + 8 * lane + 4]);
                float s = fmaf(__uint_as_float(wi[b].x << 16), x.x, acc[k]);
                s = fmaf(__uint_as_float(wi[b].x & 0xffff0000u), x.y, s);
                s = fmaf(__uint_as_float(wi[b].y << 16), x.z, s); s = fmaf(__uint_as_float(wi[b].y & 0xffff0000u), x.w, s);
                s = fmaf(__uint_as_float(wi[b].z << 16), y.x, s); s = fmaf(__uint_as_float(wi[b].z & 0xffff0000u), y.y, s);
                s = fmaf(__uint_as_float(wi[b].w << 16), y.z, s); acc[k] = fmaf(__uint_as_float(wi[b].w & 0xffff0000u), y.w, s);
            }
        }
        const float v = tsum<P>(acc, lane);
        if (owner) part[((size_t) tk * NKC + kc) * PR + LR + warp] = v;
        return;
    }
    Act act[BPC][T];
#pragma unroll
    for (int b = 0; b < BPC; ++b)
#pragma unroll
        for (int k = 0; k < T; ++k) act[b][k] = F::act(&xs[k][b * QK], lane);
#pragma unroll 1
    for (int r = 0; r < DOWN_RPW; r += DOWN_AHEAD) {
        typename F::Part now[DOWN_AHEAD][BPC];
#pragma unroll
        for (int i = 0; i < DOWN_AHEAD; ++i)
#pragma unroll
            for (int b = 0; b < BPC; ++b) now[i][b] = next[i][b];
        if (r + DOWN_AHEAD < DOWN_RPW) request(r + DOWN_AHEAD);
#pragma unroll
        for (int i = 0; i < DOWN_AHEAD; ++i) {
            float acc[P];
#pragma unroll
            for (int k = 0; k < P; ++k) acc[k] = 0.0f;
#pragma unroll
            for (int b = 0; b < BPC; ++b) dot8<T>(F::values(now[i][b], lane), F::scale(now[i][b], lane), act[b], acc);
            const float v = tsum<P>(acc, lane);
            if (owner) part[((size_t) tk * NKC + kc) * PR + row0 + r + i] = v;
        }
    }
}

// Block k: token k's scales, low-rank vector and injection from the partial sums, once for all blocks of `up`: in each
// of them the sums would be as much to read as the weights.  A thread has one row of partial sums.
constexpr int MID_THREADS = (PR + 31) / 32 * 32;
__global__ void __launch_bounds__(MID_THREADS) mid_kernel(const Args m, const float* __restrict__ part, const float* __restrict__ ssg) {
    __shared__ float rs[HC];
    const int r = threadIdx.x, k = blockIdx.x;
    const FusedGrArgs& a = m.a[k];
    const bool mine = r < LR || (r < PR && has_inject(a));
    float p[NKC];
#pragma unroll
    for (int j = 0; j < NKC; ++j) p[j] = mine ? part[((size_t) k * NKC + j) * PR + r] : 0.0f;
    if (r < HC) {
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < CPS; ++j) ss += ssg[k * NKC + r * CPS + j];
        a.rs[r] = rs[r] = rsqrtf(ss / (float) N + a.eps);
    }
    __syncthreads();
    if (!mine) return;
    float sum = 0.0f;
#pragma unroll
    for (int s = 0; s < HC; ++s) {
        float v = 0.0f;
#pragma unroll
        for (int j = 0; j < CPS; ++j) v += p[s * CPS + j];
        sum = fmaf(rs[s], v, sum);
    }
    if (r < LR) {
        const float x = sum / (float) HC;
        a.lo[r] = x / (1.0f + __expf(-x));
    } else {
        a.inject_out[r - LR] = sum;
    }
}

// Block b: the 32 columns from 32 b of the mixed output, i.e. those rows of the up projection in each stream.
template <class F, int T>
__global__ void __launch_bounds__(THREADS, T <= 4 ? 3 : 2) up_kernel(const Args m) {
    constexpr int AHEAD = F::template UP_AHEAD<T>, BLOCK = F::BLOCK;
    static_assert(UP_RPW % AHEAD == 0);
    constexpr int P = pow2_ceil(T);
    __shared__ float mix[T][HC][UP_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, d0 = blockIdx.x * UP_COLS;
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;
    // warp w holds the rows w * UP_RPW ..: half a stream's 32 columns
    const int c = warp * UP_RPW / UP_COLS, dd0 = warp * UP_RPW % UP_COLS;
    const size_t i0 = (size_t) c * N + d0 + dd0;
    const uint8_t* w = m.a[0].q8_up + i0 * BLOCK;
    struct Row { typename F::Part w; float R, norm, bo; } next[AHEAD];
    auto request = [&](int q) {
#pragma unroll
        for (int r = 0; r < AHEAD; ++r) {
            next[r].w = F::load(w + (size_t) (q + r) * BLOCK, lane);
            next[r].R = next[r].norm = next[r].bo = 0.0f;
            if (owner) {
                const FusedGrArgs& a = m.a[tk];
                next[r].R = a.R[i0 + q + r];
                next[r].norm = a.w_norm[i0 + q + r];
                if (a.apply) next[r].bo = a.bo_prev[d0 + dd0 + q + r];
            }
        }
    };
    request(0);
    const float rs = owner ? m.a[tk].rs[c] : 0.0f;
    const float gw = owner && m.a[tk].apply ? 2.0f * sigmoid(m.a[tk].inj_prev[c] / (float) HC) : 0.0f;
    Act act[T];
#pragma unroll
    for (int k = 0; k < T; ++k) act[k] = F::act(m.a[k].lo, lane);
#pragma unroll 1
    for (int q = 0; q < UP_RPW; q += AHEAD) {
        Row now[AHEAD];
#pragma unroll
        for (int r = 0; r < AHEAD; ++r) now[r] = next[r];
        if (q + AHEAD < UP_RPW) request(q + AHEAD);
#pragma unroll
        for (int r = 0; r < AHEAD; ++r) {
            float acc[P];
#pragma unroll
            for (int k = 0; k < P; ++k) acc[k] = 0.0f;
            dot8<T>(F::values(now[r].w, lane), F::scale(now[r].w, lane), act, acc);
            const float v = tsum<P>(acc, lane);
            if (owner) {
                float R = now[r].R;
                if (m.a[tk].apply) { R = fmaf(now[r].bo, gw, R); m.a[tk].R_out[i0 + q + r] = R; }
                mix[tk][c][dd0 + q + r] = R * now[r].norm * rs * sigmoid(v);
            }
        }
    }
    __syncthreads();
    if (warp >= T) return;
    float x = 0.0f;
#pragma unroll
    for (int s = 0; s < HC; ++s) x += mix[warp][s][lane];
    x /= (float) HC;
    m.a[warp].mixed[d0 + lane] = x;
    if (m.a[0].q8_mixed == nullptr) return;
    float amax = fabsf(x), sum = x;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float d = q8_1_finite(q81_div(amax, 127.0f));
    Q81* y = reinterpret_cast<Q81*>(m.a[warp].q8_mixed) + blockIdx.x;
    y->qs[lane] = q8_1_quant(x, d, amax);
    if (lane == 0) y->ds = q8_1_ds(d, sum);
}

template <class F, int T>
void launch(const Args& m, int n_tok, float* part, float* ssg, cudaStream_t st, unsigned long long* stamp, int i0) {
    if (n_tok != T) {
        if constexpr (T > 1) launch<F, T - 1>(m, n_tok, part, ssg, st, stamp, i0);
        return;
    }
    if (stamp) gpu_stamp(stamp, i0, (void*) st);
    down_kernel<F, T><<<dim3(DOWN_GROUPS + (has_inject(m.a[0]) ? 1 : 0), NKC), THREADS, 0, st>>>(m, part, ssg);
    if (stamp) gpu_stamp(stamp, i0 + 1, (void*) st);
    mid_kernel<<<T, MID_THREADS, 0, st>>>(m, part, ssg);
    up_kernel<F, T><<<UP_BLOCKS, THREADS, 0, st>>>(m);
}

}  // namespace

bool fused_gr_iq4xs_supported(int64_t n_embd, int64_t hc, int64_t hc_lr) {
    return SHAPE_OK && n_embd == N && hc == HC && hc_lr == LR;
}

bool fused_gr_read_iq4xs(const FusedGrArgs* a, int n_tok, float* scratch, void* stream, unsigned long long* stamp_buf, int stamp_i0) {
    bool ok = SHAPE_OK && n_tok >= 1 && n_tok <= kFusedGrMaxT && scratch != nullptr, q8 = ok;
    Args m;
    for (int t = 0; ok && t < n_tok; ++t) {
        const FusedGrArgs& x = m.a[t] = a[t];
        ok = x.R && x.w_norm && x.q8_down && x.q8_up && x.lo && x.rs && x.mixed && (!has_inject(x) || x.inject_out) &&
             (!x.apply || (x.bo_prev && x.inj_prev && x.R_out)) && x.q8_down == a[0].q8_down && x.q8_up == a[0].q8_up && x.q8_type == a[0].q8_type &&
             x.w_inject == a[0].w_inject && x.q8_inject == a[0].q8_inject && x.w_norm == a[0].w_norm;
        q8 = q8 && x.q8_mixed != nullptr;
    }
    ok = ok && (a[0].q8_type == 23 || a[0].q8_type == 8) && reinterpret_cast<uintptr_t>(a[0].q8_down) % 8 == 0 &&
         reinterpret_cast<uintptr_t>(a[0].q8_up) % 8 == 0 && reinterpret_cast<uintptr_t>(a[0].q8_inject) % 8 == 0;
    if (!ok) { std::fprintf(stderr, "fused_gr_read_iq4xs: invalid arguments\n"); std::exit(1); }
    if (!q8) for (int t = 0; t < n_tok; ++t) m.a[t].q8_mixed = nullptr;
    if constexpr (SHAPE_OK) {
        float* ssg = scratch + (size_t) n_tok * NKC * PR;
        const auto st = static_cast<cudaStream_t>(stream);
        if (a[0].q8_type == 8) {
            launch<Q8_0, kFusedGrMaxT>(m, n_tok, scratch, ssg, st, stamp_buf, stamp_i0);
            // said here and not where the weights are loaded, so that it stands for a read that ran
            static const bool said = std::fprintf(stderr, "strata: STRATA_HC_Q8_AHEAD=1: Q8_0 hyper-connection projections are read with the "
                                                          "kernels of STRATA_HC_IQ4XS\n") > 0;
            (void) said;
        } else launch<Iq4xs, kFusedGrMaxT>(m, n_tok, scratch, ssg, st, stamp_buf, stamp_i0);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "fused_gr_read_iq4xs: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return q8;
}

}  // namespace strata::kernels
