// src/kernels/cuda/two_pass.cu - see include/strata/kernels/two_pass.hpp.
//
// Layouts, with nb = K / 256 blocks of 256 values a row and 16 pieces of 16 values a block; m is how many tokens a dot wave works on: 12, 16, 20 or 28
// for a dense product (two_pass_tokens), 20 for an expert.
//   weights       [N / 128][nb][piece][128 rows] int4      a dot wave's 32 lanes read 512 bytes in a row, four times a piece
//   their scales  [N] float
//   activations   [T / m][nb][piece][m tokens] int4        all lanes of a wave read the same value
//   their scales  [T] float
#include "strata/kernels/two_pass.hpp"
#include "strata/kernels/two_pass_rule.hpp"

#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/i8_expert_rule.hpp"
#include "strata/kernels/i8_q2k.hpp"
#include "strata/kernels/i8_q3k.hpp"
#include "strata/kernels/iq_kernels.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"
#define ggml_cuda_dp4a(a, b, c) STRATA_DP4A((a), (b), (c))

namespace strata::kernels {
namespace {

#include "null_expert.cuh"
#include "i8_expert.cuh"   // the formats' decoders (i8_pack, i8_convert)

constexpr int TP_TOKENS = 16, TP_WAVES = 8, TP_ROWS = 128, TP_BLOCK = 256, TP_PIECES = 16;
constexpr int TP_EXPERT_TOKENS = 20;   // an expert's tokens a wave of the dot loop
constexpr int TP_MAX_BLOCKS = 32;      // the most blocks of 256 a row may have.  A CUDA block takes a whole row, 32 threads for every 256 values
constexpr int TP_MAX_EXPERT_BLOCKS = 16;   // an expert's: with twice as many the unpacking needs more registers than a multiprocessor has
constexpr float TP_MAGIC = 12582912.0f;   // 1.5 x 2^23

// round(v) for |v| <= 127, in the low byte
__device__ __forceinline__ uint32_t tp_code(float v, float inv) { return __float_as_uint(fmaf(v, inv, TP_MAGIC)) & 255u; }

// 16-bit float j of a 16-byte load
template <bool BF16>
__device__ __forceinline__ float tp_value(const uint32_t (&w)[4], int j) {
    const uint32_t h = (w[j >> 1] >> (16 * (j & 1))) & 0xffffu;
    return BF16 ? __uint_as_float(h << 16) : __half2float(__ushort_as_half((unsigned short) h));
}

// v in BF16, rounded to nearest even; a NaN stays one, which the rounding add would turn into an infinity or -0
__device__ __forceinline__ uint16_t tp_bf16(float v) {
    const uint32_t u = __float_as_uint(v);
    return (uint16_t) ((u & 0x7fffffffu) > 0x7f800000u ? (u >> 16) | 64u : (u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// 1 / (1 + e^-v), the same bits as written out like that, but without the branch per value that a division compiles to.  The branch is for denominators near 0 and
// for quotients that are denormal; this denominator is 1 or more, and where the quotient is denormal, under v = -87.3, the result is 0.
__device__ __forceinline__ float tp_sigmoid(float v) {
    const float d = 1.0f + __expf(-v);
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    r = fmaf(r, fmaf(-d, r, 1.0f), r);   // one Newton step, which rounds correctly from here
    return d > 8.5e37f ? 0.0f : r;       // a NaN is not greater, and stays
}

// up[0..K) = every column's largest |x|; a CUDA block takes 256 columns.  From 512 tokens on every fourth is looked at: a larger value elsewhere only makes the
// scale of its own token coarser.  Infinities and NaNs are left out; they spoil their token's outputs, and should not spoil the others'.
template <bool BF16>
__global__ void tp_columns_kernel(const uint16_t* __restrict__ x, long long ldx, float* __restrict__ up, int rows) {
    __shared__ float part[TP_WAVES][TP_BLOCK];
    const int b = blockIdx.x, lane = threadIdx.x & 31, wave = threadIdx.x >> 5, c = threadIdx.x;
    float m[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) m[j] = 0.0f;
    const int step = rows >= 512 ? 4 : 1;
#pragma unroll 4
    for (int r = wave * step; r < rows; r += TP_WAVES * step) {
        const uint4 v = *reinterpret_cast<const uint4*>(x + (long long) r * ldx + TP_BLOCK * b + 8 * lane);
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float a = fabsf(tp_value<BF16>(w, j));
            m[j] = a <= FLT_MAX ? fmaxf(m[j], a) : m[j];
        }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) part[wave][8 * lane + j] = m[j];
    __syncthreads();
    float a = 0.0f;
#pragma unroll
    for (int i = 0; i < TP_WAVES; ++i) a = fmaxf(a, part[i][c]);
    up[TP_BLOCK * b + c] = a;
}

// Those become up[0..K) = their square root and up[K..2K) = 1 / it, which evens the columns out: by at most a factor of 32 over the whole row, all of which
// shares a scale, so that an empty column's weights do not drown the others'.
__global__ void tp_even_kernel(float* __restrict__ up, int nb) {
    __shared__ float top[TP_WAVES];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, c = threadIdx.x;
    float t = 0.0f;
    for (int b = 0; b < nb; ++b) t = fmaxf(t, up[TP_BLOCK * b + c]);
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, o));
    if (lane == 0) top[wave] = t;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < TP_WAVES; ++i) t = fmaxf(t, top[i]);
    for (int b = 0; b < nb; ++b) {
        const float a = t > 0.0f ? sqrtf(fmaxf(up[TP_BLOCK * b + c], t * (1.0f / 1024.0f))) : 1.0f;
        up[TP_BLOCK * b + c] = a;
        up[(nb + b) * TP_BLOCK + c] = 1.0f / a;
    }
}

__global__ void tp_ones_kernel(float* __restrict__ v) { v[blockIdx.x * TP_BLOCK + threadIdx.x] = 1.0f; }

// ratio[k] = |input[k]| over the largest weight of column k, which is taken for at least a 1,024th of the largest of all.  A CUDA block takes 256 columns of unpacked
// weights; it runs once a matrix, so nothing here is made fast.
__global__ void tp_ratio_kernel(const int4* __restrict__ w, const float* __restrict__ ws, int nb, int tiles, const float* __restrict__ input, float* __restrict__ ratio) {
    const int b = blockIdx.x, c = threadIdx.x;
    float top = 0.0f, most = 0.0f;
    for (int g = 0; g < tiles; ++g) {
        const int8_t* const p = (const int8_t*) (w + ((size_t) (g * nb + b) * TP_PIECES + (c >> 4)) * TP_ROWS) + (c & 15);
        for (int r = 0; r < TP_ROWS; ++r) {
            const float s = ws[g * TP_ROWS + r];
            top = fmaxf(top, fabsf((float) p[16 * r]) * s);
            most = fmaxf(most, 127.0f * s);   // a row's largest weight is its code 127
        }
    }
    top = fmaxf(top, most * (1.0f / 1024.0f));
    ratio[TP_BLOCK * b + c] = top > 0.0f ? fabsf(input[TP_BLOCK * b + c]) / top : 0.0f;
}

// A lane takes 32 values, 8 lanes a block of 256.  A CUDA block holds whole rows, whose lanes find the row's largest value together: `rows` neighbouring ones.
// `branch` 0: 128 neighbouring rows make a tile.  Otherwise a tile is 32 neighbouring rows of each of four branches, which are `branch` rows apart.
// A lane's columns are the same in all of its rows, so it holds their multipliers in registers: they are 128 bytes, and a row's weights 34 or fewer.
template <int TYPE>
__global__ void tp_weights_kernel(const uint8_t* __restrict__ W, size_t row_bytes, const float* __restrict__ up, int nb, size_t N, int rows,
                                  int4* __restrict__ out, float* __restrict__ scale, int branch) {
    uint32_t kv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) kv[i] = TYPE == 23 ? reinterpret_cast<const uint32_t*>(kvalues_iq4nl)[i] : 0u;
    __shared__ float tops[TP_MAX_BLOCKS];
    const int part = threadIdx.x & 7, unit = threadIdx.x >> 3, b = unit % nb, nth = unit / nb;
    float e[32];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float4 f = reinterpret_cast<const float4*>(up + TP_BLOCK * b + 32 * part)[j];
        e[4 * j] = f.x; e[4 * j + 1] = f.y; e[4 * j + 2] = f.z; e[4 * j + 3] = f.w;
    }
    for (size_t first = (size_t) blockIdx.x * rows; first < N; first += (size_t) gridDim.x * rows) {
        const size_t n = first + nth;   // the row of the tiles; none past N, which is a multiple of 128 and so of `rows`
        const int row = (int) (n % TP_ROWS);
        const size_t group = n / TP_ROWS, from = branch ? (size_t) (row >> 5) * branch + group * 32 + (row & 31) : n;
        I8P const bp = (I8P) W + from * row_bytes + (size_t) b * (TYPE == 8 ? 8 * 34 : i8_block_bytes(TYPE));
        uint32_t raw[I8NR<TYPE>], packed[I8NW<TYPE>], q[8];
        if constexpr (TYPE == 8) {
            I8P const c = bp + 34 * part;
#pragma unroll
            for (int k = 0; k < 8; ++k) raw[k] = i8_ld32(c + 2 + 4 * k);
            raw[8] = i8_ld16(c);
        } else if constexpr (TYPE == 13) {
            const uint4 w[5] = {i8_ld128(bp + 48 + 32 * (part >> 1)), i8_ld128(bp + 64 + 32 * (part >> 1)), i8_ld128(bp), i8_ld128(bp + 16), i8_ld128(bp + 32)};
#pragma unroll
            for (int k = 0; k < 5; ++k) { raw[4 * k] = w[k].x; raw[4 * k + 1] = w[k].y; raw[4 * k + 2] = w[k].z; raw[4 * k + 3] = w[k].w; }
        } else {
            const uint2 w[3] = {i8_ld64(bp + 8 + 16 * part), i8_ld64(bp + 16 + 16 * part), i8_ld64(bp)};
#pragma unroll
            for (int k = 0; k < 3; ++k) { raw[2 * k] = w[k].x; raw[2 * k + 1] = w[k].y; }
        }
        int m0, m1;
        float base, minimum = 0.0f;
        i8_pack<TYPE>(raw, part, packed);
        i8_convert<TYPE>(packed, nullptr, nullptr, kv, q, m0, m1, base, part, &minimum);   // these three types have one integer scale a sub-block, m0
        const float k = i8_unit_scale(TYPE) ? base : base * (float) m0;
        float v[32], top = 0.0f;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            v[j] = fmaf((float) (int8_t) (q[j >> 2] >> (8 * (j & 3))), k, minimum) * e[j];
            top = fmaxf(top, fabsf(v[j]));
        }
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
        if (part == 0) tops[unit] = top;
        __syncthreads();
        for (int k = 0; k < nb; ++k) top = fmaxf(top, tops[nth * nb + k]);
        __syncthreads();   // the next rows' may be stored only now
        const float inv = top > 0.0f ? 127.0f / top : 0.0f;
        uint32_t c[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) c[j] = tp_code(v[4 * j], inv) | tp_code(v[4 * j + 1], inv) << 8 | tp_code(v[4 * j + 2], inv) << 16 | tp_code(v[4 * j + 3], inv) << 24;
        int4* const o = out + ((group * nb + b) * TP_PIECES + 2 * part) * TP_ROWS + row;
        o[0] = make_int4((int) c[0], (int) c[1], (int) c[2], (int) c[3]);
        o[TP_ROWS] = make_int4((int) c[4], (int) c[5], (int) c[6], (int) c[7]);
        if (part == 0 && b == 0) scale[n] = top * (1.0f / 127.0f);
    }
}

// a CUDA block does one token at a time, of which a wave takes 256 values and a lane 8; TOKENS: how many tokens a wave of the dot loop takes
template <bool BF16, int TOKENS>
__global__ void tp_activations_kernel(const uint16_t* __restrict__ x, long long ldx, int nb, const float* __restrict__ down, int4* __restrict__ out,
                                      float* __restrict__ scale, int rows) {
    __shared__ float tops[TP_MAX_BLOCKS];
    const int b = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float4 u0 = *reinterpret_cast<const float4*>(down + TP_BLOCK * b + 8 * lane), u1 = *reinterpret_cast<const float4*>(down + TP_BLOCK * b + 8 * lane + 4);
    const float u[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
    for (int r = blockIdx.x; r < rows; r += gridDim.x) {
        const uint4 l = *reinterpret_cast<const uint4*>(x + (long long) r * ldx + TP_BLOCK * b + 8 * lane);
        const uint32_t w[4] = {l.x, l.y, l.z, l.w};
        float v[8], top = 0.0f;
        bool odd = false;   // fmaxf ignores a NaN, so it is looked for apart
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = tp_value<BF16>(w, j) * u[j];
            top = fmaxf(top, fabsf(v[j]));
            odd |= !(fabsf(v[j]) <= FLT_MAX);
        }
        if (odd) top = INFINITY;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
        if (lane == 0) tops[b] = top;
        __syncthreads();
        for (int k = 0; k < nb; ++k) top = fmaxf(top, tops[k]);
        __syncthreads();   // the next token's may be stored only now
        const float inv = top > 0.0f ? 127.0f / top : 0.0f;
        uint32_t c[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) c[j] = tp_code(v[4 * j], inv) | tp_code(v[4 * j + 1], inv) << 8 | tp_code(v[4 * j + 2], inv) << 16 | tp_code(v[4 * j + 3], inv) << 24;
        int4* const o = out + (((size_t) (r / TOKENS) * nb + b) * TP_PIECES + (lane >> 1)) * TOKENS + r % TOKENS;
        reinterpret_cast<uint2*>(o)[lane & 1] = make_uint2(c[0], c[1]);
        // NAN here makes all of this token's outputs NaN, and nobody else's
        if (lane == 0 && b == 0) scale[r] = top <= FLT_MAX ? top * (1.0f / 127.0f) : NAN;
    }
}

// A wave: TOKENS tokens x 128 rows, 4 rows a lane, through the whole width, in whole numbers until the end: a sum of TP_MAX_BLOCKS x 256 products stays under 2^28.
// One block an SM: 48 to 112 running sums take most of the 255 registers a thread can have, and with nothing to wait for but the first-level cache, 8 waves keep the SM busy.
template <int TOKENS>
__global__ void __launch_bounds__(TP_WAVES * 32, 1) tp_dot_kernel(const int4* __restrict__ w, const float* __restrict__ ws, const int4* __restrict__ a,
                                                                   const float* __restrict__ as, float* __restrict__ y, long long N, int nb, int T) {
    const int lane = threadIdx.x & 31, group = blockIdx.x * TP_WAVES + (threadIdx.x >> 5);
    if (group * TOKENS >= T) return;
    w += (size_t) blockIdx.y * nb * TP_PIECES * TP_ROWS + lane;
    ws += (size_t) blockIdx.y * TP_ROWS + lane;
    a += (size_t) group * nb * TP_PIECES * TOKENS;
    as += (size_t) group * TOKENS;
    int q[TOKENS][4];
#pragma unroll
    for (int j = 0; j < TOKENS; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) q[j][i] = 0;
#pragma unroll 2
    for (int p = 0; p < nb * TP_PIECES; ++p) {
        int4 r[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) r[i] = w[32 * i];
#pragma unroll
        for (int j = 0; j < TOKENS; ++j) {
            const int4 v = a[j];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                q[j][i] = ggml_cuda_dp4a(r[i].w, v.w, ggml_cuda_dp4a(r[i].z, v.z, ggml_cuda_dp4a(r[i].y, v.y, ggml_cuda_dp4a(r[i].x, v.x, q[j][i]))));
        }
        w += TP_ROWS;
        a += TOKENS;
    }
    float k[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) k[i] = ws[32 * i];
#pragma unroll
    for (int j = 0; j < TOKENS; ++j)
        if (group * TOKENS + j < T) {
            float* const o = y + (long long) (group * TOKENS + j) * N + (long long) blockIdx.y * TP_ROWS + lane;
            const float s = as[j];
#pragma unroll
            for (int i = 0; i < 4; ++i) o[32 * i] = (float) q[j][i] * (k[i] * s);
        }
}

// The dot loop for 256 inputs, ending in the hyper-connections' mix (gr_mix_r, src/prefill/kernels.cu, whose arithmetic it repeats).  A tile holds the same
// 32 values of all four branches, so a lane ends up with the four gates of one value and needs no other lane's.
constexpr int TP_BRANCHES = 4;
template <bool R16>
__global__ void __launch_bounds__(TP_WAVES * 32, 1) tp_dot_mix_kernel(const int4* __restrict__ weights, const float* __restrict__ weight_scales,
                                                                       const int4* __restrict__ activations, const float* __restrict__ activation_scales,
                                                                       const void* __restrict__ R, const float* __restrict__ rs, const float* __restrict__ w_norm,
                                                                       float* __restrict__ mixed, uint16_t* __restrict__ mixed_bf16, uint16_t* __restrict__ mixed_fp16,
                                                                       int n_embd, int T) {
    const int lane = threadIdx.x & 31, tile = blockIdx.x, d = 32 * tile + lane;
    const int group = blockIdx.y * TP_WAVES + (threadIdx.x >> 5), t0 = group * TP_TOKENS, n = min(TP_TOKENS, T - t0);
    if (n <= 0) return;
    const float* const ws = weight_scales + (size_t) tile * TP_ROWS + lane;
    const int4* w = weights + (size_t) tile * TP_PIECES * TP_ROWS + lane;
    const int4* a = activations + (size_t) group * TP_PIECES * TP_TOKENS;
    const float* const as = activation_scales + (size_t) group * TP_TOKENS;
    int q[TP_TOKENS][TP_BRANCHES];
#pragma unroll
    for (int j = 0; j < TP_TOKENS; ++j)
#pragma unroll
        for (int c = 0; c < TP_BRANCHES; ++c) q[j][c] = 0;
#pragma unroll 2
    for (int p = 0; p < TP_PIECES; ++p) {
        int4 r[TP_BRANCHES];
#pragma unroll
        for (int c = 0; c < TP_BRANCHES; ++c) r[c] = w[32 * c];
#pragma unroll
        for (int j = 0; j < TP_TOKENS; ++j) {
            const int4 v = a[j];
#pragma unroll
            for (int c = 0; c < TP_BRANCHES; ++c)
                q[j][c] = ggml_cuda_dp4a(r[c].w, v.w, ggml_cuda_dp4a(r[c].z, v.z, ggml_cuda_dp4a(r[c].y, v.y, ggml_cuda_dp4a(r[c].x, v.x, q[j][c]))));
        }
        w += TP_ROWS;
        a += TP_TOKENS;
    }
    // all of the group's state at once: one wait, not one a token
    float x[TP_TOKENS][TP_BRANCHES], k[TP_BRANCHES], norm[TP_BRANCHES];
#pragma unroll
    for (int j = 0; j < TP_TOKENS; ++j) {
        const size_t state = (size_t) (t0 + min(j, n - 1)) * TP_BRANCHES * n_embd + d;   // tokens past the last read that one's
#pragma unroll
        for (int c = 0; c < TP_BRANCHES; ++c)
            if constexpr (R16) x[j][c] = 4.0f * __half2float(static_cast<const __half*>(R)[state + c * n_embd]);
            else x[j][c] = static_cast<const float*>(R)[state + c * n_embd];
    }
#pragma unroll
    for (int c = 0; c < TP_BRANCHES; ++c) { k[c] = ws[32 * c]; norm[c] = w_norm[c * n_embd + d]; }
#pragma unroll
    for (int j = 0; j < TP_TOKENS; ++j)
        if (j < n) {
            const size_t t = t0 + j;
            const float4 f = *reinterpret_cast<const float4*>(rs + t * TP_BRANCHES);
            const float row[TP_BRANCHES] = {f.x, f.y, f.z, f.w}, scale = as[j];
            float s = 0.0f;
#pragma unroll
            for (int c = 0; c < TP_BRANCHES; ++c) {
                const float gate = (float) q[j][c] * (k[c] * scale);
                s = fmaf(x[j][c] * row[c] * norm[c], tp_sigmoid(gate), s);
            }
            s /= (float) TP_BRANCHES;
            const size_t o = t * n_embd + d;
            if (mixed) mixed[o] = s;
            if (mixed_bf16) mixed_bf16[o] = tp_bf16(s);
            if (mixed_fp16) mixed_fp16[o] = __half_as_ushort(__float2half_rn(s));
        }
}

// where the parts of the scratch start
struct TpDense {
    size_t weights, activations, weight_scales, activation_scales, columns, bytes;
    TpDense(int64_t T, int64_t N, int64_t K) {
        const size_t nb = (size_t) K / TP_BLOCK, rows = ((size_t) T + 27 + 3) / 4 * 4;   // room for whole tiles of 12, 16, 20 or 28 tokens
        size_t at = 0;
        const auto take = [&](size_t n) { const size_t o = at; at += n; return o; };   // every part is a multiple of 16 bytes
        weights = take((size_t) N * (size_t) K);
        activations = take(rows * (size_t) K);
        weight_scales = take((size_t) N * sizeof(float));
        activation_scales = take(rows * sizeof(float));
        columns = take(2 * (size_t) K * sizeof(float));
        bytes = at;
    }
};

// the multiprocessors of the current device, 0 when it does not say.  Callers can do without the count, so a failed question must not stay behind as CUDA's last
// error: the check after the launches would take it for theirs.
int tp_processors() {
    static std::atomic<int> known[64];   // 1 + the count
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= 64) { (void) cudaGetLastError(); return 0; }
    if (const int k = known[d].load(std::memory_order_relaxed)) return k - 1;
    int n = 0;
    if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d) != cudaSuccess) { (void) cudaGetLastError(); n = 0; }
    known[d].store(1 + n, std::memory_order_relaxed);
    return n;
}
// Blocks for a kernel whose blocks can each take any share of `n` pieces of work: `each` a multiprocessor.  A block that ends after one piece costs about as
// much again as the piece: it has to be started, and to load what all pieces need.
unsigned tp_blocks(int64_t n, int each) {
    const int64_t most = tp_processors() > 0 ? (int64_t) tp_processors() * each : 65535;
    return (unsigned) std::min(n, std::min<int64_t>(most, 65535));
}
template <int TYPE>
void tp_weights(const void* W, int64_t N, int64_t K, const float* up, int4* out, float* scale, cudaStream_t s, int branch = 0) {
    const int nb = (int) (K / TP_BLOCK);
    int rows = 1;
    while (2 * rows * nb <= 32) rows *= 2;   // a power of two, so that it divides N
    // two are as many as a multiprocessor holds at a time (GTX 1660 Ti)
    tp_weights_kernel<TYPE><<<tp_blocks(N / rows, 2), 8 * nb * rows, 0, s>>>((const uint8_t*) W, iq_row_bytes(TYPE, K), up, nb, (size_t) N, rows, out, scale, branch);
}
template <bool BF16, int TOKENS>
void tp_activations(const uint16_t* X, int64_t ldx, int64_t K, int64_t T, float* columns, int4* out, float* scale, cudaStream_t s) {
    const int nb = (int) (K / TP_BLOCK);
    tp_columns_kernel<BF16><<<nb, TP_BLOCK, 0, s>>>(X, ldx, columns, (int) T);
    tp_even_kernel<<<1, TP_BLOCK, 0, s>>>(columns, nb);
    // Short rows gain nothing from fewer blocks: their kernel runs at the memory's speed as it is.  For long ones six a multiprocessor measured best, though it
    // holds only one of 8,192 values at a time.
    tp_activations_kernel<BF16, TOKENS><<<nb > 16 ? tp_blocks(T, 6) : (unsigned) std::min<int64_t>(T, 65535), nb * 32, 0, s>>>(X, ldx, nb, columns + K, out, scale, (int) T);
}

void tp_weights_any(int type, const void* W, int64_t N, int64_t K, const float* up, int4* out, float* scale, cudaStream_t s) {
    if (type == 8) tp_weights<8>(W, N, K, up, out, scale, s);
    else if (type == 13) tp_weights<13>(W, N, K, up, out, scale, s);
    else tp_weights<23>(W, N, K, up, out, scale, s);
}
template <int TOKENS>
void tp_dot(const int4* w, const float* ws, const int4* a, const float* as, float* Y, int64_t T, int64_t N, int64_t K, cudaStream_t s) {
    constexpr int kTokens = TOKENS * TP_WAVES;
    tp_dot_kernel<TOKENS><<<dim3((unsigned) ((T + kTokens - 1) / kTokens), (unsigned) (N / TP_ROWS)), TP_WAVES * 32, 0, s>>>(w, ws, a, as, Y, N, (int) (K / TP_BLOCK), (int) T);
}
template <int TOKENS>
void tp_dense(int type, const void* W, int64_t N, int64_t K, const uint16_t* X, int64_t ldx, float* Y, int64_t T, const TpDense& at, char* base, cudaStream_t s, bool x_bf16) {
    int4 *const w = (int4*) (base + at.weights), *const a = (int4*) (base + at.activations);
    float *const ws = (float*) (base + at.weight_scales), *const as = (float*) (base + at.activation_scales), *const columns = (float*) (base + at.columns);
    if (x_bf16) tp_activations<true, TOKENS>(X, ldx, K, T, columns, a, as, s);
    else tp_activations<false, TOKENS>(X, ldx, K, T, columns, a, as, s);
    tp_weights_any(type, W, N, K, columns, w, ws, s);
    tp_dot<TOKENS>(w, ws, a, as, Y, T, N, K, s);
}

// what every product here needs of its weights, its size and its scratch
bool tp_covers(int type, const void* W, int64_t N, int64_t K, int64_t T, const void* scratch) {
    if ((type != 8 && type != 13 && type != 23) || T <= 0 || T > INT32_MAX / 2 || N <= 0 || K <= 0 || N % TP_ROWS || K % TP_BLOCK) return false;
    if (N / TP_ROWS > 65535 || K / TP_BLOCK > TP_MAX_BLOCKS) return false;   // a grid's limit, and a CUDA block's: 32 lanes for every 256 inputs
    return (((uintptr_t) W | (uintptr_t) scratch) & 15u) == 0;
}
void tp_check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// ---- experts ----
//
// The same two passes for a launch of experts: gate and up, then down.  Without shared memory a wave has nothing in common with its neighbours, so a block takes
// eight consecutive pairs of (128 rows, 20 tokens of one expert) whichever experts those belong to, and only an expert's last 20 leave places empty.
struct TpExperts {   // a launch: the caller's arrays and the parts of the scratch
    const unsigned long long* blob;
    const int32_t *start, *n, *dst, *tok;
    const block_q8_1* x;
    float* out;
    int32_t* group;                       // [n + 1]: every expert's first group of TP_EXPERT_TOKENS tokens
    int4 *w_gu, *w_down, *a, *h;          // unpacked weights, activations, hidden features; laid out as the dense kernels' (one expert after the other)
    float *ws_gu, *ws_down, *as, *hs;     // their scales, one a row or token
    uint16_t* raw;                        // the hidden features before they are quantized: BF16, a row a token
    float *down, *up_max;                 // 1 / a column's multiplier; the largest multiplier of every 32 columns
    uint16_t* up;                         // the multipliers, FP16
    int n_ff, n_embd;
    size_t gu_row, d_row, up_off, down_off;
};
constexpr int TP_FEATURES = 64;   // hidden features that one wave of the gate and up loop makes

// the last i in [0, n) with off[i] <= v; experts without tokens share their successor's offset and are passed over
__device__ __forceinline__ int tp_find(const int32_t* off, int n, int v) {
    int lo = 0, hi = n - 1;
    while (lo < hi) {
        const int m = (lo + hi + 1) >> 1;
        if (off[m] <= v) lo = m; else hi = m - 1;
    }
    return lo;
}

// one thread does it: at most a few dozen experts a launch
__global__ void tp_groups_kernel(TpExperts c) {
    if (threadIdx.x != 0) return;
    const int n = *c.n;
    int s = 0;
    for (int g = 0; g < n; ++g) {
        c.group[g] = s;
        s += (c.start[g + 1] - c.start[g] + TP_EXPERT_TOKENS - 1) / TP_EXPERT_TOKENS;
    }
    c.group[n] = s;
}

// tp_columns_kernel for activations that are int8 already: down[] = the columns' largest.  About 512 tokens of the launch are looked at.
__global__ void tp_expert_columns_kernel(TpExperts c) {
    __shared__ float part[TP_WAVES][TP_BLOCK];
    const int b = blockIdx.x, lane = threadIdx.x & 31, wave = threadIdx.x >> 5, col = threadIdx.x;
    const int first = c.start[0], last = c.start[*c.n], step = max(1, (last - first) / 512);
    float m[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) m[j] = 0.0f;
#pragma unroll 2
    for (int e = first + wave * step; e < last; e += TP_WAVES * step) {
        const block_q8_1* const p = c.x + (size_t) c.tok[e] * (c.n_embd / 32) + 8 * b + (lane >> 2);
        const float d = __uint_as_float(*(const uint32_t*) &p->ds);
        const uint32_t v[2] = {((const uint32_t*) p->qs)[2 * (lane & 3)], ((const uint32_t*) p->qs)[2 * (lane & 3) + 1]};
        if (!(fabsf(d) <= FLT_MAX)) continue;
#pragma unroll
        for (int j = 0; j < 8; ++j) m[j] = fmaxf(m[j], fabsf(d * (float) (int8_t) (v[j >> 2] >> (8 * (j & 3)))));
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) part[wave][8 * lane + j] = m[j];
    __syncthreads();
    float a = 0.0f;
#pragma unroll
    for (int i = 0; i < TP_WAVES; ++i) a = fmaxf(a, part[i][col]);
    c.down[TP_BLOCK * b + col] = a;
}

// tp_even_kernel for them.  The multipliers run up to 1 and are stored in FP16, as the weights are unpacked there.
__global__ void tp_expert_even_kernel(TpExperts c) {
    __shared__ float top[TP_WAVES];
    const int nb = c.n_embd / TP_BLOCK, lane = threadIdx.x & 31, wave = threadIdx.x >> 5, col = threadIdx.x;
    float t = 0.0f;
    for (int b = 0; b < nb; ++b) t = fmaxf(t, c.down[TP_BLOCK * b + col]);
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, o));
    if (lane == 0) top[wave] = t;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < TP_WAVES; ++i) t = fmaxf(t, top[i]);
    for (int b = 0; b < nb; ++b) {
        const __half h = __float2half(t > 0.0f ? fmaxf(sqrtf(c.down[TP_BLOCK * b + col] / t), 1.0f / 32.0f) : 1.0f);
        float u = __half2float(h);
        c.up[TP_BLOCK * b + col] = __half_as_ushort(h);
        c.down[TP_BLOCK * b + col] = 1.0f / u;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) u = fmaxf(u, __shfl_xor_sync(0xffffffffu, u, o));
        if (lane == 0) c.up_max[TP_WAVES * b + wave] = u;
    }
}

// a CUDA block is one entry, a wave one block of 256 of its values
__global__ void tp_gather_kernel(TpExperts c) {
    __shared__ float tops[TP_MAX_EXPERT_BLOCKS];
    const int lane = threadIdx.x & 31, n = *c.n, nb = c.n_embd / TP_BLOCK, e = c.start[0] + blockIdx.x, b = threadIdx.x >> 5;
    if (e >= c.start[n]) return;
    const int g = tp_find(c.start, n, e), at = c.group[g] * TP_EXPERT_TOKENS + e - c.start[g];
    const block_q8_1* const p = c.x + (size_t) c.tok[e] * (c.n_embd / 32) + 8 * b + (lane >> 2);
    const float d = __uint_as_float(*(const uint32_t*) &p->ds);
    const uint32_t w[2] = {((const uint32_t*) p->qs)[2 * (lane & 3)], ((const uint32_t*) p->qs)[2 * (lane & 3) + 1]};
    const float4 u0 = *(const float4*) (c.down + TP_BLOCK * b + 8 * lane), u1 = *(const float4*) (c.down + TP_BLOCK * b + 8 * lane + 4);
    const float u[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
    float v[8], top = fabsf(d) <= FLT_MAX ? 0.0f : INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = d * u[i] * (float) (int8_t) (w[i >> 2] >> (8 * (i & 3)));
        top = fmaxf(top, fabsf(v[i]));
    }
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
    if (lane == 0) tops[b] = top;
    __syncthreads();
    for (int k = 0; k < nb; ++k) top = fmaxf(top, tops[k]);
    const float inv = top > 0.0f ? 127.0f / top : 0.0f;
    uint32_t q[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) q[i] = tp_code(v[4 * i], inv) | tp_code(v[4 * i + 1], inv) << 8 | tp_code(v[4 * i + 2], inv) << 16 | tp_code(v[4 * i + 3], inv) << 24;
    ((uint2*) (c.a + (((size_t) (at / TP_EXPERT_TOKENS) * nb + b) * TP_PIECES + (lane >> 1)) * TP_EXPERT_TOKENS + at % TP_EXPERT_TOKENS))[lane & 1] = make_uint2(q[0], q[1]);
    if (lane == 0 && b == 0) c.as[at] = top <= FLT_MAX ? top * (1.0f / 127.0f) : NAN;
}

// The hidden features to int8, one scale a token.  A CUDA block is one entry, a wave 256 of its features.
__global__ void tp_hidden_kernel(TpExperts c) {
    __shared__ float tops[TP_MAX_EXPERT_BLOCKS];
    const int lane = threadIdx.x & 31, n = *c.n, nb = c.n_ff / TP_BLOCK, e = c.start[0] + blockIdx.x, b = threadIdx.x >> 5;
    if (e >= c.start[n]) return;
    const int g = tp_find(c.start, n, e), at = c.group[g] * TP_EXPERT_TOKENS + e - c.start[g];
    const uint4 l = *(const uint4*) (c.raw + (size_t) at * c.n_ff + TP_BLOCK * b + 8 * lane);
    const uint32_t w[4] = {l.x, l.y, l.z, l.w};
    float v[8], top = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = tp_value<true>(w, i);
        top = fabsf(v[i]) <= FLT_MAX ? fmaxf(top, fabsf(v[i])) : INFINITY;
    }
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
    if (lane == 0) tops[b] = top;
    __syncthreads();
    for (int k = 0; k < nb; ++k) top = fmaxf(top, tops[k]);
    const float inv = top > 0.0f ? 127.0f / top : 0.0f;
    uint32_t q[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) q[i] = tp_code(v[4 * i], inv) | tp_code(v[4 * i + 1], inv) << 8 | tp_code(v[4 * i + 2], inv) << 16 | tp_code(v[4 * i + 3], inv) << 24;
    ((uint2*) (c.h + (((size_t) (at / TP_EXPERT_TOKENS) * nb + b) * TP_PIECES + (lane >> 1)) * TP_EXPERT_TOKENS + at % TP_EXPERT_TOKENS))[lane & 1] = make_uint2(q[0], q[1]);
    if (lane == 0 && b == 0) c.hs[at] = top <= FLT_MAX ? top * (1.0f / 127.0f) : NAN;
}

__device__ __forceinline__ __half2 tp_half2(uint32_t v) { return *(__half2*) &v; }
__device__ __forceinline__ uint32_t tp_bits(__half2 v) { return *(uint32_t*) &v; }

// IQ4_XS to int8 with one scale a row.  Every expert's weights are unpacked for that expert alone, so this pass is made for speed: a thread takes one row's
// block of 256 and a wave 32 neighbouring rows, which makes its stores contiguous; the products run on the FP16 pipe, and adding 1,536 there leaves the
// rounded value in the low byte.  The scale comes from a bound, not from the values: the table reaches 127, so a sub-block of 32 stays within
// 127 x |its scale| x the largest multiplier of its columns.  The waves of a CUDA block have the blocks of the same rows, and find each row's bound together.
template <bool GU>
__global__ void tp_expert_weights_kernel(TpExperts c) {
    __shared__ float tops[TP_MAX_EXPERT_BLOCKS][32];
    const int nb = (GU ? c.n_embd : c.n_ff) / TP_BLOCK, groups = (GU ? 2 * c.n_ff : c.n_embd) / TP_ROWS;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, b = wave % nb, set = wave / nb, per_expert = groups * 4;
    const int i = blockIdx.x * (blockDim.x / (32 * nb)) + set;   // counts (expert, 128 rows, 32 rows)
    const int g = i / per_expert, in = i % per_expert, r = in >> 2, row = 32 * (in & 3) + lane;
    // nothing to do for waves past the last expert, or for an expert whose weights are missing: the down product writes its zeros
    const bool idle = g >= *c.n || c.blob[g] == 0;
    if (idle) { __syncthreads(); return; }
    // gate and up: every 128 rows are 64 gate rows and the 64 up rows of the same features
    const size_t off = GU ? (row >= TP_FEATURES ? c.up_off : (size_t) 0) + (size_t) (TP_FEATURES * r + row % TP_FEATURES) * c.gu_row : c.down_off + (size_t) (TP_ROWS * r + row) * c.d_row;
    I8P const p = I8_GPTR(c.blob[g]) + off + (size_t) b * 136;
    // the block's 136 bytes in nine 16-byte loads from the 16-byte boundary at or below them: 8 bytes below in odd blocks
    const int odd = b & 1;
    uint32_t w[32], z[36];
#pragma unroll
    for (int k = 0; k < 9; ++k) {
        const uint4 l = i8_ld128(p - 8 * odd + 16 * k);
        z[4 * k] = l.x; z[4 * k + 1] = l.y; z[4 * k + 2] = l.z; z[4 * k + 3] = l.w;
    }
    const uint32_t head[2] = {odd ? z[2] : z[0], odd ? z[3] : z[1]};
#pragma unroll
    for (int k = 0; k < 32; ++k) w[k] = odd ? z[4 + k] : z[2 + k];
    float m[8], top = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        m[k] = (float) ((int) (((head[1] >> (4 * k)) & 15u) | (((head[0] >> (16 + 2 * k)) & 3u) << 4)) - 32);
        top = fmaxf(top, fabsf(m[k]) * (GU ? c.up_max[TP_WAVES * b + k] : 1.0f));
    }
    const float base = i8_half(head[0]);
    top *= fabsf(base);
    if (!(top <= FLT_MAX)) top = INFINITY;   // the search for the row's largest would pass over a NaN
    tops[wave][lane] = top;
    __syncthreads();
    for (int k = 0; k < nb; ++k) top = fmaxf(top, tops[set * nb + k][lane]);
    const float inv = top > 0.0f ? base / top : 0.0f;
    const __half2 magic = __float2half2_rn(1536.0f);
    // kvalues_iq4nl as FP16, its low and its high bytes: i8_table16 looks both up, so weights become FP16 without a conversion
    const uint32_t nl_low[4] = {0x103080F0u, 0x00806020u, 0xC0408000u, 0x109050A0u}, nl_high[4] = {0xD4D5D6D7u, 0xC9CDD0D2u, 0x504E4A3Cu, 0x57555452u};
    int4* const o = (GU ? c.w_gu : c.w_down) + ((size_t) (g * groups + r) * nb + b) * TP_PIECES * TP_ROWS + row;
#pragma unroll   // in full: w[] indexed by a running k would live in local memory, and cost as much as the rest of the pass
    for (int k = 0; k < 8; ++k) {
        const __half2 scale = __float2half2_rn(m[k] * inv);
        uint32_t y[8], up[16];
        if constexpr (GU) {
            const uint4* const u = (const uint4*) (c.up + TP_BLOCK * b + 32 * k);
#pragma unroll
            for (int j = 0; j < 4; ++j) { const uint4 l = u[j]; up[4 * j] = l.x; up[4 * j + 1] = l.y; up[4 * j + 2] = l.z; up[4 * j + 3] = l.w; }
        }
        const auto four = [&](uint32_t low, uint32_t high, int at) {   // the FP16 bytes of values 4 at .. 4 at + 3
            __half2 s0 = scale, s1 = scale;
            if constexpr (GU) { s0 = __hmul2(scale, tp_half2(up[2 * at])); s1 = __hmul2(scale, tp_half2(up[2 * at + 1])); }
            const __half2 v0 = __hfma2(tp_half2(__byte_perm(low, high, 0x5140)), s0, magic), v1 = __hfma2(tp_half2(__byte_perm(low, high, 0x7362)), s1, magic);
            return __byte_perm(tp_bits(v0), tp_bits(v1), 0x6420);
        };
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t ll, lh, hl, hh;
            i8_table16(w[4 * k + j], nl_low, ll, lh);
            i8_table16(w[4 * k + j], nl_high, hl, hh);
            y[j] = four(ll, hl, j);
            y[4 + j] = four(lh, hh, 4 + j);
        }
        o[2 * k * TP_ROWS] = make_int4((int) y[0], (int) y[1], (int) y[2], (int) y[3]);
        o[(2 * k + 1) * TP_ROWS] = make_int4((int) y[4], (int) y[5], (int) y[6], (int) y[7]);
    }
    if (b == 0) (GU ? c.ws_gu : c.ws_down)[(size_t) (g * groups + r) * TP_ROWS + row] = top;
}

// FP16, at most the largest finite value, as the fused kernels store expert rows (moe_fused_iq.cu); but a NaN stays one
__device__ __forceinline__ __half tp_half(float f) { return __float2half(f > 65504.0f ? 65504.0f : f < -65504.0f ? -65504.0f : f); }

// A row between its two forms, in place: a CUDA block is a row and holds it in registers while it writes
constexpr int TP_ROW_PER = 8;
template <bool TO16>
__global__ void tp_rows_kernel(float* rows, int n_embd) {
    float* const row = rows + (size_t) blockIdx.x * n_embd;
    const int n = blockDim.x;
    float v[TP_ROW_PER];
#pragma unroll
    for (int i = 0; i < TP_ROW_PER; ++i) v[i] = TO16 ? row[threadIdx.x + i * n] : __half2float(reinterpret_cast<const __half*>(row)[threadIdx.x + i * n]);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < TP_ROW_PER; ++i)
        if constexpr (TO16) reinterpret_cast<__half*>(row)[threadIdx.x + i * n] = tp_half(v[i]); else row[threadIdx.x + i * n] = v[i];
}

// tp_dot_kernel for a launch.  Gate and up end in the hidden features, which tp_hidden_kernel makes int8 for down.
template <bool GU, bool OUT16>
__global__ void __launch_bounds__(TP_WAVES * 32, 1) tp_expert_dot_kernel(TpExperts c) {
    constexpr int TOKENS = TP_EXPERT_TOKENS;
    const int nb = (GU ? c.n_embd : c.n_ff) / TP_BLOCK, groups = (GU ? 2 * c.n_ff : c.n_embd) / TP_ROWS, lane = threadIdx.x & 31, n = *c.n, total = c.group[n];
    const int i0 = blockIdx.x * TP_WAVES + (threadIdx.x >> 5);
    if (i0 >= groups * total) return;   // the grid is made for the most groups of tokens the entries can need
    const int r = i0 / total, t = i0 % total, g = tp_find(c.group, n, t);
    const int e0 = c.start[g] + (t - c.group[g]) * TOKENS, here = min(TOKENS, c.start[g + 1] - e0);
    const int4* w = (GU ? c.w_gu : c.w_down) + (size_t) (g * groups + r) * nb * TP_PIECES * TP_ROWS + lane;
    const float* const ws = (GU ? c.ws_gu : c.ws_down) + (size_t) (g * groups + r) * TP_ROWS + lane;
    const int4* a = (GU ? c.a : c.h) + (size_t) t * nb * TP_PIECES * TOKENS;
    const float* const as = (GU ? c.as : c.hs) + (size_t) t * TOKENS;
    int q[TOKENS][4];
#pragma unroll
    for (int j = 0; j < TOKENS; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) q[j][i] = 0;
#pragma unroll 2
    for (int p = 0; p < nb * TP_PIECES; ++p) {
        int4 l[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) l[i] = w[32 * i];
#pragma unroll
        for (int j = 0; j < TOKENS; ++j) {
            const int4 v = a[j];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                q[j][i] = ggml_cuda_dp4a(l[i].w, v.w, ggml_cuda_dp4a(l[i].z, v.z, ggml_cuda_dp4a(l[i].y, v.y, ggml_cuda_dp4a(l[i].x, v.x, q[j][i]))));
        }
        w += TP_ROWS;
        a += TOKENS;
    }
    float k[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) k[i] = ws[32 * i];
    const bool missing = !GU && c.blob[g] == 0;   // no weights: zeros, as from iq_kernels.cu, whatever this launch made of its scratch and of tokens that are not finite
#pragma unroll
    for (int j = 0; j < TOKENS; ++j)
        if (j < here) {
            const float s = as[j];
            float v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = (float) q[j][i] * (k[i] * s);
            if constexpr (GU) {   // rows 0, 1: this lane's gate features (lane, lane + 32); rows 2, 3: up's
                uint16_t* const o = c.raw + (size_t) (t * TOKENS + j) * c.n_ff + r * TP_FEATURES + lane;
                o[0] = tp_bf16(v[0] / (1.0f + __expf(-v[0])) * v[2]);
                o[32] = tp_bf16(v[1] / (1.0f + __expf(-v[1])) * v[3]);
            } else {
                float* const row = c.out + (size_t) c.dst[e0 + j] * c.n_embd;
                const int at = r * TP_ROWS + lane;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float f = missing ? 0.0f : v[i];
                    if constexpr (OUT16) reinterpret_cast<__half*>(row)[at + 32 * i] = tp_half(f); else row[at + 32 * i] = f;
                }
            }
        }
}

// the scratch of a launch; `c` gets its pointers when there is a scratch
size_t tp_experts_layout(const NativeExpertLayout& L, int64_t groups, int64_t entries, char* scratch, TpExperts& c) {
    const size_t G = (size_t) groups, ff = (size_t) L.n_ff, em = (size_t) L.n_embd, rows = ((size_t) entries / TP_EXPERT_TOKENS + G) * TP_EXPERT_TOKENS;   // every expert rounds up by less than TP_EXPERT_TOKENS
    size_t at = 0;
    const auto take = [&](auto*& p, size_t count) {
        using T = std::remove_reference_t<decltype(*p)>;
        if (scratch) p = (T*) (scratch + at);
        at += (count * sizeof(T) + 15) & ~(size_t) 15;
    };
    take(c.w_gu, G * 2 * ff * em / 16);
    take(c.w_down, G * em * ff / 16);
    take(c.a, rows * em / 16);
    take(c.h, rows * ff / 16);
    take(c.raw, rows * ff);
    take(c.ws_gu, G * 2 * ff);
    take(c.ws_down, G * em);
    take(c.as, rows);
    take(c.hs, rows);
    take(c.down, em);
    take(c.up_max, em / 32);
    take(c.up, em);
    take(c.group, G + 1);
    return at;
}

}  // namespace

size_t native_dense_two_pass_scratch_bytes(int64_t T, int64_t N, int64_t K) noexcept { return TpDense(T, N, K).bytes; }

bool native_dense_two_pass(int ggml_type, const void* W, int64_t N, int64_t K, const uint16_t* X, int64_t ldx, float* Y, int64_t T, void* scratch, size_t scratch_bytes,
                           void* stream, bool x_bf16) {
    if (!tp_covers(ggml_type, W, N, K, T, scratch) || ldx < K || (((uintptr_t) X | (uintptr_t) (ldx * 2)) & 15u) != 0) return false;
    const TpDense at(T, N, K);
    if (at.bytes > scratch_bytes) return false;
    const cudaStream_t s = (cudaStream_t) stream;
    char* const base = (char*) scratch;
    switch (two_pass_tokens(T, N, tp_processors())) {
        case 12: tp_dense<12>(ggml_type, W, N, K, X, ldx, Y, T, at, base, s, x_bf16); break;
        case 16: tp_dense<16>(ggml_type, W, N, K, X, ldx, Y, T, at, base, s, x_bf16); break;
        case 28: tp_dense<28>(ggml_type, W, N, K, X, ldx, Y, T, at, base, s, x_bf16); break;
        default: tp_dense<20>(ggml_type, W, N, K, X, ldx, Y, T, at, base, s, x_bf16);
    }
    tp_check("native_dense_two_pass");
    return true;
}

int two_pass_wave(int64_t T, int64_t N) { return two_pass_tokens(T, N, tp_processors()); }

bool two_pass_ratio(int ggml_type, const void* W, int64_t N, int64_t K, const float* input_scale, float* ratio, void* scratch, size_t scratch_bytes, void* stream) {
    if (!tp_covers(ggml_type, W, N, K, 1, scratch)) return false;
    const TpDense at(1, N, K);
    if (at.bytes > scratch_bytes) return false;
    const cudaStream_t s = (cudaStream_t) stream;
    char* const base = (char*) scratch;
    int4* const w = (int4*) (base + at.weights);
    float *const ws = (float*) (base + at.weight_scales), *const ones = (float*) (base + at.columns);
    const int nb = (int) (K / TP_BLOCK);
    tp_ones_kernel<<<nb, TP_BLOCK, 0, s>>>(ones);
    tp_weights_any(ggml_type, W, N, K, ones, w, ws, s);
    tp_ratio_kernel<<<nb, TP_BLOCK, 0, s>>>(w, ws, nb, (int) (N / TP_ROWS), input_scale, ratio);
    tp_check("two_pass_ratio");
    return true;
}

void two_pass_even(float* factors, int64_t K, void* stream) {
    tp_even_kernel<<<1, TP_BLOCK, 0, (cudaStream_t) stream>>>(factors, (int) (K / TP_BLOCK));
    tp_check("two_pass_even");
}

bool native_dense_two_pass_codes(int ggml_type, const void* W, int64_t N, int64_t K, const int8_t* codes, const float* scales, int wave, const float* factors, float* Y,
                                 int64_t T, void* scratch, size_t scratch_bytes, void* stream) {
    if (!tp_covers(ggml_type, W, N, K, T, scratch) || (((uintptr_t) codes | (uintptr_t) factors) & 15u) != 0) return false;
    if (wave != 12 && wave != 16 && wave != 20 && wave != 28) return false;
    const TpDense at(T, N, K);
    if (at.bytes > scratch_bytes) return false;
    const cudaStream_t s = (cudaStream_t) stream;
    char* const base = (char*) scratch;
    int4* const w = (int4*) (base + at.weights);
    float* const ws = (float*) (base + at.weight_scales);
    const int4* const a = (const int4*) codes;
    tp_weights_any(ggml_type, W, N, K, factors, w, ws, s);
    switch (wave) {
        case 12: tp_dot<12>(w, ws, a, scales, Y, T, N, K, s); break;
        case 16: tp_dot<16>(w, ws, a, scales, Y, T, N, K, s); break;
        case 28: tp_dot<28>(w, ws, a, scales, Y, T, N, K, s); break;
        default: tp_dot<20>(w, ws, a, scales, Y, T, N, K, s);
    }
    tp_check("native_dense_two_pass_codes");
    return true;
}

bool hc_up_mix_two_pass(int ggml_type, const void* W, const uint16_t* X_bf16, const void* R, const float* rs, const float* w_norm, float* mixed, uint16_t* mixed_bf16,
                        uint16_t* mixed_fp16, int64_t T, int64_t n_embd, void* scratch, size_t scratch_bytes, void* stream, bool r16) {
    constexpr int64_t K = TP_BLOCK, kTokens = TP_TOKENS * TP_WAVES;
    if ((ggml_type != 8 && ggml_type != 13 && ggml_type != 23) || T <= 0 || T > INT32_MAX / 2 || n_embd <= 0 || n_embd % 32 || n_embd / 32 > 65535) return false;
    if ((((uintptr_t) X_bf16 | (uintptr_t) W | (uintptr_t) rs | (uintptr_t) scratch) & 15u) != 0) return false;
    const int64_t N = TP_BRANCHES * n_embd;
    const TpDense at(T, N, K);
    if (at.bytes > scratch_bytes) return false;
    const cudaStream_t s = (cudaStream_t) stream;
    char* const base = (char*) scratch;
    int4 *const w = (int4*) (base + at.weights), *const a = (int4*) (base + at.activations);
    float *const ws = (float*) (base + at.weight_scales), *const as = (float*) (base + at.activation_scales), *const columns = (float*) (base + at.columns);
    tp_activations<true, TP_TOKENS>(X_bf16, K, K, T, columns, a, as, s);
    if (ggml_type == 8) tp_weights<8>(W, N, K, columns, w, ws, s, (int) n_embd);
    else if (ggml_type == 13) tp_weights<13>(W, N, K, columns, w, ws, s, (int) n_embd);
    else tp_weights<23>(W, N, K, columns, w, ws, s, (int) n_embd);
    const auto run = [&](auto kernel) {
        kernel<<<dim3((unsigned) (n_embd / 32), (unsigned) ((T + kTokens - 1) / kTokens)), TP_WAVES * 32, 0, s>>>(w, ws, a, as, R, rs, w_norm, mixed, mixed_bf16, mixed_fp16, (int) n_embd,
                                                                                                                 (int) T);
    };
    if (r16) run(tp_dot_mix_kernel<true>); else run(tp_dot_mix_kernel<false>);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        std::fprintf(stderr, "hc_up_mix_two_pass: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

size_t native_expert_two_pass_scratch_bytes(const NativeExpertLayout& L, int64_t groups, int64_t entries) noexcept {
    TpExperts c{};
    return tp_experts_layout(L, groups, entries, nullptr, c);
}

bool expert_rows_convert(float* rows, int64_t n_rows, int64_t n_embd, bool to16, void* stream) {
    const int64_t threads = n_embd / TP_ROW_PER;
    if (!rows || n_rows <= 0 || n_rows > INT32_MAX || n_embd <= 0 || n_embd % (32 * TP_ROW_PER) || threads > 1024) return false;
    if (to16) tp_rows_kernel<true><<<(unsigned) n_rows, (unsigned) threads, 0, (cudaStream_t) stream>>>(rows, (int) n_embd);
    else tp_rows_kernel<false><<<(unsigned) n_rows, (unsigned) threads, 0, (cudaStream_t) stream>>>(rows, (int) n_embd);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        std::fprintf(stderr, "expert_rows_convert: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

bool native_expert_two_pass(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                            const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries, const void* x_q8_1, void* scratch, size_t scratch_bytes, float* out,
                            void* stream, bool out16) {
    if (L.gu_type != 23 || L.d_type != 23 || L.gu_nib || L.had_block || L.tail_off) return false;
    if (cap_groups <= 0 || cap_entries <= 0 || L.n_embd <= 0 || L.n_ff <= 0 || L.n_embd % TP_BLOCK || L.n_ff % TP_BLOCK) return false;
    if (L.n_embd / TP_BLOCK > TP_MAX_EXPERT_BLOCKS || L.n_ff / TP_BLOCK > TP_MAX_EXPERT_BLOCKS) return false;
    if (((L.gu_row | L.d_row | L.up_off | L.down_off | (size_t) (uintptr_t) scratch) & 15u) != 0) return false;
    if (native_expert_two_pass_scratch_bytes(L, cap_groups, cap_entries) > scratch_bytes) return false;
    TpExperts c{grp_ptr, grp_start, n_groups, ent_dst, ent_tok, (const block_q8_1*) x_q8_1, out};
    tp_experts_layout(L, cap_groups, cap_entries, (char*) scratch, c);
    c.n_ff = (int) L.n_ff; c.n_embd = (int) L.n_embd;
    c.gu_row = L.gu_row; c.d_row = L.d_row; c.up_off = L.up_off; c.down_off = L.down_off;
    const int64_t nb = L.n_embd / TP_BLOCK, hb = L.n_ff / TP_BLOCK, gu_rows = 2 * L.n_ff / TP_ROWS, d_rows = L.n_embd / TP_ROWS, tokens = cap_entries / TP_EXPERT_TOKENS + cap_groups;
    const auto blocks = [](int64_t waves) { return (unsigned) ((waves + TP_WAVES - 1) / TP_WAVES); };
    const cudaStream_t s = (cudaStream_t) stream;
    tp_groups_kernel<<<1, 32, 0, s>>>(c);
    tp_expert_columns_kernel<<<(unsigned) nb, TP_BLOCK, 0, s>>>(c);
    tp_expert_even_kernel<<<1, TP_BLOCK, 0, s>>>(c);
    tp_gather_kernel<<<(unsigned) cap_entries, (unsigned) nb * 32, 0, s>>>(c);
    const auto sets = [](int64_t row_blocks) { return std::max<int64_t>(1, TP_WAVES / row_blocks); };   // how many times 32 rows a CUDA block unpacks
    tp_expert_weights_kernel<true><<<(unsigned) ((cap_groups * gu_rows * 4 + sets(nb) - 1) / sets(nb)), (unsigned) (sets(nb) * nb * 32), 0, s>>>(c);
    tp_expert_weights_kernel<false><<<(unsigned) ((cap_groups * d_rows * 4 + sets(hb) - 1) / sets(hb)), (unsigned) (sets(hb) * hb * 32), 0, s>>>(c);
    tp_expert_dot_kernel<true, false><<<blocks(tokens * gu_rows), TP_WAVES * 32, 0, s>>>(c);
    tp_hidden_kernel<<<(unsigned) cap_entries, (unsigned) hb * 32, 0, s>>>(c);
    if (out16) tp_expert_dot_kernel<false, true><<<blocks(tokens * d_rows), TP_WAVES * 32, 0, s>>>(c);
    else tp_expert_dot_kernel<false, false><<<blocks(tokens * d_rows), TP_WAVES * 32, 0, s>>>(c);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        std::fprintf(stderr, "native_expert_two_pass: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

}  // namespace strata::kernels
