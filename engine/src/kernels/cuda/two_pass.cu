// src/kernels/cuda/two_pass.cu - see include/strata/kernels/two_pass.hpp.
//
// Layouts, with nb = K / 256 blocks of 256 values a row and 16 pieces of 16 values a block:
//   weights       [N / 128][nb][piece][128 rows] int4      a dot wave's 32 lanes read 512 bytes in a row, four times a piece
//   their scales  [N / 128][nb][128 rows] float
//   activations   [T / 16][nb][piece][16 tokens] int4      a dot wave works on 16 tokens, and all its lanes read the same value
//   their scales  [T / 16][nb][16 tokens] float
// Integer sums start at the bits of 1.5 x 2^23, so that they are floats as they stand while they stay under 2^22: 256 x 127 x 127 does.
#include "strata/kernels/two_pass.hpp"

#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/i8_expert_rule.hpp"
#include "strata/kernels/i8_q2k.hpp"
#include "strata/kernels/i8_q3k.hpp"
#include "strata/kernels/iq_kernels.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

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
constexpr float TP_MAGIC = 12582912.0f;   // 1.5 x 2^23

// round(v) for |v| <= 127, in the low byte
__device__ __forceinline__ uint32_t tp_code(float v, float inv) { return __float_as_uint(fmaf(v, inv, TP_MAGIC)) & 255u; }

// 16-bit float j of a 16-byte load
template <bool BF16>
__device__ __forceinline__ float tp_value(const uint32_t (&w)[4], int j) {
    const uint32_t h = (w[j >> 1] >> (16 * (j & 1))) & 0xffffu;
    return BF16 ? __uint_as_float(h << 16) : __half2float(__ushort_as_half((unsigned short) h));
}

// up[0..K) = the square root of every column's largest |x|, up[K..2K) = 1 / it; a block a CUDA block.  Columns are evened out within their block of 256, which
// is all that shares a scale, and by at most a factor of 32, so that an empty column's weights do not drown the others'.  From 512 tokens on every fourth is
// looked at: a larger value elsewhere only makes the scale of its own block coarser.  Infinities and NaNs are left out; they spoil their token's
// outputs, and should not spoil the others'.
template <bool BF16>
__global__ void tp_columns_kernel(const uint16_t* __restrict__ x, long long ldx, int nb, float* __restrict__ up, int rows) {
    __shared__ float part[TP_WAVES][TP_BLOCK];
    __shared__ float top[TP_WAVES];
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
    float t = a;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, o));
    if (lane == 0) top[wave] = t;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < TP_WAVES; ++i) t = fmaxf(t, top[i]);
    a = t > 0.0f ? sqrtf(fmaxf(a, t * (1.0f / 1024.0f))) : 1.0f;
    up[TP_BLOCK * b + c] = a;
    up[(nb + b) * TP_BLOCK + c] = 1.0f / a;
}

// A lane takes 32 values; 8 lanes make a block of 256 and find its largest value together.  A CUDA block: 32 neighbouring rows of one block of values.
template <int TYPE>
__global__ void tp_weights_kernel(const uint8_t* __restrict__ W, size_t row_bytes, const float* __restrict__ up, int nb, size_t n_blocks, int4* __restrict__ out,
                                  float* __restrict__ scale) {
    uint32_t kv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) kv[i] = TYPE == 23 ? reinterpret_cast<const uint32_t*>(kvalues_iq4nl)[i] : 0u;
    const int part = threadIdx.x & 7;
    for (size_t i = (size_t) blockIdx.x * 32 + (threadIdx.x >> 3); i < n_blocks; i += (size_t) gridDim.x * 32) {   // i counts (128 rows, block, row)
        const int row = (int) (i % TP_ROWS), b = (int) (i / TP_ROWS % (size_t) nb);
        const size_t group = i / TP_ROWS / (size_t) nb;
        I8P const bp = (I8P) W + (group * TP_ROWS + row) * row_bytes + (size_t) b * (TYPE == 8 ? 8 * 34 : i8_block_bytes(TYPE));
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
        const float4* const u = reinterpret_cast<const float4*>(up + TP_BLOCK * b + 32 * part);
        float v[32], top = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float4 f = u[j];
            const float e[4] = {f.x, f.y, f.z, f.w};
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                v[4 * j + n] = fmaf((float) (int8_t) (q[j] >> (8 * n)), k, minimum) * e[n];
                top = fmaxf(top, fabsf(v[4 * j + n]));
            }
        }
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
        const float inv = top > 0.0f ? 127.0f / top : 0.0f;
        uint32_t c[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) c[j] = tp_code(v[4 * j], inv) | tp_code(v[4 * j + 1], inv) << 8 | tp_code(v[4 * j + 2], inv) << 16 | tp_code(v[4 * j + 3], inv) << 24;
        int4* const o = out + ((group * nb + b) * TP_PIECES + 2 * part) * TP_ROWS + row;
        o[0] = make_int4((int) c[0], (int) c[1], (int) c[2], (int) c[3]);
        o[TP_ROWS] = make_int4((int) c[4], (int) c[5], (int) c[6], (int) c[7]);
        if (part == 0) scale[(group * nb + b) * TP_ROWS + row] = top * (1.0f / 127.0f);
    }
}

// a wave is one block of 256 of one token, a lane 8 values
template <bool BF16>
__global__ void tp_activations_kernel(const uint16_t* __restrict__ x, long long ldx, int nb, const float* __restrict__ down, int4* __restrict__ out,
                                      float* __restrict__ scale, int rows) {
    const int b = blockIdx.x * TP_WAVES + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (b >= nb) return;
    const float4 u0 = *reinterpret_cast<const float4*>(down + TP_BLOCK * b + 8 * lane), u1 = *reinterpret_cast<const float4*>(down + TP_BLOCK * b + 8 * lane + 4);
    const float u[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
    for (int r = blockIdx.y; r < rows; r += gridDim.y) {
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
        const float inv = top > 0.0f ? 127.0f / top : 0.0f;
        uint32_t c[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) c[j] = tp_code(v[4 * j], inv) | tp_code(v[4 * j + 1], inv) << 8 | tp_code(v[4 * j + 2], inv) << 16 | tp_code(v[4 * j + 3], inv) << 24;
        const size_t group = (size_t) (r / TP_TOKENS) * nb + b;
        int4* const o = out + (group * TP_PIECES + (lane >> 1)) * TP_TOKENS + r % TP_TOKENS;
        reinterpret_cast<uint2*>(o)[lane & 1] = make_uint2(c[0], c[1]);
        // NAN here makes all of this token's outputs NaN, and nobody else's
        if (lane == 0) scale[group * TP_TOKENS + r % TP_TOKENS] = top <= FLT_MAX ? top * (1.0f / 127.0f) : NAN;
    }
}

// A wave: 16 tokens x 128 rows, 4 rows a lane, through the whole width.  One block an SM: 255 registers a thread are what 64 running sums and as many float
// ones take, and with nothing to wait for but the first-level cache, 8 waves keep the SM busy.
__global__ void __launch_bounds__(TP_WAVES * 32, 1) tp_dot_kernel(const int4* __restrict__ w, const float* __restrict__ ws, const int4* __restrict__ a,
                                                                   const float* __restrict__ as, float* __restrict__ y, long long N, int nb, int T) {
    const int lane = threadIdx.x & 31, group = blockIdx.x * TP_WAVES + (threadIdx.x >> 5);
    if (group * TP_TOKENS >= T) return;
    w += (size_t) blockIdx.y * nb * TP_PIECES * TP_ROWS + lane;
    ws += (size_t) blockIdx.y * nb * TP_ROWS + lane;
    a += (size_t) group * nb * TP_PIECES * TP_TOKENS;
    as += (size_t) group * nb * TP_TOKENS;
    float acc[TP_TOKENS][4];
    int q[TP_TOKENS][4];
#pragma unroll
    for (int j = 0; j < TP_TOKENS; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[j][i] = 0.0f;
#pragma unroll 1
    for (int b = 0; b < nb; ++b) {
#pragma unroll
        for (int j = 0; j < TP_TOKENS; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) q[j][i] = I8B_MAGIC;
#pragma unroll 2
        for (int p = 0; p < TP_PIECES; ++p) {
            int4 r[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) r[i] = w[32 * i];
#pragma unroll
            for (int j = 0; j < TP_TOKENS; ++j) {
                const int4 v = a[j];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    q[j][i] = ggml_cuda_dp4a(r[i].w, v.w, ggml_cuda_dp4a(r[i].z, v.z, ggml_cuda_dp4a(r[i].y, v.y, ggml_cuda_dp4a(r[i].x, v.x, q[j][i]))));
            }
            w += TP_ROWS;
            a += TP_TOKENS;
        }
        float k[4], start[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) { k[i] = ws[32 * i]; start[i] = -TP_MAGIC * k[i]; }
#pragma unroll
        for (int j = 0; j < TP_TOKENS; ++j) {
            const float s = as[j];
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[j][i] = fmaf(fmaf(__int_as_float(q[j][i]), k[i], start[i]), s, acc[j][i]);   // sum x scale; start's rounding adds under 1 to the sum, which runs to 4 million
        }
        ws += TP_ROWS;
        as += TP_TOKENS;
    }
#pragma unroll
    for (int j = 0; j < TP_TOKENS; ++j)
        if (group * TP_TOKENS + j < T) {
            float* const o = y + (long long) (group * TP_TOKENS + j) * N + (long long) blockIdx.y * TP_ROWS + lane;
#pragma unroll
            for (int i = 0; i < 4; ++i) o[32 * i] = acc[j][i];
        }
}

// where the parts of the scratch start
struct TpDense {
    size_t weights, activations, weight_scales, activation_scales, columns, bytes;
    TpDense(int64_t T, int64_t N, int64_t K) {
        const size_t nb = (size_t) K / TP_BLOCK, rows = ((size_t) T + TP_TOKENS - 1) / TP_TOKENS * TP_TOKENS;
        size_t at = 0;
        const auto take = [&](size_t n) { const size_t o = at; at += n; return o; };   // every part is a multiple of 16 bytes
        weights = take((size_t) N * (size_t) K);
        activations = take(rows * (size_t) K);
        weight_scales = take((size_t) N * nb * sizeof(float));
        activation_scales = take(rows * nb * sizeof(float));
        columns = take(2 * (size_t) K * sizeof(float));
        bytes = at;
    }
};

template <int TYPE>
void tp_weights(const void* W, int64_t N, int64_t K, const float* up, int4* out, float* scale, cudaStream_t s) {
    const int nb = (int) (K / TP_BLOCK);
    const size_t n_blocks = (size_t) N * nb;
    tp_weights_kernel<TYPE><<<(unsigned) std::min<size_t>(65535, (n_blocks + 31) / 32), 256, 0, s>>>((const uint8_t*) W, iq_row_bytes(TYPE, K), up, nb, n_blocks, out, scale);
}
template <bool BF16>
void tp_activations(const uint16_t* X, int64_t ldx, int64_t K, int64_t T, float* columns, int4* out, float* scale, cudaStream_t s) {
    const int nb = (int) (K / TP_BLOCK);
    tp_columns_kernel<BF16><<<nb, TP_BLOCK, 0, s>>>(X, ldx, nb, columns, (int) T);
    tp_activations_kernel<BF16><<<dim3((nb + TP_WAVES - 1) / TP_WAVES, (unsigned) std::min<int64_t>(T, 65535)), TP_WAVES * 32, 0, s>>>(X, ldx, nb, columns + K, out, scale, (int) T);
}

}  // namespace

size_t native_dense_two_pass_scratch_bytes(int64_t T, int64_t N, int64_t K) noexcept { return TpDense(T, N, K).bytes; }

bool native_dense_two_pass(int ggml_type, const void* W, int64_t N, int64_t K, const uint16_t* X, int64_t ldx, float* Y, int64_t T, void* scratch, size_t scratch_bytes,
                           void* stream, bool x_bf16) {
    if ((ggml_type != 8 && ggml_type != 13 && ggml_type != 23) || T <= 0 || T > INT32_MAX / 2 || N <= 0 || K <= 0 || N % TP_ROWS || K % TP_BLOCK || ldx < K) return false;
    if (N / TP_ROWS > 65535 || K / TP_BLOCK > 65535) return false;   // a grid's limit
    if ((((uintptr_t) X | (uintptr_t) (ldx * 2) | (uintptr_t) W | (uintptr_t) scratch) & 15u) != 0) return false;
    const TpDense at(T, N, K);
    if (at.bytes > scratch_bytes) return false;
    const cudaStream_t s = (cudaStream_t) stream;
    char* const base = (char*) scratch;
    int4 *const w = (int4*) (base + at.weights), *const a = (int4*) (base + at.activations);
    float *const ws = (float*) (base + at.weight_scales), *const as = (float*) (base + at.activation_scales), *const columns = (float*) (base + at.columns);
    if (x_bf16) tp_activations<true>(X, ldx, K, T, columns, a, as, s);
    else tp_activations<false>(X, ldx, K, T, columns, a, as, s);
    if (ggml_type == 8) tp_weights<8>(W, N, K, columns, w, ws, s);
    else if (ggml_type == 13) tp_weights<13>(W, N, K, columns, w, ws, s);
    else tp_weights<23>(W, N, K, columns, w, ws, s);
    constexpr int kTokens = TP_TOKENS * TP_WAVES;
    tp_dot_kernel<<<dim3((unsigned) ((T + kTokens - 1) / kTokens), (unsigned) (N / TP_ROWS)), TP_WAVES * 32, 0, s>>>(w, ws, a, as, Y, N, (int) (K / TP_BLOCK), (int) T);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        std::fprintf(stderr, "native_dense_two_pass: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

}  // namespace strata::kernels
