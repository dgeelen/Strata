// src/prefill/hc_write_i8.cu - see include/strata/prefill/hc_write_i8.hpp.
#include "strata/prefill/hc_write_i8.hpp"

#include "strata/core/device_error_exit.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/two_pass.hpp"

#include <cfloat>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace strata::prefill {
namespace {

constexpr int N = 2048, HC = 4, KU = 8, THREADS = 256, WAVES = THREADS / 32, PER = N / 4 / THREADS;   // a thread takes PER runs of 4 values of each branch
constexpr int TOKENS = strata::kernels::kTwoPassTokens;   // which the dot loop that reads the rows takes at a time

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ uint32_t bf16(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x7fffffffu) > 0x7f800000u ? (u >> 16) | 64u : (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;   // the rounding add would turn a NaN into -0 or an infinity
}
__device__ __forceinline__ float4 widen(uint2 h) {
    return make_float4(__uint_as_float(h.x << 16), __uint_as_float(h.x & 0xffff0000u), __uint_as_float(h.y << 16), __uint_as_float(h.y & 0xffff0000u));
}
__device__ __forceinline__ float4 halves(uint2 h) {
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&h.x)), b = __half22float2(*reinterpret_cast<const __half2*>(&h.y));
    return make_float4(a.x, a.y, b.x, b.y);
}
// The state R in its two forms: FP32, or FP16 of a quarter of the value (STRATA_PF_R16, gr_f32_to_r16 in kernels.cu), four values at a time
template <bool R16>
struct State {
    using Four = float4;
    __device__ __forceinline__ static float4 get(const Four& s) { return s; }
    __device__ __forceinline__ static float4 put(Four& s, float4 v) { return s = v; }
};
template <>
struct State<true> {
    using Four = uint2;
    __device__ __forceinline__ static float4 get(const Four& s) {
        const float4 v = halves(s);
        return make_float4(4.0f * v.x, 4.0f * v.y, 4.0f * v.z, 4.0f * v.w);
    }
    // as r16_clamp_f16 in kernels.cu: an infinity would spoil the token's later scales.  A NaN stays one, which fminf and fmaxf would not leave it.
    __device__ __forceinline__ static float quarter(float v) {
        v *= 0.25f;
        return v > 65504.0f ? 65504.0f : v < -65504.0f ? -65504.0f : v;
    }
    __device__ __forceinline__ static float4 put(Four& s, float4 v) {
        __half2 a = __floats2half2_rn(quarter(v.x), quarter(v.y)), b = __floats2half2_rn(quarter(v.z), quarter(v.w));
        s = make_uint2(*reinterpret_cast<uint32_t*>(&a), *reinterpret_cast<uint32_t*>(&b));
        return v;
    }
};
__device__ __forceinline__ float wave_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
// The sum over the block, added up in the order of block_sum in kernels.cu, on which its last bits depend
__device__ __forceinline__ float block_sum(float v, float* sh) {
    v = wave_sum(v);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    v = threadIdx.x < WAVES ? sh[threadIdx.x] : 0.0f;
    if (threadIdx.x < 32) v = wave_sum(v);
    __syncthreads();
    if (threadIdx.x == 0) sh[0] = v;
    __syncthreads();
    return sh[0];
}
__device__ __forceinline__ float4 scaled_add(float4 b, float s, float4 a) { return make_float4(fmaf(b.x, s, a.x), fmaf(b.y, s, a.y), fmaf(b.z, s, a.z), fmaf(b.w, s, a.w)); }
__device__ __forceinline__ float4 times(float4 a, float4 b) { return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w); }
__device__ __forceinline__ uint32_t code(float v, float inv) { return __float_as_uint(fmaf(v, inv, 12582912.0f)) & 255u; }   // round(v * inv) in the low byte: + 1.5 x 2^23

// A CUDA block is a token.  The scale of its int8 values is known only after the last branch, so a thread keeps its 32 normed values in registers until then, in BF16:
// that is what the kernels storing BF16 leave behind, and half the registers.
template <bool COMBINE, bool R16, bool DM16>
__global__ void __launch_bounds__(THREADS, 2) write_i8_kernel(void* __restrict__ R, const float* __restrict__ bo, const float* __restrict__ Dm, const int32_t* __restrict__ slot,
                                                              const float* __restrict__ w, const float* __restrict__ shared, const float* __restrict__ sg, const float* __restrict__ inj,
                                                              int64_t inj_ld, const float* __restrict__ norm, const uint16_t* __restrict__ w_inj, const float* __restrict__ down, float eps,
                                                              float* __restrict__ rs_out, int32_t* __restrict__ codes, float* __restrict__ scales, float* __restrict__ inj_out,
                                                              int64_t rows16) {
    __shared__ float sh[WAVES];
    __shared__ __align__(16) float xs[N];
    __shared__ float gate[HC], share[KU], shared_gate, part[HC][WAVES];
    __shared__ int32_t row[KU];
    const int tid = threadIdx.x;
    const int64_t t = blockIdx.x;
    if (tid < HC) gate[tid] = 2.0f * sigmoid(inj[t * inj_ld + tid] / (float) HC);
    if constexpr (COMBINE) {
        if (tid < KU) { row[tid] = slot[t * KU + tid]; share[tid] = w[t * KU + tid]; }
        if (tid == 0) shared_gate = sigmoid(sg[t]);
    }
    __syncthreads();

    float4 b[PER];
    if constexpr (COMBINE) {
#pragma unroll
        for (int k = 0; k < PER; ++k) b[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int e = 0; e < KU; ++e) {
            const float* const d = Dm + (int64_t) row[e] * N;
            if (DM16 && row[e] < rows16) {
#pragma unroll
                for (int k = 0; k < PER; ++k) b[k] = scaled_add(halves(reinterpret_cast<const uint2*>(d)[tid + k * THREADS]), share[e], b[k]);
            } else {
#pragma unroll
                for (int k = 0; k < PER; ++k) b[k] = scaled_add(reinterpret_cast<const float4*>(d)[tid + k * THREADS], share[e], b[k]);
            }
        }
        const float4* const d = reinterpret_cast<const float4*>(shared + t * N) + tid;
        const float g = shared_gate;
#pragma unroll
        for (int k = 0; k < PER; ++k) { const float4 v = d[k * THREADS]; b[k] = make_float4(b[k].x + v.x * g, b[k].y + v.y * g, b[k].z + v.z * g, b[k].w + v.w * g); }
    } else {
#pragma unroll
        for (int k = 0; k < PER; ++k) b[k] = reinterpret_cast<const float4*>(bo + t * N)[tid + k * THREADS];
    }

    float acc[HC], top = 0.0f;
    bool odd = false;   // fmaxf ignores a NaN, so it is looked for apart
    uint2 kept[HC][PER];
#pragma unroll
    for (int j = 0; j < HC; ++j) acc[j] = 0.0f;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        typename State<R16>::Four* const r = static_cast<typename State<R16>::Four*>(R) + (t * HC + c) * (N / 4) + tid;
        float4 x[PER];
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            x[k] = State<R16>::put(r[k * THREADS], scaled_add(b[k], gate[c], State<R16>::get(r[k * THREADS])));
            reinterpret_cast<float4*>(xs)[tid + k * THREADS] = x[k];
        }
        __syncthreads();
        float ss = 0.0f;
#pragma unroll
        for (int d = tid; d < N; d += THREADS) ss += xs[d] * xs[d];   // in this order, not the registers', for the bits of the other kernels
        const float rs = rsqrtf(block_sum(ss, sh) / (float) N + eps);
        if (tid == 0) rs_out[t * HC + c] = rs;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const int at = tid + k * THREADS;
            const float4 n = reinterpret_cast<const float4*>(norm + c * N)[at];
            const uint2 h = make_uint2(bf16(x[k].x * rs * n.x) | bf16(x[k].y * rs * n.y) << 16, bf16(x[k].z * rs * n.z) | bf16(x[k].w * rs * n.w) << 16);
            kept[c][k] = h;
            const float4 f = widen(h), v = times(f, reinterpret_cast<const float4*>(down + c * N)[at]);
            const float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            top = fmaxf(top, m);
            odd |= !(fabsf(v.x) + fabsf(v.y) + fabsf(v.z) + fabsf(v.w) <= FLT_MAX);
#pragma unroll
            for (int j = 0; j < HC; ++j) {
                const float4 u = widen(reinterpret_cast<const uint2*>(w_inj + ((int64_t) j * HC + c) * N)[at]);
                acc[j] = fmaf(f.w, u.w, fmaf(f.z, u.z, fmaf(f.y, u.y, fmaf(f.x, u.x, acc[j]))));
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < HC; ++j) {
        const float v = wave_sum(acc[j]);
        if ((tid & 31) == 0) part[j][tid >> 5] = v;
    }
    if (odd) top = INFINITY;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
    if ((tid & 31) == 0) sh[tid >> 5] = top;
    __syncthreads();
    if (tid < HC) {
        float v = 0.0f;
#pragma unroll
        for (int i = 0; i < WAVES; ++i) v += part[tid][i];
        inj_out[t * HC + tid] = v;
    }
#pragma unroll
    for (int i = 0; i < WAVES; ++i) top = fmaxf(top, sh[i]);
    const float inv = top > 0.0f ? 127.0f / top : 0.0f;
    if (tid == 0) scales[t] = top <= FLT_MAX ? top * (1.0f / 127.0f) : NAN;   // NAN makes all of this token's outputs NaN, and nobody else's
    int32_t* const o = codes + (t / TOKENS * (N * HC / 16) * TOKENS + t % TOKENS) * 4 + (tid & 3);
#pragma unroll
    for (int c = 0; c < HC; ++c)
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const float4 v = times(widen(kept[c][k]), reinterpret_cast<const float4*>(down + c * N)[tid + k * THREADS]);
            o[(int64_t) (c * (N / 16) + k * (THREADS / 4) + (tid >> 2)) * TOKENS * 4] = (int32_t) (code(v.x, inv) | code(v.y, inv) << 8 | code(v.z, inv) << 16 | code(v.w, inv) << 24);
        }
}

// factors[d] = ratio[d] * the root mean square of column d.  A CUDA block takes 256 columns; each of its waves an eighth of the tokens looked at.
template <bool R16>
__global__ void state_columns_kernel(const void* __restrict__ R, const float* __restrict__ rs, const float* __restrict__ ratio, int tokens, int step, float* __restrict__ factors) {
    __shared__ float part[WAVES][THREADS];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, first = blockIdx.x * THREADS, c = first / N;
    float ss[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) ss[j] = 0.0f;
    for (int i = wave; i < tokens; i += WAVES) {
        const int64_t row = (int64_t) i * step * HC + c;
        const auto* const r = static_cast<const typename State<R16>::Four*>(R) + (row * N + first % N) / 4 + 2 * lane;
        const float4 a = State<R16>::get(r[0]), b = State<R16>::get(r[1]);
        const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w}, s = rs[row];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float q = v[j] * s * (v[j] * s);
            if (q <= FLT_MAX) ss[j] += q;
        }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) part[wave][8 * lane + j] = ss[j];
    __syncthreads();
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < WAVES; ++i) sum += part[i][threadIdx.x];
    factors[first + threadIdx.x] = ratio[first + threadIdx.x] * sqrtf(sum / (float) tokens);
}

constexpr bool kWidth = strata::core::kCompiledGeometry.n_embd == N && strata::core::kCompiledGeometry.hc == HC && strata::core::kCompiledGeometry.n_expert_used == KU;

}  // namespace

bool hc_state_factors(const void* R, const float* rs, const float* ratio, int64_t T, float* factors, void* stream, bool r16) {
    if (!kWidth || T <= 0 || T > INT32_MAX / 2 || !R || !rs || !ratio || !factors || (((uintptr_t) R | (uintptr_t) factors) & 15u) != 0) return false;
    const int step = (int) (T > 64 ? T / 64 : 1), tokens = (int) (T > 64 ? 64 : T);
    if (r16) state_columns_kernel<true><<<N * HC / THREADS, THREADS, 0, (cudaStream_t) stream>>>(R, rs, ratio, tokens, step, factors);
    else state_columns_kernel<false><<<N * HC / THREADS, THREADS, 0, (cudaStream_t) stream>>>(R, rs, ratio, tokens, step, factors);
    strata::kernels::two_pass_even(factors, N * HC, stream);   // which looks for the launch's errors too
    return true;
}

bool gr_write_norm_rs_inject_i8(void* R, const float* bo, const float* Dm, const int32_t* slot, const float* w, const float* shared, const float* sg, const float* inj,
                                int64_t inj_ld, const float* w_norm_next, const uint16_t* w_inj_next, const float* down, float eps, float* rs, const HcCodes& out,
                                float* inj_next_out, int64_t T, void* stream, bool r16, int64_t rows16) {
    if (!kWidth) return false;
    if (T <= 0 || T > INT32_MAX / 2 || !R || !inj || !w_norm_next || !w_inj_next || !down || !rs || !out.codes || !out.scales || !inj_next_out) return false;
    if (!bo && (!Dm || !slot || !w || !shared || !sg)) return false;
    if ((((uintptr_t) R | (uintptr_t) bo | (uintptr_t) Dm | (uintptr_t) shared | (uintptr_t) w_norm_next | (uintptr_t) down | (uintptr_t) out.codes) & 15u) != 0 ||
        ((uintptr_t) w_inj_next & 7u) != 0) return false;
    const auto run = [&](auto kernel) {
        kernel<<<(unsigned) T, THREADS, 0, (cudaStream_t) stream>>>(R, bo, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, w_inj_next, down, eps, rs, (int32_t*) out.codes, out.scales,
                                                                   inj_next_out, rows16);
    };
    if (bo) { if (r16) run(write_i8_kernel<false, true, false>); else run(write_i8_kernel<false, false, false>); }
    else if (rows16 > 0) { if (r16) run(write_i8_kernel<true, true, true>); else run(write_i8_kernel<true, false, true>); }
    else if (r16) run(write_i8_kernel<true, true, false>); else run(write_i8_kernel<true, false, false>);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) strata::core::exit_device_error("prefill gr_write_norm_rs_inject_i8", cudaGetErrorString(e));
    return true;
}

}  // namespace strata::prefill
