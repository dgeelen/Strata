// src/prefill/gdn_fp16.cu - see include/strata/prefill/gdn_fp16.hpp.
#include "strata/prefill/gdn_fp16.hpp"

#include "strata/core/device_error_exit.hpp"
#include "strata/core/geometry.hpp"
#include "strata/prefill/gdn_by8.hpp"
#include "strata/prefill/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>

namespace strata::prefill {
namespace {

constexpr int S = core::kCompiledGeometry.ssm_state_size, HK = core::kCompiledGeometry.ssm_k_heads, HV = core::kCompiledGeometry.ssm_v_heads;
constexpr int C = core::kCompiledGeometry.ssm_conv_channels;
constexpr bool kBuiltShape = S == 128 && C == (2 * HK + HV) * S;   // in every kernel a wave takes one head of 128 values, four a lane
constexpr int WAVES = 4, TILE = 64;                                // the convolution's: heads and tokens a block
constexpr int STEP = 4;                                            // tokens whose loads it sends out together
constexpr int NORM_WAVES = 8;
constexpr unsigned kNormBlocks = 192;                              // each walks many rows: 8 a multiprocessor of a GTX 1660 Ti

__device__ __forceinline__ float cut(float f) { return f > 65504.0f ? 65504.0f : f < -65504.0f ? -65504.0f : f; }   // a NaN stays one
__device__ __forceinline__ void get4(const float* p, float (&v)[4]) {
    const float4 f = *reinterpret_cast<const float4*>(p);
    v[0] = f.x; v[1] = f.y; v[2] = f.z; v[3] = f.w;
}
__device__ __forceinline__ void get4(const uint16_t* p, float (&v)[4]) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = __half2float(__ushort_as_half((uint16_t) ((i < 2 ? u.x : u.y) >> (16 * (i & 1)))));
}
__device__ __forceinline__ void put4(uint16_t* p, const float (&v)[4]) {
    uint32_t h[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) h[i] = __half_as_ushort(__float2half(cut(v[i])));
    *reinterpret_cast<uint2*>(p) = make_uint2(h[0] | h[1] << 16, h[2] | h[3] << 16);
}
__device__ __forceinline__ float wave_squares(const float (&v)[4]) {
    float s = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    return s;
}

// gdn_conv_tiled_kernel and gdn_l2_kernel (kernels.cu) in one: a wave has all 128 channels of its head, so it can norm a token's without writing them first.
// A tile's first three inputs come from the tile before it, or from the history.
__global__ void __launch_bounds__(WAVES * 32) gdn_conv_fp16_kernel(const float* __restrict__ hist, const uint16_t* __restrict__ qkv, const float* __restrict__ w,
                                                                   uint16_t* __restrict__ h, int T, float eps) {
    const int lane = threadIdx.x & 31, head = blockIdx.x * WAVES + (threadIdx.x >> 5), c = head * S + 4 * lane, t0 = blockIdx.y * TILE, t1 = min(t0 + TILE, T);
    float k[4][4], v[3 + STEP][4];   // k[channel][tap]; v[token][channel]
#pragma unroll
    for (int i = 0; i < 4; ++i) get4(w + (c + i) * 4, k[i]);
#pragma unroll
    for (int j = 0; j < 3; ++j)
        if (t0 > 0) get4(qkv + (size_t) (t0 - 3 + j) * C + c, v[j]);
        else
#pragma unroll
            for (int i = 0; i < 4; ++i) v[j][i] = hist[(c + i) * 3 + j];
    for (int t = t0; t < t1; t += STEP) {
#pragma unroll
        for (int u = 0; u < STEP; ++u) get4(qkv + (size_t) min(t + u, T - 1) * C + c, v[3 + u]);   // past the end: loaded again, not used
#pragma unroll
        for (int u = 0; u < STEP; ++u)
            if (t + u < t1) {
                float o[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float s = v[u][i] * k[i][0] + v[u + 1][i] * k[i][1] + v[u + 2][i] * k[i][2] + v[u + 3][i] * k[i][3];
                    o[i] = s / (1.0f + __expf(-s));
                }
                if (head < 2 * HK) {
                    const float r = rsqrtf(wave_squares(o) + eps);
#pragma unroll
                    for (int i = 0; i < 4; ++i) o[i] *= r;
                }
                put4(h + (size_t) (t + u) * C + c, o);
            }
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) v[j][i] = v[STEP + j][i];
    }
}
__global__ void gdn_history_fp16_kernel(float* __restrict__ hist, const uint16_t* __restrict__ qkv, int T) {   // the last three tokens' inputs, T >= 3
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
#pragma unroll
    for (int j = 0; j < 3; ++j) hist[c * 3 + j] = __half2float(__ushort_as_half(qkv[(size_t) (T - 3 + j) * C + c]));
}

// gdn_out_norm_kernel (kernels.cu) with z in FP16 and a wave a head
__global__ void __launch_bounds__(NORM_WAVES * 32) gdn_out_norm_fp16_kernel(const uint16_t* __restrict__ z, const float* __restrict__ gamma, float eps,
                                                                            const float* __restrict__ y, uint16_t* __restrict__ y16, long long ld16, int rows) {
    const int lane = threadIdx.x & 31;
    float g[4];
    get4(gamma + 4 * lane, g);
    for (int r = blockIdx.x * NORM_WAVES + (threadIdx.x >> 5); r < rows; r += gridDim.x * NORM_WAVES) {
        const size_t at = (size_t) r * S + 4 * lane;
        float v[4], gate[4];
        get4(y + at, v);
        get4(z + at, gate);
        const float n = rsqrtf(wave_squares(v) / (float) S + eps);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = v[i] * n * g[i] * (1.0f / (1.0f + __expf(-gate[i])));
        put4(y16 + (size_t) (r / HV) * ld16 + (size_t) (r % HV) * S + 4 * lane, v);
    }
}

__global__ void gdn_widen_kernel(const uint16_t* __restrict__ from, float* __restrict__ to, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) to[i] = __half2float(__ushort_as_half(from[i]));
}

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) core::exit_device_error(what, cudaGetErrorString(e));
}
template <class... P> bool aligned(const P*... p) { return ((((uintptr_t) p) | ...) & 15u) == 0; }

}  // namespace

bool gdn_conv_fp16(float* history, const uint16_t* qkv, const float* conv_w, uint16_t* h, int64_t T, float eps, void* stream) {
    if (!kBuiltShape || T < kGdnFp16Min || T > 65535 * (int64_t) TILE || !aligned(qkv, conv_w, h)) return false;
    const cudaStream_t s = (cudaStream_t) stream;
    gdn_conv_fp16_kernel<<<dim3(C / S / WAVES, (unsigned) ((T + TILE - 1) / TILE)), WAVES * 32, 0, s>>>(history, qkv, conv_w, h, (int) T, eps);
    gdn_history_fp16_kernel<<<C / 128, 128, 0, s>>>(history, qkv, (int) T);
    check("prefill gdn_conv_fp16");
    return true;
}

bool gdn_recurrence_fp16(float* state, uint16_t* h, const float* gate, const float* beta, uint16_t* z, const float* gamma, float eps, float* y, uint16_t* y16, int64_t T,
                         void* stream, int64_t ld16) {
    constexpr int64_t ZV = (int64_t) HV * S;
    if (ld16 <= 0) ld16 = ZV;
    const int64_t whole = T - T % kGdnBy8Tokens, rest = T - whole;
    if (!kBuiltShape || T < kGdnFp16Min || T > INT32_MAX / HV || !aligned(z, gamma) || !gdn_rec_by8(state, h, gate, beta, y, y16, ld16, whole, stream, true)) return false;
    const cudaStream_t s = (cudaStream_t) stream;
    gdn_out_norm_fp16_kernel<<<kNormBlocks, NORM_WAVES * 32, 0, s>>>(z, gamma, eps, y, y16, ld16, (int) (whole * HV));
    if (rest > 0) {   // behind the FP16 values, which take half of their buffers
        float *const h32 = reinterpret_cast<float*>(h + T * C), *const z32 = reinterpret_cast<float*>(z + T * ZV);
        gdn_widen_kernel<<<64, 256, 0, s>>>(h + whole * C, h32, (int) (rest * C));
        gdn_widen_kernel<<<64, 256, 0, s>>>(z + whole * ZV, z32, (int) (rest * ZV));
        gdn_recurrence(state, h32, gate + whole * HV, beta + whole * HV, z32, gamma, eps, y + whole * ZV, y16 + whole * ld16, rest, stream, ld16);
    }
    check("prefill gdn_recurrence_fp16");
    return true;
}

}  // namespace strata::prefill
