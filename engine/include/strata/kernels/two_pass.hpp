// include/strata/kernels/two_pass.hpp - int8 matrix products in two passes (CUDA; src/kernels/cuda/two_pass.cu).
//
// The one-pass kernels (native_dense_i8, native_expert_i8) load, unpack and multiply in one kernel and spend more than half their cycles waiting.  Here a
// first pass unpacks the weights to int8 and quantizes the activations, both with coarse scales and in the order the second pass reads them; the
// second is a bare dot loop, without barriers or shared memory.  A dense product has one scale a row, so that its loop adds up whole numbers and makes them
// floats at the end of the row; an expert has one per 256 values, and per 64 hidden features.
//
// Those scales are coarser than the one-pass kernels' one per 32 values.  To make up for that the columns are evened out first: activations are divided by, and
// weights multiplied by, the square root of the column's largest activation, which leaves the product as it is.
#pragma once

#include "strata/kernels/iq_kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_GPU_METAL)
inline constexpr bool kTwoPassBuilt = true;
/// Bytes of scratch native_dense_two_pass needs for T tokens.
size_t native_dense_two_pass_scratch_bytes(int64_t T, int64_t N, int64_t K) noexcept;
/// Y[t * N + n] = sum_k W[n, k] X[t * ldx + k] for t < T, W the GGUF blocks of `ggml_type` (N rows of K values), X FP16, or BF16 with `x_bf16`.
/// Covered: IQ4_XS, Q5_K and Q8_0, N a multiple of 128 and K of 256, K at most 8,192, W and every row of X aligned to 16 bytes, a scratch large enough.  False: not
/// covered, nothing launched.  A token with an infinite or NaN activation gets NaN outputs and leaves the other tokens alone.
bool native_dense_two_pass(int ggml_type, const void* W, int64_t N, int64_t K, const uint16_t* X, int64_t ldx, float* Y, int64_t T, void* scratch,
                           size_t scratch_bytes, void* stream, bool x_bf16);

/// The last two steps of a hyper-connection read in one: the gates Y = X W^T (native_dense_two_pass's product with N = 4 n_embd and K = 256), and
/// mixed[t, d] = the mean over the four branches c of R[t, c, d] * rs[t, c] * w_norm[c, d] * sigmoid(Y[t, c, d]), the same bits as the two apart
/// (but a gate under -87.3 gives 0, not a denormal).  The gates never go to memory, which for them alone is 4 n_embd floats a token, written and read.
/// Each output may be null: FP32, its BF16 and its FP16 image.
/// Covered: the weights' types and alignment as above, rs at 16 bytes too, n_embd a multiple of 32, X BF16 rows of 256, a scratch of
/// native_dense_two_pass_scratch_bytes(T, 4 n_embd, 256).  False: not covered, nothing launched.
bool hc_up_mix_two_pass(int ggml_type, const void* W, const uint16_t* X_bf16, const float* R, const float* rs, const float* w_norm, float* mixed, uint16_t* mixed_bf16,
                        uint16_t* mixed_fp16, int64_t T, int64_t n_embd, void* scratch, size_t scratch_bytes, void* stream);

/// Bytes of scratch native_expert_two_pass needs for `entries` entries of at most `groups` experts.
size_t native_expert_two_pass_scratch_bytes(const NativeExpertLayout& L, int64_t groups, int64_t entries) noexcept;
/// native_expert_i8's product (iq_kernels.hpp, the same arguments): out[ent_dst[e]] = down (silu(gate x) * up x) for the tokens x = x_q8_1[ent_tok[e]] of every
/// expert.  Entry `grp_start[0]` is the first.  Covered: gate, up and down in IQ4_XS, n_embd and n_ff multiples of 512 (so that
/// every row starts at 16 bytes), blobs aligned to 16 bytes, which the caller sees to, a scratch large enough.  False: not covered, nothing launched.
bool native_expert_two_pass(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                            const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries, const void* x_q8_1, void* scratch, size_t scratch_bytes, float* out,
                            void* stream);

#else   // CUDA only: the prompt path that all backends share keeps its other kernels
inline constexpr bool kTwoPassBuilt = false;
inline bool native_expert_two_pass(const NativeExpertLayout&, const unsigned long long*, const int32_t*, const int32_t*, const int32_t*, const int32_t*, int64_t, int64_t,
                                   const void*, void*, size_t, float*, void*) {
    return false;
}
#endif

}  // namespace strata::kernels
