// include/strata/kernels/two_pass.hpp - int8 matrix products in two passes (CUDA; src/kernels/cuda/two_pass.cu).
//
// The one-pass kernels (native_dense_i8, native_expert_i8) load, unpack and multiply in one kernel and spend more than half their cycles waiting.  Here a
// first pass unpacks the weights to int8 and quantizes the activations, both with one scale per 256 values and in the order the second pass reads
// them; the second is a bare dot loop, without barriers or shared memory, that makes a float only once per 256 values.
//
// One scale per 256 values is coarser than the one-pass kernels' 32.  To make up for that the columns are evened out first: activations are divided by, and
// weights multiplied by, the square root of the column's largest activation, which leaves the product as it is.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

/// Bytes of scratch native_dense_two_pass needs for T tokens.
size_t native_dense_two_pass_scratch_bytes(int64_t T, int64_t N, int64_t K) noexcept;
/// Y[t * N + n] = sum_k W[n, k] X[t * ldx + k] for t < T, W the GGUF blocks of `ggml_type` (N rows of K values), X FP16, or BF16 with `x_bf16`.
/// Covered: IQ4_XS, Q5_K and Q8_0, N a multiple of 128 and K of 256, W and every row of X aligned to 16 bytes, a scratch large enough.  False: not
/// covered, nothing launched.  A token with an infinite or NaN activation gets NaN outputs and leaves the other tokens alone.
bool native_dense_two_pass(int ggml_type, const void* W, int64_t N, int64_t K, const uint16_t* X, int64_t ldx, float* Y, int64_t T, void* scratch,
                           size_t scratch_bytes, void* stream, bool x_bf16);

}  // namespace strata::kernels
