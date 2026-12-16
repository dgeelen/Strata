// include/strata/kernels/i8_dense_rule.hpp - on which of the two int8 kernels a dense projection (native_dense_i8) is faster: the dense kernel
// (src/kernels/cuda/i8_dense.cuh) or the experts' down kernel (i8_expert.cuh).
//
// Either splits the product into blocks of 128 outputs and a tile of tokens, one block an SM at a time.  A block of the dense kernel does more tokens (192, or
// 144 for Q5_K, against 128) and takes longer; a part-filled one is cheaper, but not in proportion to its tokens.  With few outputs the blocks make only a
// round or two of the card's SMs, and the number of rounds predicts the faster kernel well.  It is an approximation: the two cut-offs (128 tokens, 1,024
// outputs), on whose far side the dense kernel wins even where the rounds tie, were read off the timings.
// Timed on a GTX 1660 Ti (24 SMs), K = 2,048, 128 to 8,192 outputs, 96 to 2,048 tokens: the rule's kernel was within 3% of the faster one in all but 4 of 399
// cases, 15-22% slower there (IQ4_XS and Q8_0, 384 tokens of 2,048 outputs and 1,200 tokens of 512).
// A pure function: the caller passes the card's SMs, so the rule is unit-tested without one.  Whether the dense kernel can run a call at all (alignment,
// shared memory) is i8d_takes' question.
#pragma once

#include <cstdint>

namespace strata::kernels {

inline bool i8_dense_kernel_wins(int ggml_type, int64_t tokens, int64_t outputs, int sms) {
    constexpr int kQ8_0 = 8, kQ5_K = 13, kIQ4_XS = 23;
    if (ggml_type != kQ8_0 && ggml_type != kQ5_K && ggml_type != kIQ4_XS) return false;
    if (tokens < 96) return false;                                              // the experts' smaller tiles; not timed against them
    if (ggml_type == kQ5_K || tokens <= 128 || outputs > 1024) return true;     // a Q5_K block is the faster one too, as are both types' blocks of up to 128 tokens
    const auto ceil_div = [](int64_t a, int64_t b) { return (a + b - 1) / b; };
    const int64_t rows = ceil_div(outputs, 128);
    return ceil_div(ceil_div(tokens, 192) * rows, sms) < ceil_div(ceil_div(tokens, 128) * rows, sms);
}

}  // namespace strata::kernels
