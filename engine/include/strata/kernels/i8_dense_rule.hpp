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

#include <algorithm>
#include <cstdint>

namespace strata::kernels {

inline bool i8_dense_kernel_wins(int ggml_type, int64_t tokens, int64_t outputs, int sms) {
    constexpr int kQ8_0 = 8, kQ5_K = 13, kIQ4_XS = 23;
    if (ggml_type != kQ8_0 && ggml_type != kQ5_K && ggml_type != kIQ4_XS) return false;
    const auto ceil_div = [](int64_t a, int64_t b) { return (a + b - 1) / b; };
    if (tokens < 96) {
        // Under 96 tokens the experts' kernel runs its small tile: 16 x tm tokens (tm 2-4, native_dense_i8's formula before it lowers tm to fit a
        // block's shared memory, which a GTX 1660 Ti never needs; where it does, this counts too few small-tile blocks and leans towards that tile)
        // by 64 outputs, so a block reads its weights once per 32-64 tokens, where one block of the dense kernel covers every token.  The rounds of
        // blocks again predict the faster kernel, except that with IQ4_XS and Q8_0 the small tile wins below 20 tokens at every width timed, even
        // where the dense kernel needs half the rounds.  Timed on a GTX 1660 Ti, 1 to 95 tokens, Qwen4's dense shapes and K = 2,048 with 128 to
        // 4,096 outputs: within 3% of the faster kernel in all but 12 of 360 cases, 3-27% slower there; summed over Qwen4's calls at each token
        // count the same time as the faster kernel, 24% less than the small tile alone.
        if (ggml_type != kQ5_K && tokens < 20) return false;
        const int64_t tm = std::max<int64_t>(2, std::min<int64_t>(4, (tokens + 8) / 16));
        return ceil_div(ceil_div(outputs, 128), sms) < ceil_div(ceil_div(tokens, 16 * tm) * ceil_div(outputs, 64), sms);
    }
    if (ggml_type == kQ5_K || tokens <= 128 || outputs > 1024) return true;     // a Q5_K block is the faster one too, as are both types' blocks of up to 128 tokens
    const int64_t rows = ceil_div(outputs, 128);
    return ceil_div(ceil_div(tokens, 192) * rows, sms) < ceil_div(ceil_div(tokens, 128) * rows, sms);
}

}  // namespace strata::kernels
