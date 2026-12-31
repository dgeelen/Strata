// include/strata/kernels/two_pass_rule.hpp - when a prompt's matrix products run in two passes (two_pass.hpp) instead of on one of the one-pass int8
// kernels.  Pure functions, so the rule is unit-tested without a card.
//
// Unpacking the weights is a fixed cost, which the dot loop's higher rate has to earn back over the call's tokens.  The dense thresholds were read off timings of
// both, with one scale per 256 values and 16 tokens a wave, on a GTX 1660 Ti, Qwen4-35B-A3B's shapes, 128 to 3,840 tokens: past them the two passes take
// 0.58-0.97 of the time, except for 2,048 x 512 at 1,024 tokens (1.11), 8,192 x 256 at 2,048 (1.04) and 256 x 8,192 at 1,024 (1.01), all of them calls under
// 1 ms.  With one scale a row the dot loops of large products take ~10% less time than that, so the thresholds err towards one pass.
#pragma once

#include <cstdint>
#include <cstdlib>

namespace strata::kernels {

/// STRATA_TWO_PASS: 0 or unset off, 1 the dense projections, 2 the experts as well.
inline int two_pass_mode(const char* text) {
    if (text == nullptr) return 0;
    const int v = std::atoi(text);
    return v < 0 ? 0 : v > 2 ? 2 : v;
}

/// A dense projection of `tokens` rows with K inputs and N outputs.
inline bool two_pass_dense_wins(int64_t tokens, int64_t N, int64_t K) {
    if (K >= 2048 && N <= 512) return tokens >= 128;   // few outputs fill only a part of the card's SMs in one pass, and have few weights to unpack
    if (K >= 1024) return tokens >= 256;
    return tokens >= (K >= 512 ? 512 : 768);           // short rows: a wave gets few values for its set-up
}

/// How many tokens a wave of a dense dot loop takes at once: 12, 16, 20 or 28.  A CUDA block, 8 waves by 128 outputs, fills one of the card's `processors`
/// multiprocessors, so a call takes as many rounds as its blocks need.  Per token 20 and 28 are the fastest, but a call of few blocks can end with a nearly
/// empty round, which other sizes avoid.  The costs are a block's time against 12 tokens' (GTX 1660 Ti, 2,048 inputs).
inline int two_pass_tokens(int64_t tokens, int64_t N, int processors) {
    constexpr int kTokens[4] = {20, 28, 16, 12}, kCost[4] = {148, 208, 126, 100};
    if (tokens <= 0 || N <= 0 || processors <= 0) return kTokens[0];
    int best = 0;
    int64_t least = INT64_MAX;
    for (int i = 0; i < 4; ++i) {
        const int64_t blocks = (tokens + 8 * kTokens[i] - 1) / (8 * kTokens[i]) * ((N + 127) / 128), cost = (blocks + processors - 1) / processors * kCost[i];
        if (cost < least) { least = cost; best = i; }
    }
    return kTokens[best];
}

/// A launch of `groups` experts with `entries` tokens between them.  Every expert's weights are unpacked for it alone (~24 us), so its share of tokens decides.
/// The threshold is not sharp: 40 real texts of ~1.9k tokens (Qwen4-35B-A3B, IQ4_XS, 2,048 x 512) are read equally fast with 35 to 70 here, and 1% slower with
/// 160 (measured with whole launches only, of which three quarters did not fit those texts' scratch and ran in one pass at any limit).  The highest of those leaves the most launches to the one-pass kernels, whose scales are finer.
inline bool two_pass_experts_win(int64_t entries, int64_t groups) { return groups > 0 && entries >= 70 * groups; }

}  // namespace strata::kernels
