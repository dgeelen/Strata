// include/strata/kernels/qsa_walk_attn.hpp - prompt attention with one block a (position, KV head) that walks all of the
// position's selected cells (STRATA_ATTN_WALK, CUDA).
//
// The decode kernels give every 64 cells a block of their own, write a partial result for each and merge those with a
// second kernel.  That suits decode, where a few positions must fill the card.  A prompt has thousands of positions, so
// here one block takes a position's cells 64 at a time: it loads the next 64 while it folds the values of the current
// ones, keeps the sums in registers, and writes only the result.  The softmax's largest score can rise on the way; the
// sums so far are then scaled down by exp(old - new), the same step the merge kernel does over its partials.
//
// The scores are summed in whole numbers (dp4a) from the cache's int8 keys and the query rounded to int8 as well, with a
// scale per head and 64 dimensions like the cache's.  Apart from that rounding of the query the output is
// qsa_decode_attn_batch's up to FP32 rounding.
#pragma once

#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <cstdint>

namespace strata::kernels {

/// STRATA_ATTN_WALK=1 (off by default), read once.  The prompt asks the tensor-core kernels first (qsa_prompt_attn.hpp), and
/// they accept from compute capability 7.5 on: there it takes STRATA_PROMPT_ATTN_OLD=1 as well.
bool qsa_walk_attn_on();

/// The attention of qsa_decode_attn_batch for all `n_q` positions in one launch, without scratch.  False when it does not apply
/// (too few positions to fill the card, K/V not int8, another geometry than 8 query heads of 256 a KV head):
/// nothing was launched, and the caller runs the usual kernels.  A launch that fails ends the process.
bool qsa_walk_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                         int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* stream);

/// The fewest positions qsa_walk_attn_batch takes.
inline constexpr int64_t kWalkAttnMin = 64;

}  // namespace strata::kernels
