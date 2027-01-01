// include/strata/prefill/gdn_by8.hpp - the prompt's Gated DeltaNet recurrence in groups of 8 tokens (STRATA_GDN_BY8=1, CUDA).
//
// Token by token (kernels.cu) every token reads the whole state twice and rewrites it, behind barriers:
//   S_t = g_t S_{t-1} + k_t d_t',   d_t = b_t (v_t - g_t S_{t-1}' k_t),   o_t = S_t' q_t.
// Inside a group, with W the state before it and c_t = g_1 .. g_t, S_t = c_t W + sum_{s <= t} (c_t / c_s) k_s d_s', which gives
//   r_t = v_t - c_t W' k_t,   d = M r,   o_t = c_t W' q_t + (N r)_t,   W_next = c_8 W + sum_s k_s (c_8 / c_s) d_s'.
// M and N are lower triangular, 8 x 8, and depend on q, k, the gates and beta only: M = (I + A)^-1 diag(b) with A[t][s] = b_t (c_t / c_s) (k_t . k_s) for s < t, and
// N = P M with P[t][s] = (c_t / c_s) (q_t . k_s) for s <= t.  A first kernel makes them for every group and head at once; the second walks the groups and so
// touches the state for whole groups.  All decays run from an earlier token to a later one, so nothing can overflow.  A value that is not finite spoils its
// head's outputs for the whole group, so up to 7 tokens before it as well.  FP32 throughout, though `h` may be read from FP16; the sums run in another order than token by token, so the bits
// differ (gdn_harness measures both against FP64).
#pragma once

#include <cstdint>

namespace strata::prefill {

/// Tokens a group.
inline constexpr int kGdnBy8Tokens = 8;
inline constexpr int64_t kGdnBy8Min = 64;   ///< shorter calls gain nothing

/// The recurrence over T tokens, T a multiple of 8: the arguments and layouts of gdn_recurrence (kernels.hpp), the output before its normalization in `y`.
/// `y16`, T rows of `ld16` values that the normalization fills later, is scratch here; the padding behind a row's HV * S values is left alone.  False:
/// not covered, nothing launched: T not a positive multiple of 8 or past 2^31 records, no `y16`, rows of it narrower than HV * S, or a buffer or row not
/// aligned to 16 bytes.  h16: `h` holds FP16, not FP32; the same values give the same bits.
bool gdn_rec_by8(float* state, const void* h, const float* gate, const float* beta, float* y, uint16_t* y16, int64_t ld16, int64_t T, void* stream, bool h16 = false);

}  // namespace strata::prefill
