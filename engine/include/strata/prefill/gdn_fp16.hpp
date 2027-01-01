// include/strata/prefill/gdn_fp16.hpp - the prompt's Gated DeltaNet with its values in FP16 (STRATA_GDN_FP16=1, CUDA; src/prefill/gdn_fp16.cu).
//
// The input projections (qkv, z), the convolution (h) and the output's normalization hand each other T x 8,192 and T x 4,096 values.  The kernels between them
// do little arithmetic and run at the memory's speed, so they take half the time on half the bytes.  The state, the gates and the recurrence's own sums stay FP32,
// and so does its output before the normalization: that has no fixed scale, and FP16 would lose the small ones.
//
// FP16 here ends at its largest finite value, 65,504: larger values are cut to it.  A NaN stays one.
#pragma once

#include "strata/prefill/gdn_by8.hpp"

#include <cstdint>

namespace strata::prefill {

inline constexpr int64_t kGdnFp16Min = kGdnBy8Min;   ///< shorter calls gain nothing from groups of 8

/// gdn_conv (kernels.hpp) from FP16 to FP16: the convolution, silu, and the q and k heads to length 1.  `history` moves on by T tokens.
/// False, with nothing launched: T under kGdnFp16Min, or a buffer not aligned to 16 bytes.
bool gdn_conv_fp16(float* history, const uint16_t* qkv, const float* conv_w, uint16_t* h, int64_t T, float eps, void* stream);

/// gdn_recurrence (kernels.hpp) from h and z in FP16, in groups of 8 tokens (gdn_by8.hpp) whatever STRATA_GDN_BY8 says: the state gets the bits that path gives for the same
/// values in FP32.  The up to 7 tokens after the last whole group go through gdn_recurrence, from FP32 copies.  Those are made behind the FP16 values, so
/// `h` and `z` must be buffers with room for all T tokens in FP32.  ld16 as there, 0 for rows without padding.
/// False, with nothing launched: T under kGdnFp16Min, or a call gdn_rec_by8 does not cover.
bool gdn_recurrence_fp16(float* state, uint16_t* h, const float* gate, const float* beta, uint16_t* z, const float* gamma, float eps, float* y, uint16_t* y16, int64_t T,
                         void* stream, int64_t ld16 = 0);

}  // namespace strata::prefill
