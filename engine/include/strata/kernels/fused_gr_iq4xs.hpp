// include/strata/kernels/fused_gr_iq4xs.hpp - the fused hyper-connection read (fused_gr.hpp) on IQ4_XS projections.
#pragma once

#include "strata/kernels/fused_gr.hpp"

#include <cstdint>

namespace strata::kernels {

/// Whether this build has the read below for the geometry (CUDA; whole 256-value blocks per stream and hc_lr = 256).
bool fused_gr_iq4xs_supported(int64_t n_embd, int64_t hc, int64_t hc_lr);

/// `fused_gr_read_multi` for 1 .. kFusedGrMaxT tokens whose q8_down / q8_up point at IQ4_XS blocks (rows as in Q8_0:
/// down [hc_lr][hc * n_embd], up [hc * n_embd][hc_lr]).  The inject
/// rows may be BF16 or Q8_0 (8-byte aligned q8_inject, which goes first).  The arithmetic is FP32, like the Q8_0 read's.
/// `scratch` is n_tok * (hc * n_embd + kFusedGrScratchPad) floats.  Returns true when it also wrote every token's q8_mixed.
bool fused_gr_read_iq4xs(const FusedGrArgs* a, int n_tok, float* scratch, void* stream,
                         unsigned long long* stamp_buf = nullptr, int stamp_i0 = 0);

}  // namespace strata::kernels
