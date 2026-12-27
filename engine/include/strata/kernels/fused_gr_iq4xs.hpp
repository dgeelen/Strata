// include/strata/kernels/fused_gr_iq4xs.hpp - the fused hyper-connection read (fused_gr.hpp) on IQ4_XS or Q8_0 projections.
#pragma once

#include "strata/kernels/fused_gr.hpp"

#include <cstdint>
#include <cstdlib>

namespace strata::kernels {

/// Whether this build has the read below for the geometry (CUDA; whole 256-value blocks per stream and hc_lr = 256).
bool fused_gr_iq4xs_supported(int64_t n_embd, int64_t hc, int64_t hc_lr);

/// STRATA_HC_Q8_AHEAD=1: the layers' Q8_0 projections go through this read too (FusedGrArgs::q8_ahead).
inline bool hc_q8_ahead_env() {
    static const bool on = [] { const char* v = std::getenv("STRATA_HC_Q8_AHEAD"); return v != nullptr && v[0] == '1'; }();
    return on;
}

/// `fused_gr_read_multi` for 1 .. kFusedGrMaxT tokens whose q8_down / q8_up point at blocks of the ggml type q8_type
/// (IQ4_XS or Q8_0, 8-byte aligned; rows down [hc_lr][hc * n_embd], up [hc * n_embd][hc_lr]).  The inject rows
/// may be BF16 or Q8_0 (q8_inject, which goes first) with either.  The arithmetic is FP32.
/// `scratch` is n_tok * (hc * n_embd + kFusedGrScratchPad) floats.  Returns true when it also wrote every token's q8_mixed.
bool fused_gr_read_iq4xs(const FusedGrArgs* a, int n_tok, float* scratch, void* stream,
                         unsigned long long* stamp_buf = nullptr, int stamp_i0 = 0);

}  // namespace strata::kernels
