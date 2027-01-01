// include/strata/prefill/hc_write_i8.hpp - a half-layer's end that leaves the next hyper-connection read's input in int8 (CUDA; src/prefill/hc_write_i8.cu).
//
// gr_write_norm_rs_inject and gr_combine_f32_write_norm_rs_inject (kernels.hpp) store the next read's normed values in BF16, and native_dense_two_pass then reads
// them back to make them int8.  The kernel here knows all values of its token, so it finds the token's scale itself and stores int8 at once, where the dot loop reads it.
#pragma once

#include "strata/kernels/two_pass_rule.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::prefill {

/// Where the rows go: `codes` in the order native_dense_two_pass_codes (two_pass.hpp) reads, `scales` one a token.
struct HcCodes {
    int8_t* codes;    // hc_codes_bytes(T, width), aligned to 16 bytes
    float* scales;    // T
};
inline size_t hc_codes_bytes(int64_t T, int64_t width) {
    return (size_t) ((T + strata::kernels::kTwoPassTokens - 1) / strata::kernels::kTwoPassTokens * strata::kernels::kTwoPassTokens * width);
}

/// The factors that even out the next read's columns, made before the write from the state R as the half-layer now ending read it, with that read's scales rs: one
/// half-layer changes the size of the state's columns little.  factors[0..8192) for the weights, factors[8192..16384) = 1 / that, the write's `down`: the root of
/// ratio[d] (two_pass_ratio, two_pass.hpp) times the root mean square of R rs in column d, over about 64 tokens.  Values that are no numbers are left out.
/// r16: R holds FP16 of a quarter of the values (STRATA_PF_R16, gr_f32_to_r16 in kernels.cu), not FP32.  Covered as below; R and factors aligned to 16 bytes.
bool hc_state_factors(const void* R, const float* rs, const float* ratio, int64_t T, float* factors, void* stream, bool r16 = false);

/// What gr_write_norm_rs_inject does (`bo` given), or gr_combine_f32_write_norm_rs_inject (`bo` null, then Dm, slot, w, shared and sg): R, rs and inj_next_out get the
/// same bits.  In the place of its BF16 rows xn: codes * scale = xn * down, to within half a step, the largest of a token being 127; `down` is one factor a column.
/// A token with an infinite or NaN value gets a NaN scale.  r16: R as above; all else is made from the new state before it is rounded to FP16.
/// rows16: the rows of Dm below this one hold FP16 in their first half (two_pass.hpp).
/// Covered: Qwen4's width (four branches of 2,048) and 8 experts a token, R, bo, Dm, shared, w_norm_next, down and codes aligned to 16 bytes, w_inj_next to 8.
/// False: not covered, nothing launched.
bool gr_write_norm_rs_inject_i8(void* R, const float* bo, const float* Dm, const int32_t* slot, const float* w, const float* shared, const float* sg, const float* inj,
                                int64_t inj_ld, const float* w_norm_next, const uint16_t* w_inj_next, const float* down, float eps, float* rs, const HcCodes& out,
                                float* inj_next_out, int64_t T, void* stream, bool r16 = false, int64_t rows16 = 0);

}  // namespace strata::prefill
