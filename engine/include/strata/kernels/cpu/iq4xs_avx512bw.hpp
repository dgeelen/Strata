// include/strata/kernels/cpu/iq4xs_avx512bw.hpp - IQ4_XS expert rows in 512-bit lanes without VNNI, for CPUs that have AVX-512
// F/BW/VL/DQ but neither VNNI nor VBMI (Skylake-X and its Xeons), which cpu_avx512_ok() turns away.
//
// Every token's row is the quant layer's one-token AVX2 dot (dot_iq4_xs_q8_K) bit for bit, alone or in a group.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels::cpu {

/// Whether this CPU has AVX-512 F/BW/VL/DQ and no VNNI (native_expert.cpp: every CPU asks) and nothing turns the rows below off: STRATA_NO_IQ4XS512 set to any value
/// (0 too), STRATA_FORCE_AVX2=1, or STRATA_FORCE_ISA.
bool iq4xs512bw_ok();
/// ff[t][r] = silu(gate_r . a[t]) * (up_r . a[t]), rows [r0, r1); gate rows at blob, up rows at blob + up_off.  `n` a multiple of 256.
void iq4xs512bw_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt, float* const* ff,
                        int r0, int r1);
/// out[t][r] = w_r . a[t], rows [r0, r1).  `n` a multiple of 256.
void iq4xs512bw_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out, int r0, int r1);

}  // namespace strata::kernels::cpu
