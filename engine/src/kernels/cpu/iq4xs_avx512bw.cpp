// src/kernels/cpu/iq4xs_avx512bw.cpp - see iq4xs_avx512bw.hpp.  Compiled for AVX-512 F/BW/VL/DQ: no VNNI or VBMI intrinsic belongs here,
// and nothing a CPU without AVX-512 may run (no static initialiser, no inline library function the linker could share: #795).
//
// A block is 256 values in eight sub-blocks of 32, each with a signed 6-bit scale.  16 bytes hold a sub-block: value i in the low
// nibble of byte i, value 16 + i in its high nibble.  One 512-bit step takes two sub-blocks.
//
// The weights are decoded once for all tokens into |w| and a sign mask, because maddubs wants one unsigned operand; the sign moves
// to the activation.  |w| and |a| are at most 127, so a pair's sum fits int16.
//
// Bit for bit the one-token dot: eight int32 lanes a block (lane k sums the values 4k .. 4k + 3 of every sub-block, exact in
// integers whatever the order), then one fused multiply-add into eight float lanes per block, in block order, and its order of
// adding up those eight.
#include "strata/kernels/cpu/iq4xs_avx512bw.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <immintrin.h>

#include <cmath>
#include <cstring>

namespace strata::kernels::cpu {
namespace {

constexpr int kMaxTile = 8;   // tokens a pass over the weights serves; their sums and the decoded weights stay in registers

struct Consts {
    __m512i mag, nib, eight, shift;
    __m512i pick[4];   // the scales of sub-blocks 2j and 2j + 1, one per int16 lane
    Consts() {
        alignas(16) int8_t m[16];
        for (int i = 0; i < 16; ++i) m[i] = (int8_t) (kvalues_iq4nl[i] < 0 ? -kvalues_iq4nl[i] : kvalues_iq4nl[i]);
        mag = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i*) m));
        nib = _mm512_set1_epi8(0x0f);
        eight = _mm512_set1_epi8(8);
        shift = _mm512_setr_epi64(0, 0, 4, 4, 0, 0, 4, 4);
        for (int j = 0; j < 4; ++j)
            pick[j] = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi16((short) (2 * j))), _mm256_set1_epi16((short) (2 * j + 1)), 1);
    }
};

inline float h2f(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h)));
}

// the block's eight scales minus 32: the low four bits in scales_l's nibbles, the high two in scales_h
inline __m512i scales(const uint8_t* b) {
    uint16_t h;
    uint32_t l;
    std::memcpy(&h, b + 2, 2);
    std::memcpy(&l, b + 4, 4);
    const __m128i pairs = _mm_cvtepu8_epi16(_mm_cvtsi32_si128((int) l));
    const __m128i low = _mm_unpacklo_epi16(_mm_and_si128(pairs, _mm_set1_epi16(15)), _mm_srli_epi16(pairs, 4));
    const __m128i high = _mm_and_si128(_mm_srlv_epi16(_mm_set1_epi16((short) h), _mm_setr_epi16(0, 2, 4, 6, 8, 10, 12, 14)), _mm_set1_epi16(3));
    return _mm512_castsi128_si512(_mm_sub_epi16(_mm_or_si128(low, _mm_slli_epi16(high, 4)), _mm_set1_epi16(32)));
}

inline float sum8(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_extractf128_ps(v, 1), _mm256_castps256_ps128(v));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}

template <int NT>
inline void row_dot(const Consts& c, const uint8_t* row, int nb, const block_q8_K* const* y, float* res) {
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* b = row + (size_t) i * sizeof(block_iq4_xs);
        const __m512i sc = scales(b);
        __m512i sum[NT];
        for (int j = 0; j < 4; ++j) {
            const __m256i s0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) (b + 8 + 32 * j)));
            const __m256i s1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) (b + 24 + 32 * j)));
            const __m512i code = _mm512_and_si512(_mm512_srlv_epi64(_mm512_inserti64x4(_mm512_castsi256_si512(s0), s1, 1), c.shift), c.nib);
            const __m512i w = _mm512_shuffle_epi8(c.mag, code);
            const __mmask64 neg = _mm512_testn_epi8_mask(code, c.eight);   // the code book is negative for codes 0-7
            const __m512i s = _mm512_permutexvar_epi16(c.pick[j], sc);
            for (int t = 0; t < NT; ++t) {
                const __m512i a = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                const __m512i p = _mm512_madd_epi16(_mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(a, neg, _mm512_setzero_si512(), a)), s);
                sum[t] = j == 0 ? p : _mm512_add_epi32(sum[t], p);
            }
        }
        const float d = h2f(b);
        for (int t = 0; t < NT; ++t) {
            const __m256i lanes = _mm256_add_epi32(_mm512_castsi512_si256(sum[t]), _mm512_extracti64x4_epi64(sum[t], 1));
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * y[t][i].d), _mm256_cvtepi32_ps(lanes), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = sum8(acc[t]);
}

template <int NT>
void gu_tile(const uint8_t* blob, size_t gu_row, size_t up_off, int nb, const void* const* act, float* const* ff, int r0, int r1) {
    const Consts c;
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    float g[NT], u[NT];
    for (int r = r0; r < r1; ++r) {
        row_dot<NT>(c, blob + (size_t) r * gu_row, nb, y, g);
        row_dot<NT>(c, blob + up_off + (size_t) r * gu_row, nb, y, u);
        for (int t = 0; t < NT; ++t) ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
    }
}

template <int NT>
void tile(const uint8_t* w, size_t row_bytes, int nb, const void* const* act, float* const* out, int r0, int r1) {
    const Consts c;
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    float s[NT];
    for (int r = r0; r < r1; ++r) {
        row_dot<NT>(c, w + (size_t) r * row_bytes, nb, y, s);
        for (int t = 0; t < NT; ++t) out[t][r] = s[t];
    }
}

using GuTile = void (*)(const uint8_t*, size_t, size_t, int, const void* const*, float* const*, int, int);
using Tile = void (*)(const uint8_t*, size_t, int, const void* const*, float* const*, int, int);
constexpr GuTile kGuTile[kMaxTile] = {gu_tile<1>, gu_tile<2>, gu_tile<3>, gu_tile<4>, gu_tile<5>, gu_tile<6>, gu_tile<7>, gu_tile<8>};
constexpr Tile kTile[kMaxTile] = {tile<1>, tile<2>, tile<3>, tile<4>, tile<5>, tile<6>, tile<7>, tile<8>};

}  // namespace

void iq4xs512bw_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt, float* const* ff,
                        int r0, int r1) {
    for (int t = 0; t < nt; t += kMaxTile)
        kGuTile[(nt - t < kMaxTile ? nt - t : kMaxTile) - 1](blob, gu_row, up_off, n / QK_K, act + t, ff + t, r0, r1);
}

void iq4xs512bw_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out, int r0, int r1) {
    for (int t = 0; t < nt; t += kMaxTile)
        kTile[(nt - t < kMaxTile ? nt - t : kMaxTile) - 1](w, row_bytes, n / QK_K, act + t, out + t, r0, r1);
}

}  // namespace strata::kernels::cpu
