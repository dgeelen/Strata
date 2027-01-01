// src/prefill/hc_write_i8_parity.cpp - gr_write_norm_rs_inject_i8 (hc_write_i8.hpp) against the two kernels it stands in for, which store BF16 rows, and the down
// projection from its int8 rows (two_pass.hpp) against the product in FP64.  GPU, synthetic, no model.  77 without a device.
#include "strata/core/geometry.hpp"
#include "strata/kernels/two_pass.hpp"
#include "strata/prefill/hc_write_i8.hpp"
#include "strata/prefill/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

namespace k = strata::kernels;
namespace p = strata::prefill;

namespace {

constexpr int64_t N = strata::core::kCompiledGeometry.n_embd, HC = strata::core::kCompiledGeometry.hc, D = N * HC, KU = strata::core::kCompiledGeometry.n_expert_used, LR = 256;
constexpr size_t kGuard = 4096;
constexpr float kEps = 1e-6f;
int g_fail = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}
void expect(bool ok, const char* what) {
    std::printf("%s: %s\n", what, ok ? "ok" : "FAIL");
    g_fail += !ok;
}
template <class T>
struct Dev {   // a device array, and its way back
    T* p = nullptr;
    size_t n;
    explicit Dev(size_t count) : n(count) { ck(cudaMalloc((void**) &p, n * sizeof(T)), "malloc"); ck(cudaMemset(p, 0xff, n * sizeof(T)), "ones"); ck(cudaDeviceSynchronize(), "in place"); }
    explicit Dev(const std::vector<T>& v) : n(v.size()) { ck(cudaMalloc((void**) &p, n * sizeof(T)), "malloc"); ck(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice), "copy in"); ck(cudaDeviceSynchronize(), "in place"); }
    Dev(const Dev&) = delete;
    ~Dev() { cudaFree(p); }
    std::vector<T> get() const { std::vector<T> v(n); ck(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "copy out"); return v; }
};
uint16_t to_bf16(float f) { uint32_t u; std::memcpy(&u, &f, 4); return (uint16_t) (u >> 16); }
float from_bf16(uint16_t v) { const uint32_t u = (uint32_t) v << 16; float f; std::memcpy(&f, &u, 4); return f; }
bool same_bits(const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0; }

// the state as STRATA_PF_R16 keeps it: FP16 of a quarter of the value
std::vector<uint16_t> to_r16(const std::vector<float>& R) {
    std::vector<uint16_t> v(R.size());
    for (size_t i = 0; i < R.size(); ++i) v[i] = __half_as_ushort(__float2half(0.25f * R[i]));
    return v;
}
void round_to_r16(std::vector<float>& R) { for (float& v : R) v = 4.0f * __half2float(__float2half(0.25f * v)); }

struct Inputs {
    int64_t T;
    std::vector<float> R, bo, Dm, w, shared, sg, inj, norm, down;
    std::vector<int32_t> slot;
    std::vector<uint16_t> w_inj;
};
Inputs random_inputs(int64_t T, std::mt19937& rng) {
    std::normal_distribution<float> nd;
    const auto fill = [&](std::vector<float>& v, int64_t n, float scale) { v.resize((size_t) n); for (auto& x : v) x = scale * nd(rng); };
    Inputs in{T};
    fill(in.R, T * D, 3.0f); fill(in.bo, T * N, 1.0f); fill(in.Dm, T * KU * N, 1.0f); fill(in.w, T * KU, 0.3f); fill(in.shared, T * N, 1.0f); fill(in.sg, T, 1.0f); fill(in.inj, T * HC, 1.0f);
    in.norm.resize((size_t) D); in.down.resize((size_t) D);
    for (auto& v : in.norm) v = std::copysign(std::exp(nd(rng)), nd(rng));
    for (auto& v : in.down) v = std::exp(0.5f * nd(rng));   // columns of their own size, so that a factor from the wrong place shows
    in.slot.resize((size_t) (T * KU));
    for (size_t i = 0; i < in.slot.size(); ++i) in.slot[i] = (int32_t) i;
    std::shuffle(in.slot.begin(), in.slot.end(), rng);
    in.w_inj.resize((size_t) (HC * D));
    for (auto& v : in.w_inj) v = to_bf16(0.01f * nd(rng));
    return in;
}

struct Written { bool ran = false; std::vector<float> R, rs, inj, scales; std::vector<int8_t> codes; std::vector<uint16_t> xn, R16; };
Written write_bf16(const Inputs& in, bool combine, cudaStream_t s) {
    const Dev<float> R(in.R), bo(in.bo), Dm(in.Dm), w(in.w), shared(in.shared), sg(in.sg), inj(in.inj), norm(in.norm);
    const Dev<int32_t> slot(in.slot);
    const Dev<uint16_t> wi(in.w_inj);
    Dev<float> rs((size_t) (in.T * HC)), out((size_t) (in.T * HC));
    Dev<uint16_t> xn((size_t) (in.T * D));
    Written r;
    r.ran = combine ? p::gr_combine_f32_write_norm_rs_inject(R.p, Dm.p, slot.p, w.p, shared.p, sg.p, inj.p, HC, norm.p, wi.p, kEps, rs.p, xn.p, out.p, in.T, s)
                    : p::gr_write_norm_rs_inject(R.p, bo.p, inj.p, HC, norm.p, wi.p, kEps, rs.p, xn.p, out.p, in.T, s);
    ck(cudaStreamSynchronize(s), "BF16 write");
    r.R = R.get(); r.rs = rs.get(); r.inj = out.get(); r.xn = xn.get();
    return r;
}
Written write_i8(const Inputs& in, bool combine, int wave, cudaStream_t s, bool r16 = false, int64_t rows16 = 0) {
    const Dev<uint16_t> R16(to_r16(in.R));
    const Dev<float> R(in.R), bo(in.bo), Dm(in.Dm), w(in.w), shared(in.shared), sg(in.sg), inj(in.inj), norm(in.norm), down(in.down);
    const Dev<int32_t> slot(in.slot);
    const Dev<uint16_t> wi(in.w_inj);
    Dev<float> rs((size_t) (in.T * HC)), out((size_t) (in.T * HC)), scales((size_t) in.T);
    Dev<int8_t> codes(p::hc_codes_bytes(in.T, wave, D) + kGuard);
    Written r;
    r.ran = p::gr_write_norm_rs_inject_i8(r16 ? (void*) R16.p : R.p, combine ? nullptr : bo.p, combine ? Dm.p : nullptr, combine ? slot.p : nullptr, combine ? w.p : nullptr, combine ? shared.p : nullptr,
                                          combine ? sg.p : nullptr, inj.p, HC, norm.p, wi.p, down.p, kEps, rs.p, {codes.p, scales.p, wave}, out.p, in.T, s, r16, rows16);
    ck(cudaStreamSynchronize(s), "int8 write");
    ck(cudaGetLastError(), "launch");
    r.R = R.get(); r.rs = rs.get(); r.inj = out.get(); r.scales = scales.get(); r.codes = codes.get(); r.R16 = R16.get();
    return r;
}
int8_t code_at(const Written& w, int wave, int64_t t, int64_t d) { return w.codes[(size_t) (((t / wave * (D / 16) + d / 16) * wave + t % wave) * 16 + d % 16)]; }

void check_write(int64_t T, bool combine, int wave, std::mt19937& rng, cudaStream_t s) {
    const Inputs in = random_inputs(T, rng);
    const Written a = write_bf16(in, combine, s), b = write_i8(in, combine, wave, s);
    const bool same = same_bits(a.R, b.R) && same_bits(a.rs, b.rs) && same_bits(a.inj, b.inj);
    int64_t off = 0, short_of = 0, unwritten = 0;
    for (int64_t t = 0; t < T; ++t) {
        int top = 0;
        for (int64_t d = 0; d < D; ++d) {
            const int q = code_at(b, wave, t, d);
            const float want = from_bf16(a.xn[(size_t) (t * D + d)]) * in.down[(size_t) d];
            top = std::max(top, std::abs(q));
            off += !(std::fabs((double) q * b.scales[(size_t) t] - want) <= 0.501 * b.scales[(size_t) t]);
        }
        short_of += top != 127;
    }
    // the last wave's places without a token, and the bytes behind them
    for (int64_t t = T; t < (T + wave - 1) / wave * wave; ++t)
        for (int64_t d = 0; d < D; ++d) unwritten += code_at(b, wave, t, d) == -1;
    const int64_t spare = (T + wave - 1) / wave * wave - T;
    const bool inside = unwritten == spare * D && std::all_of(b.codes.end() - (std::ptrdiff_t) kGuard, b.codes.end(), [](int8_t v) { return v == -1; });
    const bool ok = a.ran && b.ran && same && off == 0 && short_of == 0 && inside;
    std::printf("write%s T %4lld wave %d: %s%s%s\n", combine ? " and combine" : "", (long long) T, wave, ok ? "ok" : "FAIL", b.ran ? "" : ", not run", same ? "" : ", other bits");
    if (off || short_of) std::printf("  %lld values off by more than half a step, %lld tokens whose largest is not 127\n", (long long) off, (long long) short_of);
    if (!inside) std::printf("  written past the last token\n");
    g_fail += !ok;
}

// a state in FP16 gives the bits that the same values in FP32 give, and is left as the FP16 of the FP32 state
void check_r16(int64_t T, bool combine, int wave, std::mt19937& rng, cudaStream_t s) {
    Inputs in = random_inputs(T, rng);
    round_to_r16(in.R);
    const Written a = write_i8(in, combine, wave, s), b = write_i8(in, combine, wave, s, true);
    const bool ok = a.ran && b.ran && same_bits(a.rs, b.rs) && same_bits(a.inj, b.inj) && same_bits(a.scales, b.scales) && a.codes == b.codes && to_r16(a.R) == b.R16;
    std::printf("write%s, state in FP16, T %4lld wave %d: %s\n", combine ? " and combine" : "", (long long) T, wave, ok ? "ok" : "FAIL");
    g_fail += !ok;
}

// expert rows in FP16, in the first half of their places, below row `rows16` and FP32 from there on: the same bits as from FP32 rows with those values
void check_rows16(int64_t T, int64_t rows16, bool r16, std::mt19937& rng, cudaStream_t s) {
    Inputs in = random_inputs(T, rng);
    round_to_r16(in.R);
    Inputs half = in;
    for (int64_t r = 0; r < rows16; ++r) {
        uint16_t* const h = (uint16_t*) &half.Dm[(size_t) (r * N)];
        for (int64_t i = 0; i < N; ++i) {
            const __half v = __float2half(in.Dm[(size_t) (r * N + i)]);
            in.Dm[(size_t) (r * N + i)] = __half2float(v);
            h[i] = __half_as_ushort(v);   // behind what is still to be read
        }
        std::fill(h + N, h + 2 * N, (uint16_t) 0x7e00);
    }
    const Written a = write_i8(in, true, 20, s, r16), b = write_i8(half, true, 20, s, r16, rows16);
    const bool ok = a.ran && b.ran && same_bits(a.rs, b.rs) && same_bits(a.inj, b.inj) && same_bits(a.scales, b.scales) && a.codes == b.codes && (r16 ? a.R16 == b.R16 : same_bits(a.R, b.R));
    std::printf("write and combine, %lld of %lld expert rows in FP16, state in %s: %s\n", (long long) rows16, (long long) (T * KU), r16 ? "FP16" : "FP32", ok ? "ok" : "FAIL");
    g_fail += !ok;
}

// A value beyond FP16's range is stored as the largest finite one: an infinity would make the token's next scale a NaN
void check_r16_range(std::mt19937& rng, cudaStream_t s) {
    Inputs in = random_inputs(30, rng);
    const size_t high = (size_t) (7 * D + 1234), low = (size_t) (9 * D + 3 * N + 77);
    in.R[high] = 262000.0f; in.R[low] = -262000.0f;
    in.inj[7 * HC] = in.inj[9 * HC + 3] = 1.0f;
    in.bo[(size_t) (7 * N + 1234)] = 1e6f; in.bo[(size_t) (9 * N + 77)] = -1e6f;
    const Written a = write_i8(in, false, 20, s), b = write_i8(in, false, 20, s, true);
    const float up = __half2float(__ushort_as_half(b.R16[high])), down = __half2float(__ushort_as_half(b.R16[low]));
    expect(a.ran && b.ran && std::fabs(a.R[high]) > 262080.0f && std::fabs(a.R[low]) > 262080.0f && up == std::copysign(65504.0f, a.R[high]) && down == std::copysign(65504.0f, a.R[low]),
           "a state beyond FP16's range is kept at its largest value");
}

// one token with a value that is no number spoils its own scale and no other's
void check_odd(float odd, const char* what, std::mt19937& rng, cudaStream_t s, bool r16 = false) {
    Inputs in = random_inputs(30, rng);
    const Written clean = write_i8(in, false, 20, s, r16);
    in.R[(size_t) (7 * D + 3 * N + 1234)] = odd;
    const Written w = write_i8(in, false, 20, s, r16);
    bool ok = w.ran && std::isnan(w.scales[7]);
    for (int64_t t = 0; t < 30; ++t) ok &= t == 7 || w.scales[(size_t) t] == clean.scales[(size_t) t];
    // piece i of token t is at (t / 20 * D / 16 + i) * 20 + t % 20
    for (size_t i = 0; i < w.codes.size(); ++i) {
        const int64_t place = (int64_t) i / 16, t = place / (20 * (D / 16)) * 20 + place % 20;
        ok &= t == 7 || t >= 30 || w.codes[i] == clean.codes[i];
    }
    expect(ok, what);
}

struct Weights { std::vector<uint8_t> blocks; std::vector<float> values; };   // Q8_0, LR rows of D
Weights random_weights(std::mt19937& rng) {
    std::normal_distribution<float> nd;
    std::vector<float> col((size_t) D);
    for (auto& v : col) v = std::exp(0.7f * nd(rng));
    Weights w{std::vector<uint8_t>((size_t) (LR * D / 32 * 34)), std::vector<float>((size_t) (LR * D))};
    for (int64_t b = 0; b < LR * D / 32; ++b) {
        float v[32], top = 0.0f;
        for (int i = 0; i < 32; ++i) { v[i] = 0.01f * nd(rng) * col[(size_t) ((b * 32 + i) % D)]; top = std::max(top, std::fabs(v[i])); }
        const uint16_t h = __half_as_ushort(__float2half(top / 127.0f));
        std::memcpy(&w.blocks[(size_t) b * 34], &h, 2);
        for (int i = 0; i < 32; ++i) {
            const int8_t q = (int8_t) std::lround(std::clamp(v[i] / __half2float(__ushort_as_half(h)), -127.0f, 127.0f));
            w.blocks[(size_t) (b * 34 + 2 + i)] = (uint8_t) q;
            w.values[(size_t) (b * 32 + i)] = q * __half2float(__ushort_as_half(h));
        }
    }
    return w;
}

// The kernel finds a column's largest weight among weights rounded to one scale a row, so it may be off by half a step of the coarsest row, and the ratio has to
// lie between those of the two ends.
void check_ratio(const Weights& w, const std::vector<float>& norm, const std::vector<float>& f) {
    std::vector<double> top((size_t) D);
    for (int64_t i = 0; i < LR * D; ++i) top[(size_t) (i % D)] = std::max(top[(size_t) (i % D)], (double) std::fabs(w.values[(size_t) i]));
    const double widest = *std::max_element(top.begin(), top.end()), half_step = 0.51 * widest / 127;
    const auto ratio = [&](int64_t d, double off) { return std::fabs((double) norm[(size_t) d]) / std::max(top[(size_t) d] + off, widest / 1024); };
    int64_t bad = 0;
    for (int64_t d = 0; d < D; ++d) bad += !(f[(size_t) d] >= ratio(d, half_step) * 0.999 && f[(size_t) d] <= ratio(d, -half_step) * 1.001);
    std::printf("ratio: %lld of %lld columns wrong: %s\n", (long long) bad, (long long) D, bad == 0 ? "ok" : "FAIL");
    g_fail += bad != 0;
}

// f from the state in R: what hc_state_factors documents, worked out in FP64; NaNs and infinities in R are left out
void check_factors(const Inputs& in, const std::vector<float>& rs, const std::vector<float>& ratio, const std::vector<float>& f) {
    const int64_t step = in.T > 64 ? in.T / 64 : 1, tokens = std::min<int64_t>(in.T, 64);
    std::vector<double> want((size_t) D);
    for (int64_t d = 0; d < D; ++d) {
        double ss = 0;
        for (int64_t i = 0; i < tokens; ++i) {
            const double v = (double) in.R[(size_t) (i * step * D + d)] * rs[(size_t) (i * step * HC + d / N)];
            if (std::isfinite(v)) ss += v * v;
        }
        want[(size_t) d] = ratio[(size_t) d] * std::sqrt(ss / (double) tokens);
    }
    const double most = *std::max_element(want.begin(), want.end());
    int64_t bad = 0;
    for (int64_t d = 0; d < D; ++d) {
        const double u = std::sqrt(std::max(want[(size_t) d], most / 1024));
        bad += !(std::fabs(f[(size_t) d] / u - 1) < 1e-5 && std::fabs((double) f[(size_t) d] * f[(size_t) (D + d)] - 1) < 1e-6);
    }
    std::printf("factors T %4lld: %lld of %lld columns wrong: %s\n", (long long) in.T, (long long) bad, (long long) D, bad == 0 ? "ok" : "FAIL");
    g_fail += bad != 0;
}
void check_state(int64_t T, bool odd, std::mt19937& rng, cudaStream_t s) {
    std::normal_distribution<float> nd;
    Inputs in = random_inputs(T, rng);
    std::vector<float> size((size_t) D), rs((size_t) (T * HC)), ratio((size_t) D);
    for (auto& v : size) v = std::exp(nd(rng));
    for (size_t i = 0; i < in.R.size(); ++i) in.R[i] *= size[i % (size_t) D];
    for (auto& v : rs) v = 0.5f + std::fabs(nd(rng));
    for (auto& v : ratio) v = std::exp(nd(rng));
    ratio[5] = 0.0f;
    if (odd) { in.R[100] = NAN; in.R[(size_t) (D + 7000)] = INFINITY; }
    const Dev<float> R(in.R), scales(rs), r(ratio);
    Dev<float> f((size_t) (2 * D));
    expect(p::hc_state_factors(R.p, scales.p, r.p, T, f.p, s), odd ? "factors from a state with a NaN and an infinity" : "factors from the state");
    ck(cudaStreamSynchronize(s), "state factors");
    check_factors(in, rs, ratio, f.get());

    round_to_r16(in.R);
    const Dev<uint16_t> R16(to_r16(in.R));
    const Dev<float> rounded(in.R);
    Dev<float> g((size_t) (2 * D));
    const bool ran = p::hc_state_factors(rounded.p, scales.p, r.p, T, f.p, s) && p::hc_state_factors(R16.p, scales.p, r.p, T, g.p, s, true);
    ck(cudaStreamSynchronize(s), "state factors, FP16");
    expect(ran && same_bits(f.get(), g.get()), "the same factors from the state in FP16");
}

// write, then multiply, as a prompt does; against the product in FP64 from the BF16 write's rows
void check_product(int64_t T, int wave, std::mt19937& rng, cudaStream_t s) {
    const Weights w = random_weights(rng);
    Inputs in = random_inputs(T, rng);
    in.norm[17] = 0.0f;   // a column that is never used
    const Dev<uint8_t> W(w.blocks);
    const Dev<float> norm(in.norm);
    Dev<float> ratio((size_t) D), factors((size_t) (2 * D));
    const size_t need = k::native_dense_two_pass_scratch_bytes(T, LR, D);
    Dev<uint8_t> scratch(need + kGuard);
    bool ran = k::two_pass_ratio(8, W.p, LR, D, norm.p, ratio.p, scratch.p, k::native_dense_two_pass_scratch_bytes(1, LR, D), s);
    const Dev<float> R(in.R), before(std::vector<float>((size_t) (T * HC), 0.3f));
    ran &= p::hc_state_factors(R.p, before.p, ratio.p, T, factors.p, s);
    ck(cudaStreamSynchronize(s), "factors");
    const std::vector<float> f = factors.get();
    check_ratio(w, in.norm, ratio.get());
    in.down.assign(f.begin() + D, f.end());
    const Written a = write_bf16(in, true, s), b = write_i8(in, true, wave, s);
    const Dev<int8_t> codes(b.codes);
    const Dev<float> scales(b.scales);
    Dev<float> Y((size_t) ((T + 3) * LR));
    ran &= k::native_dense_two_pass_codes(8, W.p, LR, D, codes.p, scales.p, wave, factors.p, Y.p, T, scratch.p, need, s);
    ck(cudaStreamSynchronize(s), "product");
    ck(cudaGetLastError(), "launch");
    const std::vector<float> y = Y.get();
    const std::vector<uint8_t> scr = scratch.get();
    double e = 0, all = 0;
    std::vector<float> x((size_t) D);
    for (int64_t t = 0; t < T; t += std::max<int64_t>(1, T / 40)) {
        for (int64_t d = 0; d < D; ++d) x[(size_t) d] = from_bf16(a.xn[(size_t) (t * D + d)]);
        for (int64_t n = 0; n < LR; ++n) {
            double want = 0;
            for (int64_t d = 0; d < D; ++d) want += (double) x[(size_t) d] * w.values[(size_t) (n * D + d)];
            const double diff = y[(size_t) (t * LR + n)] - want;
            e += diff * diff; all += want * want;
        }
    }
    const double rel = std::sqrt(e / all);
    const bool tail = std::all_of(y.begin() + (std::ptrdiff_t) (T * LR), y.end(), [](float v) { uint32_t u; std::memcpy(&u, &v, 4); return u == 0xffffffffu; }) &&
                      std::all_of(scr.begin() + (std::ptrdiff_t) need, scr.end(), [](uint8_t v) { return v == 0xff; });
    const bool ok = ran && a.ran && b.ran && rel < 2.2e-2 && tail;
    std::printf("product T %4lld wave %d: relative RMS %.1e (at most 2.2e-02)  %s%s%s\n", (long long) T, wave, rel, ok ? "ok" : "FAIL", ran ? "" : ", not run", tail ? "" : ", written past the end");
    g_fail += !ok;
}

// What is not covered is refused before anything is written
void check_refusals(std::mt19937& rng, cudaStream_t s) {
    const int64_t T = 20;
    const Inputs in = random_inputs(T, rng);
    const Dev<float> R(in.R), bo(in.bo), inj(in.inj), norm(in.norm), down(in.down);
    const Dev<uint16_t> wi(in.w_inj);
    Dev<float> rs((size_t) (T * HC)), out((size_t) (T * HC)), scales((size_t) T);
    Dev<int8_t> codes(p::hc_codes_bytes(T, 20, D) + 16);
    const auto write = [&](const float* from, const float* factors, int8_t* to, int wave, int64_t tokens) {
        return p::gr_write_norm_rs_inject_i8(R.p, from, nullptr, nullptr, nullptr, nullptr, nullptr, inj.p, HC, norm.p, wi.p, factors, kEps, rs.p, {to, scales.p, wave}, out.p, tokens, s);
    };
    const size_t need = k::native_dense_two_pass_scratch_bytes(T, LR, D);
    Dev<uint8_t> W((size_t) (LR * D / 32 * 34)), scratch(need);
    Dev<float> factors((size_t) (2 * D + 4)), Y((size_t) (T * LR));
    const auto product = [&](int type, int64_t n, int64_t width, int8_t* from, int wave, float* f, size_t bytes, int64_t tokens) {
        return k::native_dense_two_pass_codes(type, W.p, n, width, from, scales.p, wave, f, Y.p, tokens, scratch.p, bytes, s);
    };
    bool any = write(nullptr, down.p, codes.p, 20, T) || write(bo.p, down.p + 1, codes.p, 20, T) || write(bo.p, down.p, codes.p + 4, 20, T) || write(bo.p, down.p, codes.p, 18, T) ||
               write(bo.p, down.p, codes.p, 20, 0);
    any |= product(4, LR, D, codes.p, 20, factors.p, need, T) || product(8, LR + 1, D, codes.p, 20, factors.p, need, T) || product(8, LR, D + 32, codes.p, 20, factors.p, need, T) ||
           product(8, LR, D, codes.p + 4, 20, factors.p, need, T) || product(8, LR, D, codes.p, 18, factors.p, need, T) || product(8, LR, D, codes.p, 20, factors.p + 1, need, T) ||
           product(8, LR, D, codes.p, 20, factors.p, need - 1, T) || product(8, LR, D, codes.p, 20, factors.p, need, 0);
    any |= k::two_pass_ratio(4, W.p, LR, D, norm.p, factors.p, scratch.p, need, s) || k::two_pass_ratio(8, W.p, LR, D, norm.p, factors.p, scratch.p, 1024, s) ||
           p::hc_state_factors(R.p, rs.p, down.p, T, factors.p + 1, s) || p::hc_state_factors(R.p, rs.p, down.p, 0, factors.p, s);
    ck(cudaStreamSynchronize(s), "refusals");
    const auto codes_now = codes.get();
    const auto y = Y.get();
    expect(!any && same_bits(R.get(), in.R) && std::all_of(codes_now.begin(), codes_now.end(), [](int8_t v) { return v == -1; }) && std::all_of(y.begin(), y.end(), [](float v) { return std::isnan(v); }),
           "what is not covered is refused, and nothing written");
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) { std::puts("SKIP: no GPU"); return 77; }
    if (N != 2048 || HC != 4 || KU != 8) { std::puts("SKIP: the kernels are written for 4 branches of 2,048 values and 8 experts a token"); return 77; }
    cudaStream_t s = nullptr;
    ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
    std::mt19937 rng(5);
    for (const bool combine : {false, true}) {
        for (const int wave : {12, 16, 20, 28}) check_write(65, combine, wave, rng, s);
        for (const int64_t T : {1, 19, 20, 21, 300}) check_write(T, combine, 20, rng, s);
    }
    for (const bool combine : {false, true})
        for (const int64_t T : {1, 21, 300}) check_r16(T, combine, 20, rng, s);
    check_r16_range(rng, s);
    for (const bool r16 : {false, true})
        for (const int64_t rows16 : {1, 100, 167, 168}) check_rows16(21, rows16, r16, rng, s);
    check_odd(NAN, "a NaN in a state in FP16 spoils its own token's scale only", rng, s, true);
    check_odd(INFINITY, "an infinity in a state in FP16 spoils its own token's scale only", rng, s, true);
    check_odd(NAN, "a NaN spoils its own token's scale only", rng, s);
    check_odd(INFINITY, "an infinity spoils its own token's scale only", rng, s);
    for (const int64_t T : {1, 63, 65, 200}) check_state(T, false, rng, s);
    check_state(65, true, rng, s);
    for (const int64_t T : {1, 40, 700}) check_product(T, k::two_pass_wave(T, LR), rng, s);
    for (const int wave : {12, 16, 20, 28}) check_product(100, wave, rng, s);   // a prompt's length picks one of these
    check_refusals(rng, s);
    std::printf(g_fail ? "hc_write_i8_parity: %d FAILED\n" : "hc_write_i8_parity: ok\n", g_fail);
    return g_fail ? 1 : 0;
}
