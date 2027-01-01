// src/prefill/gdn_fp16_parity.cpp - the prompt's Gated DeltaNet in FP16 (gdn_fp16.hpp) against the FP32 kernels it stands for (GPU, synthetic, no model).
//
// Both get the same values, all of which FP16 holds, over several calls in a row: the history and the state must go on from one to the next.  The
// convolution must agree to FP16's rounding.  The recurrence must leave the same bits in the state, as both read the same numbers, and an output that
// is at most one FP16 step off, as the normalization adds up in another order.  Run with STRATA_GDN_BY8=1.  Exit 77 without a CUDA device.
#include "strata/core/geometry.hpp"
#include "strata/prefill/gdn_fp16.hpp"
#include "strata/prefill/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace p = strata::prefill;

namespace {

constexpr auto& g = strata::core::kCompiledGeometry;
constexpr int64_t S = g.ssm_state_size, HV = g.ssm_v_heads, ZV = HV * S, C = g.ssm_conv_channels, QK = C - ZV;
constexpr float kEps = 1e-6f;
int g_fail = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e)); std::exit(2); }
}
void expect(bool ok, const char* what, long long T) { std::printf("  %s, %lld tokens: %s\n", what, T, ok ? "ok" : "FAIL"); g_fail += !ok; }

template <class V> struct Dev {
    V* p = nullptr;
    size_t n;
    explicit Dev(size_t count) : n(count) { ck(cudaMalloc((void**) &p, n * sizeof(V)), "malloc"); ck(cudaMemset(p, 0xff, n * sizeof(V)), "ones"); }
    explicit Dev(const std::vector<V>& v) : Dev(v.size()) { put(v); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    void put(const std::vector<V>& v) { ck(cudaMemcpy(p, v.data(), v.size() * sizeof(V), cudaMemcpyHostToDevice), "copy in"); ck(cudaDeviceSynchronize(), "in place"); }
    std::vector<V> get(size_t count) const {
        ck(cudaDeviceSynchronize(), "sync");
        ck(cudaGetLastError(), "launch");
        std::vector<V> v(count);
        ck(cudaMemcpy(v.data(), p, count * sizeof(V), cudaMemcpyDeviceToHost), "copy out");
        return v;
    }
};
float wide(uint16_t v) { return __half2float(__ushort_as_half(v)); }
uint16_t narrow(float v) { return __half_as_ushort(__float2half(v)); }
std::vector<float> widened(const std::vector<uint16_t>& v) { std::vector<float> o(v.size()); for (size_t i = 0; i < v.size(); ++i) o[i] = wide(v[i]); return o; }
std::vector<float> normals(size_t n, float scale, std::mt19937& rng) { std::normal_distribution<float> nd; std::vector<float> v(n); for (auto& x : v) x = scale * nd(rng); return v; }
std::vector<uint16_t> halves(size_t n, float scale, std::mt19937& rng) { const auto f = normals(n, scale, rng); std::vector<uint16_t> v(n); for (size_t i = 0; i < n; ++i) v[i] = narrow(f[i]); return v; }
// FP16 values in order, so that neighbours differ by 1
int step(uint16_t v) { return v & 0x8000u ? -(int) (v & 0x7fffu) : (int) v; }

void check_conv(const std::vector<int64_t>& calls, std::mt19937& rng, cudaStream_t s) {
    const std::vector<float> start = normals((size_t) C * 3, 1.0f, rng);
    Dev<float> ha(start), hb(start), w(normals((size_t) C * 4, 0.5f, rng));
    for (const int64_t T : calls) {
        const size_t n = (size_t) (T * C);
        const auto x = halves(n, 2.0f, rng);
        Dev<uint16_t> x16(x), got(n + 64);
        Dev<float> x32(widened(x)), want(n);
        expect(p::gdn_conv_fp16(ha.p, x16.p, w.p, got.p, T, kEps, s), "the convolution runs", T);
        p::gdn_conv(hb.p, x32.p, w.p, want.p, T, kEps, s);
        const auto a = got.get(n + 64);
        const auto b = want.get(n);
        // off by FP16's rounding of the result, and of FP32's own where the two differ there
        double worst = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double e = std::fabs((double) wide(a[i]) - b[i]) / (std::fabs(b[i]) + 1e-4);
            worst = e <= worst ? worst : e;   // a NaN goes through
            if (std::isnan(e)) worst = std::numeric_limits<double>::infinity();
        }
        std::printf("  the largest relative error: %.1e\n", worst);
        expect(worst < 6e-4, "the convolution's values", T);
        bool tail = true;
        for (size_t i = n; i < n + 64; ++i) tail &= a[i] == 0xffff;
        expect(tail, "nothing written past the last token", T);
        expect(std::memcmp(ha.get((size_t) C * 3).data(), hb.get((size_t) C * 3).data(), (size_t) C * 12) == 0, "the history", T);
    }
}

// Values that leave FP16: cut to its largest, not infinite
void check_large(cudaStream_t s) {
    const int64_t T = 64;
    Dev<float> hist(std::vector<float>((size_t) C * 3, 0.0f)), w(std::vector<float>((size_t) C * 4, 1.0f));
    std::vector<uint16_t> x((size_t) (T * C), narrow(60000.0f));
    x[(size_t) (20 * C + C - 1)] = 0x7e00;   // a NaN in the last v channel reaches the 4 tokens from there on, and no other channel
    Dev<uint16_t> x16(x), h((size_t) (T * C));
    p::gdn_conv_fp16(hist.p, x16.p, w.p, h.p, T, kEps, s);
    const auto v = h.get((size_t) (T * C));
    bool cut = true, unit = true, nan = true;
    for (int64_t t = 1; t < T; ++t) {
        for (int64_t c = QK; c < C - 1; ++c) cut &= wide(v[(size_t) (t * C + c)]) == 65504.0f;
        for (int64_t c = 0; c < QK; ++c) unit &= std::fabs(wide(v[(size_t) (t * C + c)]) - 1.0f / std::sqrt((float) S)) < 1e-4f;
        nan &= std::isnan(wide(v[(size_t) (t * C + C - 1)])) == (t >= 20 && t < 24);
    }
    expect(cut, "values past FP16's range are cut to its largest", T);
    expect(unit, "q and k of large values still have length 1", T);
    expect(nan, "a NaN stays one, in its channel", T);
}

void check_recurrence(const std::vector<int64_t>& calls, int64_t pad, std::mt19937& rng, cudaStream_t s) {
    const std::vector<float> start = normals((size_t) (HV * S * S), 0.1f, rng);
    Dev<float> sa(start), sb(start), gamma(normals((size_t) S, 1.0f, rng));
    const int64_t ld = ZV + pad;
    for (const int64_t T : calls) {
        auto h = halves((size_t) (T * C), 1.0f, rng);
        for (int64_t t = 0; t < T; ++t) for (int64_t c = 0; c < QK; ++c) h[(size_t) (t * C + c)] = narrow(wide(h[(size_t) (t * C + c)]) / std::sqrt((float) S));
        const auto z = halves((size_t) (T * ZV), 2.0f, rng);
        std::uniform_real_distribution<float> decay(-0.3f, -0.001f), step_size(0.05f, 0.9f);
        std::vector<float> gv((size_t) (T * HV)), bv(gv.size());
        for (auto& v : gv) v = decay(rng);
        for (auto& v : bv) v = step_size(rng);
        Dev<float> gate(gv), beta(bv), h32(widened(h)), z32(widened(z)), y((size_t) (T * ZV));
        Dev<uint16_t> h16((size_t) (T * C * 2)), z16((size_t) (T * ZV * 2)), a((size_t) (T * ld)), b((size_t) (T * ld));
        h16.put(h);
        z16.put(z);
        expect(p::gdn_recurrence_fp16(sa.p, h16.p, gate.p, beta.p, z16.p, gamma.p, kEps, y.p, a.p, T, s, pad ? ld : 0), "the recurrence runs", T);
        ck(cudaStreamSynchronize(s), "sync");
        p::gdn_recurrence(sb.p, h32.p, gate.p, beta.p, z32.p, gamma.p, kEps, y.p, b.p, T, s, pad ? ld : 0);
        const auto u = a.get((size_t) (T * ld)), v = b.get((size_t) (T * ld));
        int worst = 0;
        bool padding = true, finite = true;
        for (int64_t t = 0; t < T; ++t) for (int64_t i = 0; i < ld; ++i) {
            const uint16_t m = u[(size_t) (t * ld + i)], n = v[(size_t) (t * ld + i)];
            if (i >= ZV) { padding &= m == 0xffff; continue; }
            finite &= (m & 0x7c00u) != 0x7c00u;
            worst = std::max(worst, std::abs(step(m) - step(n)));
        }
        expect(finite && worst <= 1, "the output, at most one step off", T);
        expect(padding, "the rows' padding", T);
        expect(std::memcmp(sa.get(start.size()).data(), sb.get(start.size()).data(), start.size() * 4) == 0, "the state, bit for bit", T);
    }
}

// The output past FP16's range, and a NaN among the inputs
void check_recurrence_limits(std::mt19937& rng, cudaStream_t s) {
    const int64_t T = 71;   // ends inside a group, so both ways to the output are run
    for (const bool nan : {false, true}) {
        auto h = halves((size_t) (T * C), 0.1f, rng);
        const int64_t head = 3, at = 20;
        if (nan) h[(size_t) (at * C + QK + head * S + 5)] = 0x7e00;
        Dev<float> state(std::vector<float>((size_t) (HV * S * S), 0.01f)), gamma(std::vector<float>((size_t) S, nan ? 1.0f : 1e7f));
        Dev<float> gate(std::vector<float>((size_t) (T * HV), -0.01f)), beta(std::vector<float>((size_t) (T * HV), 0.5f)), y((size_t) (T * ZV));
        Dev<uint16_t> h16((size_t) (T * C * 2)), z16((size_t) (T * ZV * 2)), out((size_t) (T * ZV));
        h16.put(h);
        z16.put(std::vector<uint16_t>((size_t) (T * ZV), narrow(1.0f)));
        p::gdn_recurrence_fp16(state.p, h16.p, gate.p, beta.p, z16.p, gamma.p, kEps, y.p, out.p, T, s);
        const auto o = out.get((size_t) (T * ZV));
        bool finite = true, cut = false, others = true, stays = true;
        for (int64_t t = 0; t < T - T % 8; ++t) for (int64_t i = 0; i < ZV; ++i) {
            const float v = wide(o[(size_t) (t * ZV + i)]);
            finite &= std::isfinite(v);
            cut |= std::fabs(v) == 65504.0f;
            if (i / S != head || t < at - at % 8) others &= std::isfinite(v);   // the NaN's own group may lose its head as a whole
            else if (t >= at) stays &= std::isnan(v);
        }
        if (nan) { expect(stays, "a NaN stays in its head's output", T); expect(others, "a NaN leaves the other heads alone", T); }
        else { expect(finite && cut, "an output past FP16's range is cut to its largest", T); }
    }
}

void check_refusals() {   // made-up addresses: a launch would fault
    constexpr uintptr_t P = 0x1000;
    const auto f = [](uintptr_t a) { return (float*) a; };
    const auto u = [](uintptr_t a) { return (uint16_t*) a; };
    expect(!p::gdn_conv_fp16(f(P), u(P), f(P), u(P), 63, kEps, nullptr), "refused: a convolution this short", 63);
    expect(!p::gdn_conv_fp16(f(P), u(P + 8), f(P), u(P), 64, kEps, nullptr), "refused: qkv at 8 bytes", 64);
    expect(!p::gdn_conv_fp16(f(P), u(P), f(P + 8), u(P), 64, kEps, nullptr), "refused: conv_w at 8 bytes", 64);
    expect(!p::gdn_conv_fp16(f(P), u(P), f(P), u(P + 8), 64, kEps, nullptr), "refused: h at 8 bytes", 64);
    const auto rec = [&](uintptr_t st, uintptr_t h, uintptr_t z, uintptr_t gm, uintptr_t y, uintptr_t y16, int64_t T, int64_t ld) {
        return p::gdn_recurrence_fp16(f(st), u(h), f(P), f(P), u(z), f(gm), kEps, f(y), u(y16), T, nullptr, ld);
    };
    expect(!rec(P, P, P, P, P, P, 63, 0), "refused: a recurrence this short", 63);
    expect(!rec(P + 8, P, P, P, P, P, 64, 0), "refused: the state at 8 bytes", 64);
    expect(!rec(P, P + 8, P, P, P, P, 64, 0), "refused: h at 8 bytes", 64);
    expect(!rec(P, P, P + 8, P, P, P, 64, 0), "refused: z at 8 bytes", 64);
    expect(!rec(P, P, P, P + 8, P, P, 64, 0), "refused: gamma at 8 bytes", 64);
    expect(!rec(P, P, P, P, P + 8, P, 64, 0), "refused: y at 8 bytes", 64);
    expect(!rec(P, P, P, P, P, P + 8, 64, 0), "refused: y16 at 8 bytes", 64);
    expect(!rec(P, P, P, P, P, P, 64, ZV - 8), "refused: rows of y16 that overlap", 64);
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) { std::puts("SKIP: no CUDA device"); return 77; }
    cudaStream_t s = nullptr;
    ck(cudaStreamCreate(&s), "stream");
    std::mt19937 rng(53);
    check_refusals();
    check_conv({64, 65, 67, 200, 1031}, rng, s);   // tiles of 64 tokens: one, one and a bit, the last one shorter than the filter
    check_large(s);
    check_recurrence({64, 71, 200, 1031}, 0, rng, s);
    check_recurrence({64, 77}, 128, rng, s);
    check_recurrence_limits(rng, s);
    std::printf(g_fail ? "gdn_fp16_parity: %d FAILED\n" : "gdn_fp16_parity: ok\n", g_fail);
    return g_fail ? 1 : 0;
}
