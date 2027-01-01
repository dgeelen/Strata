// src/kernels/native_dense_two_pass_parity.cpp - native_dense_two_pass (two_pass.hpp) against a double-precision product of the same weights dequantized to
// FP16 (dequant_f16) and the same activations.  GPU, synthetic, no model.  77 without a device.
//
// A row of weights and a token's activations carry one scale each, so the two agree to a relative RMS of 1e-2 to 2e-2 on random numbers, more for longer rows
// (checked below kLimit).  Every run also starts from a scratch full of NaN patterns, gets exactly the scratch it asked for, and must leave the bytes after it and the rows
// after the last token alone; a second run gives the same bits.
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/two_pass.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <utility>
#include <vector>

namespace k = strata::kernels;

namespace {

int g_fail = 0;
constexpr double kLimit = 2.2e-2;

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

struct Fmt { int type, block_bytes, block_vals, scale2; const char* name; };   // the FP16 scale starts the block; scale2: where a second one is (-1: none)
const Fmt kIq4xs{23, 136, 256, -1, "IQ4_XS"}, kQ5k{13, 176, 256, 2, "Q5_K"}, kQ8{8, 34, 32, -1, "Q8_0"};

std::vector<uint8_t> random_blocks(const Fmt& f, int64_t N, int64_t K, std::mt19937& rng) {
    const size_t blocks = (size_t) (N * K / f.block_vals);
    std::vector<uint8_t> w(blocks * (size_t) f.block_bytes);
    for (auto& b : w) b = (uint8_t) rng();
    const auto half = [&] { const uint32_t r = rng(); return (uint16_t) (((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu)); };   // 2^-10 .. 2^-6, either sign
    for (size_t b = 0; b < blocks; ++b) {
        uint16_t v = half();
        std::memcpy(&w[b * (size_t) f.block_bytes], &v, 2);
        if (f.scale2 >= 0) { v = half(); std::memcpy(&w[b * (size_t) f.block_bytes + (size_t) f.scale2], &v, 2); }
    }
    return w;
}
uint16_t to_half(float v) { return __half_as_ushort(__float2half(v)); }
uint16_t to_bf16(float v) { uint32_t u; std::memcpy(&u, &v, 4); return (uint16_t) (u >> 16); }
float from_bf16(uint16_t v) { const uint32_t u = (uint32_t) v << 16; float f; std::memcpy(&f, &u, 4); return f; }

struct Case {
    Fmt f;
    int64_t T, N, K, ldx;
    bool bf16 = false;
    std::vector<uint8_t> w;
    std::vector<uint16_t> x;
};
Case random_case(const Fmt& f, int64_t T, int64_t N, int64_t K, int64_t ldx, bool bf16, std::mt19937& rng, float spread = 0.0f) {
    Case c{f, T, N, K, ldx, bf16, random_blocks(f, N, K, rng), {}};
    std::normal_distribution<float> nd;
    std::vector<float> col((size_t) K);
    for (auto& v : col) v = std::exp(spread * nd(rng));
    c.x.assign((size_t) (T * ldx), bf16 ? to_bf16(1e30f) : to_half(6e4f));   // between K and ldx: a value that shows if it is read
    for (int64_t t = 0; t < T; ++t)
        for (int64_t i = 0; i < K; ++i) {
            const float v = 2.0f * nd(rng) * col[(size_t) i];
            c.x[(size_t) (t * ldx + i)] = bf16 ? to_bf16(v) : to_half(v);
        }
    return c;
}

struct Result { bool ran = false; std::vector<float> y; std::vector<double> want; };
constexpr size_t kGuard = 4096;
constexpr int64_t kPadRows = 3;

// runs the case twice and checks everything that holds for any input; the reference product in `want`
Result run(const Case& c, const char* what, cudaStream_t s) {
    const size_t need = k::native_dense_two_pass_scratch_bytes(c.T, c.N, c.K), out = (size_t) ((c.T + kPadRows) * c.N);
    uint8_t *W = nullptr, *scr = nullptr;
    uint16_t *X = nullptr, *Wf = nullptr;
    float* Y = nullptr;
    ck(cudaMalloc((void**) &W, c.w.size()), "W");
    ck(cudaMalloc((void**) &X, c.x.size() * 2), "X");
    ck(cudaMalloc((void**) &Wf, (size_t) (c.N * c.K) * 2), "Wf");
    ck(cudaMalloc((void**) &Y, out * 4), "Y");
    ck(cudaMalloc((void**) &scr, need + kGuard), "scratch");
    ck(cudaMemcpy(W, c.w.data(), c.w.size(), cudaMemcpyHostToDevice), "W copy");
    ck(cudaMemcpy(X, c.x.data(), c.x.size() * 2, cudaMemcpyHostToDevice), "X copy");
    Result r;
    std::vector<float> first;
    for (int pass = 0; pass < 2; ++pass) {
        ck(cudaMemset(Y, 0xff, out * 4), "Y NaN");
        ck(cudaMemset(scr, pass ? 0x7f : 0xff, need + kGuard), "scratch");
        ck(cudaDeviceSynchronize(), "inputs in place");
        r.ran = k::native_dense_two_pass(c.f.type, W, c.N, c.K, X, c.ldx, Y, c.T, scr, need, s, c.bf16);
        ck(cudaStreamSynchronize(s), "run");
        ck(cudaGetLastError(), "launch");
        r.y.resize(out);
        ck(cudaMemcpy(r.y.data(), Y, out * 4, cudaMemcpyDeviceToHost), "Y back");
        std::vector<uint8_t> g(kGuard);
        ck(cudaMemcpy(g.data(), scr + need, kGuard, cudaMemcpyDeviceToHost), "guard back");
        for (const uint8_t b : g)
            if (b != (pass ? 0x7f : 0xff)) { std::printf("  %s: written past the scratch\n", what); ++g_fail; break; }
        if (!pass) first = r.y;
    }
    if (!r.ran) { std::printf("  %s: not run\n", what); ++g_fail; }
    if (std::memcmp(first.data(), r.y.data(), out * 4) != 0) { std::printf("  %s: a second run gave other bits\n", what); ++g_fail; }
    for (size_t i = (size_t) (c.T * c.N); i < out; ++i) {
        uint32_t u;
        std::memcpy(&u, &r.y[i], 4);
        if (u != 0xffffffffu) { std::printf("  %s: rows past T were written\n", what); ++g_fail; break; }
    }
    k::dequant_f16(c.f.type, W, 0, c.N, c.K, Wf, s);
    ck(cudaStreamSynchronize(s), "dequant");
    std::vector<__half> wf((size_t) (c.N * c.K));
    ck(cudaMemcpy(wf.data(), Wf, wf.size() * 2, cudaMemcpyDeviceToHost), "Wf back");
    std::vector<float> wd(wf.size()), xd((size_t) c.K);
    for (size_t i = 0; i < wf.size(); ++i) wd[i] = __half2float(wf[i]);
    r.want.resize((size_t) (c.T * c.N));
    for (int64_t t = 0; t < c.T; ++t) {
        for (int64_t i = 0; i < c.K; ++i) { const uint16_t v = c.x[(size_t) (t * c.ldx + i)]; xd[(size_t) i] = c.bf16 ? from_bf16(v) : __half2float(__ushort_as_half(v)); }
        for (int64_t n = 0; n < c.N; ++n) {
            double a = 0;
            const float* wr = &wd[(size_t) (n * c.K)];
            for (int64_t i = 0; i < c.K; ++i) a += (double) wr[i] * xd[(size_t) i];
            r.want[(size_t) (t * c.N + n)] = a;
        }
    }
    cudaFree(W); cudaFree(X); cudaFree(Wf); cudaFree(Y); cudaFree(scr);
    return r;
}
double rel_rms(const Result& r, int64_t N, int64_t t0, int64_t t1) {   // infinite when a value is not finite
    double e = 0, n = 0;
    for (size_t i = (size_t) (t0 * N); i < (size_t) (t1 * N); ++i) {
        if (!std::isfinite(r.y[i])) return std::numeric_limits<double>::infinity();
        e += (r.y[i] - r.want[i]) * (r.y[i] - r.want[i]);
        n += r.want[i] * r.want[i];
    }
    return n > 0 ? std::sqrt(e / n) : std::sqrt(e);
}
void check(const Case& c, double limit, const char* what, cudaStream_t s) {
    const Result r = run(c, what, s);
    const double e = r.ran ? rel_rms(r, c.N, 0, c.T) : 0.0;
    const bool ok = r.ran && e <= limit;
    std::printf("%-14s %-7s T %4lld N %5lld K %5lld ldx %5lld %s: relative RMS %.2e (at most %.1e)  %s\n", what, c.f.name, (long long) c.T, (long long) c.N,
                (long long) c.K, (long long) c.ldx, c.bf16 ? "BF16" : "FP16", e, limit, ok ? "ok" : "FAIL");
    g_fail += !ok;
}

// every code, and so every product, at its largest, over rows of K values: a sum that outgrew its integer would show at the longest
void check_largest(int64_t N, int64_t K, cudaStream_t s) {
    const int64_t T = 17;
    Case c{kQ8, T, N, K, K, false, {}, {}};
    c.w.resize((size_t) (N * K / 32 * 34));
    for (size_t b = 0; b < c.w.size(); b += 34) { const uint16_t d = to_half(0.01f); std::memcpy(&c.w[b], &d, 2); std::memset(&c.w[b + 2], 127, 32); }
    for (int sign = 0; sign < 2; ++sign) {
        c.x.assign((size_t) (T * K), to_half(sign ? -3.0f : 3.0f));
        check(c, 1e-3, sign ? "largest, neg." : "largest", s);
    }
}

// out16: the FP32 result rounded to FP16, at most its largest finite value; a NaN stays one
void check_out16(std::mt19937& rng, cudaStream_t s) {
    for (const int64_t T : {1, 16, 130}) {
        const int64_t N = 512, K = 1024, guard = 64;
        Case c = random_case(kIq4xs, T, N, K, K, false, rng);
        for (int64_t i = 0; i < K; ++i) c.x[(size_t) ((T - 1) * K + i)] = to_half(6e4f * (i % 2 ? 1.0f : -0.5f));   // the last token's outputs leave FP16
        if (T > 2) c.x[(size_t) (K + 5)] = 0x7e00;                                                                 // and the second one's are NaN
        const size_t n = (size_t) (T * N), need = k::native_dense_two_pass_scratch_bytes(T, N, K);
        uint8_t *W = nullptr, *scr = nullptr;
        uint16_t *X = nullptr, *H = nullptr;
        float* Y = nullptr;
        ck(cudaMalloc((void**) &W, c.w.size()), "W"); ck(cudaMalloc((void**) &X, c.x.size() * 2), "X"); ck(cudaMalloc((void**) &scr, need), "scratch");
        ck(cudaMalloc((void**) &Y, n * 4), "Y"); ck(cudaMalloc((void**) &H, (n + guard) * 2), "H");
        ck(cudaMemcpy(W, c.w.data(), c.w.size(), cudaMemcpyHostToDevice), "W copy"); ck(cudaMemcpy(X, c.x.data(), c.x.size() * 2, cudaMemcpyHostToDevice), "X copy");
        ck(cudaMemset(H, 0xff, (n + guard) * 2), "H ones"); ck(cudaDeviceSynchronize(), "inputs in place");
        const bool ran = k::native_dense_two_pass(c.f.type, W, N, K, X, K, Y, T, scr, need, s, false) &&
                         k::native_dense_two_pass(c.f.type, W, N, K, X, K, (float*) H, T, scr, need, s, false, true);
        ck(cudaStreamSynchronize(s), "run");
        std::vector<float> y(n);
        std::vector<uint16_t> h(n + guard);
        ck(cudaMemcpy(y.data(), Y, n * 4, cudaMemcpyDeviceToHost), "Y back"); ck(cudaMemcpy(h.data(), H, h.size() * 2, cudaMemcpyDeviceToHost), "H back");
        bool same = ran, large = false;
        for (size_t i = 0; i < n; ++i) {
            large |= std::fabs(y[i]) > 65504.0f;
            same &= std::isnan(y[i]) ? (h[i] & 0x7fff) > 0x7c00 : h[i] == to_half(std::fmin(std::fmax(y[i], -65504.0f), 65504.0f));
        }
        for (size_t i = n; i < h.size(); ++i) same &= h[i] == 0xffff;
        std::printf("FP16 outputs, %lld tokens: %s\n", (long long) T, same && large ? "ok" : "FAIL");
        g_fail += !(same && large);
        cudaFree(W); cudaFree(X); cudaFree(scr); cudaFree(Y); cudaFree(H);
    }
}

// A wave of the dot loop takes 256 rows, or 128 where the rows are no multiple of 256.  Both must give a row the same bits, whichever rows stand beside it.
void check_rows_alone(std::mt19937& rng, cudaStream_t s) {
    for (const int64_t T : {1, 16, 17, 130, 300}) {
        const Case all = random_case(kQ8, T, 768, 512, 512, true, rng);
        const Result whole = run(all, "768 rows", s);
        const size_t row = all.w.size() / 768;
        bool same = true;
        for (const auto& [first, n] : {std::pair<int64_t, int64_t>{0, 128}, {128, 128}, {128, 384}, {512, 256}}) {
            Case part = all;
            part.N = n;
            part.w.assign(all.w.begin() + (ptrdiff_t) (first * (int64_t) row), all.w.begin() + (ptrdiff_t) ((first + n) * (int64_t) row));
            const Result r = run(part, "some of them", s);
            for (int64_t t = 0; t < T; ++t) same &= std::memcmp(&r.y[(size_t) (t * n)], &whole.y[(size_t) (t * 768 + first)], (size_t) n * 4) == 0;
        }
        char what[64];
        std::snprintf(what, sizeof what, "a row's bits do not depend on the others, %d tokens", (int) T);
        expect(same, what);
    }
}

void check_odd_values(std::mt19937& rng, cudaStream_t s) {
    const int64_t N = 256, K = 1024;
    {   // zeros: a token, a column, everything
        Case c = random_case(kIq4xs, 40, N, K, K, false, rng);
        std::fill_n(c.x.begin() + 7 * K, K, (uint16_t) 0);
        for (int64_t t = 0; t < c.T; ++t) c.x[(size_t) (t * K + 300)] = 0;
        const Result r = run(c, "zeros", s);
        bool zero = true;
        for (int64_t n = 0; n < N; ++n) zero &= r.y[(size_t) (7 * N + n)] == 0.0f;
        expect(zero && rel_rms(r, N, 0, c.T) < kLimit, "a token of zeros gives zeros, a column of zeros is no harm");
        std::fill(c.x.begin(), c.x.end(), (uint16_t) 0);
        const Result z = run(c, "all zeros", s);
        expect(rel_rms(z, N, 0, c.T) == 0.0, "all activations zero");
    }
    {   // 256 columns of zeros beside small ones: evened out block by block, the zeros' weights would set the rows' scale
        Case c = random_case(kQ8, 40, N, K, K, true, rng);
        for (int64_t t = 0; t < c.T; ++t)
            for (int64_t i = 0; i < K; ++i) c.x[(size_t) (t * K + i)] = i < 256 ? (uint16_t) 0 : to_bf16(1e-6f * from_bf16(c.x[(size_t) (t * K + i)]));
        const double e = rel_rms(run(c, "empty block", s), N, 0, c.T);
        std::printf("  empty block: relative RMS %.2e\n", e);
        expect(e < kLimit, "256 columns of zeros do not drown the others");
    }
    {   // weights of zero
        Case c = random_case(kQ8, 20, N, K, K, false, rng);
        std::fill(c.w.begin(), c.w.end(), (uint8_t) 0);
        const Result r = run(c, "zero weights", s);
        expect(rel_rms(r, N, 0, c.T) == 0.0, "all weights zero");
    }
    for (const bool bf16 : {false, true}) {   // a token with an infinity: NaN there, the others as accurate as ever
        Case c = random_case(kIq4xs, 40, N, K, K, bf16, rng);
        c.x[(size_t) (5 * K + 77)] = bf16 ? 0x7f80 : 0x7c00;
        c.x[(size_t) (9 * K + 78)] = bf16 ? 0x7fc0 : 0x7e00;
        const Result r = run(c, "infinity", s);
        bool bad = true;
        for (const int64_t t : {5, 9}) for (int64_t n = 0; n < N; ++n) bad &= !std::isfinite(r.y[(size_t) (t * N + n)]);
        const double e = std::max({rel_rms(r, N, 0, 5), rel_rms(r, N, 6, 9), rel_rms(r, N, 10, c.T)});
        std::printf("  infinity: the other tokens' relative RMS %.2e\n", e);
        expect(bad && e < kLimit, bf16 ? "infinity and NaN stay with their tokens, BF16" : "infinity and NaN stay with their tokens, FP16");
    }
}

// What is not covered is refused before anything is written
void check_refusals(std::mt19937& rng, cudaStream_t s) {
    const int64_t T = 16, N = 256, K = 512;
    const Case c = random_case(kQ8, T, N, K, K, false, rng);
    const size_t need = k::native_dense_two_pass_scratch_bytes(T, N, K);
    uint8_t *W = nullptr, *X = nullptr, *scr = nullptr;
    float* Y = nullptr;
    ck(cudaMalloc((void**) &W, c.w.size() + 64), "W");
    ck(cudaMalloc((void**) &X, c.x.size() * 4), "X");
    ck(cudaMalloc((void**) &scr, need), "scratch");
    ck(cudaMalloc((void**) &Y, (size_t) (T * N) * 4), "Y");
    const auto refused = [&](const char* what, const std::function<bool()>& call) {
        ck(cudaMemset(Y, 0xff, (size_t) (T * N) * 4), "Y NaN");
        ck(cudaDeviceSynchronize(), "in place");
        const bool ran = call();
        ck(cudaStreamSynchronize(s), "sync");
        std::vector<uint32_t> y((size_t) (T * N));
        ck(cudaMemcpy(y.data(), Y, y.size() * 4, cudaMemcpyDeviceToHost), "Y back");
        expect(!ran && std::all_of(y.begin(), y.end(), [](uint32_t u) { return u == 0xffffffffu; }), what);
    };
    const uint16_t* x = (const uint16_t*) X;
    refused("refused: Q6_K", [&] { return k::native_dense_two_pass(14, W, N, K, x, K, Y, T, scr, need, s, false); });
    refused("refused: 64 outputs", [&] { return k::native_dense_two_pass(8, W, 64, K, x, K, Y, T, scr, need, s, false); });
    refused("refused: 128 inputs", [&] { return k::native_dense_two_pass(8, W, N, 128, x, K, Y, T, scr, need, s, false); });
    refused("refused: weights at 8 bytes", [&] { return k::native_dense_two_pass(8, W + 8, N, K, x, K, Y, T, scr, need, s, false); });
    refused("refused: activations at 8 bytes", [&] { return k::native_dense_two_pass(8, W, N, K, x + 4, K, Y, T, scr, need, s, false); });
    refused("refused: a stride that breaks the alignment", [&] { return k::native_dense_two_pass(8, W, N, K, x, K + 4, Y, T, scr, need, s, false); });
    refused("refused: a stride under K", [&] { return k::native_dense_two_pass(8, W, N, K, x, K - 8, Y, T, scr, need, s, false); });
    refused("refused: a scratch one byte short", [&] { return k::native_dense_two_pass(8, W, N, K, x, K, Y, T, scr, need - 1, s, false); });
    refused("refused: 8,448 inputs", [&] { return k::native_dense_two_pass(8, W, 128, 8448, x, 8448, Y, 1, scr, (size_t) 1 << 40, s, false); });
    refused("refused: more tokens than a launch has room for", [&] { return k::native_dense_two_pass(8, W, N, K, x, K, Y, 65535 * 128 + 1, scr, (size_t) 1 << 40, s, false); });
    refused("refused: FP16 outputs, 128 of them", [&] { return k::native_dense_two_pass(8, W, 128, K, x, K, Y, T, scr, need, s, false, true); });
    refused("refused: no tokens", [&] { return k::native_dense_two_pass(8, W, N, K, x, K, Y, 0, scr, need, s, false); });
    cudaFree(W); cudaFree(X); cudaFree(scr); cudaFree(Y);
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) { std::puts("SKIP: no GPU"); return 77; }
    cudaStream_t s = nullptr;
    ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
    std::mt19937 rng(11);
    for (const Fmt& f : {kIq4xs, kQ5k, kQ8}) {
        for (const int64_t T : {1, 15, 16, 17, 127, 128, 129, 300}) check(random_case(f, T, 256, 512, 512, false, rng), kLimit, "tokens", s);
        check(random_case(f, 40, 128, 256, 256, false, rng), kLimit, "smallest", s);
        check(random_case(f, 40, 384, 1792, 1792, true, rng), kLimit, "7 blocks", s);   // blocks a row that are no power of two
        check(random_case(f, 40, 512, 4096, 4096, true, rng), kLimit, "wide", s);
        check(random_case(f, 40, 256, 512, 520, false, rng), kLimit, "strided", s);
        // columns of very different size, as a model's activations have them.  Without evening them out this is about 3e-2
        check(random_case(f, 600, 256, 1024, 1024, true, rng, 1.0f), kLimit, "uneven columns", s);
    }
    check(random_case(kQ8, 40, 256, 8192, 8192, true, rng), kLimit, "hc_down", s);
    // more tokens than the card takes CUDA blocks for at such a width, so that a block has to do several, and not all blocks as many
    check(random_case(kQ8, 700, 256, 8192, 8192, true, rng), kLimit, "hc_down, many tokens", s);
    check(random_case(kQ5k, 40, 8192, 2048, 2048, true, rng), kLimit, "gdn qkv", s);
    for (const int64_t N : {640, 768, 2048})   // an odd number of 128 rows, and waves of 256
        for (const int64_t T : {31, 257}) check(random_case(kQ8, T, N, 512, 512, true, rng), kLimit, "rows", s);
    for (const int64_t N : {128, 256})   // 4 and 8 rows a lane
        for (const int64_t K : {512, 8192}) check_largest(N, K, s);
    check_rows_alone(rng, s);
    check_odd_values(rng, s);
    check_out16(rng, s);
    check_refusals(rng, s);
    std::printf(g_fail ? "native_dense_two_pass_parity: %d FAILED\n" : "native_dense_two_pass_parity: ok\n", g_fail);
    return g_fail ? 1 : 0;
}
