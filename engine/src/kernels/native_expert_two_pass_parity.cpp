// src/kernels/native_expert_two_pass_parity.cpp - native_expert_two_pass (two_pass.hpp) against down (silu(gate x) * up x) in double precision, from the same
// weights dequantized to FP16 and the same quantized activations.  GPU, synthetic, no model.  77 without a device.
//
// Every run starts from a scratch full of a byte pattern, gets exactly the scratch it asked for, and must leave the bytes after it and the output rows no entry
// maps to alone; a second run gives the same bits.
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/iq_kernels.hpp"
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
#include <numeric>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {

constexpr int kIq4xs = 23;
constexpr size_t kGuard = 4096;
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
T* up(const std::vector<T>& v) {
    T* p = nullptr;
    ck(cudaMalloc((void**) &p, v.size() * sizeof(T) + 16), "malloc");
    ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return p;
}

struct Launch {
    int64_t H, FF;
    std::vector<int> sizes;          // entries of every expert
    int base = 0;                    // the first entry
    float spread = 0.0f;             // how uneven the activations' columns are
    int odd_token = -1;              // a token with an activation that is not finite
    const char* what;
    float odd = std::numeric_limits<float>::infinity();
    uint16_t odd_weight = 0;         // the FP16 scale of one gate block of the first blob, when not 0
    bool largest = false;            // every weight and activation code at its largest: the longest integer sums
    int missing = -1;                // an expert without weights (a null pointer): it adds zeros
};

// `rows16` holds the FP16 of `rows`, at most its largest finite value, in the first half of every row, and its second half is still all ones
bool same_as_halves(const std::vector<float>& rows, const std::vector<float>& rows16, int64_t width) {
    for (size_t r = 0; r < rows.size() / (size_t) width; ++r) {
        const uint16_t* const h = (const uint16_t*) &rows16[r * (size_t) width];
        for (size_t i = 0; i < (size_t) width; ++i) {
            const float f = rows[r * (size_t) width + i], got = __half2float(__ushort_as_half(h[i]));
            if (std::isnan(f) ? !std::isnan(got) : got != __half2float(__float2half(std::clamp(f, -65504.0f, 65504.0f)))) return false;
            if (h[(size_t) width + i] != 0xffff) return false;
        }
    }
    return true;
}

// Rows to FP16 in place and back: only those asked for, NaNs kept, and what FP16 cannot hold at its largest value
void check_rows(int64_t width, cudaStream_t s) {
    constexpr int64_t kRows = 5;
    std::mt19937 rng(3);
    std::normal_distribution<float> nd;
    std::vector<float> in((size_t) ((kRows + 1) * width)), out(in.size());
    for (auto& v : in) v = nd(rng) * std::exp(3.0f * nd(rng));
    const float odd[] = {1e6f, -1e6f, INFINITY, -INFINITY, NAN, 65504.0f, 65519.0f, 1e-7f, -0.0f};
    for (size_t i = 0; i < std::size(odd); ++i) in[(size_t) width + 30 * i] = odd[i];
    float* const R = up(in);
    ck(cudaDeviceSynchronize(), "inputs in place");   // a copy from ordinary memory may return before the card has it all
    bool ok = k::expert_rows_convert(R, kRows, width, true, s);
    ck(cudaStreamSynchronize(s), "to FP16");
    ck(cudaMemcpy(out.data(), R, out.size() * 4, cudaMemcpyDeviceToHost), "back");
    const auto want = [&](float f) { return __half2float(__float2half(std::clamp(f, -65504.0f, 65504.0f))); };
    const auto same = [](float a, float b) { return std::isnan(a) ? std::isnan(b) : a == b && std::signbit(a) == std::signbit(b); };
    for (int64_t r = 0; r < kRows; ++r)
        for (int64_t i = 0; i < width; ++i) ok &= same(want(in[(size_t) (r * width + i)]), __half2float(__ushort_as_half(((const uint16_t*) &out[(size_t) (r * width)])[i])));
    ok &= k::expert_rows_convert(R, kRows, width, false, s);
    ck(cudaStreamSynchronize(s), "to FP32");
    ck(cudaMemcpy(out.data(), R, out.size() * 4, cudaMemcpyDeviceToHost), "back");
    for (size_t i = 0; i < in.size(); ++i) ok &= same(i < (size_t) (kRows * width) ? want(in[i]) : in[i], out[i]);
    ok &= !k::expert_rows_convert(R, 0, width, true, s) && !k::expert_rows_convert(R, 1, width - 32, true, s) && !k::expert_rows_convert(R, 1, 8448, true, s);
    std::printf("rows of %lld to FP16 and back: %s\n", (long long) width, ok ? "ok" : "FAIL");
    g_fail += !ok;
    cudaFree(R);
}

void check(const Launch& c, double limit, std::mt19937& rng, cudaStream_t s) {
    const k::NativeExpertLayout L = k::native_expert_layout(kIq4xs, kIq4xs, c.H, c.FF);
    const int G = (int) c.sizes.size(), blobs = std::min(G, 3), tokens = 64;
    const int entries = std::accumulate(c.sizes.begin(), c.sizes.end(), 0), cap = c.base + entries, rows = cap + 5;
    std::vector<uint8_t> w(L.bytes * (size_t) blobs);
    for (auto& b : w) b = (uint8_t) rng();
    for (size_t o = 0; o < w.size(); o += 136) { const uint16_t d = __half_as_ushort(__float2half((rng() & 1 ? 1.0f : -1.0f) * 2e-4f * (float) (1 + rng() % 5))); std::memcpy(&w[o], &d, 2); }
    std::normal_distribution<float> nd;
    std::vector<float> col((size_t) c.H), x((size_t) (tokens * c.H));
    for (auto& v : col) v = std::exp(c.spread * nd(rng));
    for (size_t i = 0; i < x.size(); ++i) x[i] = nd(rng) * col[i % (size_t) c.H];
    if (c.largest) {   // zeros are the table's -127 and the lowest scale, -32
        for (size_t i = 0; i < w.size(); ++i) if (i % 136 >= 2) w[i] = 0;
        std::fill(x.begin(), x.end(), 1.0f);
    }
    if (c.odd_weight) std::memcpy(&w[3 * L.gu_row], &c.odd_weight, 2);
    uint8_t* const W = up(w);
    float* const X = up(x);
    std::vector<uint8_t> xq((size_t) (tokens * c.H / 32) * 36);
    uint8_t* XQ = up(xq);
    k::native_expert_i8_quantize(X, tokens, c.H, XQ, s);
    ck(cudaStreamSynchronize(s), "quantize");
    ck(cudaMemcpy(xq.data(), XQ, xq.size(), cudaMemcpyDeviceToHost), "quantized back");
    if (c.odd_token >= 0) {
        std::memcpy(&xq[(size_t) (c.odd_token * (c.H / 32) + 1) * 36], &c.odd, 4);
        ck(cudaMemcpy(XQ, xq.data(), xq.size(), cudaMemcpyHostToDevice), "odd token");
    }
    std::vector<double> xd(x.size());   // the reference reads the activations the kernel reads
    for (size_t b = 0; b < xq.size() / 36; ++b) {
        float d;
        std::memcpy(&d, &xq[b * 36], 4);
        for (int i = 0; i < 32; ++i) xd[b * 32 + (size_t) i] = (double) d * (int8_t) xq[b * 36 + 4 + (size_t) i];
    }
    std::vector<unsigned long long> ptr;
    std::vector<int32_t> start{c.base}, tok((size_t) cap), dst((size_t) rows);
    for (int g = 0; g < G; ++g) { ptr.push_back((unsigned long long) (uintptr_t) (W + L.bytes * (size_t) (g % blobs))); start.push_back(start.back() + c.sizes[(size_t) g]); }
    if (c.missing >= 0) ptr[(size_t) c.missing] = 0;
    for (auto& t : tok) t = (int32_t) (rng() % tokens);
    std::iota(dst.begin(), dst.end(), 0);
    std::shuffle(dst.begin(), dst.end(), rng);
    auto* const P = up(ptr);
    int32_t *const S = up(start), *const D = up(dst), *const K = up(tok), *const N = up(std::vector<int32_t>{G});
    const size_t need = k::native_expert_two_pass_scratch_bytes(L, G, std::max(entries, 1)), out = (size_t) (rows * c.H);
    uint8_t* scr = nullptr;
    float* Y = nullptr;
    ck(cudaMalloc((void**) &scr, need + kGuard), "scratch");
    ck(cudaMalloc((void**) &Y, out * 4), "Y");
    std::vector<float> y(out), first;
    bool ran = false, fail = false;
    for (int pass = 0; pass < 2; ++pass) {
        ck(cudaMemset(Y, 0xff, out * 4), "Y NaN");
        ck(cudaMemset(scr, pass ? 0x7f : 0xff, need + kGuard), "scratch");
        ck(cudaDeviceSynchronize(), "inputs in place");
        ran = k::native_expert_two_pass(L, P, S, N, D, K, G, std::max(entries, 1), XQ, scr, need, Y, s);
        ck(cudaStreamSynchronize(s), "run");
        ck(cudaGetLastError(), "launch");
        ck(cudaMemcpy(y.data(), Y, out * 4, cudaMemcpyDeviceToHost), "Y back");
        std::vector<uint8_t> guard(kGuard);
        ck(cudaMemcpy(guard.data(), scr + need, kGuard, cudaMemcpyDeviceToHost), "guard back");
        if (std::any_of(guard.begin(), guard.end(), [&](uint8_t b) { return b != (pass ? 0x7f : 0xff); })) { std::printf("  written past the scratch\n"); fail = true; }
        if (!pass) first = y;
    }
    if (!ran) { std::printf("  not run\n"); fail = true; }
    if (std::memcmp(first.data(), y.data(), out * 4) != 0) { std::printf("  a second run gave other bits\n"); fail = true; }

    // the same as FP16: each row in the first half of its place, and nothing past it
    ck(cudaMemset(Y, 0xff, out * 4), "Y NaN");
    ck(cudaDeviceSynchronize(), "in place");
    fail |= !k::native_expert_two_pass(L, P, S, N, D, K, G, std::max(entries, 1), XQ, scr, need, Y, s, true);
    ck(cudaStreamSynchronize(s), "run, FP16");
    std::vector<float> y16(out);
    ck(cudaMemcpy(y16.data(), Y, out * 4, cudaMemcpyDeviceToHost), "Y back");
    if (!same_as_halves(y, y16, c.H)) { std::printf("  other rows in FP16\n"); fail = true; }

    // the reference
    const int64_t FF = c.FF, H = c.H;
    std::vector<std::vector<float>> gate((size_t) blobs), upw((size_t) blobs), down((size_t) blobs);
    uint16_t* F = nullptr;
    ck(cudaMalloc((void**) &F, (size_t) (FF * H) * 2), "F");
    const auto weights = [&](const uint8_t* at, int64_t n, int64_t m) {
        k::dequant_f16(kIq4xs, at, 0, n, m, F, s);
        ck(cudaStreamSynchronize(s), "dequant");
        std::vector<__half> h((size_t) (n * m));
        ck(cudaMemcpy(h.data(), F, h.size() * 2, cudaMemcpyDeviceToHost), "weights back");
        std::vector<float> f(h.size());
        for (size_t i = 0; i < h.size(); ++i) f[i] = __half2float(h[i]);
        return f;
    };
    for (int b = 0; b < blobs; ++b) {
        const uint8_t* const at = W + L.bytes * (size_t) b;
        gate[(size_t) b] = weights(at, FF, H);
        upw[(size_t) b] = weights(at + L.up_off, FF, H);
        down[(size_t) b] = weights(at + L.down_off, H, FF);
    }
    double e2 = 0, r2 = 0;
    long long odd = 0;
    bool odd_ok = true, zeros = true;
    std::vector<char> used((size_t) rows, 0);
    std::vector<double> h((size_t) FF);
    for (int g = 0; g < G; ++g)
        for (int e = start[(size_t) g]; e < start[(size_t) g + 1]; ++e) {
            const float* const row = &y[(size_t) (dst[(size_t) e] * H)];
            used[(size_t) dst[(size_t) e]] = 1;
            if (g == c.missing) {
                for (int64_t i = 0; i < H; ++i) zeros &= row[i] == 0.0f;
                continue;
            }
            if (tok[(size_t) e] == c.odd_token || (c.odd_weight != 0 && g % blobs == 0)) {
                for (int64_t i = 0; i < H; ++i) odd_ok &= !std::isfinite(row[i]);
                continue;
            }
            const double* const v = &xd[(size_t) (tok[(size_t) e] * H)];
            const size_t b = (size_t) (g % blobs);
            for (int64_t f = 0; f < FF; ++f) {
                double a = 0, u = 0;
                for (int64_t i = 0; i < H; ++i) { a += gate[b][(size_t) (f * H + i)] * v[i]; u += upw[b][(size_t) (f * H + i)] * v[i]; }
                h[(size_t) f] = a / (1 + std::exp(-a)) * u;
            }
            for (int64_t i = 0; i < H; ++i) {
                double r = 0;
                for (int64_t f = 0; f < FF; ++f) r += down[b][(size_t) (i * FF + f)] * h[(size_t) f];
                if (!std::isfinite(row[i])) { ++odd; continue; }
                e2 += (row[i] - r) * (row[i] - r);
                r2 += r * r;
            }
        }
    for (int r = 0; r < rows; ++r)
        for (int64_t i = 0; !used[(size_t) r] && i < H; ++i) {
            uint32_t u;
            std::memcpy(&u, &y[(size_t) (r * H + i)], 4);
            if (u != 0xffffffffu) { std::printf("  row %d, which no entry maps to, was written\n", r); fail = true; break; }
        }
    const double rel = r2 > 0 ? std::sqrt(e2 / r2) : 0.0;
    if (odd) { std::printf("  %lld values not finite\n", odd); fail = true; }
    if (!odd_ok) { std::printf("  an input that is not finite gave finite values\n"); fail = true; }
    if (!zeros) { std::printf("  an expert without weights did not add zeros\n"); fail = true; }
    fail |= !(rel <= limit);
    std::printf("%-28s %lld x %lld, %2d experts, %4d entries: relative RMS %.2e (at most %.1e)  %s\n", c.what, (long long) H, (long long) FF, G, entries, rel, limit, fail ? "FAIL" : "ok");
    g_fail += fail;
    for (void* p : {(void*) W, (void*) X, (void*) XQ, (void*) P, (void*) S, (void*) D, (void*) K, (void*) N, (void*) scr, (void*) Y, (void*) F}) cudaFree(p);
}

// What is not covered is refused before anything is launched: the pointers here lead nowhere
void check_refusals(cudaStream_t s) {
    const auto refused = [&](const char* what, k::NativeExpertLayout L, size_t short_by = 0, int64_t entries = 64) {
        alignas(16) static char none[16];
        const size_t need = k::native_expert_two_pass_scratch_bytes(L, 2, 64);
        const bool ran = k::native_expert_two_pass(L, nullptr, nullptr, nullptr, nullptr, nullptr, 2, entries, nullptr, none, need - short_by, nullptr, s);
        ck(cudaStreamSynchronize(s), "sync");
        expect(!ran, what);
    };
    const auto layout = [](int gu, int d, int64_t H, int64_t FF) { return k::native_expert_layout(gu, d, H, FF); };
    refused("refused: Q8_0 gate and up", layout(8, kIq4xs, 1024, 512));
    refused("refused: Q8_0 down", layout(kIq4xs, 8, 1024, 512));
    refused("refused: rows of 256 features, 8 bytes out of step", layout(kIq4xs, kIq4xs, 1024, 256));
    refused("refused: a scratch one byte short", layout(kIq4xs, kIq4xs, 1024, 512), 1);
    refused("refused: no entries", layout(kIq4xs, kIq4xs, 1024, 512), 0, 0);
    refused("refused: 4,352 inputs", layout(kIq4xs, kIq4xs, 4352, 512));
    refused("refused: 4,608 hidden features", layout(kIq4xs, kIq4xs, 1024, 4608));
    k::NativeExpertLayout L = layout(kIq4xs, kIq4xs, 1024, 512);
    L.down_off += 8;
    refused("refused: down weights at 8 bytes", L);
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) { std::puts("SKIP: no GPU"); return 77; }
    cudaStream_t s = nullptr;
    ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
    std::mt19937 rng(12);
    const double kLimit = 3.8e-2;   // 2.1e-2 to 3.5e-2 measured: a row of weights, a token's activations and its hidden features have one int8 scale each
    check({512, 512, {1}, 0, 0, -1, "one entry"}, kLimit, rng, s);
    check({512, 512, {15, 16, 17, 1, 33}, 0, 0, -1, "around the tiles' edges"}, kLimit, rng, s);
    check({512, 512, {0, 5, 0, 0, 16, 0}, 0, 0, -1, "experts without tokens"}, kLimit, rng, s);
    check({512, 512, {0, 0}, 0, 0, -1, "no tokens at all"}, kLimit, rng, s);
    check({512, 512, {9, 40, 3}, 7, 0, -1, "a first entry that is not 0"}, kLimit, rng, s);
    check({512, 512, {130, 200, 1}, 0, 0, -1, "more than one block"}, kLimit, rng, s);
    check({1536, 1024, {20, 30}, 0, 0, -1, "other widths"}, kLimit, rng, s);
    check({4096, 512, {20, 3}, 0, 0, -1, "the widest input"}, kLimit, rng, s);
    check({512, 4096, {20, 3}, 0, 0, -1, "the most hidden features"}, kLimit, rng, s);
    check({512, 512, {300, 300}, 0, 1.0f, 5, "a token with an infinity"}, kLimit, rng, s);
    check({512, 512, {300, 300}, 0, 1.0f, 5, "a token with a NaN scale", std::numeric_limits<float>::quiet_NaN()}, kLimit, rng, s);
    check({512, 512, {30, 40}, 0, 0, -1, "a weight with an infinity", 0.0f, 0x7c00}, kLimit, rng, s);
    check({512, 512, {30, 40}, 0, 0, -1, "a weight with a NaN scale", 0.0f, 0x7e00}, kLimit, rng, s);
    check({512, 512, {300, 300}, 0, 1.0f, -1, "uneven columns"}, kLimit, rng, s);
    check({2048, 512, {3, 20, 7, 0, 12, 1, 9, 2, 0, 16, 4, 5, 8, 6, 3, 2}, 0, 0.8f, -1, "Qwen4-35B-A3B"}, kLimit, rng, s);
    check({2048, 512, {250, 170}, 0, 0.8f, -1, "Qwen4-35B-A3B, a full load"}, kLimit, rng, s);
    check({2048, 512, {20, 3}, 0, 0, -1, "every code at its largest", 0.0f, 0, true}, kLimit, rng, s);
    check({2048, 512, {20, 40, 3}, 0, 0, -1, "an expert without weights", 0.0f, 0, false, 1}, kLimit, rng, s);
    check({512, 512, {300, 300}, 0, 0, 5, "the same, with a NaN token", std::numeric_limits<float>::quiet_NaN(), 0, false, 1}, kLimit, rng, s);
    for (const int64_t width : {256, 2048, 8192}) check_rows(width, s);
    check_refusals(s);
    std::printf(g_fail ? "native_expert_two_pass_parity: %d FAILED\n" : "native_expert_two_pass_parity: ok\n", g_fail);
    return g_fail ? 1 : 0;
}
