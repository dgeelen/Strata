// src/prefill/i8_group_two_pass_parity.cpp - which kernels i8grp::run (i8_group.hpp) launches a group of experts on, and in how many parts, told by the bits of the output.  GPU,
// synthetic, no model.  77 without a device.
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/two_pass.hpp"
#include "strata/prefill/i8_group.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace k = strata::kernels;
namespace g8 = strata::prefill::i8grp;

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}
template <class T>
T* dev(size_t n, const T* from = nullptr) {
    T* p = nullptr;
    ck(cudaMalloc((void**) &p, n * sizeof(T) + 16), "malloc");
    if (from) ck(cudaMemcpy(p, from, n * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return p;
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) { std::puts("SKIP: no GPU"); return 77; }
    cudaStream_t s = nullptr;
    ck(cudaStreamCreate(&s), "stream");
    constexpr int H = 512, FF = 512, kExperts = 16, kBefore = g8::kGroupMax, kTokens = 2000;   // tokens enough that no two parts see the same ones, which would give them the same scales
    const k::NativeExpertLayout L = k::native_expert_layout(23, 23, H, FF);
    std::mt19937 rng(5);
    std::vector<uint8_t> w(L.bytes * kExperts);
    for (auto& b : w) b = (uint8_t) rng();
    for (size_t o = 0; o < w.size(); o += 136) { const uint16_t d = __half_as_ushort(__float2half(1e-4f * (float) (1 + rng() % 5))); std::memcpy(&w[o], &d, 2); }
    std::normal_distribution<float> nd;
    std::vector<float> x((size_t) kTokens * H);
    for (auto& v : x) v = nd(rng);
    const uint8_t* const W = dev(w.size(), w.data());
    uint8_t* const W8 = dev<uint8_t>(w.size() + 8);
    ck(cudaMemcpy(W8 + 8, w.data(), w.size(), cudaMemcpyHostToDevice), "shifted weights");
    const float* const X = dev(x.size(), x.data());
    uint8_t *const XQ = dev<uint8_t>((size_t) kTokens * H / 32 * 36), *const rec = dev<uint8_t>(g8::kRecBytes);
    k::native_expert_i8_quantize(X, kTokens, H, XQ, s);
    ck(cudaStreamSynchronize(s), "quantize");

    // cnt: the tokens of the group's experts, in launch order.  first: how many of them were launched before.  parts: how many launches in two passes are wanted, 0 for one
    // pass; the scratch is just large enough for that many and too small for fewer
    struct Case { std::vector<int32_t> cnt; int first; bool on; int parts; const char* what; size_t shift = 0; };
    const std::vector<int32_t> even(5, 200), uneven{500, 20, 30, 410, 90}, skewed{900, 10, 10, 10, 700, 10, 10, 300, 10, 10, 10, 200, 10, 10, 10, 600};
    const Case cases[] = {
        {even, 0, true, 1, "many tokens an expert"},
        {even, 2, true, 1, "the rest of a group that was flushed halfway"},
        {even, 0, false, 0, "the switch off"},
        {std::vector<int32_t>(5, 60), 0, true, 0, "too few tokens an expert"},
        {even, 0, true, 2, "even, two parts"},
        {even, 0, true, 3, "even, three parts"},
        {even, 1, true, 2, "the rest of a group, in parts"},
        {uneven, 0, true, 2, "uneven, two parts"},
        {skewed, 0, true, 1, "16 uneven experts"},
        {skewed, 0, true, 2, "16 uneven experts, two parts"},
        {skewed, 0, true, 4, "16 uneven experts, four parts"},
        {{400, 0}, 0, true, 2, "a part without tokens"},
        {even, 0, true, 0, "a scratch too small for four parts"},
        {even, 0, true, 0, "blobs at 8 bytes", 8},
    };
    int bad = 0;
    for (const Case& c : cases) {
        const int E = (int) c.cnt.size(), ne = E - c.first;
        // the group is the layer's second one, and its experts' ids run against the launch order
        std::vector<int32_t> order(kBefore + E), off(order.size()), cnt(order.size(), 3);
        std::iota(order.rbegin(), order.rend(), 0);
        for (int e = 0; e < E; ++e) cnt[(size_t) order[(size_t) (kBefore + e)]] = c.cnt[(size_t) e];
        int rows = 0;
        std::vector<int> row;   // of the group's expert e, in the layer; one more for the end
        for (size_t j = 0; j < order.size(); ++j) {
            if (j >= (size_t) kBefore) row.push_back(rows);
            off[(size_t) order[j]] = rows;
            rows += cnt[(size_t) order[j]];
        }
        row.push_back(rows);
        const auto border = [&](int p, int parts) { return c.first + p * ne / parts; };
        const auto part_rows = [&](int parts) {   // what tells one way to split from another: the parts that have rows
            std::vector<int> v;
            for (int p = 0; p < parts; ++p)
                if (const int n = row[(size_t) border(p + 1, parts)] - row[(size_t) border(p, parts)]; n > 0) v.push_back(n);
            return v;
        };
        const auto bytes = [&](int parts) {
            size_t most = 0;
            for (int p = 0; p < parts; ++p)
                most = std::max(most, k::native_expert_two_pass_scratch_bytes(L, border(p + 1, parts) - border(p, parts), row[(size_t) border(p + 1, parts)] - row[(size_t) border(p, parts)]));
            return most;
        };
        std::vector<int32_t> ident((size_t) rows), src((size_t) rows);
        std::iota(ident.begin(), ident.end(), 0);
        for (auto& t : src) t = (int32_t) (rng() % kTokens);
        int32_t *const I = dev(ident.size(), ident.data()), *const S = dev(src.size(), src.data());
        const bool small = c.parts == 0 && c.on && !c.shift && row.back() - row[0] >= 70 * E;
        const size_t two_bytes = bytes(1), total = small ? bytes(4) - 16 : bytes(std::max(c.parts, 1));
        const bool sized = c.parts < 2 || bytes(c.parts - 1) > total;
        const size_t out = (size_t) rows * H, gu_bytes = std::max(total, (size_t) rows * 2 * FF * 4) + 4096;
        float *const GU = (float*) dev<uint8_t>(gu_bytes), *const Y = dev<float>(out);
        uint8_t* const own = dev<uint8_t>(two_bytes);
        g8::Group g;
        for (int e = 0; e < E; ++e) g.add((size_t) (kBefore + e), (c.shift ? W8 + c.shift : W) + L.bytes * (size_t) e);
        g.first = c.first;
        const auto upload = [&](const void* h, size_t n) { return k::native_expert_i8_put_record(rec, h, n, s); };
        const auto result = [&](auto&& call) {
            ck(cudaMemset(Y, 0xff, out * 4), "Y");
            ck(cudaMemset(GU, 0xab, gu_bytes), "GU");
            ck(cudaDeviceSynchronize(), "in place");
            const bool ok = call();
            ck(cudaStreamSynchronize(s), "run");
            std::vector<uint32_t> y(out);
            ck(cudaMemcpy(y.data(), Y, out * 4, cudaMemcpyDeviceToHost), "Y back");
            if (!ok) y.clear();
            return y;
        };
        const auto run = [&](auto&& up, bool out16 = false) { return g8::run(L, g, order.data(), off.data(), cnt.data(), up, rec, I, S, XQ, GU, 2 * FF, Y, H, s, nullptr, nullptr, false, total, c.on, out16); };
        const auto got = result([&] { return run(upload); });
        std::vector<uint8_t> past(gu_bytes - total);
        ck(cudaMemcpy(past.data(), (const uint8_t*) GU + total, past.size(), cudaMemcpyDeviceToHost), "past the scratch");
        const bool inside = c.parts == 0 || std::all_of(past.begin(), past.end(), [](uint8_t v) { return v == 0xab; });
        const auto* const ptr = (const unsigned long long*) rec;
        const auto *const start = (const int32_t*) (rec + g8::kRecStart), *const n = (const int32_t*) (rec + g8::kRecN);
        // what it should have done, launched here part by part, each from a record of its own
        const auto by_hand = [&](int parts) {
            for (int p = 0; p < std::max(parts, 1); ++p) {
                const int from = border(p, std::max(parts, 1)), to = border(p + 1, std::max(parts, 1)), at = row[(size_t) from], rows_in = row[(size_t) to] - at;
                if (rows_in == 0) continue;
                uint8_t h[g8::kRecBytes] = {};
                for (int i = from; i <= to; ++i) {
                    const int32_t first_row = row[(size_t) i] - at;
                    if (i < to) std::memcpy(h + 8 * (i - from), &g.blob[i], 8);
                    std::memcpy(h + g8::kRecStart + 4 * (i - from), &first_row, 4);
                }
                const int32_t count = to - from;
                std::memcpy(h + g8::kRecN, &count, 4);
                if (!upload(h, g8::kRecBytes)) return false;
                if (parts == 0) k::native_expert_i8(L, ptr, start, n, I, S + at, count, rows_in, XQ, GU, Y + (size_t) at * H, s);
                else if (!k::native_expert_two_pass(L, ptr, start, n, I, S + at, count, rows_in, XQ, own, two_bytes, Y + (size_t) at * H, s)) return false;
            }
            return true;
        };
        const auto want = result([&] { return by_hand(c.parts); });
        // the other ways to run it must differ, or equal bits would say nothing
        bool told_apart = true;
        for (int parts = 0; parts <= 4; ++parts)
            if (parts != c.parts && !(c.shift && parts) && !(parts && c.parts && part_rows(parts) == part_rows(c.parts))) told_apart &= result([&] { return by_hand(parts); }) != want;
        // a record that does not reach the device between two parts is an error, not a result
        int uploads = 0;
        const bool stops = c.parts < 2 || part_rows(c.parts).size() < 2 || result([&] { return run([&](const void* h, size_t n) { return ++uploads == 1 && upload(h, n); }); }).empty();
        // the same rows as FP16, each in the first half of its place
        const auto halves = result([&] { return run(upload, true); });
        bool rows16 = !halves.empty();
        for (size_t r = 0; rows16 && r < (size_t) rows; ++r) {
            const bool mine = r >= (size_t) row[(size_t) c.first];
            const uint16_t* const h = (const uint16_t*) &halves[r * H];
            for (size_t i = 0; i < (size_t) H; ++i) {
                float f;
                std::memcpy(&f, &want[r * H + i], 4);
                rows16 &= mine ? h[i] == __half_as_ushort(__float2half(std::clamp(f, -65504.0f, 65504.0f))) : halves[r * H + i] == 0xffffffffu;
            }
        }
        const bool ok = !got.empty() && got == want && told_apart && sized && inside && stops && rows16;
        std::printf("%s: want %s%d  %s%s%s%s%s%s\n", c.what, c.parts ? "two passes, launches: " : "one pass, launches: ", std::max(c.parts, 1), ok ? "ok" : "FAIL",
                    told_apart ? "" : " (the ways to run it are alike)", sized ? "" : " (the scratch holds fewer parts)", inside ? "" : " (written past the scratch)",
                    stops ? "" : " (a failed upload went unseen)", rows16 ? "" : " (other rows in FP16)");
        bad += !ok;
        cudaFree(I); cudaFree(S); cudaFree(GU); cudaFree(Y); cudaFree(own);
    }
    {   // the few-rows route, whose kernels know FP32 only: its FP16 rows are the FP16 of its FP32 rows
        constexpr int kRows = 15;
        std::vector<int32_t> order(5), off(5), ident(kRows), src(kRows);
        const std::vector<int32_t> cnt(5, 3);
        std::iota(order.begin(), order.end(), 0);
        std::iota(ident.begin(), ident.end(), 0);
        for (int e = 0; e < 5; ++e) off[(size_t) e] = 3 * e;
        for (auto& t : src) t = (int32_t) (rng() % kTokens);
        int32_t *const I = dev(ident.size(), ident.data()), *const S = dev(src.size(), src.data());
        const size_t total = k::native_expert_scratch_bytes(kRows, FF);
        float *const GU = (float*) dev<uint8_t>(total), *const Y = dev<float>((size_t) kRows * H);
        uint8_t* const xq = dev<uint8_t>((size_t) kTokens * H / 32 * 36);
        k::quantize_q8_1_rows(X, kTokens, H, xq, s);
        g8::Group g;
        for (int e = 0; e < 5; ++e) g.add((size_t) e, W + L.bytes * (size_t) e);
        const auto upload = [&](const void* h, size_t n) { return k::native_expert_i8_put_record(rec, h, n, s); };
        std::vector<float> rows[2];
        bool ok = true;
        for (const bool out16 : {false, true}) {
            ok &= g8::run(L, g, order.data(), off.data(), cnt.data(), upload, rec, I, S, xq, GU, 2 * FF, Y, H, s, nullptr, nullptr, true, total, true, out16);
            ck(cudaStreamSynchronize(s), "few rows");
            rows[out16].resize((size_t) kRows * H);
            ck(cudaMemcpy(rows[out16].data(), Y, rows[out16].size() * 4, cudaMemcpyDeviceToHost), "few rows back");
        }
        bool some = false;
        for (size_t r = 0; r < (size_t) kRows; ++r)
            for (size_t i = 0; i < (size_t) H; ++i) {
                const float f = rows[0][r * H + i];
                some |= f != 0.0f;
                ok &= ((const uint16_t*) &rows[1][r * H])[i] == __half_as_ushort(__float2half(std::clamp(f, -65504.0f, 65504.0f)));
            }
        ok &= some;
        std::printf("the few-rows route in FP16: %s\n", ok ? "ok" : "FAIL");
        bad += !ok;
        cudaFree(I); cudaFree(S); cudaFree(GU); cudaFree(Y); cudaFree(xq);
    }
    std::printf(bad ? "i8_group_two_pass_parity: %d FAILED\n" : "i8_group_two_pass_parity: ok\n", bad);
    return bad ? 1 : 0;
}
