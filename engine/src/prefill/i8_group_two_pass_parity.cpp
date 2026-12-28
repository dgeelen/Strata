// src/prefill/i8_group_two_pass_parity.cpp - which kernels i8grp::run (i8_group.hpp) launches a group of experts on, told by the bits of the output.  GPU,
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
    constexpr int H = 512, FF = 512, E = 5, kTokens = 100;
    const k::NativeExpertLayout L = k::native_expert_layout(23, 23, H, FF);
    std::mt19937 rng(5);
    std::vector<uint8_t> w(L.bytes * E);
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

    struct Case { int per_expert, first; bool on, scratch_ok, two; const char* what; size_t shift = 0; };
    const Case cases[] = {
        {200, 0, true, true, true, "many tokens an expert"},
        {200, 2, true, true, true, "the rest of a group that was flushed halfway"},
        {200, 0, false, true, false, "the switch off"},
        {60, 0, true, true, false, "too few tokens an expert"},
        {200, 0, true, false, false, "a scratch that holds one pass, not two"},
        {200, 0, true, true, false, "blobs at 8 bytes", 8},
    };
    int bad = 0;
    for (const Case& c : cases) {
        std::vector<int32_t> order(E), off(E), cnt(E, c.per_expert);
        std::iota(order.begin(), order.end(), 0);
        for (int e = 0; e < E; ++e) off[(size_t) e] = e * c.per_expert;
        const int rows = E * c.per_expert, r0 = c.first * c.per_expert, nr = rows - r0, ne = E - c.first;
        std::vector<int32_t> ident((size_t) rows), src((size_t) rows);
        std::iota(ident.begin(), ident.end(), 0);
        for (auto& t : src) t = (int32_t) (rng() % kTokens);
        int32_t *const I = dev(ident.size(), ident.data()), *const S = dev(src.size(), src.data());
        const size_t two_bytes = k::native_expert_two_pass_scratch_bytes(L, ne, nr), total = c.scratch_ok ? std::max(two_bytes, (size_t) rows * 2 * FF * 4) : two_bytes - 16;
        const size_t out = (size_t) rows * H;
        float *const GU = (float*) dev<uint8_t>(std::max(total, (size_t) rows * 2 * FF * 4)), *const Y = dev<float>(out);
        g8::Group g;
        for (int e = 0; e < E; ++e) g.add((size_t) e, (c.shift ? W8 + c.shift : W) + L.bytes * (size_t) e);
        g.first = c.first;
        const auto upload = [&](const void* h, size_t n) { return k::native_expert_i8_put_record(rec, h, n, s); };
        const auto result = [&](auto&& call) {
            ck(cudaMemset(Y, 0xff, out * 4), "Y");
            ck(cudaDeviceSynchronize(), "in place");
            const bool ok = call();
            ck(cudaStreamSynchronize(s), "run");
            std::vector<uint32_t> y(out);
            ck(cudaMemcpy(y.data(), Y, out * 4, cudaMemcpyDeviceToHost), "Y back");
            if (!ok) y.clear();
            return y;
        };
        const auto got = result([&] { return g8::run(L, g, order.data(), off.data(), cnt.data(), upload, rec, I, S, XQ, GU, 2 * FF, Y, H, s, nullptr, nullptr, false, total, c.on); });
        // the record is still there: the same launch on either kernel
        const auto* const ptr = (const unsigned long long*) rec;
        const auto *const start = (const int32_t*) (rec + g8::kRecStart), *const n = (const int32_t*) (rec + g8::kRecN);
        const auto one = result([&] { k::native_expert_i8(L, ptr, start, n, I, S + r0, ne, nr, XQ, GU, Y + (size_t) r0 * H, s); return true; });
        uint8_t* const own = dev<uint8_t>(two_bytes);
        const auto two = result([&] { return !c.shift && k::native_expert_two_pass(L, ptr, start, n, I, S + r0, ne, nr, XQ, own, two_bytes, Y + (size_t) r0 * H, s); });
        const bool ok = !got.empty() && one != two && got == (c.two ? two : one);
        std::printf("%s: %s, want %s  %s\n", c.what, got == two ? "two passes" : got == one ? "one pass" : "neither kernel's bits", c.two ? "two passes" : "one pass", ok ? "ok" : "FAIL");
        bad += !ok;
        cudaFree(I); cudaFree(S); cudaFree(GU); cudaFree(Y); cudaFree(own);
    }
    std::printf(bad ? "i8_group_two_pass_parity: %d FAILED\n" : "i8_group_two_pass_parity: ok\n", bad);
    return bad ? 1 : 0;
}
