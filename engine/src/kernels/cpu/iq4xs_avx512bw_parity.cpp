// src/kernels/cpu/iq4xs_avx512bw_parity.cpp - the IQ4_XS rows for AVX-512 without VNNI (iq4xs_avx512bw.hpp) against ggml-cpu's
// one-token dot, bit for bit: the rows themselves, and what native_gu_rows / native_down_rows give the engine's CPU pool.
// Random blocks (every code, scale and sign occurs), 1 to 33 tokens, row ranges that start and end anywhere.  No GPU, no model.
//
//     iq4xs_avx512bw_parity            rc 77 (skipped) on a CPU without AVX-512 F/BW/VL/DQ, or with VNNI (the engine then has other rows)
//     iq4xs_avx512bw_parity --off      with STRATA_NO_IQ4XS512 set: the rows report themselves off
//     iq4xs_avx512bw_parity --bench    GB/s of one thread, the engine's rows, experts in RAM and in cache
#include "strata/core/geometry.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/iq4xs_avx512bw.hpp"
#include "strata/kernels/cpu/native_expert.hpp"

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace cpu = strata::kernels::cpu;

namespace {

constexpr int kType = 23;   // GGML_TYPE_IQ4_XS
int g_bad = 0, g_checks = 0;

struct Case {
    cpu::NativeFmt f;
    std::vector<uint8_t> mem;
    uint8_t* blob = nullptr;
    std::vector<std::vector<uint8_t>> x, h;   // the tokens' activations for gate / up and for down
};

void fill(uint8_t* p, size_t bytes, std::mt19937& rng) {
    for (size_t i = 0; i < bytes; ++i) p[i] = (uint8_t) rng();
    std::uniform_real_distribution<float> d(0.5e-3f, 1.5e-3f);
    for (size_t o = 0; o + 136 <= bytes; o += 136) {   // a block starts with its fp16 scale: random bits could be a NaN
        const ggml_fp16_t s = ggml_fp32_to_fp16(d(rng));
        std::memcpy(p + o, &s, 2);
    }
}

Case make(int64_t H, int64_t FF, int tokens, unsigned seed) {
    Case c;
    std::string err;
    if (!cpu::native_fmt(kType, kType, H, FF, c.f, err)) { std::fprintf(stderr, "native_fmt: %s\n", err.c_str()); std::exit(1); }
    std::mt19937 rng(seed);
    c.mem.resize(c.f.bytes + 64);
    c.blob = (uint8_t*) (((uintptr_t) c.mem.data() + 63) & ~(uintptr_t) 63);
    fill(c.blob, c.f.bytes, rng);
    std::normal_distribution<float> nd(0.f, 1.f);
    const ggml_from_float_t q = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    for (int t = 0; t < tokens; ++t) {
        std::vector<float> x((size_t) H), h((size_t) FF);
        for (auto& v : x) v = nd(rng);
        for (auto& v : h) v = nd(rng);
        if (t == 1) std::fill(h.begin(), h.end(), 0.f);         // an all-zero block has scale 0
        if (t == 2) for (auto& v : x) v = v < 0.f ? -1.f : 1.f;  // every value at the largest magnitude: the int16 sums at their limit
        c.x.emplace_back(ggml_row_size(GGML_TYPE_Q8_K, H));
        c.h.emplace_back(ggml_row_size(GGML_TYPE_Q8_K, FF));
        q(x.data(), c.x.back().data(), H);
        q(h.data(), c.h.back().data(), FF);
    }
    return c;
}

float dot(int64_t n, const uint8_t* w, const std::vector<uint8_t>& a) {
    float s = 0.f;
    ggml_get_type_traits_cpu(GGML_TYPE_IQ4_XS)->vec_dot((int) n, &s, 0, w, 0, a.data(), 0, 1);
    return s;
}

using Rows = void (*)(const Case&, const void* const*, int, float* const*, int, int);
void gu_kernel(const Case& c, const void* const* a, int nt, float* const* o, int r0, int r1) {
    cpu::iq4xs512bw_gu_rows(c.blob, c.f.gu_row, c.f.up_off, (int) c.f.n_embd, a, nt, o, r0, r1);
}
void down_kernel(const Case& c, const void* const* a, int nt, float* const* o, int r0, int r1) {
    cpu::iq4xs512bw_rows(c.blob + c.f.down_off, c.f.d_row, (int) c.f.n_ff, a, nt, o, r0, r1);
}
void gu_engine(const Case& c, const void* const* a, int nt, float* const* o, int r0, int r1) { cpu::native_gu_rows(c.f, c.blob, a, nt, o, r0, r1); }
void down_engine(const Case& c, const void* const* a, int nt, float* const* o, int r0, int r1) { cpu::native_down_rows(c.f, c.blob, a, nt, o, r0, r1); }

void check(const char* name, const Case& c, bool gu, Rows fn, const std::vector<std::vector<float>>& want, int nt, int r0, int r1) {
    const int R = (int) (gu ? c.f.n_ff : c.f.n_embd);
    std::vector<std::vector<float>> got((size_t) nt, std::vector<float>((size_t) R, -7.5f));
    std::vector<const void*> a;
    std::vector<float*> o;
    for (int t = 0; t < nt; ++t) { a.push_back(gu ? c.x[(size_t) t].data() : c.h[(size_t) t].data()); o.push_back(got[(size_t) t].data()); }
    fn(c, a.data(), nt, o.data(), r0, r1);
    int bad = 0;
    for (int t = 0; t < nt; ++t)
        for (int r = 0; r < R; ++r) {
            const float w = r >= r0 && r < r1 ? want[(size_t) t][(size_t) r] : -7.5f;   // rows outside the range stay as they were
            bad += std::memcmp(&w, &got[(size_t) t][(size_t) r], 4) != 0;
        }
    ++g_checks;
    if (bad) { ++g_bad; std::printf("FAIL %s %lld x %lld, %d tokens, rows [%d, %d): %d values differ\n", name, (long long) c.f.n_embd, (long long) c.f.n_ff, nt, r0, r1, bad); }
}

int parity() {
    const int tokens = 33;
    if (!cpu::iq4xs512bw_ok()) { std::printf("FAIL: this CPU can run the rows, but they are off\n"); return 1; }
    for (const auto& g : {std::pair<int64_t, int64_t>{2048, 512}, {2560, 768}}) {
        const Case c = make(g.first, g.second, tokens, (unsigned) g.first);
        std::vector<std::vector<float>> gu, dn;
        for (int t = 0; t < tokens; ++t) {
            gu.emplace_back((size_t) c.f.n_ff);
            dn.emplace_back((size_t) c.f.n_embd);
            for (int64_t r = 0; r < c.f.n_ff; ++r) {
                const float a = dot(c.f.n_embd, c.blob + (size_t) r * c.f.gu_row, c.x[(size_t) t]);
                const float b = dot(c.f.n_embd, c.blob + c.f.up_off + (size_t) r * c.f.gu_row, c.x[(size_t) t]);
                gu.back()[(size_t) r] = (a / (1.f + std::exp(-a))) * b;
            }
            for (int64_t r = 0; r < c.f.n_embd; ++r) dn.back()[(size_t) r] = dot(c.f.n_ff, c.blob + c.f.down_off + (size_t) r * c.f.d_row, c.h[(size_t) t]);
        }
        for (int nt = 0; nt <= tokens; nt += nt < 9 ? 1 : 8)
            for (const auto& r : {std::pair<int, int>{0, 1 << 30}, {0, 1}, {3, 10}, {17, 18}, {5, 5}, {1, 1 << 30}}) {
                const int g1 = (int) std::min<int64_t>(r.second, c.f.n_ff), d1 = (int) std::min<int64_t>(r.second, c.f.n_embd);
                check("gate/up rows", c, true, gu_kernel, gu, nt, r.first, g1);
                check("down rows", c, false, down_kernel, dn, nt, r.first, d1);
                check("gate/up, the engine's", c, true, gu_engine, gu, nt, r.first, g1);
                check("down, the engine's", c, false, down_engine, dn, nt, r.first, d1);
            }
    }
    std::printf("iq4xs_avx512bw_parity: %d checks, %d failed\n", g_checks, g_bad);
    return g_bad ? 1 : 0;
}

int bench() {
    const int64_t H = strata::core::kCompiledGeometry.n_embd, FF = strata::core::kCompiledGeometry.n_ff;
    const Case c = make(H, FF, 8, 5);
    for (const size_t experts : {(size_t) 256, (size_t) 1}) {   // ~430 MB, far more than the caches hold, or one expert
        std::vector<uint8_t> arena(experts * c.f.bytes + 64);
        uint8_t* base = (uint8_t*) (((uintptr_t) arena.data() + 63) & ~(uintptr_t) 63);
        for (size_t e = 0; e < experts; ++e) std::memcpy(base + e * c.f.bytes, c.blob, c.f.bytes);
        for (const int nt : {1, 2, 4, 8}) {
            std::vector<std::vector<float>> ff((size_t) nt, std::vector<float>((size_t) FF)), out((size_t) nt, std::vector<float>((size_t) H));
            std::vector<const void*> a, h;
            std::vector<float*> fp, op;
            for (int t = 0; t < nt; ++t) { a.push_back(c.x[(size_t) t].data()); h.push_back(c.h[(size_t) t].data()); fp.push_back(ff[(size_t) t].data()); op.push_back(out[(size_t) t].data()); }
            double best_gu = 1e9, best_dn = 1e9;
            for (int rep = 0; rep < 5; ++rep) {
                double gu = 0, dn = 0;
                const size_t runs = std::max<size_t>(experts, 256);
                for (size_t i = 0; i < runs; ++i) {
                    const uint8_t* b = base + (i % experts) * c.f.bytes;
                    const auto t0 = std::chrono::steady_clock::now();
                    cpu::native_gu_rows(c.f, b, a.data(), nt, fp.data(), 0, (int) FF);
                    const auto t1 = std::chrono::steady_clock::now();
                    cpu::native_down_rows(c.f, b, h.data(), nt, op.data(), 0, (int) H);
                    gu += std::chrono::duration<double>(t1 - t0).count();
                    dn += std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
                }
                best_gu = std::min(best_gu, gu / (double) runs);
                best_dn = std::min(best_dn, dn / (double) runs);
            }
            const double mb = (double) c.f.bytes / 1e9;
            std::printf("%s, %d token%s: gate/up %6.1f us, down %6.1f us, %5.1f GB/s\n", experts > 1 ? "RAM  " : "cache", nt, nt > 1 ? "s" : " ",
                        best_gu * 1e6, best_dn * 1e6, mb / (best_gu + best_dn));
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    ggml_cpu_init();
    if (argc > 1 && std::string(argv[1]) == "--bench") return bench();
    if (!cpu::cpu_avx512bw_ok() || cpu::cpu_features().avx512_vnni) {   // the CPU itself, not iq4xs512bw_ok(): that is under test
        std::printf("SKIP: needs AVX-512 F/BW/VL/DQ without VNNI\n");
        return 77;
    }
    if (argc > 1 && std::string(argv[1]) == "--off") {
        std::printf("with STRATA_NO_IQ4XS512 the rows are %s\n", cpu::iq4xs512bw_ok() ? "still on: FAIL" : "off");
        return cpu::iq4xs512bw_ok() ? 1 : 0;
    }
    return parity();
}
