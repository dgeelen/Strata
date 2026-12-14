// src/kernels/native_dense_bench.cpp - the prompt path's dense int8 GEMMs (native_dense_i8, the call Gemm::native makes under
// STRATA_DENSE_DP4A=1) at Qwen4-35B-A3B's projection shapes and the weight types of its IQ4_XS GGUF, on synthetic weights: the time
// a call takes, its rate in multiply-adds a second, and a hash of its output (FNV-1a over Y's bytes; the weights and activations are the
// same from run to run, so two builds whose kernels are meant to give the same bits must print the same hashes).  A benchmark, no test
// (native_dense_i8_parity checks the values).
//
//     build/native_dense_bench [--tokens 2048] [--iters 20] [--warm-ms 1500] [--only NAME]
//
// The card's clock climbs for about a second under load (GTX 1660 Ti: 1,500 -> ~1,950 MHz), so every shape is run for --warm-ms
// before it is timed.  Under Nsight Compute (scripts/strata/bench/kernel_ab.py) use --iters 1 --warm-ms 0: the profiler holds
// the clock itself.
#include "strata/kernels/iq_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace k = strata::kernels;

namespace {
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

struct Fmt {
    int type, block_bytes, block_vals;
    int scale_at[2];   // byte offsets of the block's fp16 scales (-1: none)
};
constexpr Fmt kIQ4XS{23, 136, 256, {0, -1}}, kQ5K{13, 176, 256, {0, 2}}, kQ80{8, 34, 32, {0, -1}};

struct Shape {
    const char* name;
    Fmt f;
    int64_t K, N;
    int per_token;   // calls of this shape a token passes through (40 layers: 30 Gated DeltaNet, 10 attention)
};
const Shape kShapes[] = {
    {"gdn_qkv", kQ5K, 2048, 8192, 30},     {"gdn_gate", kQ5K, 2048, 4096, 30},  {"ssm_out", kIQ4XS, 4096, 2048, 30},
    {"attn_q", kIQ4XS, 2048, 8192, 10},    {"attn_k", kIQ4XS, 2048, 512, 10},   {"attn_v", kQ5K, 2048, 512, 10},
    {"attn_out", kIQ4XS, 4096, 2048, 10},  {"shexp_gu", kIQ4XS, 2048, 512, 80}, {"shexp_down", kIQ4XS, 512, 2048, 40},
    {"hc_down", kQ80, 8192, 256, 80},      {"hc_up", kQ80, 256, 8192, 80},
};

uint16_t sane_half(std::mt19937& rng) {   // 2^-10 .. 2^-6, either sign
    const uint32_t r = rng();
    return (uint16_t) (((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));
}

double run_ms(const Shape& sh, const void* W, const uint16_t* X, float* Y, int64_t T, void* scr, cudaStream_t s, int iters) {
    cudaEvent_t a, b;
    ck(cudaEventCreate(&a), "event");
    ck(cudaEventCreate(&b), "event");
    ck(cudaEventRecord(a, s), "record");
    for (int i = 0; i < iters; ++i)
        if (!k::native_dense_i8(sh.f.type, W, sh.N, sh.K, X, sh.K, Y, T, scr, s)) {
            std::fprintf(stderr, "%s: native_dense_i8 refused the shape\n", sh.name);
            std::exit(1);
        }
    ck(cudaEventRecord(b, s), "record");
    ck(cudaEventSynchronize(b), "sync");
    float ms = 0;
    ck(cudaEventElapsedTime(&ms, a, b), "elapsed");
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return ms / iters;
}
}  // namespace

int main(int argc, char** argv) {
    int64_t T = 2048;
    int iters = 20, warm_ms = 1500;
    std::string only;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&]() -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(1); }
            return argv[++i];
        };
        if (a == "--tokens") T = std::atoll(val());
        else if (a == "--iters") iters = std::atoi(val());
        else if (a == "--warm-ms") warm_ms = std::atoi(val());
        else if (a == "--only") only = val();
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 1; }
    }
    if (T <= 0 || iters <= 0 || warm_ms < 0) { std::fprintf(stderr, "--tokens and --iters must be positive, --warm-ms not negative\n"); return 1; }
    bool found = only.empty();
    for (const Shape& sh : kShapes) found = found || only == sh.name;
    if (!found) { std::fprintf(stderr, "--only %s: no such shape\n", only.c_str()); return 1; }

    cudaStream_t s;
    ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
    std::mt19937 rng(20261214);
    std::printf("%-11s %-6s %5s %5s %9s %8s %14s  %s\n", "shape", "type", "K", "N", "ms/call", "TMAC/s", "ms per 1k tok", "output hash");
    double total = 0;
    for (const Shape& sh : kShapes) {
        if (!only.empty() && only != sh.name) continue;
        const Fmt& f = sh.f;
        const size_t blocks = (size_t) (sh.N * sh.K / f.block_vals);
        std::vector<uint8_t> w(blocks * (size_t) f.block_bytes);
        for (auto& b : w) b = (uint8_t) (rng() & 0xff);
        for (size_t b = 0; b < blocks; ++b)
            for (int at : f.scale_at)
                if (at >= 0) { const uint16_t v = sane_half(rng); std::memcpy(&w[b * (size_t) f.block_bytes + (size_t) at], &v, 2); }
        std::vector<__half> x((size_t) (T * sh.K));
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (auto& v : x) v = __float2half(nd(rng));
        void *W = nullptr, *scr = nullptr;
        uint16_t* X = nullptr;
        float* Y = nullptr;
        ck(cudaMalloc(&W, w.size()), "W");
        ck(cudaMalloc((void**) &X, x.size() * 2), "X");
        ck(cudaMalloc((void**) &Y, (size_t) (T * sh.N) * 4), "Y");
        ck(cudaMalloc(&scr, k::native_dense_i8_scratch_bytes(T, sh.K)), "scratch");
        ck(cudaMemcpy(W, w.data(), w.size(), cudaMemcpyHostToDevice), "W copy");
        ck(cudaMemcpy(X, x.data(), x.size() * 2, cudaMemcpyHostToDevice), "X copy");
        const auto t0 = std::chrono::steady_clock::now();
        do run_ms(sh, W, X, Y, T, scr, s, 1);
        while (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() < warm_ms);
        const double ms = run_ms(sh, W, X, Y, T, scr, s, iters);
        const double tmacs = (double) T * (double) sh.N * (double) sh.K / (ms * 1e-3) / 1e12;
        const double per_1k = ms * sh.per_token * 1000.0 / (double) T;
        total += per_1k;
        std::vector<uint8_t> y((size_t) (T * sh.N) * 4);
        ck(cudaMemcpy(y.data(), Y, y.size(), cudaMemcpyDeviceToHost), "Y back");
        uint64_t h = 1469598103934665603ull;
        for (uint8_t c : y) h = (h ^ c) * 1099511628211ull;
        std::printf("%-11s %-6s %5lld %5lld %9.3f %8.2f %14.1f  %016llx\n", sh.name, f.type == 13 ? "Q5_K" : f.type == 8 ? "Q8_0" : "IQ4_XS",
                    (long long) sh.K, (long long) sh.N, ms, tmacs, per_1k, (unsigned long long) h);
        cudaFree(W); cudaFree(X); cudaFree(Y); cudaFree(scr);
    }
    if (only.empty()) std::printf("all shapes, the calls of 1,000 prompt tokens: %.1f ms\n", total);
    return 0;
}
