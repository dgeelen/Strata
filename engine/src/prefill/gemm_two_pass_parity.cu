// src/prefill/gemm_two_pass_parity.cu - which kernel Gemm::native_i8 runs with STRATA_TWO_PASS (GPU, synthetic, no model).
//
//     build/gemm_two_pass_parity          STRATA_TWO_PASS=1
//     build/gemm_two_pass_parity --off    without it
//     build/gemm_two_pass_parity --gemm   with it, but without STRATA_DENSE_DP4A, where Gemm::native runs no int8 kernel: nor may native_f16_out
//
// Every call must give the bits of the kernel it should have run on: native_dense_two_pass where the switch is on, the rule (two_pass_rule.hpp) says it is
// faster, and the operands and the scratch allow it, else native_dense_i8.  Gemm::hc_up_mix runs hc_up_mix_two_pass under the same conditions, and otherwise
// says no and leaves its outputs alone; so does Gemm::native_f16_out.  The switch is read once, hence a process each.  Exit 77 without a CUDA device.
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/two_pass.hpp"
#include "strata/prefill/gemm.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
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
struct Case {
    int64_t T, N, K, ldx, x_off;
    bool bf16, two;   // two: runs in two passes with the switch on
    const char* what;
};

// Gemm::hc_up_mix at Qwen4-35B-A3B's shapes; `runs`: with the switch on
int check_up_mix(strata::prefill::Gemm& gemm, int64_t T, int64_t branches, int64_t K, bool runs, const char* what, std::mt19937& rng, cudaStream_t s, bool r16 = false) {
    const int64_t E = 2048;
    std::normal_distribution<float> nd;
    std::vector<uint8_t> w((size_t) (4 * E * K / 32 * 34));
    for (auto& b : w) b = (uint8_t) rng();
    for (size_t o = 0; o < w.size(); o += 34) { const uint16_t d = __half_as_ushort(__float2half(1e-3f * (float) (1 + rng() % 7))); std::memcpy(&w[o], &d, 2); }
    std::vector<uint16_t> x((size_t) (T * K));
    for (auto& v : x) { const float f = nd(rng); uint32_t u; std::memcpy(&u, &f, 4); v = (uint16_t) (u >> 16); }
    std::vector<float> r((size_t) (T * 4 * E));
    for (auto& v : r) v = nd(rng);
    const size_t out = (size_t) (T * E), need = k::native_dense_two_pass_scratch_bytes(T, 4 * E, 256);
    void *W = nullptr, *scr = nullptr;
    uint16_t *X = nullptr, *H[2] = {}, *B[2] = {};
    float *R = nullptr, *Y[2] = {};
    ck(cudaMalloc(&W, w.size()), "W"); ck(cudaMalloc((void**) &X, x.size() * 2), "X"); ck(cudaMalloc((void**) &R, r.size() * 4), "R"); ck(cudaMalloc(&scr, need), "scratch");
    ck(cudaMemcpy(W, w.data(), w.size(), cudaMemcpyHostToDevice), "W copy"); ck(cudaMemcpy(X, x.data(), x.size() * 2, cudaMemcpyHostToDevice), "X copy");
    ck(cudaMemcpy(R, r.data(), r.size() * 4, cudaMemcpyHostToDevice), "R copy");
    for (int i = 0; i < 2; ++i) {
        ck(cudaMalloc((void**) &Y[i], out * 4), "Y"); ck(cudaMalloc((void**) &B[i], out * 2), "B"); ck(cudaMalloc((void**) &H[i], out * 2), "H");
        ck(cudaMemset(Y[i], 0xff, out * 4), "ones"); ck(cudaMemset(B[i], 0xff, out * 2), "ones"); ck(cudaMemset(H[i], 0xff, out * 2), "ones");
    }
    ck(cudaDeviceSynchronize(), "inputs in place");
    // R stands in for the scales and the norm's weights too: any numbers do
    const bool ran = gemm.hc_up_mix(8, W, X, R, R, R, Y[0], B[0], H[0], T, E, branches, K, r16);
    if (runs && !k::hc_up_mix_two_pass(8, W, X, R, R, R, Y[1], B[1], H[1], T, E, scr, need, s, r16)) { std::printf("%s: no reference  FAIL\n", what); return 1; }
    ck(cudaStreamSynchronize(s), "run");
    const auto same = [&](const void* a, const void* b, size_t bytes) {
        std::vector<uint8_t> p(bytes), q(bytes);
        ck(cudaMemcpy(p.data(), a, bytes, cudaMemcpyDeviceToHost), "back"); ck(cudaMemcpy(q.data(), b, bytes, cudaMemcpyDeviceToHost), "back");
        return p == q;
    };
    const bool ok = ran == runs && same(Y[0], Y[1], out * 4) && same(B[0], B[1], out * 2) && same(H[0], H[1], out * 2);   // not run: both still all ones
    std::printf("up and mix, %s: %s, want %s  %s\n", what, ran ? "run" : "not run", runs ? "run" : "not run", ok ? "ok" : "FAIL");
    cudaFree(W); cudaFree(X); cudaFree(R); cudaFree(scr);
    for (int i = 0; i < 2; ++i) { cudaFree(Y[i]); cudaFree(B[i]); cudaFree(H[i]); }
    return !ok;
}

// Gemm::native_f16_out at the recurrence's qkv shape; `runs`: with the switch on.  Not run: Y stays as it was
int check_f16_out(strata::prefill::Gemm& gemm, int64_t T, int64_t N, bool runs, const char* what, std::mt19937& rng, cudaStream_t s) {
    const int64_t K = 2048;
    std::normal_distribution<float> nd;
    std::vector<uint8_t> w((size_t) (N * K / 32 * 34));
    for (auto& b : w) b = (uint8_t) rng();
    for (size_t o = 0; o < w.size(); o += 34) { const uint16_t d = __half_as_ushort(__float2half(1e-3f * (float) (1 + rng() % 7))); std::memcpy(&w[o], &d, 2); }
    std::vector<uint16_t> x((size_t) (T * K));
    for (auto& v : x) v = __half_as_ushort(__float2half(nd(rng)));
    const size_t out = (size_t) (T * N), need = k::native_dense_two_pass_scratch_bytes(T, N, K);
    void *W = nullptr, *scr = nullptr;
    uint16_t *X = nullptr, *Y[2] = {};
    ck(cudaMalloc(&W, w.size()), "W"); ck(cudaMalloc((void**) &X, x.size() * 2), "X"); ck(cudaMalloc(&scr, need), "scratch");
    for (auto& y : Y) { ck(cudaMalloc((void**) &y, out * 2), "Y"); ck(cudaMemset(y, 0xff, out * 2), "ones"); }
    ck(cudaMemcpy(W, w.data(), w.size(), cudaMemcpyHostToDevice), "W copy"); ck(cudaMemcpy(X, x.data(), x.size() * 2, cudaMemcpyHostToDevice), "X copy");
    ck(cudaDeviceSynchronize(), "inputs in place");
    const bool ran = gemm.native_f16_out(X, 8, W, Y[0], T, N, K);
    if (runs && !k::native_dense_two_pass(8, W, N, K, X, K, (float*) Y[1], T, scr, need, s, false, true)) { std::printf("%s: no reference  FAIL\n", what); return 1; }
    ck(cudaStreamSynchronize(s), "run");
    std::vector<uint16_t> a(out), b(out);
    ck(cudaMemcpy(a.data(), Y[0], out * 2, cudaMemcpyDeviceToHost), "back"); ck(cudaMemcpy(b.data(), Y[1], out * 2, cudaMemcpyDeviceToHost), "back");
    const bool ok = ran == runs && a == b && (!runs || a[0] != 0xffff);
    std::printf("FP16 outputs, %s: %s, want %s  %s\n", what, ran ? "run" : "not run", runs ? "run" : "not run", ok ? "ok" : "FAIL");
    cudaFree(W); cudaFree(X); cudaFree(scr); cudaFree(Y[0]); cudaFree(Y[1]);
    return !ok;
}

}  // namespace

int main(int argc, char** argv) {
    const bool off = argc > 1 && std::strcmp(argv[1], "--off") == 0, no_dp4a = argc > 1 && std::strcmp(argv[1], "--gemm") == 0;
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) { std::puts("SKIP: no CUDA device"); return 77; }
#if defined(_WIN32)
    _putenv_s("STRATA_TWO_PASS", off ? "" : "1");
    _putenv_s("STRATA_DENSE_DP4A", no_dp4a ? "" : "1");
#else
    if (off) unsetenv("STRATA_TWO_PASS"); else setenv("STRATA_TWO_PASS", "1", 1);
    if (no_dp4a) unsetenv("STRATA_DENSE_DP4A"); else setenv("STRATA_DENSE_DP4A", "1", 1);
#endif
    cudaStream_t s = nullptr;
    ck(cudaStreamCreate(&s), "stream");
    const int64_t scratch_elems = 4ll << 20;   // 8 MiB
    strata::prefill::Gemm gemm;
    std::string err;
    if (!gemm.init(s, scratch_elems, err)) { std::printf("FAIL: %s\n", err.c_str()); return 1; }
    const Case cases[] = {
        {300, 1024, 2048, 2048, 0, false, true, "a prompt chunk"},
        {300, 256, 8192, 8192, 0, true, true, "BF16, hyper-connection down"},
        {300, 1024, 2048, 2056, 0, false, true, "a strided X"},
        {100, 1024, 2048, 2048, 0, false, false, "too few tokens for the rule"},
        {300, 1024 + 64, 2048, 2048, 0, false, false, "outputs that are no multiple of 128"},
        {300, 1024, 2048, 2048, 4, false, false, "X at 8 bytes"},
        {3400, 1024, 2048, 2048, 0, false, false, "a scratch that holds one pass, not two"},
    };
    std::mt19937 rng(28);
    std::normal_distribution<float> nd;
    int bad = 0;
    for (const Case& c : cases) {
        std::vector<uint8_t> w((size_t) (c.N * c.K / 32 * 34));   // Q8_0
        for (auto& b : w) b = (uint8_t) rng();
        for (size_t o = 0; o < w.size(); o += 34) { const uint16_t d = __half_as_ushort(__float2half(1e-3f * (float) (1 + rng() % 7))); std::memcpy(&w[o], &d, 2); }
        std::vector<uint16_t> x((size_t) (c.T * c.ldx + c.x_off));
        for (auto& v : x) {
            const float f = nd(rng);
            uint32_t u;
            std::memcpy(&u, &f, 4);
            v = c.bf16 ? (uint16_t) (u >> 16) : __half_as_ushort(__float2half(f));
        }
        const size_t out = (size_t) (c.T * c.N), two_bytes = k::native_dense_two_pass_scratch_bytes(c.T, c.N, c.K), one_bytes = k::native_dense_i8_scratch_bytes(c.T, c.K);
        void *W = nullptr, *scr = nullptr;
        uint16_t* X = nullptr;
        float* Y = nullptr;
        ck(cudaMalloc(&W, w.size()), "W");
        ck(cudaMalloc((void**) &X, x.size() * 2), "X");
        ck(cudaMalloc((void**) &Y, out * 4), "Y");
        ck(cudaMalloc(&scr, std::max(two_bytes, one_bytes)), "scratch");
        ck(cudaMemcpy(W, w.data(), w.size(), cudaMemcpyHostToDevice), "W copy");
        ck(cudaMemcpy(X, x.data(), x.size() * 2, cudaMemcpyHostToDevice), "X copy");
        ck(cudaDeviceSynchronize(), "inputs in place");
        const auto result = [&](bool ran) {
            ck(cudaStreamSynchronize(s), "run");
            std::vector<float> y(out);
            ck(cudaMemcpy(y.data(), Y, out * 4, cudaMemcpyDeviceToHost), "Y back");
            if (!ran) y.clear();
            return y;
        };
        const uint16_t* const xp = X + c.x_off;
        const auto got = result(gemm.native_i8(xp, c.bf16, 8, W, Y, c.T, c.N, c.K, c.ldx));
        const auto one = result(k::native_dense_i8(8, W, c.N, c.K, xp, c.ldx, Y, c.T, scr, s, c.bf16));
        const auto two = result(k::native_dense_two_pass(8, W, c.N, c.K, xp, c.ldx, Y, c.T, scr, two_bytes, s, c.bf16));
        const auto same = [&](const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && !a.empty() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0; };
        const bool want_two = c.two && !off;
        const bool ok = same(got, want_two ? two : one) && !same(one, two);
        std::printf("%s: %s, want %s  %s\n", c.what, same(got, two) ? "two passes" : same(got, one) ? "one pass" : "neither kernel's bits", want_two ? "two passes" : "one pass", ok ? "ok" : "FAIL");
        bad += !ok;
        cudaFree(W); cudaFree(X); cudaFree(Y); cudaFree(scr);
    }
    bad += check_up_mix(gemm, 768, 4, 256, !off, "the fewest tokens the rule takes", rng, s);
    bad += check_up_mix(gemm, 768, 4, 256, !off, "the state in FP16", rng, s, true);
    bad += check_up_mix(gemm, 767, 4, 256, false, "too few tokens for the rule", rng, s);
    bad += check_up_mix(gemm, 768, 3, 256, false, "three branches", rng, s);
    bad += check_up_mix(gemm, 768, 4, 512, false, "512 inputs", rng, s);
    bad += check_f16_out(gemm, 256, 1024, !off && !no_dp4a, "the fewest tokens the rule takes", rng, s);
    bad += check_f16_out(gemm, 255, 1024, false, "too few tokens for the rule", rng, s);
    bad += check_f16_out(gemm, 3400, 1024, false, "a scratch that is too small", rng, s);
    strata::prefill::Gemm small;
    if (!small.init(s, 1ll << 20, err)) { std::printf("FAIL: %s\n", err.c_str()); return 1; }
    bad += check_up_mix(small, 768, 4, 256, false, "a scratch that is too small", rng, s);
    std::printf(bad ? "gemm_two_pass_parity: %d FAILED\n" : "gemm_two_pass_parity: ok\n", bad);
    return bad ? 1 : 0;
}
