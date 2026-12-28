// src/prefill/gemm_two_pass_parity.cu - which kernel Gemm::native_i8 runs with STRATA_TWO_PASS (GPU, synthetic, no model).
//
//     build/gemm_two_pass_parity          STRATA_TWO_PASS=1
//     build/gemm_two_pass_parity --off    without it
//
// Every call must give the bits of the kernel it should have run on: native_dense_two_pass where the switch is on, the rule (two_pass_rule.hpp) says it is
// faster, and the operands and the scratch allow it, else native_dense_i8.  The switch is read once, hence a process each.  Exit 77 without a CUDA device.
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

}  // namespace

int main(int argc, char** argv) {
    const bool off = argc > 1 && std::strcmp(argv[1], "--off") == 0;
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) { std::puts("SKIP: no CUDA device"); return 77; }
#if defined(_WIN32)
    _putenv_s("STRATA_TWO_PASS", off ? "" : "1");
#else
    if (off) unsetenv("STRATA_TWO_PASS"); else setenv("STRATA_TWO_PASS", "1", 1);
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
    std::printf(bad ? "gemm_two_pass_parity: %d FAILED\n" : "gemm_two_pass_parity: ok\n", bad);
    return bad ? 1 : 0;
}
