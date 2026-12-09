// src/prefill/gemm_dense_i8_parity.cu - Gemm::native with STRATA_DENSE_DP4A=1 (a quantized dense projection on the int8 dot-product down kernel,
// strata::kernels::native_dense_i8) against a double product of the weight dequantized to FP16 (GPU, synthetic, no model).
//
// The route shows in the error: the int8 kernel quantizes the activations per 32 values (relative RMS ~5e-3), the GEMM paths multiply the FP16
// operands exactly and sum in FP32 (~1e-6).  So a call the switch covers must land between 1e-3 and 1e-2, and a call it leaves to the old path
// (beta = 1, an output row stride wider than N, N not a multiple of 64) below 1e-4 - with the right answer, accumulation included.  One call has
// more tokens than the scratch holds at once (the tokens go through in slices); one has a single token.  The switch is set before the first call
// (it is read once).  Exit 77 without a CUDA device.
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/prefill/gemm.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

bool ok(cudaError_t e, const char* what) {
    if (e != cudaSuccess) std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(e));
    return e == cudaSuccess;
}
uint16_t sane_half(std::mt19937& rng) {
    const uint32_t r = rng();
    return (uint16_t) (((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));
}
struct Case {
    int type, block_bytes, scale_at[2];
    int64_t T, N, K, ldy;
    float beta;
    bool int8;   // the switch covers it
    const char* what;
};

}  // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) { std::printf("no CUDA device (skipped)\n"); return 77; }
    // STRATA_PREFILL_DENSE_DP4A's path (on by default on GTX 16xx cards) would take some of the calls left to the old path, which here must be the GEMM
#if defined(_WIN32)
    _putenv_s("STRATA_DENSE_DP4A", "1");
    _putenv_s("STRATA_PREFILL_DENSE_DP4A", "0");
#else
    setenv("STRATA_DENSE_DP4A", "1", 1);
    setenv("STRATA_PREFILL_DENSE_DP4A", "0", 1);
#endif
    cudaStream_t st = nullptr;
    if (!ok(cudaStreamCreate(&st), "stream")) return 1;
    const int64_t scratch_elems = 2048LL * 2048;   // 8 MiB: 4,096 tokens of K 2,048 need ~9.4 MiB of int8 rows, so they go in slices
    strata::prefill::Gemm gemm;
    std::string err;
    if (!gemm.init(st, scratch_elems, err)) { std::printf("FAIL: %s\n", err.c_str()); return 1; }

    const Case cases[] = {
        {23, 136, {0, -1}, 300, 2048, 2048, 0, 0.0f, true, "IQ4_XS projection"},
        {13, 176, {0, 2}, 300, 4096, 2048, 0, 0.0f, true, "Q5_K projection (GDN qkv's type)"},
        {23, 136, {0, -1}, 4096, 2048, 2048, 0, 0.0f, true, "more tokens than the scratch holds (sliced)"},
        {13, 176, {0, 2}, 1, 2048, 4096, 0, 0.0f, true, "one token"},
        {23, 136, {0, -1}, 200, 2048, 2048, 2048, 0.0f, true, "ldy == N given explicitly"},
        {23, 136, {0, -1}, 200, 2048, 2048, 0, 1.0f, false, "beta = 1: the old path"},
        {13, 176, {0, 2}, 200, 2048, 2048, 2048 + 64, 0.0f, false, "ldy wider than N: the old path"},
        {23, 136, {0, -1}, 200, 2048 + 32, 2048, 0, 0.0f, false, "N % 64 != 0: the old path"},
    };
    std::mt19937 rng(20261209u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    int bad = 0;
    for (const Case& c : cases) {
        const int64_t ldy = c.ldy > 0 ? c.ldy : c.N;
        const size_t blocks = (size_t) (c.N * c.K / 256), wbytes = blocks * (size_t) c.block_bytes;
        std::vector<uint8_t> wh(wbytes);
        for (auto& b : wh) b = (uint8_t) (rng() & 0xff);
        for (size_t k = 0; k < blocks; ++k)
            for (int at : c.scale_at)
                if (at >= 0) { const uint16_t v = sane_half(rng); std::memcpy(&wh[k * (size_t) c.block_bytes + (size_t) at], &v, 2); }
        std::vector<__half> xh((size_t) (c.T * c.K));
        for (auto& v : xh) v = __float2half(2.0f * nd(rng));
        std::vector<float> y0((size_t) (c.T * ldy));   // what Y holds before the call (beta = 1 adds to it)
        for (auto& v : y0) v = c.beta != 0.0f ? nd(rng) : 0.0f;
        void* W = nullptr;
        uint16_t *X = nullptr, *Wf = nullptr;
        float* Y = nullptr;
        if (!ok(cudaMalloc(&W, wbytes), "W") || !ok(cudaMalloc((void**) &X, xh.size() * 2), "X") ||
            !ok(cudaMalloc((void**) &Wf, (size_t) (c.N * c.K) * 2), "Wf") || !ok(cudaMalloc((void**) &Y, y0.size() * 4), "Y"))
            return 1;
        cudaMemcpy(W, wh.data(), wbytes, cudaMemcpyHostToDevice);
        cudaMemcpy(X, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(Y, y0.data(), y0.size() * 4, cudaMemcpyHostToDevice);
        strata::kernels::dequant_f16(c.type, W, 0, c.N, c.K, Wf, st);
        gemm.native(X, c.type, W, Y, c.T, c.N, c.K, c.ldy, c.beta);
        if (!ok(cudaStreamSynchronize(st), "run")) return 1;
        std::vector<float> y(y0.size());
        std::vector<__half> wf((size_t) (c.N * c.K));
        cudaMemcpy(y.data(), Y, y.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(wf.data(), Wf, wf.size() * 2, cudaMemcpyDeviceToHost);
        std::vector<double> wd(wf.size()), xd(xh.size());
        for (size_t i = 0; i < wf.size(); ++i) wd[i] = __half2float(wf[i]);
        for (size_t i = 0; i < xh.size(); ++i) xd[i] = __half2float(xh[i]);
        double se = 0, sr = 0;
        bool finite = true;
        // every row is checked except in the sliced case, where every 7th row (both slices) keeps the double product affordable
        const int64_t step = c.T > 1000 ? 7 : 1;
        for (int64_t t = 0; t < c.T; t += step)
            for (int64_t n = 0; n < c.N; ++n) {
                double r = 0;
                for (int64_t k = 0; k < c.K; ++k) r += wd[(size_t) (n * c.K + k)] * xd[(size_t) (t * c.K + k)];
                r += (double) c.beta * y0[(size_t) (t * ldy + n)];
                const double v = y[(size_t) (t * ldy + n)];
                finite &= std::isfinite(v);
                se += (v - r) * (v - r);
                sr += r * r;
            }
        bool pad_ok = true;   // the columns past N of a wide row stride keep what they held
        for (int64_t t = 0; t < c.T && ldy > c.N; ++t)
            for (int64_t n = c.N; n < ldy; ++n) pad_ok &= y[(size_t) (t * ldy + n)] == y0[(size_t) (t * ldy + n)];
        const double rel = std::sqrt(se / sr);
        const bool pass = finite && pad_ok && (c.int8 ? (rel > 1e-3 && rel < 1e-2) : rel < 1e-4);
        std::printf("  %-46s T %5lld N %5lld K %5lld: relative RMS %.2e, %s  %s\n", c.what, (long long) c.T, (long long) c.N, (long long) c.K, rel,
                    rel > 1e-3 ? "int8 route" : "GEMM route", pass ? "ok" : "FAIL");
        bad += !pass;
        cudaFree(W); cudaFree(X); cudaFree(Wf); cudaFree(Y);
    }
    std::printf("gemm_dense_i8_parity: %s\n", bad ? "FAILED" : "OK");
    return bad ? 1 : 0;
}
