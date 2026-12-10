// src/prefill/gemm_native_i8_parity.cu - Gemm::native_i8: a quantized projection on the int8 dot-product down kernel for FP16 or BF16
// activations, against a double product of the weight dequantized to FP16 (GPU, synthetic, no model).
//
// The hyper-connection read's activations are BF16 on cards without a BF16 matrix path (sm_75), and BF16 carries FP32's range: the
// quantizer must read them as BF16, not through FP16 (which ends at 65504).  One case scales X far past that range; through FP16 it would
// turn to infinities.  The int8 quantization per 32 values puts the relative RMS error between 1e-3 and 1e-2 on every covered call.  The
// shapes are the hyper-connection projections' (down 8192 -> 256, up 256 -> 8192), the weights Q8_0 as STRATA_HC_Q8 holds them (one IQ4_XS
// call for a second format); one call has more tokens than the scratch holds (the tokens go through in slices), one a single token,
// one a padded X row stride, one both (each slice must start at its token's padded row).  A shape the kernel does not cover (the
// inject projection's 4 rows) returns false and leaves Y as it was.  STRATA_DENSE_DP4A is set to 0 first: native_i8 runs whatever that switch
// says.  Exit 77 without a CUDA device.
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
uint16_t to_bf16(float f) {   // round to nearest even (the inputs are finite)
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
double from_bf16(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
struct Format {
    int type, block_vals, block_bytes;   // the block's FP16 scale sits at byte 0 in both formats used here
    const char* name;
};
constexpr Format kQ8_0{8, 32, 34, "Q8_0"}, kIQ4_XS{23, 256, 136, "IQ4_XS"};
struct Case {
    Format f;
    bool bf16;
    int64_t T, N, K, ldx;
    float x_scale;
    bool covered;
    const char* what;
};

}  // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) { std::printf("no CUDA device (skipped)\n"); return 77; }
#if defined(_WIN32)
    _putenv_s("STRATA_DENSE_DP4A", "0");
#else
    setenv("STRATA_DENSE_DP4A", "0", 1);
#endif
    cudaStream_t st = nullptr;
    if (!ok(cudaStreamCreate(&st), "stream")) return 1;
    const int64_t scratch_elems = 2048LL * 2048;   // 8 MiB: 4,096 tokens of K 8,192 need ~37 MiB of int8 rows, so they go in slices
    strata::prefill::Gemm gemm;
    std::string err;
    if (!gemm.init(st, scratch_elems, err)) { std::printf("FAIL: %s\n", err.c_str()); return 1; }

    const Case cases[] = {
        {kQ8_0, true, 300, 256, 8192, 0, 2.0f, true, "BF16 X, down 8192 -> 256"},
        {kQ8_0, true, 300, 8192, 256, 0, 2.0f, true, "BF16 X, up 256 -> 8192"},
        {kQ8_0, true, 300, 256, 8192, 0, 1.0e6f, true, "BF16 X past FP16's range"},
        {kQ8_0, true, 200, 256, 8192, 8192 + 64, 2.0f, true, "BF16 X, padded row stride"},
        {kQ8_0, true, 4096, 256, 8192, 0, 2.0f, true, "more tokens than the scratch holds (sliced)"},
        {kQ8_0, true, 4096, 256, 8192, 8192 + 64, 2.0f, true, "padded row stride, sliced"},
        {kQ8_0, true, 1, 8192, 256, 0, 2.0f, true, "one token"},
        {kQ8_0, false, 300, 256, 8192, 0, 2.0f, true, "FP16 X, down 8192 -> 256"},
        {kIQ4_XS, true, 300, 256, 8192, 0, 2.0f, true, "BF16 X, down 8192 -> 256"},
        {kQ8_0, true, 300, 4, 8192, 0, 2.0f, false, "4 rows (inject): not covered"},
    };
    std::mt19937 rng(20261210u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    int bad = 0;
    for (const Case& c : cases) {
        const int64_t lx = c.ldx > 0 ? c.ldx : c.K;
        const size_t blocks = (size_t) (c.N * c.K / c.f.block_vals), wbytes = blocks * (size_t) c.f.block_bytes;
        std::vector<uint8_t> wh(wbytes);
        for (auto& b : wh) b = (uint8_t) (rng() & 0xff);
        for (size_t k = 0; k < blocks; ++k) { const uint16_t v = sane_half(rng); std::memcpy(&wh[k * (size_t) c.f.block_bytes], &v, 2); }
        std::vector<uint16_t> xh((size_t) (c.T * lx), 0);
        std::vector<double> xd((size_t) (c.T * c.K));
        for (int64_t t = 0; t < c.T; ++t)
            for (int64_t k = 0; k < c.K; ++k) {
                const float f = c.x_scale * nd(rng);
                uint16_t& h = xh[(size_t) (t * lx + k)];
                if (c.bf16) {
                    h = to_bf16(f);
                    xd[(size_t) (t * c.K + k)] = from_bf16(h);
                } else {
                    const __half v = __float2half(f);
                    std::memcpy(&h, &v, 2);
                    xd[(size_t) (t * c.K + k)] = __half2float(v);
                }
            }
        const std::vector<float> y0((size_t) (c.T * c.N), -7.0f);   // a value no covered call leaves behind
        void* W = nullptr;
        uint16_t *X = nullptr, *Wf = nullptr;
        float* Y = nullptr;
        if (!ok(cudaMalloc(&W, wbytes), "W") || !ok(cudaMalloc((void**) &X, xh.size() * 2), "X") ||
            !ok(cudaMalloc((void**) &Wf, (size_t) (c.N * c.K) * 2), "Wf") || !ok(cudaMalloc((void**) &Y, y0.size() * 4), "Y"))
            return 1;
        cudaMemcpy(W, wh.data(), wbytes, cudaMemcpyHostToDevice);
        cudaMemcpy(X, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(Y, y0.data(), y0.size() * 4, cudaMemcpyHostToDevice);
        strata::kernels::dequant_f16(c.f.type, W, 0, c.N, c.K, Wf, st);
        const bool ran = gemm.native_i8(X, c.bf16, c.f.type, W, Y, c.T, c.N, c.K, c.ldx);
        if (!ok(cudaStreamSynchronize(st), "run")) return 1;
        std::vector<float> y(y0.size());
        cudaMemcpy(y.data(), Y, y.size() * 4, cudaMemcpyDeviceToHost);
        bool pass = ran == c.covered;
        double rel = 0;
        if (!c.covered) {
            pass &= std::memcmp(y.data(), y0.data(), y.size() * 4) == 0;
            std::printf("  %-6s %-44s T %5lld N %5lld K %5lld: %s, Y %s  %s\n", c.f.name, c.what, (long long) c.T, (long long) c.N, (long long) c.K,
                        ran ? "ran" : "refused", std::memcmp(y.data(), y0.data(), y.size() * 4) == 0 ? "untouched" : "written",
                        pass ? "ok" : "FAIL");
        } else {
            std::vector<__half> wf((size_t) (c.N * c.K));
            cudaMemcpy(wf.data(), Wf, wf.size() * 2, cudaMemcpyDeviceToHost);
            std::vector<double> wd(wf.size());
            for (size_t i = 0; i < wf.size(); ++i) wd[i] = __half2float(wf[i]);
            double se = 0, sr = 0;
            bool finite = true;
            const int64_t step = c.T > 1000 ? 7 : 1;   // the sliced case: every 7th row (every slice) keeps the double product affordable
            for (int64_t t = 0; t < c.T; t += step)
                for (int64_t n = 0; n < c.N; ++n) {
                    double r = 0;
                    for (int64_t k = 0; k < c.K; ++k) r += wd[(size_t) (n * c.K + k)] * xd[(size_t) (t * c.K + k)];
                    const double v = y[(size_t) (t * c.N + n)];
                    finite &= std::isfinite(v);
                    se += (v - r) * (v - r);
                    sr += r * r;
                }
            rel = std::sqrt(se / sr);
            pass &= finite && rel > 1e-3 && rel < 1e-2;
            std::printf("  %-6s %-44s T %5lld N %5lld K %5lld: %s, relative RMS %.2e%s  %s\n", c.f.name, c.what, (long long) c.T, (long long) c.N,
                        (long long) c.K, ran ? "ran" : "refused", rel, finite ? "" : " (not finite)", pass ? "ok" : "FAIL");
        }
        bad += !pass;
        cudaFree(W); cudaFree(X); cudaFree(Wf); cudaFree(Y);
    }
    std::printf("gemm_native_i8_parity: %s\n", bad ? "FAILED" : "OK");
    return bad ? 1 : 0;
}
