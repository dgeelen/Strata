// src/prefill/gemm_f16_sgemm_parity.cu - Gemm::f16 with STRATA_F16_SGEMM=1 (cublasSgemm on FP32 copies of the FP16
// operands) against two references (GPU, synthetic, no model):
//   - cublasSgemm on FP32 copies made here, bitwise: the route under test was taken and sliced the activations right;
//   - cuBLAS's own FP16-operand call (FP32 out and sums), within fp32 rounding: the same product as without the switch.
// Over Qwen4-35B-A3B's prompt shapes (dense projections, an expert's gate/up and down), a T large enough to slice the
// activations, a single token, beta = 1 accumulation, an output row stride wider than N, and sizes that alternate so the
// conversion buffers grow and are reused.  The switch is set here before the first Gemm call (it is read once).
#include "strata/prefill/gemm.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace {

bool ok_or(cudaError_t e, const char* what) {
    if (e != cudaSuccess) std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(e));
    return e == cudaSuccess;
}

void set_switch() {
#if defined(_WIN32)
    _putenv_s("STRATA_F16_SGEMM", "1");
#else
    setenv("STRATA_F16_SGEMM", "1", 1);
#endif
}

struct Shape {
    int64_t T, N, K, ldy;
    float beta;   // 1: Y already holds a first product (written by the same route with beta 0)
    const char* what;
};

}  // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    set_switch();
    int dev = 0, maj = 0, min = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev);
    std::printf("gemm_f16_sgemm_parity: compute capability %d.%d\n", maj, min);

    cudaStream_t st = nullptr;
    if (!ok_or(cudaStreamCreate(&st), "stream")) return 1;
    strata::prefill::Gemm gemm;
    std::string err;
    if (!gemm.init(st, 0, err)) { std::printf("FAIL: %s\n", err.c_str()); return 1; }
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) { std::printf("FAIL: cublasCreate\n"); return 1; }
    cublasSetStream(h, st);

    const Shape shapes[] = {
        {9000, 12288, 2048, 0, 0.0f, "gdn qkv + gate (activations sliced)"},
        {260, 1024, 2048, 0, 0.0f, "expert gate/up"},
        {4096, 2048, 4096, 0, 0.0f, "gdn / attention out"},
        {7, 2048, 512, 0, 0.0f, "expert down, few rows"},
        {1, 2048, 512, 0, 0.0f, "single token"},
        {260, 1024, 2048, 0, 1.0f, "beta = 1 accumulation"},
        {333, 128, 2048, 136, 0.0f, "row stride wider than N"},
    };
    std::mt19937 rng(4321);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    int failures = 0;
    for (const Shape& s : shapes) {
        const int64_t ldy = s.ldy > 0 ? s.ldy : s.N;
        std::vector<__half> x((size_t) (s.T * s.K)), w((size_t) (s.N * s.K));
        std::vector<float> xf(x.size()), wf(w.size());
        for (size_t i = 0; i < x.size(); ++i) { x[i] = __float2half(3.0f * nd(rng)); xf[i] = __half2float(x[i]); }
        for (size_t i = 0; i < w.size(); ++i) { w[i] = __float2half(0.02f * nd(rng)); wf[i] = __half2float(w[i]); }
        __half *dx = nullptr, *dw = nullptr;
        float *dxf = nullptr, *dwf = nullptr, *dy = nullptr, *ds = nullptr, *dh = nullptr;
        const size_t ybytes = (size_t) (s.T * ldy) * 4;
        bool ok = ok_or(cudaMalloc((void**) &dx, x.size() * 2), "x") && ok_or(cudaMalloc((void**) &dw, w.size() * 2), "w") &&
                  ok_or(cudaMalloc((void**) &dxf, xf.size() * 4), "xf") && ok_or(cudaMalloc((void**) &dwf, wf.size() * 4), "wf") &&
                  ok_or(cudaMalloc((void**) &dy, ybytes), "y") && ok_or(cudaMalloc((void**) &ds, ybytes), "sgemm ref") &&
                  ok_or(cudaMalloc((void**) &dh, ybytes), "fp16 ref");
        if (!ok) return 1;
        cudaMemcpy(dx, x.data(), x.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dxf, xf.data(), xf.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dwf, wf.data(), wf.size() * 4, cudaMemcpyHostToDevice);
        for (float* p : {dy, ds, dh}) cudaMemset(p, 0, ybytes);

        const auto* X = reinterpret_cast<const uint16_t*>(dx);
        const auto* W = reinterpret_cast<const uint16_t*>(dw);
        const float one = 1.0f, zero = 0.0f;
        // the references, sliced as the route slices (16M activation elements a slice) so the sums are in the same order
        const int64_t n_sl = (s.T * s.K + (16ll << 20) - 1) / (16ll << 20);
        const int64_t rows = (s.T + n_sl - 1) / n_sl;
        auto sgemm_ref = [&](float beta) {
            for (int64_t t0 = 0; t0 < s.T; t0 += rows) {
                const int64_t n = std::min<int64_t>(rows, s.T - t0);
                if (cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) s.N, (int) n, (int) s.K, &one, dwf, (int) s.K,
                                dxf + t0 * s.K, (int) s.K, &beta, ds + t0 * ldy, (int) ldy) != CUBLAS_STATUS_SUCCESS)
                    return false;
            }
            return true;
        };
        auto f16_ref = [&](float beta) {
            return cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) s.N, (int) s.T, (int) s.K, &one, dw, CUDA_R_16F, (int) s.K,
                                dx, CUDA_R_16F, (int) s.K, &beta, dh, CUDA_R_32F, (int) ldy, CUBLAS_COMPUTE_32F,
                                CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
        };
        // beta = 1: a first product with beta 0, then the same product added on top
        if (s.beta == 1.0f) {
            gemm.f16(X, W, dy, s.T, s.N, s.K, ldy);
            if (!sgemm_ref(zero) || !f16_ref(zero)) { std::printf("FAIL: reference (first product)\n"); return 1; }
        }
        gemm.f16(X, W, dy, s.T, s.N, s.K, ldy, s.beta);
        if (!sgemm_ref(s.beta) || !f16_ref(s.beta)) { std::printf("FAIL: reference cuBLAS call\n"); return 1; }
        if (!ok_or(cudaStreamSynchronize(st), "sync")) return 1;

        std::vector<float> y((size_t) (s.T * ldy)), rs(y.size()), rh(y.size());
        cudaMemcpy(y.data(), dy, ybytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(rs.data(), ds, ybytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(rh.data(), dh, ybytes, cudaMemcpyDeviceToHost);
        int64_t not_bitwise = 0, bad = 0;
        double worst = 0.0, mag = 1e-30;
        for (int64_t t = 0; t < s.T; ++t)
            for (int64_t c = 0; c < s.N; ++c) {
                const size_t i = (size_t) (t * ldy + c);
                if (!std::isfinite(y[i])) ++bad;
                if (y[i] != rs[i]) ++not_bitwise;
                worst = std::max(worst, (double) std::fabs(y[i] - rh[i]));
                mag = std::max(mag, (double) std::fabs(rh[i]));
            }
        // the untouched columns of a wider row stride stay as they were
        for (int64_t t = 0; t < s.T && ldy > s.N; ++t)
            for (int64_t c = s.N; c < ldy; ++c)
                if (y[(size_t) (t * ldy + c)] != 0.0f) ++bad;
        const bool pass = bad == 0 && not_bitwise == 0 && worst <= 1e-4 * mag;
        if (!pass) ++failures;
        std::printf("  %-38s T %5lld N %5lld K %5lld ldy %5lld beta %.0f: %lld not bitwise the Sgemm ref, worst |diff| "
                    "to the FP16 call %.3e of %.3e (rel %.2e) %s\n",
                    s.what, (long long) s.T, (long long) s.N, (long long) s.K, (long long) ldy, s.beta,
                    (long long) not_bitwise, worst, mag, worst / mag, pass ? "pass" : "FAIL");
        for (void* p : {(void*) dx, (void*) dw, (void*) dxf, (void*) dwf, (void*) dy, (void*) ds, (void*) dh}) cudaFree(p);
    }
    cublasDestroy(h);
    cudaStreamDestroy(st);
    std::printf("gemm_f16_sgemm_parity: %d failures\n", failures);
    return failures == 0 ? 0 : 1;
}
