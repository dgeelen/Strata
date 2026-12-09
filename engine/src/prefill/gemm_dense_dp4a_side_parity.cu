// src/prefill/gemm_dense_dp4a_side_parity.cu - STRATA_DENSE_DP4A=1 together with STRATA_DEQUANT_SIDE (Gemm::set_dequant_side): the int8
// route writes its quantized rows into the first dequant scratch, which the side stream also fills for the calls left on the GEMM route
// (GPU, synthetic, no model).
//
// A run that alternates weights the int8 route takes (IQ4_XS, Q5_K, Q6_K) with weights it leaves to the GEMM route (Q4_K, one of them larger
// than the scratch, so sliced) goes twice from the same inputs: serially, and with the side stream, also with a long queue of compute work
// ahead of each call so the side dequant really overlaps.  Every output must be bitwise the serial one's.  Each output is also held against an
// FP16 product of the dequantized weight, so the run proves which route each call took: int8 (relative RMS 1e-3..1e-2) or GEMM (< 1e-4).
// The switch is set before the first call (it is read once).  Exit 77 without a CUDA device.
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
__global__ void fill_f16(__half* p, int64_t n, unsigned seed, float scale) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned x = (unsigned) i * 2654435761u + seed;
    x ^= x >> 16; x *= 2246822519u; x ^= x >> 13; x *= 3266489917u; x ^= x >> 16;
    p[i] = __float2half(((float) (x & 0xffff) / 32768.0f - 1.0f) * scale);
}
// busy work on the compute stream ahead of a call
__global__ void spin(float* p, int64_t n, int iters) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = p[i];
    for (int k = 0; k < iters; ++k) v = v * 1.0000001f + 1e-7f;
    p[i] = v;
}
bool ok(cudaError_t e, const char* what) {
    if (e != cudaSuccess) std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(e));
    return e == cudaSuccess;
}
uint16_t sane_half(std::mt19937& rng) {
    const uint32_t r = rng();
    return (uint16_t) (((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));
}
struct Weight { int type, bytes_per_block; int at[2]; int64_t N, K; bool int8; void* dev = nullptr; };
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
    const int64_t T = 512;
    const int64_t scratch_elems = 2560LL * 4096;   // 6144 x 2560 does not fit: that Q4_K weight takes the sliced GEMM path
    strata::prefill::Gemm gemm;
    std::string err;
    if (!gemm.init(st, scratch_elems, err)) { std::printf("FAIL: %s\n", err.c_str()); return 1; }
    uint16_t* scratch2 = nullptr;
    if (!ok(cudaMalloc((void**) &scratch2, (size_t) scratch_elems * 2), "scratch2")) return 1;

    // Q4_K (12) is never on the int8 route, so its dequant goes to the side stream between the int8 calls
    std::vector<Weight> ws = {
        {12, 144, {0, 2}, 2560, 2560, false}, {23, 136, {0, -1}, 2048, 2560, true}, {12, 144, {0, 2}, 3072, 2560, false},
        {12, 144, {0, 2}, 512, 2560, false},  {13, 176, {0, 2}, 4096, 2560, true},  {12, 144, {0, 2}, 6144, 2560, false},
        {14, 210, {208, -1}, 2560, 4096, true}, {12, 144, {0, 2}, 2560, 4096, false},
    };
    std::mt19937 rng(20261209u);
    int64_t max_k = 0, max_n = 0;
    for (Weight& w : ws) {
        const size_t blocks = (size_t) (w.N * w.K / 256), bytes = blocks * (size_t) w.bytes_per_block;
        std::vector<uint8_t> h(bytes);
        for (auto& b : h) b = (uint8_t) (rng() & 0xff);
        for (size_t k = 0; k < blocks; ++k)
            for (int at : w.at)
                if (at >= 0) { const uint16_t v = sane_half(rng); std::memcpy(&h[k * (size_t) w.bytes_per_block + (size_t) at], &v, 2); }
        if (!ok(cudaMalloc(&w.dev, bytes), "W") || !ok(cudaMemcpy(w.dev, h.data(), bytes, cudaMemcpyHostToDevice), "W copy")) return 1;
        max_k = std::max(max_k, w.K);
        max_n = std::max(max_n, w.N);
    }
    const size_t out_elems = (size_t) T * max_n;   // each weight's output: T rows of N floats, at out_elems per weight
    uint16_t *X = nullptr, *Wf = nullptr;
    float *busy = nullptr, *Y[2] = {nullptr, nullptr}, *Yref = nullptr;
    const int64_t busy_n = 1 << 22;
    if (!ok(cudaMalloc((void**) &X, (size_t) T * max_k * 2), "X") || !ok(cudaMalloc((void**) &busy, (size_t) busy_n * 4), "busy") ||
        !ok(cudaMalloc((void**) &Wf, (size_t) max_n * max_k * 2), "Wf") || !ok(cudaMalloc((void**) &Yref, out_elems * 4), "Yref") ||
        !ok(cudaMalloc((void**) &Y[0], out_elems * 4 * ws.size()), "Y0") || !ok(cudaMalloc((void**) &Y[1], out_elems * 4 * ws.size()), "Y1"))
        return 1;
    fill_f16<<<(unsigned) ((T * max_k + 255) / 256), 256, 0, st>>>((__half*) X, T * max_k, 17u, 2.0f);
    cudaMemset(busy, 0, (size_t) busy_n * 4);
    if (!ok(cudaStreamSynchronize(st), "fill")) return 1;

    int bad = 0;
    std::vector<uint8_t> a(out_elems * 4 * ws.size()), b(a.size());
    for (int busy_iters : {0, 20000}) {
        for (int side = 0; side < 2; ++side) {
            std::string e2;
            if (!gemm.set_dequant_side(side ? scratch2 : nullptr, e2)) { std::printf("FAIL: set_dequant_side: %s\n", e2.c_str()); return 1; }
            cudaMemset(Y[side], 0xff, out_elems * 4 * ws.size());
            for (int round = 0; round < 3; ++round)   // the scratch parity of the second round differs from the first
                for (size_t i = 0; i < ws.size(); ++i) {
                    if (busy_iters) spin<<<(unsigned) ((busy_n + 255) / 256), 256, 0, st>>>(busy, busy_n, busy_iters);
                    gemm.native((const uint16_t*) X, ws[i].type, ws[i].dev, Y[side] + i * out_elems, T, ws[i].N, ws[i].K);
                }
            if (!ok(cudaStreamSynchronize(st), "run") || !ok(cudaDeviceSynchronize(), "device")) return 1;
        }
        cudaMemcpy(a.data(), Y[0], a.size(), cudaMemcpyDeviceToHost);
        cudaMemcpy(b.data(), Y[1], b.size(), cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < ws.size(); ++i) {
            const size_t at = i * out_elems * 4, len = (size_t) T * ws[i].N * 4;
            const bool same = std::memcmp(&a[at], &b[at], len) == 0;
            std::printf("  busy %-6d type %2d N %5lld K %4lld %s: side stream %s\n", busy_iters, ws[i].type, (long long) ws[i].N,
                        (long long) ws[i].K, ws[i].int8 ? "(int8)" : "(GEMM)", same ? "bitwise equal" : "*** DIFFERS ***");
            bad += !same;
        }
    }
    gemm.set_dequant_side(nullptr, err);

    // the route each call took: the serial output against an FP16 product of the dequantized weight
    std::vector<float> y(out_elems), r(out_elems);
    for (size_t i = 0; i < ws.size(); ++i) {
        const Weight& w = ws[i];
        strata::kernels::dequant_f16(w.type, w.dev, 0, w.N, w.K, Wf, st);
        gemm.f16((const uint16_t*) X, Wf, Yref, T, w.N, w.K);
        if (!ok(cudaStreamSynchronize(st), "reference")) return 1;
        const size_t n = (size_t) T * w.N;
        std::memcpy(y.data(), &a[i * out_elems * 4], n * 4);
        cudaMemcpy(r.data(), Yref, n * 4, cudaMemcpyDeviceToHost);
        double se = 0, sr = 0;
        for (size_t k = 0; k < n; ++k) { se += ((double) y[k] - r[k]) * ((double) y[k] - r[k]); sr += (double) r[k] * r[k]; }
        const double rel = std::sqrt(se / sr);
        const bool pass = std::isfinite(rel) && (w.int8 ? (rel > 1e-3 && rel < 1e-2) : rel < 1e-4);
        std::printf("  type %2d N %5lld K %4lld: relative RMS %.2e against FP16, %s route expected  %s\n", w.type, (long long) w.N,
                    (long long) w.K, rel, w.int8 ? "int8" : "GEMM", pass ? "ok" : "FAIL");
        bad += !pass;
    }
    std::printf("gemm_dense_dp4a_side_parity: %s\n", bad ? "FAILED" : "OK");
    return bad ? 1 : 0;
}
