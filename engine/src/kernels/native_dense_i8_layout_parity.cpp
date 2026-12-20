// src/kernels/native_dense_i8_layout_parity.cpp - native_dense_i8 gives the same bits whatever the layout of its activations: FP16 rows packed, with
// a stride that keeps them 16-byte aligned, with an odd stride, from an address 2 bytes past an aligned one, and BF16 rows of the same values, packed and
// strided.  The call quantizes the activations to int8 itself, so this pins down that step: every layout must reach the same int8 image.  GPU,
// synthetic, no model.
//
//     build/native_dense_i8_layout_parity        the checks (a ctest; 77 without a device)
//
// The activations are m x 2^e with |m| < 128 and e in [-10, 2], which FP16 and BF16 both hold exactly, so the two input types carry the same values.
// Each row has one block of 32 zeros (a block whose scale is 0).  Q8_0 weights (the quantization does not depend on the weight type), N 256 and
// K 2,048: by i8_dense_rule.hpp the call of 96 tokens takes the dense kernel and those of 1, 33 and 200 the experts' tiles, after the same quantization.
#include "strata/kernels/iq_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {
int g_fail = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "native_dense_i8_layout_parity: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

constexpr int kQ8_0 = 8;
constexpr int64_t kN = 256, kK = 2048;

uint16_t half_bits(float v) { const __half h = __float2half(v); uint16_t b; std::memcpy(&b, &h, 2); return b; }
uint16_t bf16_bits(float v) { uint32_t u; std::memcpy(&u, &v, 4); return (uint16_t) (u >> 16); }   // exact: the values have at most 8 significant bits

// one layout of the same T x K values: FP16 or BF16, row stride ldx, the first value `lead` elements past a cudaMalloc'd (256-byte aligned) address
struct Layout {
    const char* name;
    bool bf16;
    int64_t ldx;
    int64_t lead;
};

std::vector<float> run(const void* W, const std::vector<float>& vals, int64_t T, const Layout& l, cudaStream_t s) {
    std::vector<uint16_t> xh((size_t) (l.lead + T * l.ldx), 0);
    for (int64_t t = 0; t < T; ++t)
        for (int64_t c = 0; c < kK; ++c) {
            const float v = vals[(size_t) (t * kK + c)];
            xh[(size_t) (l.lead + t * l.ldx + c)] = l.bf16 ? bf16_bits(v) : half_bits(v);
        }
    uint16_t* X = nullptr;
    float* Y = nullptr;
    void* scr = nullptr;
    ck(cudaMalloc((void**) &X, xh.size() * 2), "X");
    ck(cudaMalloc((void**) &Y, (size_t) (T * kN) * 4), "Y");
    ck(cudaMalloc(&scr, k::native_dense_i8_scratch_bytes(T, kK)), "scratch");
    ck(cudaMemcpy(X, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice), "X copy");
    ck(cudaMemset(Y, 0xff, (size_t) (T * kN) * 4), "Y NaN");
    ck(cudaDeviceSynchronize(), "inputs in place");
    std::vector<float> y((size_t) (T * kN));
    if (!k::native_dense_i8(kQ8_0, W, kN, kK, X + l.lead, l.ldx, Y, T, scr, s, l.bf16)) {
        std::printf("  T %lld %s: not run  FAIL\n", (long long) T, l.name);
        ++g_fail;
    } else {
        ck(cudaStreamSynchronize(s), "run");
        ck(cudaMemcpy(y.data(), Y, y.size() * 4, cudaMemcpyDeviceToHost), "Y back");
    }
    cudaFree(X); cudaFree(Y); cudaFree(scr);
    return y;
}
}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) { std::printf("no device: skipped\n"); return 77; }
    cudaStream_t s;
    ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
    std::mt19937 rng(20261221);

    // Q8_0 blocks: an FP16 scale, then 32 int8 codes (34 bytes; a row of 2,048 values is 2,176 bytes, a multiple of 16)
    const int64_t blocks = kN * kK / 32;
    std::vector<uint8_t> wh((size_t) (blocks * 34));
    std::uniform_real_distribution<float> scale(0.002f, 0.02f);
    for (int64_t b = 0; b < blocks; ++b) {
        const uint16_t d = half_bits(scale(rng));
        std::memcpy(&wh[(size_t) (b * 34)], &d, 2);
        for (int i = 0; i < 32; ++i) wh[(size_t) (b * 34 + 2 + i)] = (uint8_t) (rng() & 0xff);
    }
    void* W = nullptr;
    ck(cudaMalloc(&W, wh.size()), "W");
    ck(cudaMemcpy(W, wh.data(), wh.size(), cudaMemcpyHostToDevice), "W copy");

    const Layout ref{"FP16 packed", false, kK, 0};
    const Layout others[] = {
        {"FP16 stride K+8 (aligned rows)", false, kK + 8, 0},
        {"FP16 stride K+1 (odd)", false, kK + 1, 0},
        {"FP16 packed, 2 bytes past alignment", false, kK, 1},
        {"BF16 packed", true, kK, 0},
        {"BF16 stride K+3, 2 bytes past alignment", true, kK + 3, 1},
    };
    std::uniform_int_distribution<int> mant(-127, 127), expo(-10, 2);
    for (const int64_t T : {1, 33, 96, 200}) {
        std::vector<float> vals((size_t) (T * kK));
        for (auto& v : vals) v = std::ldexp((float) mant(rng), expo(rng));
        for (int64_t t = 0; t < T; ++t)
            for (int c = 0; c < 32; ++c) vals[(size_t) (t * kK + 64 + c)] = 0.0f;   // the row's third block: all zeros
        const auto y0 = run(W, vals, T, ref, s);
        for (const auto& l : others) {
            const auto y = run(W, vals, T, l, s);
            const bool same = std::memcmp(y0.data(), y.data(), y0.size() * 4) == 0;
            std::printf("T %4lld %-42s %s\n", (long long) T, l.name, same ? "same bits as FP16 packed" : "other bits  FAIL");
            g_fail += !same;
        }
    }
    cudaFree(W);
    cudaStreamDestroy(s);
    std::printf(g_fail ? "native_dense_i8_layout_parity: %d FAILED\n" : "native_dense_i8_layout_parity: ok\n", g_fail);
    return g_fail ? 1 : 0;
}
