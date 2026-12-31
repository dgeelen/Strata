// src/prefill/gemm_router_i8_parity.cpp - Gemm::bf16_i8: a BF16 weight's product on the int8 dot-product kernels, by way of a Q8_0 copy
// in the GEMM's own scratch (GPU, synthetic, no model).
//
// Checked: the bits of native_i8 on a Q8_0 copy made elsewhere, in the router's shape and with an all-zero weight row; the same with a scratch so
// small that the tokens go through in slices, where a copy the slices overwrite would show; two weights in one call, against one weight that holds the
// rows of both, in the recurrence gates' shape (32 + 32 rows, which the kernels cover only together) and in 128 + 128, with no write behind the scratch; no write past the last token's row; the scratch at its
// full size again for the next call; and the calls it declines, with Y left as it was: too few tokens, a row length
// that is no whole number of blocks, a shape the kernels do not cover, a scratch that cannot hold the copy, of one weight or of both.  Exit 77 without a CUDA device.
#include "strata/kernels/fused_gr.hpp"
#include "strata/prefill/gemm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
int failures = 0;
void check(bool good, const char* what) {
    std::printf("%s: %s\n", good ? "ok" : "FAIL", what);
    failures += !good;
}
void must(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}
std::vector<uint16_t> bf16_normal(size_t n, float scale, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> d(0.0f, scale);
    std::vector<uint16_t> v(n);
    for (auto& x : v) {
        const float f = d(rng);
        uint32_t u;
        std::memcpy(&u, &f, 4);
        x = (uint16_t) (u >> 16);
    }
    return v;
}
template <class V> V* on_gpu(const std::vector<V>& v) {
    V* p = nullptr;
    must(cudaMalloc((void**) &p, v.size() * sizeof(V)), "alloc");
    must(cudaMemcpy(p, v.data(), v.size() * sizeof(V), cudaMemcpyHostToDevice), "upload");
    return p;
}
std::vector<float> from_gpu(const float* p, size_t n) {
    std::vector<float> v(n);
    must(cudaMemcpy(v.data(), p, n * sizeof(float), cudaMemcpyDeviceToHost), "download");
    return v;
}
bool same(const std::vector<float>& a, const std::vector<float>& b, size_t n) { return std::memcmp(a.data(), b.data(), n * sizeof(float)) == 0; }
}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) { std::printf("no CUDA device (skipped)\n"); return 77; }
    const int64_t T = 1000, N = 256, K = 2048;
    const size_t cells = (size_t) (T + 1) * N;   // a guard row
    auto w = bf16_normal((size_t) N * K, 0.02f, 1);
    std::fill(w.begin() + 5 * K, w.begin() + 6 * K, (uint16_t) 0);
    const uint16_t *X = on_gpu(bf16_normal((size_t) T * K, 1.0f, 2)), *W = on_gpu(w);
    const std::vector<float> mark(cells, -7.0f);
    float *Y = on_gpu(mark), *Y2 = on_gpu(mark);
    uint8_t* Q = on_gpu(std::vector<uint8_t>((size_t) N * K / 32 * 34));
    cudaStream_t s = nullptr;
    must(cudaStreamCreate(&s), "stream");
    strata::kernels::fused_gr_quantize_q8_0(W, Q, N * K / 32, s);

    const auto with_scratch = [&](int64_t elems, const char* what) {
        strata::prefill::Gemm g;
        std::string err;
        if (!g.init(s, elems, err)) { std::printf("FAIL: init: %s\n", err.c_str()); std::exit(1); }
        must(cudaMemcpy(Y, mark.data(), cells * 4, cudaMemcpyHostToDevice), "mark");
        must(cudaMemcpy(Y2, mark.data(), cells * 4, cudaMemcpyHostToDevice), "mark");
        strata::prefill::Gemm ref;   // its scratch is smaller by the copy, so both calls cut the tokens into the same slices
        if (!ref.init(s, elems - N * K / 32 * 34 / 2, err)) { std::printf("FAIL: init: %s\n", err.c_str()); std::exit(1); }
        const bool a = g.bf16_i8(X, W, Y, T, N, K), b = ref.native_i8(X, true, 8, Q, Y2, T, N, K);
        must(cudaStreamSynchronize(s), "sync");
        const auto y = from_gpu(Y, cells), y2 = from_gpu(Y2, cells);
        std::printf("%s\n", what);
        check(a && b, "both calls ran");
        check(same(y, y2, cells), "the bits of native_i8 on a copy made elsewhere, guard row included");
        bool finite = true, any = false, zero = true;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t n = 0; n < N; ++n) {
                const float v = y[(size_t) (t * N + n)];
                finite &= std::isfinite(v);
                any |= v != 0.0f && v != -7.0f;
                if (n == 5) zero &= v == 0.0f;
            }
        check(finite && any && zero, "finite, not all zero, and zero for the zero row");
        check(g.scratch_elems() == elems, "the scratch has its full size again");
    };
    with_scratch(4096LL * 2048, "scratch for all tokens at once");
    with_scratch(1024LL * 1024, "scratch for a slice of the tokens");

    strata::prefill::Gemm g;
    std::string err;
    if (!g.init(s, 4096LL * 2048, err)) { std::printf("FAIL: init: %s\n", err.c_str()); return 1; }
    constexpr size_t kGuard = 1 << 20, kWorkspace = 32 << 20;
    uint8_t* const workspace = on_gpu(std::vector<uint8_t>(kWorkspace));
    for (const int64_t half : {(int64_t) 32, (int64_t) 128}) {
        const auto rows = [&](int64_t from) { return std::vector<uint16_t>(w.begin() + from * K, w.begin() + (from + half) * K); };
        const uint16_t *first = on_gpu(rows(0)), *second = on_gpu(rows(half));   // apart in memory, as two tensors are
        for (const int64_t elems : {4096LL * 2048, 1024LL * 1024}) {   // the second one forces slices
            // a scratch in memory of the test's own, with a guard behind it that a copy sized for one weight only would overwrite
            const std::vector<uint16_t> filled((size_t) elems + kGuard, 0x4bcd);
            uint16_t* const buf = on_gpu(filled);
            strata::prefill::Gemm two;
            if (!two.init_external(s, buf, elems, workspace, kWorkspace, err)) { std::printf("FAIL: init: %s\n", err.c_str()); return 1; }
            must(cudaMemcpy(Y, mark.data(), cells * 4, cudaMemcpyHostToDevice), "mark");
            must(cudaMemcpy(Y2, mark.data(), cells * 4, cudaMemcpyHostToDevice), "mark");
            const bool a = two.bf16_i8(X, first, Y, T, half, K, second), b = two.bf16_i8(X, W, Y2, T, 2 * half, K);
            must(cudaStreamSynchronize(s), "sync");
            std::printf("two weights of %lld rows, scratch of %lld elements\n", (long long) half, (long long) elems);
            check(a && b, "both calls ran");
            check(same(from_gpu(Y, cells), from_gpu(Y2, cells), cells), "the bits of one weight with the rows of both, guard row included");
            check(two.scratch_elems() == elems, "the scratch has its full size again");
            std::vector<uint16_t> behind(kGuard);
            must(cudaMemcpy(behind.data(), buf + elems, kGuard * sizeof(uint16_t), cudaMemcpyDeviceToHost), "download");
            check(std::equal(behind.begin(), behind.end(), filled.begin()), "nothing written behind the scratch");
            must(cudaFree(buf), "free");
        }
        strata::prefill::Gemm one;   // room for the copy of one weight and a half
        if (!one.init(s, half * K / 32 * 34 / 2 * 3 / 2, err)) { std::printf("FAIL: init: %s\n", err.c_str()); return 1; }
        must(cudaMemcpy(Y, mark.data(), cells * 4, cudaMemcpyHostToDevice), "mark");
        const bool ran = one.bf16_i8(X, first, Y, T, half, K, second);
        must(cudaStreamSynchronize(s), "sync");
        check(!ran && same(from_gpu(Y, cells), mark, cells), "declined: a scratch that holds the copy of one of the two weights");
    }
    const auto declines = [&](strata::prefill::Gemm& gm, int64_t t, int64_t n, int64_t k, const char* what) {
        must(cudaMemcpy(Y, mark.data(), cells * 4, cudaMemcpyHostToDevice), "mark");
        const bool ran = gm.bf16_i8(X, W, Y, t, n, k);
        must(cudaStreamSynchronize(s), "sync");
        check(!ran && same(from_gpu(Y, cells), mark, cells) && gm.scratch_elems() > 0, what);
    };
    declines(g, strata::prefill::Gemm::kBf16I8MinTokens - 1, N, K, "declined: one token too few");
    declines(g, T, N, 2040, "declined: rows that are no whole number of blocks");
    declines(g, T, 1, K, "declined: a shape the kernels do not cover");
    strata::prefill::Gemm tiny;
    if (!tiny.init(s, N * K / 2, err)) { std::printf("FAIL: init: %s\n", err.c_str()); return 1; }
    declines(tiny, T, N, K, "declined: a scratch smaller than the copy");
    std::printf(failures ? "%d FAILED\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
