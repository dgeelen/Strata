// src/prefill/hc_up_mix_parity.cpp - hc_up_mix_two_pass (two_pass.hpp) against the two steps it stands for: native_dense_two_pass, which writes the gates to
// memory, and gr_mix_r, which reads them back.  The arithmetic is the same, so every output has to be the same bit for bit.  GPU, synthetic, no model.  77
// without a device.
#include "strata/core/geometry.hpp"
#include "strata/kernels/two_pass.hpp"
#include "strata/prefill/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {

constexpr int64_t N = strata::core::kCompiledGeometry.n_embd, HC = strata::core::kCompiledGeometry.hc, D = N * HC, K = 256;
constexpr size_t kGuard = 4096;
constexpr int64_t kPadRows = 3;
int g_fail = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}
void expect(bool ok, const char* what) {
    std::printf("%s: %s\n", what, ok ? "ok" : "FAIL");
    g_fail += !ok;
}
template <class T>
T* put(const std::vector<T>& v) {
    T* p = nullptr;
    ck(cudaMalloc((void**) &p, v.size() * sizeof(T)), "malloc");
    ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "copy in");
    return p;
}

struct Inputs {
    int type;
    int64_t T;
    std::vector<uint8_t> w;
    std::vector<uint16_t> x;
    std::vector<float> R, rs, norm;
};
Inputs random_inputs(int type, int64_t T, std::mt19937& rng) {
    const size_t bytes = type == 23 ? 136 : type == 13 ? 176 : 34, values = type == 8 ? 32 : 256;
    Inputs in{type, T};
    in.w.resize((size_t) (D * K) / values * bytes);
    for (auto& b : in.w) b = (uint8_t) rng();
    for (size_t b = 0; b < in.w.size(); b += bytes)
        for (size_t i = 0; i < (type == 13 ? 4u : 2u); i += 2) { const uint16_t h = (uint16_t) (0x1400u | (rng() & 0x83ffu)); std::memcpy(&in.w[b + i], &h, 2); }   // the FP16 scales: +-2^-10 .. 2^-9
    std::normal_distribution<float> nd;
    in.x.resize((size_t) (T * K));
    for (auto& v : in.x) { const float f = nd(rng); uint32_t u; std::memcpy(&u, &f, 4); v = (uint16_t) (u >> 16); }
    // every token, branch and column at a size of its own, so that a value taken from the wrong place shows
    in.R.resize((size_t) (T * D)); in.rs.resize((size_t) (T * HC)); in.norm.resize((size_t) D);
    for (auto& v : in.R) v = 3.0f * nd(rng);
    for (auto& v : in.rs) v = 0.5f + std::fabs(nd(rng));
    for (auto& v : in.norm) v = 1.0f + 0.3f * nd(rng);
    return in;
}

enum Which { kAll, kNoFp32, kNoBf16, kNoFp16 };   // the output a caller has no use for and passes as null
const char* const kWhich[] = {"", " without FP32", " without BF16", " without FP16"};

struct Out { std::vector<uint8_t> f32, bf16, fp16; };
struct Buffers {   // the outputs with rows to spare, all ones, and what holds afterwards
    float* f32 = nullptr;
    uint16_t *bf16 = nullptr, *fp16 = nullptr;
    size_t n;
    explicit Buffers(int64_t T) : n((size_t) ((T + kPadRows) * N)) {
        ck(cudaMalloc((void**) &f32, n * 4), "f32"); ck(cudaMalloc((void**) &bf16, n * 2), "bf16"); ck(cudaMalloc((void**) &fp16, n * 2), "fp16");
        ck(cudaMemset(f32, 0xff, n * 4), "ones"); ck(cudaMemset(bf16, 0xff, n * 2), "ones"); ck(cudaMemset(fp16, 0xff, n * 2), "ones");
        ck(cudaDeviceSynchronize(), "in place");
    }
    ~Buffers() { cudaFree(f32); cudaFree(bf16); cudaFree(fp16); }
    Out get() const {
        Out o{std::vector<uint8_t>(n * 4), std::vector<uint8_t>(n * 2), std::vector<uint8_t>(n * 2)};
        ck(cudaMemcpy(o.f32.data(), f32, n * 4, cudaMemcpyDeviceToHost), "out"); ck(cudaMemcpy(o.bf16.data(), bf16, n * 2, cudaMemcpyDeviceToHost), "out");
        ck(cudaMemcpy(o.fp16.data(), fp16, n * 2, cudaMemcpyDeviceToHost), "out");
        return o;
    }
};
bool untouched(const std::vector<uint8_t>& v, size_t from = 0) { return std::all_of(v.begin() + (std::ptrdiff_t) from, v.end(), [](uint8_t b) { return b == 0xff; }); }

// r16: the state as STRATA_PF_R16 keeps it, FP16 of a quarter of the value, against the two steps on the same values in FP32
void check(Inputs in, Which out, const char* what, cudaStream_t s, bool r16 = false) {
    std::vector<uint16_t> half(in.R.size());
    for (size_t i = 0; r16 && i < half.size(); ++i) {
        const __half h = __float2half(0.25f * in.R[i]);
        half[i] = __half_as_ushort(h);
        in.R[i] = 4.0f * __half2float(h);
    }
    uint16_t* const R16 = put(half);
    uint8_t* const W = put(in.w);
    uint16_t* const X = put(in.x);
    float *const R = put(in.R), *const rs = put(in.rs), *const norm = put(in.norm);
    const size_t need = k::native_dense_two_pass_scratch_bytes(in.T, D, K);
    uint8_t* scratch = nullptr;
    float* gates = nullptr;
    ck(cudaMalloc((void**) &scratch, need + kGuard), "scratch");
    ck(cudaMalloc((void**) &gates, (size_t) (in.T * D) * 4), "gates");
    const Buffers a(in.T), b(in.T);
    bool ran = k::native_dense_two_pass(in.type, W, D, K, X, K, gates, in.T, scratch, need, s, true);
    strata::prefill::gr_mix_r(R, rs, norm, gates, out == kNoFp32 ? nullptr : a.f32, out == kNoBf16 ? nullptr : a.bf16, in.T, s, out == kNoFp16 ? nullptr : a.fp16);
    ck(cudaStreamSynchronize(s), "two steps");
    ck(cudaMemset(scratch, 0xff, need + kGuard), "scratch");
    ck(cudaDeviceSynchronize(), "in place");
    ran &= k::hc_up_mix_two_pass(in.type, W, X, r16 ? (const void*) R16 : R, rs, norm, out == kNoFp32 ? nullptr : b.f32, out == kNoBf16 ? nullptr : b.bf16, out == kNoFp16 ? nullptr : b.fp16, in.T, N, scratch, need, s, r16);
    ck(cudaStreamSynchronize(s), "one step");
    ck(cudaGetLastError(), "launch");
    const Out x = a.get(), y = b.get();
    std::vector<uint8_t> guard(kGuard);
    ck(cudaMemcpy(guard.data(), scratch + need, kGuard, cudaMemcpyDeviceToHost), "guard");
    const size_t end = (size_t) (in.T * N);
    const bool same = x.f32 == y.f32 && x.bf16 == y.bf16 && x.fp16 == y.fp16, inside = untouched(y.f32, end * 4) && untouched(y.bf16, end * 2) && untouched(y.fp16, end * 2);
    const bool ok = ran && same && inside && untouched(guard);
    std::printf("%-9s type %2d T %4lld%s: %s%s%s%s\n", what, in.type, (long long) in.T, kWhich[out], ok ? "ok" : "FAIL", ran ? "" : ", not run",
                same ? "" : ", other bits", inside && untouched(guard) ? "" : ", written past the end");
    g_fail += !ok;
    cudaFree(W); cudaFree(X); cudaFree(R); cudaFree(R16); cudaFree(rs); cudaFree(norm); cudaFree(scratch); cudaFree(gates);
}

// What is not covered is refused before anything is written
void check_refusals(std::mt19937& rng, cudaStream_t s) {
    const int64_t T = 40;
    const Inputs in = random_inputs(8, T, rng);
    uint8_t* const W = put(in.w);
    uint16_t* const X = put(in.x);
    float *const R = put(in.R), *const rs = put(in.rs), *const norm = put(in.norm);
    const size_t need = k::native_dense_two_pass_scratch_bytes(T, D, K);
    uint8_t* scratch = nullptr;
    ck(cudaMalloc((void**) &scratch, need), "scratch");
    const auto refused = [&](const char* what, const std::function<bool(const Buffers&)>& call) {
        const Buffers b(T);
        const bool ran = call(b);
        ck(cudaStreamSynchronize(s), "sync");
        const Out o = b.get();
        expect(!ran && untouched(o.f32) && untouched(o.bf16) && untouched(o.fp16), what);
    };
    const auto run = [&](const Buffers& b, int type, const uint8_t* w, const uint16_t* x, const float* scales, int64_t tokens, int64_t n, size_t bytes) {
        return k::hc_up_mix_two_pass(type, w, x, R, scales, norm, b.f32, b.bf16, b.fp16, tokens, n, scratch, bytes, s);
    };
    refused("refused: Q6_K", [&](const Buffers& b) { return run(b, 14, W, X, rs, T, N, need); });
    refused("refused: weights at 8 bytes", [&](const Buffers& b) { return run(b, 8, W + 8, X, rs, T, N, need); });
    refused("refused: activations at 8 bytes", [&](const Buffers& b) { return run(b, 8, W, X + 4, rs, T, N, need); });
    refused("refused: scales at 4 bytes", [&](const Buffers& b) { return run(b, 8, W, X, rs + 1, T, N, need); });
    refused("refused: a width that is no multiple of 32", [&](const Buffers& b) { return run(b, 8, W, X, rs, T, N - 16, need); });
    refused("refused: a scratch one byte short", [&](const Buffers& b) { return run(b, 8, W, X, rs, T, N, need - 1); });
    refused("refused: no tokens", [&](const Buffers& b) { return run(b, 8, W, X, rs, 0, N, need); });
    cudaFree(W); cudaFree(X); cudaFree(R); cudaFree(rs); cudaFree(norm); cudaFree(scratch);
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) { std::puts("SKIP: no GPU"); return 77; }
    if (HC != 4 || N % 32 != 0) { std::puts("SKIP: this geometry's hyper-connections do not have four branches"); return 77; }
    cudaStream_t s = nullptr;
    ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
    std::mt19937 rng(11);
    for (const int type : {8, 13, 23})
        for (const int64_t T : {1, 15, 16, 17, 127, 128, 129, 900}) {   // a wave takes 16 tokens, a block 128
            const Inputs in = random_inputs(type, T, rng);
            check(in, kNoFp32, "random", s);
            check(in, kAll, "random", s);
            check(in, kAll, "FP16 state", s, true);
        }
    for (const Which out : {kNoBf16, kNoFp16}) check(random_inputs(8, 40, rng), out, "random", s);
    {   // a token with an infinity, one with a NaN state and one whose gates are far beyond the sigmoid's range
        Inputs in = random_inputs(8, 40, rng);
        in.x[5 * K + 77] = 0x7f80;
        in.R[(size_t) (9 * D + 3 * N + 100)] = NAN;
        for (int64_t i = 0; i < K; ++i) in.x[(size_t) (20 * K + i)] = i & 1 ? 0xc7c0 : 0x47c0;   // +-98,304
        check(in, kAll, "extremes", s);
        check(in, kAll, "extremes, FP16 state", s, true);
    }
    check_refusals(rng, s);
    std::printf(g_fail ? "hc_up_mix_parity: %d FAILED\n" : "hc_up_mix_parity: ok\n", g_fail);
    return g_fail ? 1 : 0;
}
