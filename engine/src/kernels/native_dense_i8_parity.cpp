// src/kernels/native_dense_i8_parity.cpp - native_dense_i8 (a dense projection on the int8 dot-product kernels) against a
// double-precision product of the same weights dequantized to FP16 (dequant_f16) and the same FP16 activations.  GPU, synthetic, no model.
//
//     build/native_dense_i8_parity        the checks (a ctest; 77 without a device)
//
// The activations are quantized per 32 values to int8 inside the call, so the two agree to the int8 error (relative RMS checked below 1e-2;
// about 3e-3 measured).  Per covered call: the call says it ran, every written value is finite, rows past T keep their NaN pattern, and a second
// run gives the same bits.  Formats: IQ4_XS, Q5_K, Q6_K, Q8_0, IQ4_NL (the dense types of the GGUF packs) and Q5_0, Q5_1, Q2_0 (the other types it takes); shapes of Qwen4-35B-A3B's
// projections, one token, a strided X, token counts around the tiles' edges.  The tile: a projection in the formats of the GGUF
// packs' large projections (IQ4_XS, Q5_K, Q8_0), N a multiple of 128 and K of 256, every weight row aligned to 16 bytes, runs on the dense kernel where i8_dense_rule.hpp finds it faster (CUDA;
// native_expert_i8_last_launch's tile 9); otherwise from 96 tokens on the experts' 128 x 128 tile (8), below on their small tiles (2-4), and where a
// block may have less shared memory than these need on a smaller one.  Not covered (false, nothing written): N not a multiple of 64, K not a multiple of 128,
// a K that splits a super-block, Q4_K, a type the kernel has no decoder for.
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/iq_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace k = strata::kernels;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

struct Fmt {
    int type, block_bytes, block_vals;
    int scale_at[2];   // byte offsets of the block's fp16 scales (-1: none)
    const char* name;
};
const Fmt kFmts[] = {
    {23, 136, 256, {0, -1}, "IQ4_XS"}, {13, 176, 256, {0, 2}, "Q5_K"}, {14, 210, 256, {208, -1}, "Q6_K"},
    {8, 34, 32, {0, -1}, "Q8_0"},      {20, 18, 32, {0, -1}, "IQ4_NL"},
    {6, 22, 32, {0, -1}, "Q5_0"},      {7, 24, 32, {0, 2}, "Q5_1"},     {42, 18, 64, {0, -1}, "Q2_0"},
};

// the shared memory a block may have, as native_dense_i8 sees it: the device's own limit (0) or a smaller device's
void set_smem_limit(size_t bytes) {
    const std::string v = std::to_string(bytes);
#ifdef _WIN32
    _putenv_s("STRATA_I8_SMEM_LIMIT", v.c_str());
#else
    setenv("STRATA_I8_SMEM_LIMIT", v.c_str(), 1);
#endif
}
constexpr int kExpertTile = 8, kDenseTile = 9;
// Both take up to ~55 KB of shared memory a block; a device that allows less (48 KB on Pascal) falls back to a smaller tile.
constexpr size_t kTileSmem = 56 * 1024;
bool tile_available(int tile) {
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
    if (tile == kDenseTile) return false;   // CUDA only
#endif
    return k::native_expert_i8_smem_limit() >= kTileSmem;
}

uint16_t sane_half(std::mt19937& rng) {   // 2^-10 .. 2^-6, either sign
    const uint32_t r = rng();
    return (uint16_t) (((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));
}

std::vector<uint8_t> random_blocks(const Fmt& f, int64_t N, int64_t K, std::mt19937& rng) {
    const size_t blocks = (size_t) (N * K / f.block_vals);
    std::vector<uint8_t> w(blocks * (size_t) f.block_bytes);
    for (auto& b : w) b = (uint8_t) (rng() & 0xff);
    for (size_t b = 0; b < blocks; ++b)
        for (int at : f.scale_at)
            if (at >= 0) { const uint16_t v = sane_half(rng); std::memcpy(&w[b * (size_t) f.block_bytes + (size_t) at], &v, 2); }
    return w;
}

void check(const Fmt& f, int64_t T, int64_t N, int64_t K, int64_t ldx, std::mt19937& rng, cudaStream_t s) {
    const auto wh = random_blocks(f, N, K, rng);
    std::vector<__half> xh((size_t) (T * ldx));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& v : xh) v = __float2half(2.0f * nd(rng));
    void* W = nullptr;
    uint16_t *X = nullptr, *Wf = nullptr;
    float* Y = nullptr;
    const int64_t pad_rows = 3;   // rows past T: must keep their NaN pattern
    ck(cudaMalloc(&W, wh.size()), "W");
    ck(cudaMalloc((void**) &X, xh.size() * 2), "X");
    ck(cudaMalloc((void**) &Wf, (size_t) (N * K) * 2), "Wf");
    ck(cudaMalloc((void**) &Y, (size_t) ((T + pad_rows) * N) * 4), "Y");
    void* scr = nullptr;
    ck(cudaMalloc(&scr, k::native_dense_i8_scratch_bytes(T, K)), "scratch");
    ck(cudaMemcpy(W, wh.data(), wh.size(), cudaMemcpyHostToDevice), "W copy");
    ck(cudaMemcpy(X, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice), "X copy");
    ck(cudaMemset(Y, 0xff, (size_t) ((T + pad_rows) * N) * 4), "Y NaN");
    // cudaMemcpy from pageable memory and cudaMemset may return before the device has finished, and the non-blocking stream s does not wait for them
    ck(cudaDeviceSynchronize(), "inputs in place");
    k::dequant_f16(f.type, W, 0, N, K, Wf, s);
    const bool ran = k::native_dense_i8(f.type, W, N, K, X, ldx, Y, T, scr, s);
    ck(cudaStreamSynchronize(s), "run");
    std::vector<float> y((size_t) ((T + pad_rows) * N)), y2(y.size());
    std::vector<__half> wf((size_t) (N * K));
    ck(cudaMemcpy(y.data(), Y, y.size() * 4, cudaMemcpyDeviceToHost), "Y back");
    ck(cudaMemcpy(wf.data(), Wf, wf.size() * 2, cudaMemcpyDeviceToHost), "Wf back");
    bool fail = !ran;
    if (!ran) std::printf("  %s T %lld N %lld K %lld ldx %lld: not run  FAIL\n", f.name, (long long) T, (long long) N, (long long) K, (long long) ldx);
    double se = 0, sr = 0;
    long long nonfinite = 0;
    std::vector<double> wd(wf.size());
    for (size_t i = 0; i < wf.size(); ++i) wd[i] = __half2float(wf[i]);
    for (int64_t t = 0; ran && t < T; ++t)
        for (int64_t n = 0; n < N; ++n) {
            double r = 0;
            const __half* xr = &xh[(size_t) (t * ldx)];
            const double* wr = &wd[(size_t) (n * K)];
            for (int64_t c = 0; c < K; ++c) r += wr[c] * (double) __half2float(xr[c]);
            const float v = y[(size_t) (t * N + n)];
            if (!std::isfinite(v)) { ++nonfinite; continue; }
            se += (v - r) * (v - r);
            sr += r * r;
        }
    uint32_t pat = 0;
    for (size_t i = (size_t) (T * N); i < y.size(); ++i) { std::memcpy(&pat, &y[i], 4); if (pat != 0xffffffffu) { fail = true; break; } }
    if (pat != 0xffffffffu && ran) std::printf("  rows past T were written  FAIL\n");
    const double rel = sr > 0 ? std::sqrt(se / sr) : 0.0;
    if (ran && nonfinite) { std::printf("  %lld values not finite  FAIL\n", nonfinite); fail = true; }
    if (ran && rel > 1e-2) { std::printf("  relative RMS %.3e > 1e-2  FAIL\n", rel); fail = true; }
    if (ran) {
        k::native_dense_i8(f.type, W, N, K, X, ldx, Y, T, scr, s);
        ck(cudaStreamSynchronize(s), "rerun");
        ck(cudaMemcpy(y2.data(), Y, y2.size() * 4, cudaMemcpyDeviceToHost), "Y2 back");
        if (std::memcmp(y.data(), y2.data(), (size_t) (T * N) * 4) != 0) { std::printf("  a second run gave other bits  FAIL\n"); fail = true; }
    }
    std::printf("%-7s T %5lld N %5lld K %5lld ldx %5lld: %s (relative RMS %.3e)\n", f.name, (long long) T, (long long) N, (long long) K, (long long) ldx,
                fail ? "FAIL" : "ok", rel);
    g_fail += fail;
    cudaFree(W); cudaFree(X); cudaFree(Wf); cudaFree(Y); cudaFree(scr);
}

// which kernel a projection of T tokens runs on, the weights `off` bytes past a 256-byte boundary; with a `limit` on a block's shared memory (bytes; 0: the
// device's own) whichever it is (want 0) must stay within it
void check_tile(const Fmt& f, int64_t T, int64_t N, int64_t K, size_t limit, int off, int want, cudaStream_t s) {
    if (want && !tile_available(want)) { std::printf("tile: %-7s skipped: tile %d does not run on this device\n", f.name, want); return; }
    uint8_t* W = nullptr;
    void* scr = nullptr;
    uint16_t* X = nullptr;
    float* Y = nullptr;
    const size_t wb = (size_t) (N * K / f.block_vals) * (size_t) f.block_bytes;
    ck(cudaMalloc((void**) &W, wb + 16), "W");
    ck(cudaMalloc((void**) &X, (size_t) (T * K) * 2), "X");
    ck(cudaMalloc((void**) &Y, (size_t) (T * N) * 4), "Y");
    ck(cudaMalloc(&scr, k::native_dense_i8_scratch_bytes(T, K)), "scratch");
    ck(cudaMemset(W, 0, wb + 16), "W");
    ck(cudaMemset(X, 0, (size_t) (T * K) * 2), "X");
    set_smem_limit(limit);
    const bool ran = k::native_dense_i8(f.type, W + off, N, K, X, K, Y, T, scr, s);
    set_smem_limit(0);
    ck(cudaStreamSynchronize(s), "tile run");
    const auto la = k::native_expert_i8_last_launch();
    const bool fail = !ran || (want && la.tile != want) || (limit && la.down_bytes > limit) || la.down_err != 0;
    std::printf("tile: %-7s T %lld N %lld K %lld limit %zu offset %d: tile %d (want %d), %zu bytes%s\n", f.name, (long long) T, (long long) N, (long long) K, limit, off,
                la.tile, want, la.down_bytes, fail ? "  FAIL" : "");
    g_fail += fail;
    cudaFree(W); cudaFree(X); cudaFree(Y); cudaFree(scr);
}

// The same weights at other addresses give the same bits on the experts' 128 x 128 tile: it reads IQ4_XS and Q8_0 with wide loads where the weights are
// aligned to 8 bytes, and 2 bytes at a time where they are not.
void check_weight_offsets(const Fmt& f, std::mt19937& rng, cudaStream_t s) {
    const int64_t T = 200, N = 2048, K = 1024;   // 4 super-blocks a row
    if (!tile_available(kExpertTile)) {
        std::printf("offset: %-7s skipped: not enough shared memory for tile 8\n", f.name);
        return;
    }
    const auto wh = random_blocks(f, N, K, rng);
    std::vector<__half> xh((size_t) (T * K));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& v : xh) v = __float2half(2.0f * nd(rng));
    uint8_t* W = nullptr;
    uint16_t* X = nullptr;
    float* Y = nullptr;
    void* scr = nullptr;
    ck(cudaMalloc((void**) &W, wh.size() + 16), "W");
    ck(cudaMalloc((void**) &X, xh.size() * 2), "X");
    ck(cudaMalloc((void**) &Y, (size_t) (T * N) * 4), "Y");
    ck(cudaMalloc(&scr, k::native_dense_i8_scratch_bytes(T, K)), "scratch");
    ck(cudaMemcpy(X, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice), "X copy");
    std::vector<float> y0((size_t) (T * N)), y(y0.size());
    const int first = 8;   // not aligned to 16 bytes: the dense kernel does not take it
    for (const int off : {first, 4, 12}) {
        ck(cudaMemcpy(W + off, wh.data(), wh.size(), cudaMemcpyHostToDevice), "W copy");
        ck(cudaMemset(Y, 0xff, y.size() * 4), "Y NaN");
        ck(cudaDeviceSynchronize(), "inputs in place");   // as in check()
        const bool ran = k::native_dense_i8(f.type, W + off, N, K, X, K, Y, T, scr, s) && k::native_expert_i8_last_launch().tile == kExpertTile;
        ck(cudaStreamSynchronize(s), "offset run");
        ck(cudaMemcpy((off == first ? y0 : y).data(), Y, y.size() * 4, cudaMemcpyDeviceToHost), "Y back");
        if (off == first && ran) continue;
        const bool fail = !ran || std::memcmp(y.data(), y0.data(), y.size() * 4) != 0;
        std::printf("offset: %-7s weights at +%d: %s\n", f.name, off, !ran ? "not run on tile 8  FAIL" : fail ? "other bits  FAIL" : "ok");
        g_fail += fail;
    }
    cudaFree(W); cudaFree(X); cudaFree(Y); cudaFree(scr);
}

// sum over a sub-block's 32 values of (its integer weights) x (a): the block's bytes decoded by the formats' definitions, its fp16 scales left out
long long integer_sum(int type, const uint8_t* b, int ib, const int* a) {
    static const int kIq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    long long qa = 0, sa = 0;
    if (type == 13) {   // Q5_K: d, dmin, 12 bytes of 6-bit scales and minimums (ggml's get_scale_min_k4), 32 bytes of fifth bits, 128 of nibbles
        const uint8_t* const sb = b + 4;
        const int sc = ib < 4 ? sb[ib] & 63 : (sb[ib + 4] & 15) | ((sb[ib - 4] >> 6) << 4);
        const int mn = ib < 4 ? sb[ib + 4] & 63 : (sb[ib + 4] >> 4) | ((sb[ib] >> 6) << 4);
        for (int i = 0; i < 32; ++i) {
            const int code = ((b[48 + 32 * (ib / 2) + i] >> (4 * (ib & 1))) & 15) | (((b[16 + i] >> ib) & 1) << 4);
            qa += code * a[i];
            sa += a[i];
        }
        return sc * qa - mn * sa;
    }
    if (type == 23) {   // IQ4_XS: d, 2 high bits a scale (16 bits), 4 low bits a scale (4 bytes), 16 code bytes a sub-block
        const int h = b[2] | (b[3] << 8);
        const int sc = (((b[4 + ib / 2] >> (4 * (ib & 1))) & 15) | (((h >> (2 * ib)) & 3) << 4)) - 32;
        for (int i = 0; i < 32; ++i) qa += kIq4nl[(b[8 + 16 * ib + i % 16] >> (i < 16 ? 0 : 4)) & 15] * a[i];
        return sc * qa;
    }
    for (int i = 0; i < 32; ++i) qa += (int8_t) b[2 + i] * a[i];   // Q8_0: d, 32 codes
    return qa;
}

// Bit for bit: every token has codes in one 32-value sub-block only, and all scales are powers of two, so each product is an integer below 2^24 times a
// power of two and every float step is exact.  The result must equal plain integer arithmetic on the block's bytes.  Rows 0..3 (every byte `extreme`)
// and tokens 0..15 (all activations 127) are the largest sums the format can give.
void check_exact(const Fmt& f, uint8_t extreme, int tile, std::mt19937& rng, cudaStream_t s) {
    const int64_t T = 400, N = 2048, K = 512;
    if (!tile_available(tile)) { std::printf("exact: %-7s skipped: tile %d does not run on this device\n", f.name, tile); return; }
    const int64_t blocks = K / f.block_vals, subs = K / 32;
    std::vector<uint8_t> wh((size_t) (N * blocks * f.block_bytes));
    for (auto& b : wh) b = (uint8_t) (rng() & 0xff);
    std::fill(wh.begin(), wh.begin() + (size_t) (4 * blocks * f.block_bytes), extreme);
    const uint16_t p4 = 0x2c00;   // 2^-4 as fp16: the block's scale and the scale of its minimums
    for (size_t b = 0; b < (size_t) (N * blocks); ++b)
        for (int at : f.scale_at)
            if (at >= 0) std::memcpy(&wh[b * (size_t) f.block_bytes + (size_t) at], &p4, 2);
    std::vector<int> a((size_t) (T * 32));
    std::vector<__half> xh((size_t) (T * K), __float2half(0.0f));
    for (int64_t t = 0; t < T; ++t)
        for (int64_t i = 0; i < 32; ++i) {
            const int v = t < 16 || i == 0 ? 127 : (int) (rng() % 255) - 127;   // one 127 a sub-block makes the quantizer's scale exactly 2^-7
            a[(size_t) (t * 32 + i)] = v;
            xh[(size_t) (t * K + (t % subs) * 32 + i)] = __float2half((float) v / 128.0f);
        }
    void* scr = nullptr;
    uint8_t* W = nullptr;
    uint16_t* X = nullptr;
    float* Y = nullptr;
    const int off = tile == kExpertTile && tile_available(kDenseTile) ? 8 : 0;   // the dense kernel takes weights aligned to 16 bytes only
    ck(cudaMalloc((void**) &W, wh.size() + 16), "W");
    ck(cudaMalloc((void**) &X, xh.size() * 2), "X");
    ck(cudaMalloc((void**) &Y, (size_t) (T * N) * 4), "Y");
    ck(cudaMalloc(&scr, k::native_dense_i8_scratch_bytes(T, K)), "scratch");
    ck(cudaMemcpy(W + off, wh.data(), wh.size(), cudaMemcpyHostToDevice), "W copy");
    ck(cudaMemcpy(X, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice), "X copy");
    ck(cudaDeviceSynchronize(), "inputs in place");   // as in check()
    const bool ran = k::native_dense_i8(f.type, W + off, N, K, X, K, Y, T, scr, s);
    const int got = k::native_expert_i8_last_launch().tile;
    ck(cudaStreamSynchronize(s), "exact run");
    std::vector<float> y((size_t) (T * N));
    ck(cudaMemcpy(y.data(), Y, y.size() * 4, cudaMemcpyDeviceToHost), "Y back");
    long long bad = 0;
    for (int64_t t = 0; t < T; ++t)
        for (int64_t n = 0; n < N; ++n) {
            const int64_t sub = t % subs, per = f.block_vals / 32;
            const uint8_t* const b = &wh[(size_t) ((n * blocks + sub / per) * f.block_bytes)];
            const float want = (float) ((double) integer_sum(f.type, b, (int) (sub % per), &a[(size_t) (t * 32)]) / 2048.0);   // 2^-4 x 2^-7
            if (y[(size_t) (t * N + n)] != want) ++bad;
        }
    const bool fail = !ran || got != tile || bad != 0;
    std::printf("exact: %-7s tile %d (want %d): %lld of %lld values differ from integer arithmetic%s\n", f.name, got, tile, bad, (long long) (T * N),
                fail ? "  FAIL" : "");
    g_fail += fail;
    cudaFree(W); cudaFree(X); cudaFree(Y); cudaFree(scr);
}

void check_refused(int type, int64_t N, int64_t K, const char* why, cudaStream_t s) {
    const int64_t T = 8;
    float* Y = nullptr;
    uint16_t* X = nullptr;
    void *W = nullptr, *scr = nullptr;
    ck(cudaMalloc((void**) &Y, (size_t) (T * N) * 4), "Y");
    ck(cudaMalloc((void**) &X, (size_t) (T * K) * 2), "X");
    ck(cudaMalloc(&W, (size_t) (N * K)), "W");   // a byte per value is more than any covered format reads
    ck(cudaMalloc(&scr, k::native_dense_i8_scratch_bytes(T, K)), "scratch");
    ck(cudaMemset(Y, 0xff, (size_t) (T * N) * 4), "Y NaN");
    ck(cudaMemset(X, 0, (size_t) (T * K) * 2), "X");
    ck(cudaMemset(W, 0, (size_t) (N * K)), "W");
    const bool sup = k::native_dense_i8_supported(type, N, K);
    const bool ran = k::native_dense_i8(type, W, N, K, X, K, Y, T, scr, s);
    ck(cudaStreamSynchronize(s), "refused run");
    std::vector<uint32_t> y((size_t) (T * N));
    ck(cudaMemcpy(y.data(), Y, y.size() * 4, cudaMemcpyDeviceToHost), "Y back");
    bool touched = false;
    for (uint32_t v : y) touched |= v != 0xffffffffu;
    const bool fail = sup || ran || touched;
    std::printf("refused: type %2d N %5lld K %5lld (%s): %s\n", type, (long long) N, (long long) K, why, fail ? "FAIL" : "ok");
    g_fail += fail;
    cudaFree(Y); cudaFree(X); cudaFree(W); cudaFree(scr);
}

}  // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) { std::printf("no GPU device: skipped\n"); return 77; }
    cudaStream_t s;
    ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
    std::mt19937 rng(20261209);
    set_smem_limit(0);
    for (const Fmt& f : kFmts) {
        check(f, 200, 2048, 2048, 2048, rng, s);   // a GDN / attention projection's shape, two tiles of rows
        check(f, 1, 512, 4096, 4096, rng, s);      // one token
        check(f, 37, 4096, 512, 512 + 64, rng, s); // a strided X, a part tile
    }
    check(kFmts[0], 130, 8192, 2048, 2048, rng, s);   // the GDN qkv's width
    for (const Fmt& f : kFmts) {
        if (f.type != 23 && f.type != 13 && f.type != 8) continue;   // IQ4_XS, Q5_K, Q8_0: the packs' large projections
        // token counts around the dense kernel's tiles (144 tokens for Q5_K, 192 for the others) and its warps' shares of them
        for (const int64_t T : {96, 144, 145, 192, 193, 385}) check(f, T, 2048, 512, 512, rng, s);
        check(f, 96, 128, 512, 512, rng, s);    // one row of blocks on the dense kernel
        for (const int64_t T : {1, 20, 33, 72, 95}) check(f, T, 2048, 512, 512, rng, s);   // under 96 tokens, where i8_dense_rule.hpp picks either kernel
        check(f, 200, 256, 512, 512, rng, s);   // few outputs: Q5_K on the dense kernel, the others on the experts'
        check(f, 200, 2048, 8192, 8192 + 32, rng, s);   // the hyper-connection down's length, a strided X
        check(f, 200, 4096, 256, 256, rng, s);         // the hyper-connection up's, one super-block a row
        check_tile(f, 200, 2048, 2048, 0, 0, kDenseTile, s);
        check_tile(f, 96, 128, 512, 0, 0, kDenseTile, s);
        check_tile(f, 95, 128, 512, 0, 0, 4, s);
        check_tile(f, 20, 2048, 512, 0, 0, kDenseTile, s);
        check_tile(f, 8, 2048, 512, 0, 0, f.type == 13 ? kDenseTile : 2, s);   // IQ4_XS and Q8_0 keep the small tile below 20 tokens
        check_tile(f, 200, 2048, 8192, 0, 0, kDenseTile, s);
        check_tile(f, 200, 256, 512, 0, 0, f.type == 13 ? kDenseTile : kExpertTile, s);   // few outputs: i8_dense_rule.hpp
        check_tile(f, 96, 128, 256, 0, 0, f.type == 23 ? kExpertTile : kDenseTile, s);   // an IQ4_XS row of one block is 136 bytes: not 16-byte aligned
        check_tile(f, 200, 2048, 2048, 48 * 1024, 0, 0, s);
        check_tile(f, 200, 2048, 2048, 0, 8, kExpertTile, s);
        if (f.type != 13) check_weight_offsets(f, rng, s);   // (Q5_K's wide loads need 16 bytes: the dense kernel's case)
        for (const int tile : {kExpertTile, kDenseTile}) check_exact(f, f.type == 13 ? 0xff : f.type == 8 ? 0x80 : 0x00, tile, rng, s);
    }
    check_tile(kFmts[3], 200, 2048, 2048 + 128, 0, 0, kExpertTile, s);   // Q8_0, K not a multiple of 256
    check_refused(23, 2048 + 32, 2048, "N not a multiple of 64", s);
    check_refused(8, 2048, 2048 + 32, "K not a multiple of 128", s);
    check_refused(23, 2048, 2048 + 128, "K splits a 256-value super-block", s);
    check_refused(12, 2048, 2048, "Q4_K", s);
    check_refused(2, 2048, 2048, "Q4_0: no decoder", s);
    // formats the experts' down kernel reads and the dense call has no case for
    for (const int t : {10, 11, 16, 17, 18, 21, 22}) check_refused(t, 2048, 2048, "a down type of the experts only", s);
    std::printf("native_dense_i8_parity: %s\n", g_fail ? "FAILED" : "all ok");
    return g_fail ? 1 : 0;
}
