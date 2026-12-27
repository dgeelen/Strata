// src/kernels/fused_gr_iq4xs_parity.cpp - the hyper-connection read of fused_gr_iq4xs.hpp, on IQ4_XS and on Q8_0
// projections, against the formulas of fused_gr.hpp in double precision on the CPU, which decodes the blocks by ggml's reference.  Every
// output is compared: lo, rs, inject, mixed, the in-place R and the q8_1 image.
//
//     fused_gr_iq4xs_parity                     rc 77 (skipped) when the build has no such read
//     fused_gr_iq4xs_parity --bench [iters]     its time on cold weights beside the usual Q8_0 read's (two stamps included)
#include <cuda_runtime.h>   // first: verify_kernels.hpp uses cudaEvent_t without including it

#include "strata/core/geometry.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/fused_gr_iq4xs.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace K = strata::kernels;

namespace {
const int N = (int) strata::core::kCompiledGeometry.n_embd, HC = (int) strata::core::kCompiledGeometry.hc;
const int LR = (int) strata::core::kCompiledGeometry.hc_lr, D = N * HC;
constexpr double kValues[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

void ok(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}
double half(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const double v = e ? std::ldexp(1024.0 + m, e - 25) : std::ldexp((double) m, -24);
    return h & 0x8000 ? -v : v;
}
float bf16(uint16_t b) { const uint32_t u = (uint32_t) b << 16; float f; std::memcpy(&f, &u, 4); return f; }

constexpr int IQ4_XS = 23, Q8_0 = 8;
const char* name(int type) { return type == Q8_0 ? "Q8_0" : "IQ4_XS"; }

// Random blocks: every code and every 6-bit scale occurs; d is a power of two times 1 .. 2, positive or negative
std::vector<uint8_t> random_blocks(std::mt19937& rng, int type, size_t values, int exponent) {
    const size_t block = type == Q8_0 ? 34 : 136;
    std::vector<uint8_t> b(values / (type == Q8_0 ? 32 : 256) * block);
    for (auto& x : b) x = (uint8_t) rng();
    for (size_t i = 0; i < b.size(); i += block) {
        const uint16_t d = (uint16_t) ((rng() & 0x83ff) | (unsigned) (exponent + 15) << 10);
        std::memcpy(&b[i], &d, 2);
    }
    return b;
}
double value(const std::vector<uint8_t>& w, int type, size_t i) {   // ggml's dequantize_row_q8_0 / _iq4_xs, one value
    if (type == Q8_0) {
        uint16_t h;
        std::memcpy(&h, &w[i / 32 * 34], 2);
        return half(h) * (int8_t) w[i / 32 * 34 + 2 + i % 32];
    }
    const uint8_t* b = &w[i / 256 * 136];
    const int j = (int) (i % 256), sub = j / 32;
    uint16_t d, h;
    std::memcpy(&d, b, 2); std::memcpy(&h, b + 2, 2);
    const int ls = ((b[4 + sub / 2] >> (4 * (sub % 2))) & 15) | (((h >> (2 * sub)) & 3) << 4);
    const int code = (b[8 + sub * 16 + j % 16] >> (j % 32 < 16 ? 0 : 4)) & 15;   // a byte holds values j and j + 16 of its 32
    return half(d) * (ls - 32) * kValues[code];
}

template <class T> T* upload(const std::vector<T>& v) {
    T* p = nullptr;
    ok(cudaMalloc((void**) &p, v.size() * sizeof(T)), "alloc");
    ok(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return p;
}
template <class T> std::vector<T> download(const T* p, size_t n) {
    std::vector<T> v(n);
    ok(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return v;
}

constexpr int kGuard = 4096;
constexpr int kWindows[] = {1, 2, 3, 4, 5, 6, 7, 8, 12};   // 12 (builds with wide windows): read in slices

enum Inject { NONE, BF16, Q8 };   // the inject rows' format

struct Case {
    int type;
    std::vector<float> R, bo, inj, wn;
    std::vector<uint16_t> wi;
    std::vector<uint8_t> wd, wu, wiq;
    float *dR, *dbo, *dinj, *dwn, *scratch, *lo, *rs, *io, *mix;
    uint16_t* dwi;
    uint8_t *dwd, *dwu, *dwiq, *image;
    Case(int type_, int T) : type(type_) {
        std::mt19937 rng(11);
        std::normal_distribution<float> nd(0.f, 1.f);
        auto fill = [&](std::vector<float>& v, size_t n, float mean, float dev) { v.resize(n); for (auto& x : v) x = mean + dev * nd(rng); };
        fill(R, (size_t) T * D, 0, 1); fill(bo, (size_t) T * N, 0, 0.5f); fill(inj, (size_t) T * HC, 0, 2); fill(wn, D, 1, 0.3f);
        wi.resize((size_t) HC * D);
        for (auto& x : wi) { const float f = 0.02f * nd(rng); uint32_t u; std::memcpy(&u, &f, 4); x = (uint16_t) (u >> 16); }
        const int e = type == Q8_0 ? -10 : -14;   // the scale bits of IQ4_XS add up to 5 more
        wd = random_blocks(rng, type, (size_t) LR * D, e); wu = random_blocks(rng, type, (size_t) D * LR, e + 1);
        wiq = random_blocks(rng, Q8_0, (size_t) HC * D, -12); dwiq = upload(wiq);
        dR = upload(R); dbo = upload(bo); dinj = upload(inj); dwn = upload(wn); dwi = upload(wi); dwd = upload(wd); dwu = upload(wu);
        // exactly the room the engine gives a window, then a guard that must stay as it is
        std::vector<float> room((size_t) T * (D + K::kFusedGrScratchPad) + kGuard, NAN);
        std::fill(room.end() - kGuard, room.end(), 42.0f);
        scratch = upload(room); lo = upload(std::vector<float>((size_t) T * LR, NAN)); mix = upload(std::vector<float>((size_t) T * N, NAN));
        rs = upload(std::vector<float>((size_t) T * HC, NAN)); io = upload(std::vector<float>((size_t) T * HC, NAN));
        image = upload(std::vector<uint8_t>((size_t) T * (N / 32) * 36, 0xff));
    }
    ~Case() { for (void* p : {(void*) dR, (void*) dbo, (void*) dinj, (void*) dwn, (void*) dwi, (void*) dwd, (void*) dwu, (void*) dwiq, (void*) scratch, (void*) lo, (void*) mix, (void*) rs, (void*) io, (void*) image}) cudaFree(p); }
    void args(K::FusedGrArgs* a, int T, bool apply, Inject inject) const {
        for (int t = 0; t < T; ++t) {
            a[t] = K::FusedGrArgs();
            a[t].R = a[t].R_out = dR + (size_t) t * D; a[t].apply = apply;
            a[t].bo_prev = dbo + (size_t) t * N; a[t].inj_prev = dinj + (size_t) t * HC;
            a[t].q8_type = type; a[t].q8_ahead = true; a[t].w_norm = dwn; a[t].q8_down = dwd; a[t].q8_up = dwu; a[t].w_inject = inject ? dwi : nullptr;   // as the engine does: with Q8_0 rows the BF16 ones may be there too
            a[t].q8_inject = inject == Q8 ? dwiq : nullptr;
            a[t].lo = lo + (size_t) t * LR; a[t].rs = rs + (size_t) t * HC; a[t].inject_out = io + (size_t) t * HC;
            a[t].mixed = mix + (size_t) t * N; a[t].q8_mixed = image + (size_t) t * (N / 32) * 36;
        }
    }
};

// relative RMS difference; NaN (an output not written) fails every comparison with it
double rms(const std::vector<float>& got, const std::vector<double>& want) {
    double n = 0, d = 0;
    for (size_t i = 0; i < want.size(); ++i) { n += (got[i] - want[i]) * (got[i] - want[i]); d += want[i] * want[i]; }
    return std::sqrt(n / d);
}

int parity(int type) {
    int checks = 0, failed = 0;
    cudaStream_t s;
    ok(cudaStreamCreate(&s), "stream");
    auto check = [&](const char* what, int T, bool apply, int inject, double err, double limit) {
        ++checks;
        if (!(err <= limit)) { ++failed; std::printf("FAIL %s: %s, %d tokens, apply %d, inject %d: %.3g (limit %.1g)\n", name(type), what, T, apply, inject, err, limit); }
    };
    {   // the reference decoder below against the engine's own, which the real models run on: both could share a mistake with the kernel
        const Case x(type, 1);
        const size_t n = (size_t) LR * D;
        uint16_t* d = upload(std::vector<uint16_t>(n));
        if (type == Q8_0) K::fused_gr_dequant_q8_0(x.dwd, d, (int64_t) n / 32, s);
        else K::dequant_bf16(IQ4_XS, x.dwd, 0, LR, D, d, s);
        ok(cudaStreamSynchronize(s), "dequantize");
        const auto got = download(d, n);
        std::vector<float> f(n);
        std::vector<double> want(n);
        for (size_t i = 0; i < n; ++i) { f[i] = bf16(got[i]); want[i] = value(x.wd, type, i); }
        check("the reference decoder", 0, false, NONE, rms(f, want), 0.004);   // BF16 keeps 8 bits
        cudaFree(d);
    }
    for (const int T : kWindows) if (T <= K::kFusedGrWideT) for (const bool apply : {false, true}) for (const Inject inject : {NONE, BF16, Q8}) {
        Case x(type, T);
        K::FusedGrArgs a[K::kFusedGrWideT];
        x.args(a, T, apply, inject);
        if (!K::fused_gr_read_multi(a, T, x.scratch, s)) { std::printf("FAIL %s: no q8_1 image, %d tokens\n", name(type), T); ++failed; }
        ok(cudaStreamSynchronize(s), "the read");
        std::vector<double> R((size_t) T * D), rs((size_t) T * HC), lo((size_t) T * LR), io((size_t) T * HC), mix((size_t) T * N);
        std::vector<double> wd((size_t) LR * D), wu((size_t) D * LR);
        for (size_t i = 0; i < wd.size(); ++i) { wd[i] = value(x.wd, type, i); wu[i] = value(x.wu, type, i); }
        for (int t = 0; t < T; ++t) {
            std::vector<double> xn(D);
            for (int c = 0; c < HC; ++c) {
                const double g = apply ? 2 / (1 + std::exp(-(double) x.inj[t * HC + c] / HC)) : 0;
                double ss = 0;
                for (int i = 0; i < N; ++i) {
                    double& r = R[(size_t) t * D + c * N + i];
                    r = x.R[(size_t) t * D + c * N + i] + g * x.bo[(size_t) t * N + i];
                    ss += r * r;
                }
                rs[t * HC + c] = 1 / std::sqrt(ss / N + a[0].eps);
                for (int i = 0; i < N; ++i) xn[c * N + i] = R[(size_t) t * D + c * N + i] * x.wn[c * N + i] * rs[t * HC + c];
            }
            for (int k = 0; k < LR; ++k) {
                double v = 0;
                for (int i = 0; i < D; ++i) v += wd[(size_t) k * D + i] * xn[i];
                v /= HC;
                lo[t * LR + k] = v / (1 + std::exp(-v));
            }
            for (int c = 0; c < HC; ++c) { double v = 0; for (int i = 0; i < D; ++i) v += (inject == Q8 ? value(x.wiq, Q8_0, (size_t) c * D + i) : bf16(x.wi[(size_t) c * D + i])) * xn[i]; io[t * HC + c] = v; }
            for (int i = 0; i < D; ++i) {
                double v = 0;
                for (int k = 0; k < LR; ++k) v += wu[(size_t) i * LR + k] * lo[t * LR + k];
                mix[(size_t) t * N + i % N] += xn[i] / (1 + std::exp(-v)) / HC;
            }
        }
        const auto guard = download(x.scratch + (size_t) T * (D + K::kFusedGrScratchPad), kGuard);
        check("room behind the scratch", T, apply, inject, std::all_of(guard.begin(), guard.end(), [](float f) { return f == 42.0f; }) ? 0 : 1, 0);
        const auto got = download(x.mix, (size_t) T * N);
        if (type == Q8_0 && T <= K::kFusedGrMaxT) {   // q8_ahead reaches the read under test: that read's own bits, and not the usual one's
            for (const bool usual : {false, true}) {
                Case y(type, T);
                y.args(a, T, apply, inject);
                for (int t = 0; t < T; ++t) a[t].q8_ahead = false;
                if (usual) K::fused_gr_read_multi(a, T, y.scratch, s); else K::fused_gr_read_iq4xs(a, T, y.scratch, s);
                ok(cudaStreamSynchronize(s), "the read to compare with");
                const bool same = download(y.mix, (size_t) T * N) == got;
                check(usual ? "other bits than the usual read's" : "the bits of fused_gr_read_iq4xs", T, apply, inject, same == usual, 0);
            }
        }
        check("rs", T, apply, inject, rms(download(x.rs, (size_t) T * HC), rs), 1e-6);
        check("lo", T, apply, inject, rms(download(x.lo, (size_t) T * LR), lo), 1e-5);
        check("mixed", T, apply, inject, rms(got, mix), 1e-5);
        check("R", T, apply, inject, rms(download(x.dR, (size_t) T * D), R), 1e-6);
        const auto gi = download(x.io, (size_t) T * HC);
        if (inject) check("inject", T, apply, inject, rms(gi, io), 1e-5);
        else check("inject left alone", T, apply, inject, std::all_of(gi.begin(), gi.end(), [](float f) { return std::isnan(f); }) ? 0 : 1, 0);
        // the image against its own definition: d = amax / 127 (fp16), codes within half a step of mixed / d, the sum of the values
        const auto im = download(x.image, (size_t) T * (N / 32) * 36);
        double worst = 0, sums = 0;
        for (int g = 0; g < T * N / 32; ++g) {
            uint16_t h[2]; std::memcpy(h, &im[(size_t) g * 36], 4);
            double amax = 0, sum = 0;
            for (int j = 0; j < 32; ++j) { amax = std::fmax(amax, std::fabs(got[g * 32 + j])); sum += got[g * 32 + j]; }
            for (int j = 0; j < 32; ++j) worst = std::fmax(worst, std::fabs((double) (int8_t) im[(size_t) g * 36 + 4 + j] - got[g * 32 + j] / (amax / 127)));
            sums = std::fmax(sums, std::fmax(std::fabs(half(h[0]) - amax / 127) / (amax / 127), std::fabs(half(h[1]) - sum) / amax));
        }
        check("q8_1 codes", T, apply, inject, worst, 0.501);
        check("q8_1 scale and sum", T, apply, inject, sums, 0.02);
    }
    {   // the image byte for byte against the separate quantizer's.  A different division shows in about one code in 10^6
        // (q8_1_finite.hpp), so many reads: each adds bo to R once more, so no two give the same values.
        constexpr int T = K::kFusedGrMaxT, kReads = 1200;
        Case x(type, T);
        K::FusedGrArgs a[T];
        x.args(a, T, true, NONE);
        const size_t bytes = (size_t) T * (N / 32) * 36;
        uint8_t* want = upload(std::vector<uint8_t>(bytes, 0));
        int differ = 0;
        for (int i = 0; i < kReads; ++i) {
            K::fused_gr_read_multi(a, T, x.scratch, s);
            K::native_quantize_q8_1(x.mix, want, N, T, s);
            ok(cudaStreamSynchronize(s), "the image");
            const auto u = download(x.image, bytes), v = download(want, bytes);
            for (size_t j = 0; j < bytes; ++j) differ += u[j] != v[j];
        }
        check("bytes of the q8_1 image unlike native_quantize_q8_1's", T, true, NONE, differ, 0);
        cudaFree(want);
    }
    std::printf("fused_gr_iq4xs_parity %s: %d checks, %d failed\n", name(type), checks, failed);
    return failed;
}

void bench(int iters) {
    constexpr int kSets = 80;   // more weights than the card's cache holds, as the layers of a model
    const int Tm = K::kFusedGrMaxT;
    const Case xi(IQ4_XS, Tm), xq(Q8_0, Tm);
    std::vector<uint8_t*> w[2][2];
    for (int c = 0; c < kSets; ++c) for (int q = 0; q < 2; ++q) { const Case& x = q ? xq : xi; w[q][0].push_back(upload(x.wd)); w[q][1].push_back(upload(x.wu)); }
    unsigned* cnt = upload(std::vector<unsigned>(N / 32, 0));
    cudaStream_t s;
    ok(cudaStreamCreate(&s), "stream");
    std::vector<unsigned long long> host((size_t) iters * 3);
    unsigned long long* dev = upload(host);
    for (int T = 1; T <= Tm; ++T) for (int f = 0; f < 3; ++f) {   // f 2: the usual Q8_0 read
        const int q = f > 0;
        const Case& x = q ? xq : xi;
        double best[2] = {1e9, 1e9};
        for (int rep = 0; rep < 4; ++rep) {
            for (int i = 0; i < iters; ++i) {
                K::FusedGrArgs a[K::kFusedGrMaxT];
                x.args(a, T, true, BF16);
                for (int t = 0; t < T; ++t) a[t].q8_ahead = f < 2;
                for (int t = 0; t < T; ++t) { a[t].q8_down = w[q][0][i % kSets]; a[t].q8_up = w[q][1][i % kSets]; a[t].q8_cnt = cnt; }
                K::fused_gr_read_multi(a, T, x.scratch, s, dev, i * 3);
                K::gpu_stamp(dev, i * 3 + 2, s);
            }
            ok(cudaStreamSynchronize(s), "bench");
            host = download(dev, host.size());
            for (int k = 0; k < 2; ++k) {
                std::vector<double> v;
                for (int i = 0; i < iters; ++i) v.push_back((double) (host[i * 3 + k + 1] - host[i * 3 + k]) / 1e3);
                std::nth_element(v.begin(), v.begin() + iters / 2, v.end());
                best[k] = std::fmin(best[k], v[iters / 2]);
            }
        }
        std::printf("%s, %d tokens: down %5.1f us, up %5.1f us\n", f == 0 ? "IQ4_XS     " : f == 1 ? "Q8_0, ahead" : "Q8_0, usual", T, best[0], best[1]);
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (!K::fused_gr_iq4xs_supported(N, HC, LR)) { std::printf("skipped: no such read for this geometry\n"); return 77; }
    if (argc > 1 && std::string(argv[1]) == "--bench") { bench(argc > 2 ? std::atoi(argv[2]) : 400); return 0; }
    return parity(IQ4_XS) + parity(Q8_0) ? 1 : 0;
}
