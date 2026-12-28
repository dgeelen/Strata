// src/kernels/qsa_walk_attn_parity.cpp - STRATA_ATTN_WALK's kernel (qsa_walk_attn.hpp) against the same attention in FP64
// on the CPU (GPU, synthetic, no model).  The kernel rounds the query to int8, so the CPU does too, with the same FP32
// steps; what is left is the FP32 rounding of the rest.  One case more leaves the CPU's query as it is, to bound what the
// rounding to int8 costs, and compares with qsa_decode_attn_batch, whose place the kernel takes.
//
// Every case holds positions of many widths side by side, among them 0, 1 and the sizes around a multiple of 64.  The
// cases differ in what the softmax meets on its way through the cells: scores of one size, a largest score that rises in
// steps from one 64 to the next, one that falls, pages without a row, and a first 64 without a single live cell.
#include "strata/kernels/qsa_walk_attn.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_walk_attn_parity: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}
template <typename T> struct Buf {
    T* p = nullptr;
    size_t n = 0;
    explicit Buf(size_t count) : n(count) { ck(cudaMalloc((void**) &p, n * sizeof(T)), "cudaMalloc"); }
    explicit Buf(const std::vector<T>& h) : Buf(h.size()) { ck(cudaMemcpy(p, h.data(), n * sizeof(T), cudaMemcpyHostToDevice), "upload"); }
    ~Buf() { cudaFree(p); }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
};

constexpr int64_t kCells = 4096;
enum class Scores { Even, Rising, Falling };
struct Case {
    const char* name;
    Scores scores;
    bool dead_pages;   // some pages, and all cells of the first 64, have no row
    int64_t cap;
};

// 2^-6 to 2^-5 in fp16
uint16_t scale_bits(uint32_t r) { return (uint16_t) ((9u << 10) | (r & 0x3FFu)); }
double scale_of(uint16_t b) { return std::ldexp(1.0 + (b & 0x3FF) / 1024.0, (b >> 10) - 15); }

bool run(const Case& c, bool round_query, double limit, std::mt19937& rng) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t D = s.head_dim, NK = s.n_head_kv, NH = s.n_head, G = NH / NK, PS = s.page_size, pages = kCells / PS;
    std::vector<int32_t> table((size_t) pages);
    for (int64_t i = 0; i < pages; ++i) table[(size_t) i] = (int32_t) i;
    std::shuffle(table.begin(), table.end(), rng);
    const int64_t dead_cells = std::max<int64_t>(64, PS);   // whole pages
    if (c.dead_pages) {
        for (auto& p : table) if (rng() % 8 == 0) p = -1;
        for (int64_t i = 0; i < dead_cells / PS; ++i) table[(size_t) i] = -1;
    }
    const size_t rows = (size_t) (pages * NK * PS);
    std::vector<int8_t> kq(rows * (size_t) D), vq(kq.size());
    for (auto& x : kq) x = (int8_t) ((int) (rng() % 255u) - 127);
    for (auto& x : vq) x = (int8_t) ((int) (rng() % 255u) - 127);
    std::vector<uint16_t> ks(rows * (size_t) (D / 64)), vs(ks.size());
    for (auto& x : ks) x = scale_bits(rng());
    for (auto& x : vs) x = scale_bits(rng());

    std::vector<int32_t> widths;
    for (int32_t w : {0, 1, 63, 64, 65, 127, 128, 129, 191, 1000, 2047, 2048, 2049, 2051, 2112}) widths.push_back(std::min<int32_t>(w, (int32_t) c.cap));
    while ((int64_t) widths.size() < k::kWalkAttnMin + 5) widths.push_back((int32_t) (rng() % (uint32_t) (c.cap + 1)));
    const int64_t T = (int64_t) widths.size();
    std::vector<int32_t> ids((size_t) (T * c.cap)), steps((size_t) (T * k::kStepCount), 0);
    std::vector<float> q((size_t) (T * NH * D));
    std::normal_distribution<float> nd;
    for (auto& x : q) x = nd(rng);
    std::fill(q.begin() + 64, q.begin() + 128, 0.0f);                                  // 64 dimensions of zeros: no scale to divide by
    std::fill(q.begin() + 3 * NH * D, q.begin() + (3 * NH + 1) * D, 0.0f);             // and a whole head: every cell weighs the same
    for (int64_t t = 0; t < T; ++t) {
        steps[(size_t) (t * k::kStepCount + k::kStepWidth)] = widths[(size_t) t];
        int32_t* id = ids.data() + t * c.cap;
        for (int64_t j = 0; j < c.cap; ++j) id[j] = c.dead_pages && j < 64 ? (int32_t) j : (int32_t) (rng() % (uint32_t) kCells);
        std::sort(id, id + widths[(size_t) t]);
        if (c.scores == Scores::Even) continue;
        // head 0's query points along one direction, and the cells are ordered by their score for it
        std::vector<std::pair<double, int32_t>> by((size_t) widths[(size_t) t]);
        for (size_t j = 0; j < by.size(); ++j) {
            const int64_t page = table[(size_t) (id[j] / PS)];
            double v = 0;
            if (page >= 0) for (int64_t d = 0; d < D; ++d) v += q[(size_t) (t * NH * D + d)] * kq[(size_t) ((page * NK * PS + id[j] % PS) * D + d)];
            by[j] = {c.scores == Scores::Rising ? v : -v, id[j]};
        }
        std::sort(by.begin(), by.end());
        for (size_t j = 0; j < by.size(); ++j) id[j] = by[j].second;
        for (int64_t i = 0; i < NH * D; ++i) q[(size_t) (t * NH * D + i)] *= 8.0f;   // scores tens apart
    }

    std::vector<double> qref(q.begin(), q.end());   // the query the CPU uses
    if (round_query)
        for (size_t g = 0; g < q.size(); g += 64) {
            float top = 0;
            for (size_t i = g; i < g + 64; ++i) top = std::max(top, std::fabs(q[i]));
            const float inv = top > 0 ? 127.0f / top : 0.0f;
            for (size_t i = g; i < g + 64; ++i) qref[i] = (double) (std::fmaf(q[i], inv, 12582912.0f) - 12582912.0f) * top / 127.0;
        }

    std::vector<double> want((size_t) (T * NH * D), 0.0);
    std::vector<double> size((size_t) (T * NH), 0.0);   // the largest |value| a head's result is made of: what an error is measured against
    for (int64_t t = 0; t < T; ++t)
        for (int64_t h = 0; h < NH; ++h) {
            const double* qh = qref.data() + (t * NH + h) * D;
            double* out = want.data() + (t * NH + h) * D;
            std::vector<double> sc((size_t) widths[(size_t) t], -INFINITY);
            std::vector<int64_t> row(sc.size(), -1);
            double top = -INFINITY, sum = 0;
            for (size_t j = 0; j < sc.size(); ++j) {
                const int32_t cell = ids[(size_t) (t * c.cap) + j];
                const int64_t page = table[(size_t) (cell / PS)];
                if (page < 0) continue;
                row[j] = (page * NK + h / G) * PS + cell % PS;
                double v = 0;
                for (int64_t g = 0; g < D / 64; ++g) {
                    double sum64 = 0;
                    for (int64_t d = 64 * g; d < 64 * (g + 1); ++d) sum64 += qh[d] * kq[(size_t) (row[j] * D + d)];
                    v += sum64 * scale_of(ks[(size_t) (row[j] * (D / 64) + g)]);
                }
                sc[j] = v / std::sqrt((double) D);
                top = std::max(top, sc[j]);
            }
            for (size_t j = 0; j < sc.size(); ++j) {
                if (row[j] < 0) continue;
                const double w = std::exp(sc[j] - top);
                sum += w;
                for (int64_t g = 0; g < D / 64; ++g) {
                    const double ws = w * scale_of(vs[(size_t) (row[j] * (D / 64) + g)]);
                    for (int64_t d = 64 * g; d < 64 * (g + 1); ++d) out[d] += ws * vq[(size_t) (row[j] * D + d)];
                }
            }
            if (sum > 0) { for (int64_t d = 0; d < D; ++d) out[d] /= sum; size[(size_t) (t * NH + h)] = 4.0; }
        }

    Buf<int32_t> dtable(table), dids(ids), dsteps(steps);
    Buf<int8_t> dk(kq), dv(vq);
    Buf<uint16_t> dks(ks), dvs(vs);
    Buf<float> dq(q), dout(want.size() + 256);
    ck(cudaMemset(dout.p, 0x7F, dout.n * 4), "fill");
    k::QsaAttnPools pools;
    pools.k_q = dk.p; pools.v_q = dv.p; pools.k_scale = dks.p; pools.v_scale = dvs.p; pools.page_table = dtable.p;
    if (!k::qsa_walk_attn_batch(dq.p, pools, dids.p, dsteps.p, c.cap, s, dout.p, T, nullptr)) {
        std::printf("FAIL %s: declined\n", c.name);
        return false;
    }
    ck(cudaDeviceSynchronize(), "kernel");
    std::vector<float> got(dout.n);
    ck(cudaMemcpy(got.data(), dout.p, dout.n * 4, cudaMemcpyDeviceToHost), "read");
    if (!round_query) {
        Buf<float> scratch((size_t) k::qsa_decode_attn_scratch_floats(c.cap, s) * 8), dold(want.size());
        for (int64_t t = 0; t < T; t += 8)
            k::qsa_decode_attn_batch(dq.p + t * NH * D, pools, dids.p + t * c.cap, dsteps.p + t * k::kStepCount, c.cap, s, scratch.p, dold.p + t * NH * D, std::min<int64_t>(8, T - t), nullptr);
        ck(cudaDeviceSynchronize(), "decode kernels");
        std::vector<float> old(want.size());
        ck(cudaMemcpy(old.data(), dold.p, old.size() * 4, cudaMemcpyDeviceToHost), "read the decode kernels' output");
        double most = 0;
        for (size_t i = 0; i < old.size(); ++i) { const double e = std::fabs(got[i] - old[i]) / 4.0; if (!(e <= most)) most = e; }
        std::printf("%s %s, against the decode kernels: largest difference %.2e (limit %.0e)\n", most <= limit ? "ok  " : "FAIL", c.name, most, limit);
        if (!(most <= limit)) return false;
    }
    double worst = 0;
    int64_t at = 0;
    bool ok = true;
    for (size_t i = 0; i < want.size(); ++i) {
        const double sz = size[i / (size_t) D];
        const double e = sz > 0 ? std::fabs(got[i] - want[i]) / sz : got[i] == 0.0f ? 0.0 : INFINITY;   // no live cell: exactly 0
        if (!(e <= worst)) { worst = e; at = (int64_t) i; }
    }
    if (!(worst <= limit)) ok = false;
    for (size_t i = want.size(); i < got.size(); ++i) {
        uint32_t b;
        std::memcpy(&b, &got[i], 4);
        if (b != 0x7F7F7F7Fu) { std::printf("  wrote past the last position\n"); ok = false; break; }
    }
    std::printf("%s %s, %s, cap %lld: largest error %.2e of the values' size (limit %.0e), at position %lld (width %d) head %lld\n", ok ? "ok  " : "FAIL",
                c.name, round_query ? "int8 query" : "exact query", (long long) c.cap, worst, limit, (long long) (at / (NH * D)), widths[(size_t) (at / (NH * D))], (long long) (at / D % NH));
    return ok;
}

bool refusals() {
    const k::QsaShapes s = k::qsa_real_shapes();
    k::QsaAttnPools none;   // no int8 pools
    Buf<float> x(16);
    Buf<int32_t> i(16);
    Buf<int8_t> c(16);
    Buf<uint16_t> h(16);
    k::QsaAttnPools good;
    good.k_q = good.v_q = c.p; good.k_scale = good.v_scale = h.p; good.page_table = i.p;
    bool ok = true;
    const auto expect = [&](const char* what, bool took) { if (took) { std::printf("FAIL: accepted %s\n", what); ok = false; } };
    expect("too few positions", k::qsa_walk_attn_batch(x.p, good, i.p, i.p, 64, s, x.p, k::kWalkAttnMin - 1, nullptr));
    expect("pools that are not int8", k::qsa_walk_attn_batch(x.p, none, i.p, i.p, 64, s, x.p, k::kWalkAttnMin, nullptr));
    k::QsaAttnPools q4 = good;
    q4.k_q4 = (const uint8_t*) c.p;
    const auto refuse = [&](const char* what, const k::QsaAttnPools& p, const k::QsaShapes& shape) {
        expect(what, k::qsa_walk_attn_batch(x.p, p, i.p, i.p, 64, shape, x.p, k::kWalkAttnMin, nullptr));
    };
    refuse("q4 keys", q4, s);
    q4 = good;
    q4.v_q4 = (const uint8_t*) c.p;
    refuse("q4 values", q4, s);
    k::QsaAttnPools bare = good;
    bare.v_q = nullptr;
    refuse("no value codes", bare, s);
    bare = good; bare.k_scale = nullptr;
    refuse("no key scales", bare, s);
    bare = good; bare.v_scale = nullptr;
    refuse("no value scales", bare, s);
    bare = good; bare.page_table = nullptr;
    refuse("no page table", bare, s);
    k::QsaShapes other = s;
    other.head_dim = 128;
    refuse("another head size", good, other);
    other = s;
    other.n_head = 12 * s.n_head_kv;
    refuse("12 query heads a KV head", good, other);
    std::printf("%s refusals\n", ok ? "ok  " : "FAIL");
    return ok;
}
}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) { std::puts("SKIP: no GPU"); return 77; }
    const k::QsaShapes s = k::qsa_real_shapes();
    if (s.n_head != 8 * s.n_head_kv || s.head_dim != 256) { std::puts("SKIP: the kernel is for 8 query heads of 256 a KV head"); return 77; }
    std::mt19937 rng(20261228u);
    bool ok = refusals();
    const Case cases[] = {{"even scores", Scores::Even, false, 2112},       {"even scores, dead pages", Scores::Even, true, 2112},
                          {"rising scores", Scores::Rising, false, 2112},   {"rising scores, dead pages", Scores::Rising, true, 2112},
                          {"falling scores", Scores::Falling, false, 2112}, {"a short selection", Scores::Even, false, 100}};
    for (const Case& c : cases) ok = run(c, true, 2e-5, rng) && ok;
    ok = run(cases[0], false, 2e-2, rng) && ok;
    std::puts(ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
