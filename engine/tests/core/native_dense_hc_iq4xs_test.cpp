// tests/core/native_dense_hc_iq4xs_test.cpp - NativeDense with STRATA_HC_IQ4XS=1, on a synthetic GGUF and pack: which
// hyper-connection projections stay in IQ4_XS, that their price is what `load` allocates, that `hc_bf16_view` decodes them,
// and which settings are refused; and STRATA_HC_Q8_AHEAD=1, which loads the same as
// without it but refuses the same settings.
// The switches are read once a process, so every case is a run of its own:
//
//     native_dense_hc_iq4xs_test kept | off | no-q8 | inject | ahead | ahead-no-q8
//
// Exits 77 without a CUDA device, or in a build whose model shape has no such read.
#include "gguf_fixture.hpp"

#include "strata/core/geometry.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/fused_gr_iq4xs.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using strata::core::NativeDense;
using strata::core::WeightTable;

namespace {
constexpr uint64_t NE0 = 256, NE1 = 4, Q8 = NE0 / 32 * 34 * NE1, IQ4 = NE0 / 256 * 136 * NE1;
constexpr uint32_t F32 = 0, Q8_0 = 8, IQ4_XS = 23;
const char *const QKV = "blk.0.attn_qkv.weight", *const DOWN = "blk.0.hc_attn_down.weight", *const UP = "blk.0.hc_attn_up.weight",
           *const MIXER = "output_hc_down.weight", *const INJECT = "blk.0.hc_attn_inject.weight";

int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-90s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
void set_flag(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

struct TempDir {
    fs::path path = fs::temp_directory_path() /
                    ("strata-hc-iq4xs-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    TempDir() { fs::create_directories(path); }
    ~TempDir() { std::error_code ignored; fs::remove_all(path, ignored); }
};

struct Loaded {
    bool ok = false;
    std::string err;
    uint64_t priced = 0, allocated = 0;
    int down = 0, up = 0, mixer = 0, inject = 0;   // the ggml types the matrices ended up in; the injection's: 0 without a copy
    uint64_t down_bytes = 0;
    std::vector<uint16_t> view;           // hc_bf16_view of the down projection
};

// One card's order in generate.cpp: the skip sets, the price, the load.  The pack's own BF16 rows are zeros, so a value from
// them cannot pass for one of the GGUF's.
Loaded run(const fs::path& dir, uint32_t down, uint32_t up, uint32_t mixer, uint32_t inject = F32) {
    Loaded r;
    const fs::path pack = dir / "pack";
    fs::create_directories(pack);
    const uint64_t row = NE0 * NE1 * 2;
    std::string idx = "# align 256 pool " + std::to_string(4 * row) + " tensors 5\n" + QKV + " 0 0 0 0 0 0 256 4 8 0 32 0 0 0 0 0 0 0\n";
    uint64_t at = 0;
    for (const char* n : {DOWN, UP, MIXER, INJECT}) {
        const std::string place = std::to_string(at) + " " + std::to_string(row);
        idx += std::string(n) + " 0 4 " + place + " " + place + " 256 4 0 0 0 0 0 0 0 0 0 0\n";
        at += row;
    }
    std::ofstream(pack / "index.txt", std::ios::binary) << idx;
    std::ofstream(pack / "dense.bin", std::ios::binary) << std::string((size_t) (4 * row), '\0');
    constexpr auto& g = strata::core::kCompiledGeometry;
    const std::string shard = (dir / "dense.gguf").string();
    fixture::write(shard, {fixture::str("general.architecture", "qwen4exp"), fixture::u32("qwen4exp.block_count", g.n_layers),
                           fixture::u32("qwen4exp.embedding_length", g.n_embd), fixture::u32("qwen4exp.expert_count", g.n_expert),
                           fixture::u32("qwen4exp.expert_used_count", g.n_expert_used), fixture::u32("qwen4exp.attention.head_count", g.n_head),
                           fixture::u32("qwen4exp.attention.head_count_kv", g.n_head_kv)},
                   {{QKV, {NE0, NE1}, Q8_0, 1}, {DOWN, {NE0, NE1}, down, 2}, {UP, {NE0, NE1}, up, 3}, {MIXER, {NE0, NE1}, mixer, 4}, {INJECT, {NE0, NE1}, inject, 5}});
    const std::vector<std::string> shards{shard};
    std::set<std::string> skip;
    uint64_t pool = 0;
    if (!NativeDense::served_names(shards, true, skip, r.err) || !NativeDense::add_hc_skip(pack.string(), skip) ||
        !WeightTable::pool_bytes(pack.string(), pool, r.err, &skip)) return r;
    void* arena = nullptr;
    if (cudaMalloc(&arena, pool ? pool : 256) != cudaSuccess) { r.err = "cudaMalloc"; return r; }
    WeightTable wt;
    NativeDense dense;
    if (wt.load(pack.string(), arena, pool ? pool : 256, r.err, &skip) &&
        NativeDense::weight_bytes_for(shards, wt, true, 0, 1, r.priced, r.err) && dense.load(shards, wt, r.err, true)) {
        r.ok = true;
        r.allocated = dense.allocated_bytes();
        const auto &d = *wt.find(DOWN), &u = *wt.find(UP), &m = *wt.find(MIXER), &i = *wt.find(INJECT);
        r.down = d.hc_type; r.up = u.hc_type; r.mixer = m.hc_type; r.inject = i.hc_q8 ? i.hc_type : 0; r.down_bytes = d.hc_bytes;
        cudaStream_t s;
        cudaStreamCreate(&s);
        r.view.resize(NE0 * NE1);
        if (const uint16_t* v = NativeDense::hc_bf16_view(d, s, 0, 1))
            if (cudaStreamSynchronize(s) != cudaSuccess || cudaMemcpy(r.view.data(), v, row, cudaMemcpyDeviceToHost) != cudaSuccess) r.view.clear();
        cudaStreamDestroy(s);
    }
    dense.release();
    cudaFree(arena);
    return r;
}

// the fixture's payload of a tensor, decoded by the engine's own IQ4_XS decoder
std::vector<uint16_t> decoded(uint8_t seed) {
    std::vector<uint8_t> raw(IQ4);
    for (size_t i = 0; i < raw.size(); ++i) raw[i] = fixture::pattern(seed, i);
    std::vector<uint16_t> out(NE0 * NE1);
    void *in = nullptr, *dev = nullptr;
    cudaMalloc(&in, raw.size()); cudaMalloc(&dev, out.size() * 2);
    cudaMemcpy(in, raw.data(), raw.size(), cudaMemcpyHostToDevice);
    strata::kernels::dequant_bf16((int) IQ4_XS, in, 0, NE1, NE0, (uint16_t*) dev, nullptr);
    cudaDeviceSynchronize();
    cudaMemcpy(out.data(), dev, out.size() * 2, cudaMemcpyDeviceToHost);
    cudaFree(in); cudaFree(dev);
    return out;
}
}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "kept";
    int devices = 0;
    constexpr auto& g = strata::core::kCompiledGeometry;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0 || !strata::kernels::fused_gr_iq4xs_supported(g.n_embd, g.hc, g.hc_lr)) {
        std::printf("native_dense_hc_iq4xs_test: no CUDA device or no such read in this build, skipped\n");
        return 77;
    }
    const bool ahead = mode.rfind("ahead", 0) == 0;
    set_flag("STRATA_HC_IQ4XS", mode == "off" || ahead ? "0" : "1");
    set_flag("STRATA_HC_Q8_AHEAD", ahead ? "1" : "0");
    set_flag("STRATA_HC_Q8", mode.ends_with("no-q8") ? "0" : "1");
    set_flag("STRATA_HC_Q8_INJECT", mode == "inject" ? "1" : "0");
    set_flag("STRATA_HC_SOA128", "0");
    set_flag("STRATA_Q8_PACKED", "0");
    set_flag("STRATA_NATIVE_DENSE_ARENA", "0");
    TempDir tmp;
    std::string why;
    const bool asked = mode != "off", ok = NativeDense::hc_own_read_ok({}, why);
    check(ok != asked && (!asked || why.find(ahead ? "STRATA_HC_Q8_AHEAD=1 needs --native-dense-gguf" : "STRATA_HC_IQ4XS=1 needs --native-dense-gguf") != std::string::npos),
          "without a dense GGUF, which nothing else would notice: " + (ok ? std::string("ok") : why));
    if (mode == "kept") {
        const Loaded a = run(tmp.path, IQ4_XS, IQ4_XS, Q8_0);
        check(a.ok, "IQ4_XS projections load " + a.err);
        check(a.down == (int) IQ4_XS && a.up == (int) IQ4_XS && a.mixer == (int) Q8_0, "the pair stays in IQ4_XS, the final mixer in Q8_0");
        check(a.down_bytes == IQ4, "their size is IQ4_XS's");
        check(a.allocated == 2 * Q8 + 2 * IQ4, "load allocates two Q8_0 and two IQ4_XS matrices (" + std::to_string(a.allocated) + ")");
        check(a.priced == a.allocated, "priced == allocated (" + std::to_string(a.priced) + ")");
        check(a.view == decoded(2), "hc_bf16_view gives the GGUF's values");
        const Loaded m = run(tmp.path, IQ4_XS, IQ4_XS, IQ4_XS);
        check(m.ok && m.mixer == (int) Q8_0, "an IQ4_XS final mixer is not kept: its read has no such format " + m.err);
        const Loaded q = run(tmp.path, Q8_0, Q8_0, Q8_0);
        check(q.ok && q.down == (int) Q8_0 && q.up == (int) Q8_0 && q.priced == q.allocated, "Q8_0 projections stay in Q8_0 " + q.err);
        const Loaded x = run(tmp.path, IQ4_XS, Q8_0, Q8_0);
        check(!x.ok && x.err.find("not in the same format") != std::string::npos, "a pair in two formats is refused: " + x.err);
        set_flag("STRATA_NATIVE_DENSE_ARENA", "1");
        const Loaded r = run(tmp.path, IQ4_XS, IQ4_XS, Q8_0);
        check(r.ok && r.down == (int) IQ4_XS && r.priced == r.allocated && r.view == decoded(2), "the same in one arena " + r.err);
        check(a.inject == 0, "the inject rows get no copy unless asked for");
    } else if (mode == "inject") {
        for (const uint32_t type : {F32, Q8_0}) {
            const Loaded a = run(tmp.path, IQ4_XS, IQ4_XS, Q8_0, type);
            check(a.ok && a.down == (int) IQ4_XS && a.inject == (int) Q8_0, "inject rows in Q8_0 beside IQ4_XS projections, from type " + std::to_string(type) + " " + a.err);
            check(a.priced == a.allocated && a.allocated == 3 * Q8 + 2 * IQ4, "priced == allocated (" + std::to_string(a.priced) + ", " + std::to_string(a.allocated) + ")");
        }
    } else if (mode == "off" || mode == "ahead") {
        const Loaded a = run(tmp.path, IQ4_XS, IQ4_XS, Q8_0);
        check(a.ok && a.down == (int) Q8_0 && a.up == (int) Q8_0, "without STRATA_HC_IQ4XS the projections become Q8_0 copies " + a.err);
        check(a.priced == a.allocated && a.allocated == 4 * Q8, "priced == allocated, all in Q8_0");
    } else {
        const Loaded a = run(tmp.path, IQ4_XS, IQ4_XS, Q8_0);
        check(!a.ok && a.err.find(ahead ? "STRATA_HC_Q8_AHEAD" : "STRATA_HC_IQ4XS") != std::string::npos && a.err.find("STRATA_HC_Q8=1") != std::string::npos,
              "refused, naming both switches: " + a.err);
    }
    std::printf("native_dense_hc_iq4xs_test %s: %d failed\n", mode.c_str(), g_fail);
    return g_fail ? 1 : 0;
}
