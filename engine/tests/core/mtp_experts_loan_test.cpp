// The draft layer's experts lent to a prompt and taken back (MtpDrafter::experts_unload, _place, _lend, _reclaim, _verify), on
// a small draft layer written here: `load` runs on it as on a real one, but no draft is computed.  A prompt writes over the lent
// bytes; the test does that with a fill of its own.  Needs a CUDA device (exits 77 without).
#include "strata/core/geometry.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/mtp.hpp"
#include "strata/core/session.hpp"
#include "strata/kernels/cpu/expert.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using strata::core::MtpDrafter;

namespace {

int g_fail = 0;

void check(bool ok, const std::string& what, const std::string& err = "") {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s%s%s\n", what.c_str(), err.empty() ? "" : ": ", err.c_str());
        ++g_fail;
    }
}

struct TempDir {
    fs::path path = fs::temp_directory_path() / ("strata-mtp-loan-" + std::to_string((uintptr_t) this));
    TempDir() { fs::create_directories(path); }
    ~TempDir() { std::error_code ec; fs::remove_all(path, ec); }
};

// Every byte depends on its position over the whole block, so a copy that is short, shifted or repeated shows.
std::vector<uint8_t> expert_bytes(uint64_t n) {
    std::vector<uint8_t> b((size_t) n);
    uint32_t x = 2463534242u;
    for (auto& v : b) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; v = (uint8_t) x; }
    return b;
}

void write_layer(const fs::path& dir, const std::vector<uint8_t>& experts) {
    std::ofstream idx(dir / "dense.txt");
    uint64_t off = 0;
    for (const char* n : {"fc_embedding", "fc_hidden", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                          "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj"}) {
        idx << n << ".weight q8_0 1 32 " << off << " 34\n";
        off += 64;
    }
    const std::vector<char> dense((size_t) off, 0);
    std::ofstream(dir / "dense.bin", std::ios::binary).write(dense.data(), (std::streamsize) dense.size());
    std::ofstream(dir / "experts.bin", std::ios::binary).write((const char*) experts.data(), (std::streamsize) experts.size());
}

bool device_equals(const void* dev, const std::vector<uint8_t>& want) {
    std::vector<uint8_t> got(want.size());
    return cudaMemcpy(got.data(), dev, got.size(), cudaMemcpyDeviceToHost) == cudaSuccess && got == want;
}

bool overwrite(void* dev, size_t n) {
    return cudaMemset(dev, 0xA5, n) == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess;
}

bool refuses_to_draft(MtpDrafter& d) {
    const int32_t tokens[2] = {1, 2};
    int32_t drafts[2] = {0, 0};
    std::string err;
    return !d.draft(2, tokens, 0, 0, drafts, err) && err.find("experts are") != std::string::npos;
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::puts("no CUDA device: skipped");
        return 77;
    }
    strata::core::ModelGeometry g;
    g.n_expert = 8;
    const uint64_t bytes = (uint64_t) g.n_expert * strata::kernels::cpu::BLOB;
    const std::vector<uint8_t> experts = expert_bytes(bytes);
    TempDir dir;
    write_layer(dir.path, experts);

    // What load reads of a session: the full-attention state whose length and rope tables the draft layer takes over.
    strata::core::qsa_set_kv_int8(true);
    strata::core::qsa_set_kv_resident(0);
    const int64_t cells = 4096;
    void* arena = nullptr;
    strata::core::QsaState state;
    check(cudaMalloc(&arena, strata::core::qsa_state_bytes(g, cells)) == cudaSuccess, "the session's state fits");
    check(strata::core::qsa_state_init(g, cells, arena, state, nullptr) > 0, "the session's state");
    strata::core::SessionState ss;
    ss.max_cells = cells;
    ss.qsa_states = &state;
    std::string err;

    {   // placed in another owner's memory, then lent and taken back, twice
        uint8_t* place = nullptr;
        const size_t edge = 4096;   // the owner's bytes on either side
        check(cudaMalloc((void**) &place, (size_t) bytes + 2 * edge) == cudaSuccess && overwrite(place, (size_t) bytes + 2 * edge),
              "the other owner's memory");
        {
            MtpDrafter d;
            check(d.load(dir.path.string(), g, ss, 2, err), "load", err);
            check(d.experts_bytes() == bytes && d.experts_resident(), "the drafter owns its experts");
            check(d.experts_unload(err), "unload", err);
            check(!d.experts_resident() && refuses_to_draft(d), "unloaded: no draft");
            check(d.experts_place(place + edge, err), "place", err);
            check(d.experts_resident() && device_equals(place + edge, experts), "placed byte for byte");
            const std::vector<uint8_t> edge_want(edge, 0xA5);
            check(device_equals(place, edge_want) && device_equals(place + edge + bytes, edge_want), "nothing written beside the block");
            check(!d.experts_unload(err), "a placed block is not unloaded");
            for (int round = 0; round < 2; ++round) {
                const std::string r = "loan " + std::to_string(round + 1) + ": ";
                check(d.experts_lend(err), r + "lend", err);
                check(!d.experts_resident() && refuses_to_draft(d), r + "no draft while lent");
                check(!d.experts_verify(err), r + "nothing to compare while lent");
                check(overwrite(place + edge, (size_t) bytes), r + "the prompt writes over it");
                check(d.experts_lend(err), r + "lending what is lent keeps the snapshot", err);
                check(d.experts_reclaim(err), r + "reclaim", err);
                check(d.experts_resident() && device_equals(place + edge, experts), r + "back byte for byte");
                check(d.experts_verify(err), r + "verify agrees", err);
            }
            check(d.experts_reclaim(err) && device_equals(place + edge, experts), "a reclaim with nothing lent changes nothing");
            check(cudaMemset(place + edge + bytes - 1, experts.back() ^ 1, 1) == cudaSuccess && !d.experts_verify(err),
                  "verify finds one wrong byte");
        }
        check(cudaFree(place) == cudaSuccess, "free the other owner's memory");
    }
    {   // The block at the start of an allocation, the one address there that CUDA would free: a drafter that freed it leaves
        // the owner a second free, which CUDA refuses.
        uint8_t* place = nullptr;
        check(cudaMalloc((void**) &place, (size_t) bytes) == cudaSuccess, "another allocation");
        {
            MtpDrafter d;
            check(d.load(dir.path.string(), g, ss, 2, err) && d.experts_unload(err) && d.experts_place(place, err), "placed", err);
        }
        check(cudaFree(place) == cudaSuccess, "the drafter's end leaves the other owner's memory alone");
        (void) cudaGetLastError();
    }
    {   // lent where load put them (STRATA_MTP_ROOM_MIN)
        MtpDrafter d;
        check(d.load(dir.path.string(), g, ss, 2, err), "load again", err);
        check(d.experts_lend(err) && refuses_to_draft(d), "in place: lent", err);
        check(!d.experts_unload(err), "a lent block is not unloaded");
        check(d.experts_reclaim(err) && d.experts_verify(err), "in place: back", err);
    }
    (void) cudaDeviceSynchronize();
    strata::core::qsa_kv_host_release(state);
    (void) cudaFree(arena);
    if (g_fail == 0) std::puts("mtp_experts_loan_test: PASS");
    return g_fail == 0 ? 0 : 1;
}
