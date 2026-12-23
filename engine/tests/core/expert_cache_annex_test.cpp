// The expert cache's annex (set_annex_bytes): bytes of the same allocation right after the last slot, for another owner
// (the draft layer's experts, STRATA_MTP_EXPERTS_LEND), so that the prompt path's loan can run on from the last slots
// into them.  Also the draft layer's side of it (MtpDrafter::experts_unload / experts_place) where it can be tested without a
// model: the calls out of order.  Needs a CUDA device (exits 77 without).
#include "strata/core/expert_cache.hpp"
#include "strata/core/mtp.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

// Slots and annex are one range of device memory: a pattern written across the border reads back on both sides.
void check_border(strata::core::ExpertCache& c, int32_t last, size_t slot_bytes, const char* what) {
    std::vector<uint8_t> out(slot_bytes + (size_t) c.annex_bytes()), back(out.size(), 0);
    for (size_t i = 0; i < out.size(); ++i) out[i] = (uint8_t) (i * 31 + 7);
    const bool ok = cudaMemcpy(c.device_slot(last), out.data(), out.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                    cudaMemcpy(back.data(), c.device_slot(last), slot_bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
                    cudaMemcpy(back.data() + slot_bytes, c.annex(), (size_t) c.annex_bytes(), cudaMemcpyDeviceToHost) == cudaSuccess;
    check(ok && back == out, what);
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::puts("no CUDA device: skipped");
        return 77;
    }
    using strata::core::ExpertCache;
    std::string err;

    {   // none asked: no annex
        ExpertCache c;
        check(c.open(6, 3, 4, 1024, err), "open without an annex");
        check(c.annex() == nullptr && c.annex_bytes() == 0, "no annex unless asked for");
    }
    {   // uniform slots
        ExpertCache c;
        c.set_annex_bytes(5000);
        check(c.annex() == nullptr && c.annex_bytes() == 0, "no annex before open");
        check(c.open(6, 3, 4, 1024, err), "uniform: open");
        check(c.slots() == 6 && c.bytes() == 6 * 1024 && c.full_bytes() == 6 * 1024, "uniform: the slots do not count it");
        check(c.annex_bytes() == 5000 && c.annex() == c.device_slot(0) + 6 * 1024, "uniform: it starts where the slots end");
        check(c.device_slot(6) == nullptr, "uniform: it is not a slot");
        for (int64_t l = 0; l < 3; ++l)
            for (int64_t e = 0; e < 4; ++e) (void) c.admit(l, e);
        check(c.resident() == 6, "uniform: no expert is admitted into it");
        check_border(c, 5, 1024, "uniform: slots and annex are one range");
        check(c.open(4, 3, 4, 1024, err), "uniform: reopened smaller, as the auto cache's retry does");
        check(c.annex_bytes() == 5000 && c.annex() == c.device_slot(0) + 4 * 1024, "uniform: the annex moves with the end");
        c.close();
        check(c.annex() == nullptr && c.annex_bytes() == 0, "uniform: closed");
    }
    {   // sized slots
        const std::vector<int64_t> blobs = {1000, 700, 256, 3000, 512, 900};
        ExpertCache c;
        c.set_annex_bytes(4096);
        check(c.open_sized(blobs, 3, 4, err), "sized: open");
        check(c.slots() == 6 && c.bytes() == (int64_t) c.slot_offset(6), "sized: the slots do not count it");
        check(c.annex_bytes() == 4096 && c.annex() == c.device_slot(0) + c.slot_offset(6), "sized: it starts where the slots end");
        check_border(c, 5, c.slot_capacity(5), "sized: slots and annex are one range");
    }
    {   // memory that can be unmapped from the end cannot hold somebody else's bytes there
        ExpertCache c;
        c.set_segment_bytes(64ll << 20);
        c.set_annex_bytes(4096);
        err.clear();
        check(!c.open(6, 3, 4, 1024, err) && !err.empty() && !c.valid(), "a segmented cache refuses an annex");
    }
    {   // the draft layer, out of order
        strata::core::MtpDrafter d;
        int dummy = 0;
        err.clear();
        check(!d.experts_unload(err) && !err.empty(), "nothing loaded: nothing to unload");
        err.clear();
        check(!d.experts_place(&dummy, err) && !err.empty(), "nothing unloaded: nothing to place");
        check(!d.experts_resident(), "nothing loaded: not resident");
        err.clear();
        check(!d.experts_verify(err) && !err.empty(), "nothing loaded: nothing to verify");
    }
    if (g_fail == 0) std::puts("expert_cache_annex_test: PASS");
    return g_fail == 0 ? 0 : 1;
}
