// When STRATA_MTP_EXPERTS_LEND applies (strata/program/mtp_experts_lend.hpp): one supported set-up, and every single
// departure from it refused with a reason of its own.  No GPU.
#include "strata/program/mtp_experts_lend.hpp"

#include <cstdio>
#include <set>
#include <string>

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

}  // namespace

int main() {
    using namespace strata::program::mtp_experts_lend;
    Config ok;
    ok.env_on = ok.mtp = ok.serve = ok.one_gpu = ok.loan = true;
    ok.experts_bytes = 432ull << 20;

    const Decision d = evaluate(ok);
    check(d.active && d.refusal == nullptr && d.notice == nullptr, "the supported set-up lends");

    const Decision none = evaluate(Config{});
    check(!none.active && none.refusal == nullptr && none.notice == nullptr, "not asked for: nothing happens, nothing is said");
    Config off = ok;
    off.env_on = false;
    off.batch = 4;
    check(!evaluate(off).active && evaluate(off).refusal == nullptr, "not asked for: no set-up is refused");

    Config no_mtp = ok;
    no_mtp.mtp = false;
    no_mtp.experts_bytes = 0;
    const Decision n = evaluate(no_mtp);
    check(!n.active && n.refusal == nullptr && n.notice != nullptr, "no draft layer: said, and the start goes on");

    std::set<std::string> reasons;
    auto refused = [&](void (*change)(Config&), const char* what) {
        Config c = ok;
        change(c);
        const Decision r = evaluate(c);
        check(!r.active && r.refusal != nullptr && r.notice == nullptr, what);
        if (r.refusal != nullptr) check(reasons.insert(r.refusal).second, "each reason is its own");
    };
    refused([](Config& c) { c.serve = false; }, "without --serve");
    refused([](Config& c) { c.batch = 1; }, "with --batch");
    refused([](Config& c) { c.experts_bytes = 0; }, "shared experts");
    refused([](Config& c) { c.one_gpu = false; }, "a second GPU");
    refused([](Config& c) { c.loan = false; }, "no loan of cache slots");
    refused([](Config& c) { c.prefill_head_alias = true; }, "--prefill-head-alias");
    refused([](Config& c) { c.elastic_cache = true; }, "an elastic cache");
    refused([](Config& c) { c.mtp_room = true; }, "STRATA_MTP_ROOM_MIN");

    if (g_fail == 0) std::puts("mtp_experts_lend_test: PASS");
    return g_fail == 0 ? 0 : 1;
}
