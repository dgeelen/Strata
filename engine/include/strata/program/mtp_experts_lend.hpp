// include/strata/program/mtp_experts_lend.hpp - when STRATA_MTP_EXPERTS_LEND=1 applies.
//
// The switch puts the draft layer's experts at the end of the expert cache's allocation (ExpertCache::set_annex_bytes), so
// that a prompt's loan of cache slots runs on into them.  Pure C++17, so the rule is tested without a GPU.
#pragma once

#include <cstdint>

namespace strata::program::mtp_experts_lend {

struct Config {
    bool env_on = false;              ///< STRATA_MTP_EXPERTS_LEND=1
    bool mtp = false;                 ///< --mtp
    bool serve = false;               ///< --serve
    int batch = 0;                    ///< --batch slot count
    uint64_t experts_bytes = 0;       ///< MtpDrafter::experts_bytes: 0 when they are not the drafter's own
    bool one_gpu = false;             ///< no layer split, helper cache or peer GPU, and the drafter on the cache's GPU
    bool loan = false;                ///< the prompt path borrows slots of an expert cache
    bool prefill_head_alias = false;  ///< --prefill-head-alias
    bool elastic_cache = false;       ///< --vram-elastic or the elastic K/V: the end of the cache can be unmapped
    bool mtp_room = false;            ///< STRATA_MTP_ROOM_MIN
};

struct Decision {
    bool active = false;
    const char* refusal = nullptr;    ///< why the start must stop (asked for, and this run cannot do it)
    const char* notice = nullptr;     ///< why it has nothing to do, which is no error
};

/// The least loan a cache can make is priced without the annex (`min_slots` in generate.cpp), so a cache of little more
/// than the 128 slots a loan must leave ends as `loan` = false although the annex would have made room.
inline Decision evaluate(const Config& c) noexcept {
    Decision d{};
    if (!c.env_on) return d;
    // the server leaves --mtp out when drafting is switched off, and keeps the run's environment
    if (!c.mtp) { d.notice = "no draft layer (--mtp), so nothing to lend"; return d; }
    d.refusal = !c.serve ? "it needs --serve"
              : c.batch > 0 ? "it does not support --batch: its slot drafters share the drafter's weights"
              : c.experts_bytes == 0 ? "the draft layer's experts are not this drafter's to lend"
              : !c.one_gpu ? "it needs the draft layer and the whole expert cache on one GPU, and no other"
              : !c.loan ? "the prompt path borrows no expert-cache slots"
              : c.prefill_head_alias ? "it does not combine with --prefill-head-alias"
              : c.elastic_cache ? "it does not combine with --vram-elastic or the elastic K/V"
              : c.mtp_room ? "it does not combine with STRATA_MTP_ROOM_MIN, which lends the same experts another way"
              : nullptr;
    d.active = d.refusal == nullptr;
    return d;
}

}  // namespace strata::program::mtp_experts_lend
