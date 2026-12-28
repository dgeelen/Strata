// gdn_by8_refusal_test - gdn_rec_by8 (include/strata/prefill/gdn_by8.hpp) launches nothing for a call it does not cover.  The addresses are made up: a call that
// got past the checks would fault on the GPU instead of returning false.
#include "strata/prefill/gdn_by8.hpp"

#include "strata/core/geometry.hpp"

#include <cstdio>

int main() {
    constexpr int64_t ROW = (int64_t) strata::core::kCompiledGeometry.ssm_v_heads * strata::core::kCompiledGeometry.ssm_state_size;
    struct Case { const char* what; uintptr_t state, h, y, y16; int64_t ld16, T; };
    constexpr uintptr_t P = 0x1000;
    const Case cases[] = {
        {"no tokens", P, P, P, P, ROW, 0},
        {"fewer than no tokens", P, P, P, P, ROW, -8},
        {"a group cut short", P, P, P, P, ROW, 68},
        {"more groups than a launch can count", P, P, P, P, ROW, (int64_t) 1 << 40},
        {"no y16", P, P, P, 0, ROW, 64},
        {"rows of y16 that overlap", P, P, P, P, ROW - 8, 64},
        {"rows of y16 not 16 bytes apart", P, P, P, P, ROW + 4, 64},
        {"state not aligned", P + 8, P, P, P, ROW, 64},
        {"h not aligned", P, P + 8, P, P, ROW, 64},
        {"y not aligned", P, P, P + 8, P, ROW, 64},
        {"y16 not aligned", P, P, P, P + 8, ROW, 64},
    };
    int bad = 0;
    for (const Case& c : cases) {
        const bool ran = strata::prefill::gdn_rec_by8((float*) c.state, (const float*) c.h, (const float*) P, (const float*) P, (float*) c.y, (uint16_t*) c.y16, c.ld16, c.T, nullptr);
        std::printf("%s: %s\n", c.what, ran ? "launched  FAIL" : "refused");
        bad += ran;
    }
    return bad != 0;
}
