// two_pass_rule (include/strata/kernels/two_pass_rule.hpp): the switch, and which products take the two passes.  The expectations follow timings
// on a GTX 1660 Ti, the ratio to the one-pass kernel in the comments.  No GPU, no model.
#include <cstdio>

#include "strata/kernels/two_pass_rule.hpp"

using namespace strata::kernels;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    CHECK(two_pass_mode(nullptr) == 0);
    CHECK(two_pass_mode("") == 0);
    CHECK(two_pass_mode("0") == 0);
    CHECK(two_pass_mode("1") == 1);
    CHECK(two_pass_mode("2") == 2);
    CHECK(two_pass_mode("7") == 2);
    CHECK(two_pass_mode("-1") == 0);
    CHECK(two_pass_mode("yes") == 0);
    // GDN qkv
    CHECK(!two_pass_dense_wins(192, 8192, 2048));   // 1.12
    CHECK(two_pass_dense_wins(256, 8192, 2048));    // 0.97
    CHECK(two_pass_dense_wins(3840, 8192, 2048));
    // ssm_out, attention output
    CHECK(!two_pass_dense_wins(192, 2048, 4096));   // 1.06
    CHECK(two_pass_dense_wins(256, 2048, 4096));    // 0.88
    // hyper-connection down, shared expert gate and up
    CHECK(two_pass_dense_wins(128, 256, 8192));     // 0.82
    CHECK(two_pass_dense_wins(128, 512, 2048));     // 0.88
    CHECK(!two_pass_dense_wins(127, 256, 8192));
    // shared expert down
    CHECK(!two_pass_dense_wins(384, 2048, 512));    // 1.11
    CHECK(two_pass_dense_wins(512, 2048, 512));     // 0.91
    // hyper-connection up
    CHECK(!two_pass_dense_wins(512, 8192, 256));    // 1.10
    CHECK(two_pass_dense_wins(768, 8192, 256));     // 0.89
    // a single token, no token
    CHECK(!two_pass_dense_wins(1, 256, 8192));
    CHECK(!two_pass_dense_wins(0, 256, 8192));
    // tokens a wave, on 24 multiprocessors
    CHECK(two_pass_tokens(3840, 8192, 24) == 20);   // many blocks: the fastest a token
    CHECK(two_pass_tokens(1890, 256, 24) == 20);    // 24 blocks: one full round
    CHECK(two_pass_tokens(2110, 256, 24) == 12);    // 28 blocks of 20 would take two rounds, for as long as 48 do
    CHECK(two_pass_tokens(6144, 256, 24) == 16);    // 96 blocks: four full rounds
    CHECK(two_pass_tokens(2600, 256, 24) == 28);    // 24 blocks
    CHECK(two_pass_tokens(1, 128, 24) == 12);       // one block: the one that is done first
    CHECK(two_pass_tokens(3840, 8192, 0) == 20);    // a card that did not say
    CHECK(two_pass_tokens(0, 8192, 24) == 20);
    // launches of experts
    CHECK(two_pass_experts_win(70 * 16, 16));     // whole prompts are as fast with 35 to 70
    CHECK(!two_pass_experts_win(70 * 16 - 1, 16));
    CHECK(two_pass_experts_win(171 * 16, 16));
    CHECK(two_pass_experts_win(500, 1));
    CHECK(!two_pass_experts_win(0, 0));
    CHECK(!two_pass_experts_win(0, 16));
    if (failed) { std::fprintf(stderr, "%d checks failed\n", failed); return 1; }
    std::puts("two_pass_rule_test: ok");
    return 0;
}
