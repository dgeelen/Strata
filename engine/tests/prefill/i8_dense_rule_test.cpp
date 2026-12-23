// i8_dense_rule (include/strata/kernels/i8_dense_rule.hpp): which of the two int8 kernels a dense projection is faster on.  The expectations follow
// timings of both on a GTX 1660 Ti (24 SMs, K = 2,048), except the ones marked as known misses.  No GPU, no model.
#include <cstdio>
#include <initializer_list>

#include "strata/kernels/i8_dense_rule.hpp"

using namespace strata::kernels;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    constexpr int kQ8_0 = 8, kQ5_K = 13, kIQ4_XS = 23, kSms = 24;
    // the types the dense kernel has
    for (const int t : {kQ8_0, kQ5_K, kIQ4_XS}) {
        CHECK(i8_dense_kernel_wins(t, 96, 8192, kSms));
        CHECK(i8_dense_kernel_wins(t, 2048, 8192, kSms));
    }
    for (const int t : {6, 7, 12, 14, 20, 42})
        for (const int tok : {1, 32, 95, 2048}) CHECK(!i8_dense_kernel_wins(t, tok, 8192, kSms));
    // under 96 tokens the other kernel is the experts' small tile (32, 48 or 64 tokens, 64 outputs a block)
    for (const int tok : {1, 8, 16, 32, 64, 95}) {
        CHECK(i8_dense_kernel_wins(kQ5_K, tok, 8192, kSms));   // GDN qkv: 35-62% less time
        CHECK(i8_dense_kernel_wins(kQ5_K, tok, 4096, kSms));
        CHECK(!i8_dense_kernel_wins(kQ5_K, tok, 128, kSms));
    }
    for (const int t : {kQ8_0, kIQ4_XS}) {
        for (const int tok : {1, 8, 16}) CHECK(!i8_dense_kernel_wins(t, tok, 8192, kSms));   // one part-filled tile of either: 3-20% slower
        for (const int tok : {20, 32, 64, 95}) CHECK(i8_dense_kernel_wins(t, tok, 8192, kSms));
        for (const int tok : {1, 20, 40, 64, 95}) {
            CHECK(!i8_dense_kernel_wins(t, tok, 128, kSms));
            CHECK(!i8_dense_kernel_wins(t, tok, 256, kSms));
        }
        // 1,024 outputs: the experts' tile wins while it reads the weights once, up to 64 tokens
        for (const int tok : {20, 40, 64}) CHECK(!i8_dense_kernel_wins(t, tok, 1024, kSms));
        for (const int tok : {72, 95}) CHECK(i8_dense_kernel_wins(t, tok, 1024, kSms));
    }
    // known misses under 96 tokens: the other kernel took 16-21% less time
    CHECK(i8_dense_kernel_wins(kIQ4_XS, 24, 4096, kSms));
    CHECK(!i8_dense_kernel_wins(kQ5_K, 48, 512, kSms));
    // Q5_K: at every width
    for (const int n : {128, 256, 512, 1024, 2048, 4096, 8192})
        for (const int tok : {96, 200, 400, 600, 1500, 2048}) CHECK(i8_dense_kernel_wins(kQ5_K, tok, n, kSms));
    for (const int t : {kQ8_0, kIQ4_XS}) {
        // wide outputs
        for (const int n : {2048, 4096, 8192})
            for (const int tok : {96, 144, 200, 400, 600, 1536, 2048}) CHECK(i8_dense_kernel_wins(t, tok, n, kSms));
        // one part-filled tile of either kernel: at every width
        for (const int n : {128, 256, 512, 1024}) {
            CHECK(i8_dense_kernel_wins(t, 96, n, kSms));
            CHECK(i8_dense_kernel_wins(t, 128, n, kSms));
        }
        // narrow outputs: only where the larger tile saves a round of blocks
        for (const int tok : {144, 200, 400, 600, 1024, 1500, 2048}) CHECK(!i8_dense_kernel_wins(t, tok, 128, kSms));
        for (const int tok : {144, 200, 400, 600, 1024, 1500}) CHECK(!i8_dense_kernel_wins(t, tok, 256, kSms));
        for (const int tok : {1800, 2048}) CHECK(i8_dense_kernel_wins(t, tok, 256, kSms));
        for (const int tok : {200, 600, 768, 1536}) CHECK(!i8_dense_kernel_wins(t, tok, 512, kSms));
        for (const int tok : {900, 1024, 1800, 2048}) CHECK(i8_dense_kernel_wins(t, tok, 512, kSms));
        for (const int tok : {200, 300, 600, 768}) CHECK(!i8_dense_kernel_wins(t, tok, 1024, kSms));
        for (const int tok : {400, 512, 900, 1200, 2048}) CHECK(i8_dense_kernel_wins(t, tok, 1024, kSms));
        // known misses: the other kernel was 15-22% faster
        CHECK(i8_dense_kernel_wins(t, 384, 2048, kSms));
        CHECK(!i8_dense_kernel_wins(t, 1200, 512, kSms));
        // the rounds depend on the card: 2,048 tokens of 256 outputs are one round of either kernel's blocks on 40 SMs
        CHECK(!i8_dense_kernel_wins(t, 2048, 256, 40));
    }
    if (failed) { std::fprintf(stderr, "i8_dense_rule_test: %d FAILED\n", failed); return 1; }
    std::printf("i8_dense_rule_test: all ok\n");
    return 0;
}
