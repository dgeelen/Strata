// src/core/loan_return_test.cpp - LoanReturn: memory lent to a prompt gets its contents back while the caller goes on (GPU, synthetic, no model).
//
// Checked: every copy is handed out once, in the order given, and only when its bytes are on the device; the first copy is there when wait_first
// says so; the bytes behind a copy are zeroed for 512 bytes and left alone after that; the object can be used again; a loan that is still coming
// back is not mixed with a new one; a copy that cannot be made is reported, until the next loan, and never handed out; and the object can go while copies are in flight.
// Exit 77 without a CUDA device.
#include "strata/core/loan_return.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using strata::core::LoanReturn;

namespace {
int failures = 0;
void check(bool good, const char* what) {
    std::printf("%s: %s\n", good ? "ok" : "FAIL", what);
    failures += !good;
}
void must(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}
constexpr size_t kRoom = 16 << 20, kBytes = kRoom - 4096, kFirst = 64 << 20;   // large, so that a copy handed out too early is still on its way
constexpr int kCopies = 20;
constexpr uint8_t kOld = 0xEE;   // what the prompt left in the lent memory

struct Rig {
    uint8_t *host = nullptr, *dev = nullptr;
    cudaStream_t side = nullptr;   // reads back beside the copies
    Rig() {
        must(cudaMallocHost((void**) &host, kFirst + kCopies * kRoom), "host");
        must(cudaMalloc((void**) &dev, kFirst + kCopies * kRoom), "device");
        must(cudaStreamCreate(&side), "stream");
        for (size_t i = 0; i < kFirst + kCopies * kRoom; ++i) host[i] = (uint8_t) (1 + (i * 2654435761u >> 13) % 200);
        soil();
    }
    void soil() { must(cudaMemset(dev, kOld, kFirst + kCopies * kRoom), "memset"); }
    LoanReturn::Copy first() const { return {dev, host, kFirst, kFirst, -1, -1}; }
    std::vector<LoanReturn::Copy> copies() const {
        std::vector<LoanReturn::Copy> v;
        for (int k = 0; k < kCopies; ++k) {
            const int at = (k * 7) % kCopies;   // not in the order of the addresses
            v.push_back({dev + kFirst + at * kRoom, host + kFirst + at * kRoom, kBytes, kRoom, 1000 + k, at});
        }
        return v;
    }
    std::vector<uint8_t> back(const void* p, size_t n) const {
        std::vector<uint8_t> v(n);
        must(cudaMemcpyAsync(v.data(), p, n, cudaMemcpyDeviceToHost, side), "read back");
        must(cudaStreamSynchronize(side), "read back");
        return v;
    }
    // The end first, in a read so short that a copy still on its way is caught.
    bool end_there(const LoanReturn::Copy& c) const {
        constexpr size_t n = 4096;
        const auto v = back((const uint8_t*) c.dst + c.bytes - n, n);
        return std::equal(v.begin(), v.end(), (const uint8_t*) c.src + c.bytes - n);
    }
    bool there(const LoanReturn::Copy& c) const {
        if (!end_there(c)) return false;
        const auto v = back(c.dst, c.bytes);
        return std::equal(v.begin(), v.end(), (const uint8_t*) c.src);
    }
    bool tail_right(const LoanReturn::Copy& c) const {
        const auto v = back((const uint8_t*) c.dst + c.bytes, c.room - c.bytes);
        return std::all_of(v.begin(), v.begin() + 512, [](uint8_t b) { return b == 0; }) &&
               std::all_of(v.begin() + 512, v.end(), [](uint8_t b) { return b == kOld; });
    }
};

void one_loan(LoanReturn& loan, const Rig& rig, const char* name) {
    std::printf("%s\n", name);
    std::string err;
    int threads = 0;
    check(loan.begin(rig.first(), rig.copies(), [&] { ++threads; }, err), "begun");
    check(loan.active(), "active");
    check(!loan.begin({}, rig.copies(), {}, err) && !err.empty(), "a second loan is refused while the first comes back");
    check(loan.wait_first(err) && rig.there(rig.first()), "the first copy is there once wait_first returns");
    std::vector<int64_t> tags;
    bool there = true, tails = true, good = true;
    while (loan.active()) {
        std::vector<LoanReturn::Copy> now;
        good = loan.take(false, [&](const LoanReturn::Copy& c) { now.push_back(c); }, err) && good;
        if (!now.empty()) there &= rig.end_there(now.back());   // the last one landed last
        for (const auto& c : now) { tags.push_back(c.tag); there &= rig.there(c); tails &= rig.tail_right(c); }
    }
    check(good && threads == 1, "no error, and the caller's hook ran once on the copying thread");
    check(there, "every copy was on the device when it was handed out");
    check(tails, "512 zero bytes behind each copy, the rest as it was");
    bool order = tags.size() == (size_t) kCopies;
    for (size_t k = 0; order && k < tags.size(); ++k) order = tags[k] == 1000 + (int64_t) k;
    check(order, "each copy once, in the order given");
}
}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) { std::printf("no CUDA device (skipped)\n"); return 77; }
    Rig rig;
    std::string err;
    LoanReturn loan;
    check(!loan.active() && loan.wait_first(err) && loan.take(true, [](const LoanReturn::Copy&) { check(false, "nothing to hand out"); }, err), "nothing lent: nothing to do");
    one_loan(loan, rig, "a loan");
    rig.soil();
    one_loan(loan, rig, "the same object again");

    std::printf("waiting for all of it, without a first copy\n");
    rig.soil();
    int n = 0;
    check(loan.begin({}, rig.copies(), {}, err) && loan.wait_first(err), "begun, and there is no first copy to wait for");
    check(loan.take(true, [&](const LoanReturn::Copy& c) { n += rig.there(c); }, err) && n == kCopies && !loan.active(), "one call hands out everything");

    std::printf("a copy that cannot be made\n");
    rig.soil();
    auto bad = rig.copies();
    bad[kCopies - 1].src = nullptr;
    n = 0;
    err.clear();
    bool last = false;
    check(loan.begin(rig.first(), bad, {}, err), "begun");
    check(!loan.take(true, [&](const LoanReturn::Copy& c) { ++n; last |= c.src == nullptr; }, err) && !err.empty(), "reported");
    check(!last && n < kCopies && !loan.active(), "never handed out, and the loan is over");

    std::printf("a first copy that cannot be made\n");
    rig.soil();
    auto first = rig.first();
    first.src = nullptr;
    n = 0;
    check(loan.begin(first, rig.copies(), {}, err), "begun");
    err.clear();
    check(!loan.wait_first(err) && !err.empty(), "wait_first reports it");
    check(!loan.take(true, [&](const LoanReturn::Copy&) { ++n; }, err) && n == 0, "and nothing after it is handed out");
    err.clear();
    check(!loan.active() && !loan.wait_first(err) && !err.empty(), "it stays reported once the loan is over");
    check(loan.begin(rig.first(), rig.copies(), {}, err) && loan.wait_first(err) && loan.take(true, [](const LoanReturn::Copy&) {}, err),
          "until the next loan, which works");

    std::printf("an object that goes while copies are in flight\n");
    rig.soil();
    {
        LoanReturn gone;
        check(gone.begin(rig.first(), rig.copies(), {}, err), "begun");
    }
    bool all = rig.there(rig.first());
    for (const auto& c : rig.copies()) all &= rig.there(c);
    check(all, "its thread made all of them first");
    std::printf(failures ? "%d FAILED\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
