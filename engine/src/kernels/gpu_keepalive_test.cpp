// src/kernels/gpu_keepalive_test.cpp - GpuKeepalive: the GPU is occupied for the asked share of an idle time, freed at once when work comes, and left alone after
// the window (GPU, no model).  Whether the clocks stay up is the driver's doing and not checked here.  Exit 77 without a CUDA device.
#include "strata/kernels/gpu_keepalive.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <memory>
#include <thread>

namespace {
using Clock = std::chrono::steady_clock;
int failures = 0;
void check(bool good, const char* what) {
    std::printf("%s: %s\n", good ? "ok" : "FAIL", what);
    failures += !good;
}
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
void sleep_ms(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }
double occupied_ms(double span_ms) {   // how long the device is busy within the span: a synchronize returns when it is not
    double busy = 0;
    for (const auto t0 = Clock::now(); ms_since(t0) < span_ms;) {
        const auto t = Clock::now();
        cudaDeviceSynchronize();
        const double w = ms_since(t);
        if (w > 2.0) busy += w;
        sleep_ms(1);
    }
    return busy;
}
bool wait_for_burst(const strata::kernels::GpuKeepalive& k, int64_t after) {
    for (const auto t0 = Clock::now(); ms_since(t0) < 3000; sleep_ms(1))
        if (k.bursts() > after) return true;
    return false;
}
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) { std::printf("no CUDA device (skipped)\n"); return 77; }
    using strata::kernels::GpuKeepalive;
    {
        GpuKeepalive k(60, 100, 400);
        sleep_ms(600);
        check(k.bursts() == 0, "nothing runs before the first idle()");
        k.busy();
        k.idle();
        const double busy = occupied_ms(4000);
        std::printf("   occupied %.0f of 4000 ms, %lld bursts\n", busy, (long long) k.bursts());
        check(busy > 700 && busy < 1500, "occupied for about 100 ms of every 400");
        check(k.bursts() >= 8 && k.bursts() <= 11, "a burst every 400 ms");
    }
    {
        GpuKeepalive k(60, 1000, 1500);   // bursts long enough that one runs when busy() is called
        bool started = true;
        for (int i = 0; i < 3; ++i) {
            const int64_t before = k.bursts();
            k.idle();
            started &= wait_for_burst(k, before);
            sleep_ms(50);
            const auto t = Clock::now();
            k.busy();
            cudaDeviceSynchronize();
            check(ms_since(t) < 5, "the GPU is free within 5 ms of busy()");
        }
        check(started, "idle() starts bursts again after each busy()");
        const int64_t at = k.bursts();
        sleep_ms(1800);
        check(k.bursts() == at, "no burst while the engine is busy");
    }
    {
        auto k = std::make_unique<GpuKeepalive>(60, 1000, 1500);
        k->idle();
        const bool ran = wait_for_burst(*k, 0);
        const auto t = Clock::now();
        k.reset();
        check(ran && ms_since(t) < 100, "destroyed in the middle of a burst without waiting for its end");
    }
    {
        GpuKeepalive k(1.0, 50, 200);
        k.idle();
        sleep_ms(600);
        k.busy(false);   // e.g. a status query between requests
        k.idle();
        sleep_ms(700);
        const int64_t at = k.bursts();
        sleep_ms(700);
        check(at >= 4 && k.bursts() == at, "the window ends, and busy(false) does not extend it");
        k.busy();
        k.idle();
        check(wait_for_burst(k, at), "the next request opens a new window");
    }
    std::printf(failures ? "%d FAILED\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
