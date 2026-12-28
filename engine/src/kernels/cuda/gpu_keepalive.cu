// src/kernels/cuda/gpu_keepalive.cu - see gpu_keepalive.hpp
#include "strata/kernels/gpu_keepalive.hpp"
#include "strata/platform/aux_cpus.hpp"
#include "strata/platform/thread_name.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <thread>

namespace strata::kernels {
namespace {
// Runs until the host sets *stop.  The timer is a safety net for a host thread that is held up: Windows resets a card whose kernel runs for two seconds.
__global__ void keepalive_kernel(const volatile int* stop, unsigned long long limit_ns) {
    const auto now = [] { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; };
    for (const unsigned long long t0 = now(); !*stop && now() - t0 < limit_ns;) {}
}
}  // namespace

struct GpuKeepalive::Impl {
    using Clock = std::chrono::steady_clock;
    using Ms = std::chrono::duration<double, std::milli>;
    const double window_s, busy_ms, period_ms;
    int device = 0;
    cudaStream_t stream = nullptr;
    std::mutex mu;
    std::condition_variable cv;
    volatile int* stop = nullptr;   // pinned host memory, read by the kernel
    bool is_idle = false, renew = true, quit = false;
    Clock::time_point window_end;
    int64_t n = 0;
    std::thread worker;

    Impl(double w, double b, double p) : window_s(std::min(w, 1e6)), busy_ms(b), period_ms(p) {
        if (cudaGetDevice(&device) != cudaSuccess) { (void) cudaGetLastError(); std::fprintf(stderr, "GPU keep-alive: no device, off\n"); return; }
        worker = std::thread([this] { run(); });
    }
    ~Impl() {
        { std::lock_guard<std::mutex> lk(mu); quit = true; if (stop) *stop = 1; }
        cv.notify_all();
        if (worker.joinable()) worker.join();
    }

    bool ok(cudaError_t e, const char* what) {
        if (e != cudaSuccess) std::fprintf(stderr, "GPU keep-alive: %s: %s; off from here\n", what, cudaGetErrorString(e));
        return e == cudaSuccess;
    }
    void run() {
        strata::platform::name_this_thread("strata-gpuawake");
        strata::aux_cpus::pin_current_thread();
        void* flag = nullptr;
        if (!ok(cudaSetDevice(device), "device") || !ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream") || !ok(cudaHostAlloc(&flag, sizeof(int), cudaHostAllocMapped), "flag")) {
            if (stream) (void) cudaStreamDestroy(stream);
            return;
        }
        std::unique_lock<std::mutex> lk(mu);
        stop = static_cast<volatile int*>(flag);
        while (!quit) {
            if (!is_idle) { cv.wait(lk, [&] { return quit || is_idle; }); continue; }
            const auto t0 = Clock::now();
            // busy() and idle() can both have been called by the time this thread wakes, so a window that has reopened counts too
            if (t0 >= window_end) { cv.wait(lk, [&] { return quit || !is_idle || Clock::now() < window_end; }); continue; }
            *stop = 0;
            ++n;
            keepalive_kernel<<<1, 1, 0, stream>>>(stop, (unsigned long long) (2 * busy_ms * 1e6));
            if (!ok(cudaGetLastError(), "launch")) break;
            (void) cudaStreamQuery(stream);   // Windows collects launches and submits them later; a query submits them now
            (void) cudaGetLastError();        // its "not ready" is no failure of the next launch
            cv.wait_for(lk, Ms(busy_ms), [&] { return quit || !is_idle; });
            *stop = 1;
            if (!ok(cudaStreamSynchronize(stream), "burst")) break;   // microseconds: the kernel sees the flag
            cv.wait_until(lk, t0 + std::chrono::duration_cast<Clock::duration>(Ms(period_ms)), [&] { return quit || !is_idle; });
        }
        stop = nullptr;
        lk.unlock();
        (void) cudaStreamDestroy(stream);
        (void) cudaFreeHost(flag);
    }
};

GpuKeepalive::GpuKeepalive(double window_s, double busy_ms, double period_ms) : impl_(std::make_unique<Impl>(window_s, busy_ms, period_ms)) {}
GpuKeepalive::~GpuKeepalive() = default;

void GpuKeepalive::idle() {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (impl_->is_idle) return;
    impl_->is_idle = true;
    if (impl_->renew) impl_->window_end = Impl::Clock::now() + std::chrono::duration_cast<Impl::Clock::duration>(std::chrono::duration<double>(impl_->window_s));
    impl_->renew = false;
    impl_->cv.notify_all();
}

void GpuKeepalive::busy(bool new_window) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->is_idle = false;
    impl_->renew |= new_window;
    if (impl_->stop) *impl_->stop = 1;   // here, not only in the worker: on a loaded CPU that thread may wake late
    impl_->cv.notify_all();
}

int64_t GpuKeepalive::bursts() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->n;
}

}  // namespace strata::kernels
