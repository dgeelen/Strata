// src/prefill/side_upload_test.cpp - side_upload(): the copy runs while the compute stream is still busy, and what that stream does next sees the new bytes (GPU, no
// model).  Exit 77 without a CUDA device.
#include "strata/prefill/side_upload.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

namespace {
int failures = 0;
void check(bool good, const char* what) {
    std::printf("%s: %s\n", good ? "ok" : "FAIL", what);
    failures += !good;
}
std::atomic<bool> hold{false};
void wait_for_release(void*) {
    while (hold.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
}
bool done_within(cudaEvent_t e, int ms) {
    for (int i = 0; i < ms; ++i) {
        if (cudaEventQuery(e) == cudaSuccess) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return false;
}
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) { std::printf("no CUDA device (skipped)\n"); return 77; }
    using strata::prefill::side_upload;
    constexpr size_t kBytes = 8u << 20;
    cudaStream_t cs = nullptr, side = nullptr;
    cudaEvent_t done = nullptr;
    void *dev = nullptr, *up = nullptr, *back = nullptr;
    if (cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking) != cudaSuccess || cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking) != cudaSuccess ||
        cudaMalloc(&dev, kBytes) != cudaSuccess || cudaHostAlloc(&up, kBytes, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&back, kBytes, cudaHostAllocDefault) != cudaSuccess) {
        std::printf("no streams or memory\n");
        return 1;
    }
    for (int round = 1; round <= 3; ++round) {   // the event is made once and used again
        std::memset(up, round, kBytes);
        hold = true;
        cudaLaunchHostFunc(cs, wait_for_release, nullptr);
        check(side_upload(dev, up, kBytes, side, done, cs), "the copy is queued");
        check(done != nullptr && done_within(done, 2000), "it finishes while the compute stream is held up");
        check(cudaStreamQuery(cs) == cudaErrorNotReady, "which it still is");
        cudaMemcpyAsync(back, dev, kBytes, cudaMemcpyDeviceToHost, cs);
        hold = false;
        cudaStreamSynchronize(cs);
        check(std::memcmp(back, up, kBytes) == 0, "the compute stream then reads the new bytes");
    }
    {
        std::memset(up, 9, kBytes);
        hold = true;
        cudaLaunchHostFunc(side, wait_for_release, nullptr);   // the copy is late
        check(side_upload(dev, up, kBytes, side, done, cs), "a late copy is queued");
        cudaMemcpyAsync(back, dev, kBytes, cudaMemcpyDeviceToHost, cs);
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        check(cudaStreamQuery(cs) == cudaErrorNotReady, "the compute stream waits for it");
        hold = false;
        cudaStreamSynchronize(cs);
        check(std::memcmp(back, up, kBytes) == 0, "and reads the new bytes");
    }
    {
        cudaEvent_t none = nullptr;
        check(!side_upload(dev, up, kBytes, nullptr, none, cs) && none == nullptr, "without a stream of its own it does nothing and says so");
        std::memset(back, 1, kBytes);
        cudaMemcpyAsync(back, dev, kBytes, cudaMemcpyDeviceToHost, cs);
        cudaStreamSynchronize(cs);
        check(static_cast<const unsigned char*>(back)[0] == 9, "the device's bytes stay as they were");
    }
    return failures ? 1 : 0;
}
