#pragma once
// include/strata/core/loan_return.hpp - gives memory that was lent to a prompt its contents back while the caller goes on.
//
// A prompt borrows expert cache slots and the draft layer's experts for its buffers, and their bytes come back from RAM over the link.  LoanReturn
// makes those copies on a thread and a stream of its own.  The caller goes on with the experts marked as not in VRAM, and at a point where nothing runs
// on the device `take` hands it the copies that have landed.  Until a copy has been handed out nobody may read its memory.
//
// One copy can go first: the draft layer's experts are needed right after the first answer window, the slots only make the next windows faster.
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace strata::core {

class LoanReturn {
public:
    struct Copy {
        void* dst = nullptr;         ///< device memory of `room` bytes
        const void* src = nullptr;   ///< host memory, best pinned: the thread stages pageable memory itself
        size_t bytes = 0;            ///< how much to copy; up to 512 bytes behind it are zeroed, as ExpertCache's fills do
        size_t room = 0;
        int64_t tag = 0;             ///< the caller's
        int32_t slot = 0;            ///< the caller's
    };

    LoanReturn() = default;
    ~LoanReturn() {
        if (thread_.joinable()) thread_.join();
        if (stream_ != nullptr) (void) cudaStreamDestroy(stream_);
    }
    LoanReturn(const LoanReturn&) = delete;
    LoanReturn& operator=(const LoanReturn&) = delete;

    /// Starts the copies on the calling thread's device: `first` (bytes 0: none), then `copies` in their order.  The device must be done with all of
    /// that memory.
    /// `on_thread` (may be empty) runs on the thread before them.  False: nothing was started.
    bool begin(Copy first, std::vector<Copy> copies, std::function<void()> on_thread, std::string& err) {
        if (active_) { err = "loan return: the last loan is still coming back"; return false; }
        int device = 0;
        cudaError_t e = cudaGetDevice(&device);
        if (e == cudaSuccess && stream_ == nullptr) e = cudaStreamCreate(&stream_);
        if (e != cudaSuccess) {
            err = std::string("loan return: no stream: ") + cudaGetErrorString(e);
            return false;
        }
        first_ = first;
        copies_ = std::move(copies);
        landed_ = taken_ = 0;
        first_landed_ = done_ = false;
        error_ = cudaSuccess;
        bad_ = false;
        thread_ = std::thread([this, device, hook = std::move(on_thread)] { run(device, hook); });
        active_ = true;
        return true;
    }

    /// Some of the last loan has not been handed out.
    bool active() const { return active_; }

    /// Waits until the first copy has landed.  False when it could not be made, and after any loan that failed, until the next begin.
    bool wait_first(std::string& err) {
        if (!active_) return !(error_ != cudaSuccess || bad_) || failed(err);
        if (first_.bytes == 0) return true;
        while (!first_landed_.load(std::memory_order_acquire) && !done_.load(std::memory_order_acquire)) std::this_thread::yield();
        return first_landed_.load(std::memory_order_acquire) || failed(err);
    }

    /// Calls `use(copy)` for every copy that has landed since the last call, in order (`wait`: for all of them, once they have).  After the last one the
    /// loan is over.  False when a copy failed: it and those after it are not handed out, and the loan is over.
    template <class Use> bool take(bool wait, Use&& use, std::string& err) {
        if (!active_) return true;
        if (wait) thread_.join();
        const bool done = done_.load(std::memory_order_acquire);   // before landed_: once it is set, landed_ is final
        for (const size_t to = landed_.load(std::memory_order_acquire); taken_ < to; ++taken_) use(static_cast<const Copy&>(copies_[taken_]));
        if (!done) return true;
        if (thread_.joinable()) thread_.join();
        active_ = false;
        return !(error_ != cudaSuccess || bad_) || failed(err);
    }

private:
    static constexpr size_t kGroup = 16;   ///< copies between two waits: ~25 MB, 2 ms at 12 GB/s, so the wait's own cost does not show

    bool failed(std::string& err) const {
        err = std::string("loan return: a copy back to the device failed: ") +
              (bad_ ? "it has no source, no target or no room" : cudaGetErrorString((cudaError_t) error_.load()));
        return false;
    }
    static bool good(const Copy& c) { return c.dst != nullptr && c.src != nullptr && c.bytes <= c.room; }
    cudaError_t queue(const Copy& c) const {
        cudaError_t e = cudaMemcpyAsync(c.dst, c.src, c.bytes, cudaMemcpyHostToDevice, stream_);
        if (e == cudaSuccess && c.bytes < c.room) e = cudaMemsetAsync((uint8_t*) c.dst + c.bytes, 0, std::min<size_t>(512, c.room - c.bytes), stream_);
        return e;
    }
    void run(int device, const std::function<void()>& hook) {
        if (hook) hook();
        cudaError_t e = cudaSetDevice(device);
        if (e == cudaSuccess && first_.bytes > 0 && !(bad_ = !good(first_))) {
            if ((e = queue(first_)) == cudaSuccess) e = cudaStreamSynchronize(stream_);
            if (e == cudaSuccess) first_landed_.store(true, std::memory_order_release);
        }
        for (size_t k = 0; k < copies_.size() && e == cudaSuccess && !bad_;) {
            const size_t to = std::min(copies_.size(), k + kGroup);
            for (; k < to && e == cudaSuccess && !(bad_ = !good(copies_[k])); ++k) e = queue(copies_[k]);
            const cudaError_t s = cudaStreamSynchronize(stream_);   // also after an error: nothing may be in flight when the loan is over
            if (e == cudaSuccess) e = s;
            if (e == cudaSuccess && !bad_) landed_.store(k, std::memory_order_release);
        }
        error_ = e;
        done_.store(true, std::memory_order_release);
    }

    cudaStream_t stream_ = nullptr;
    std::thread thread_;
    Copy first_;
    std::vector<Copy> copies_;
    size_t taken_ = 0;
    bool active_ = false;
    std::atomic<size_t> landed_{0};
    std::atomic<bool> first_landed_{false}, done_{false}, bad_{false};
    std::atomic<int> error_{0};
};

}  // namespace strata::core
