// include/strata/kernels/gpu_keepalive.hpp - keeps the GPU's clocks up between requests (STRATA_GPU_KEEPALIVE).
//
// A card with nothing to run lowers its clocks within about two seconds, and raises them again only after some 0.3 s of work, during which everything runs many
// times slower (GTX 1660 Ti on Windows: 300 MHz, memory at 405 MHz, kernels 12-18 times slower).  Every message of a chat pays that at its start.  The driver
// goes by the share of time in which a kernel runs, not by how much of the card it uses, so one thread that waits is enough, and costs far less power than work.
#pragma once

#include <cstdint>
#include <memory>

namespace strata::kernels {

class GpuKeepalive {
public:
    /// On the calling thread's current device.  From idle() on, for `window_s` seconds, one thread of one kernel occupies the GPU for `busy_ms` of every `period_ms`.
    /// The defaults hold a GTX 1660 Ti at full clocks; 60 ms of 500 already lets them sag.
    explicit GpuKeepalive(double window_s, double busy_ms = 90, double period_ms = 500);
    ~GpuKeepalive();
    GpuKeepalive(const GpuKeepalive&) = delete;
    GpuKeepalive& operator=(const GpuKeepalive&) = delete;

    /// The GPU has nothing to do from now on.  Opens a window if busy(true) came since the last one opened, or none has yet; otherwise what is left of it goes on.
    void idle();
    /// Something else is about to run: no new burst starts, and one that runs ends within a fraction of a millisecond.  `new_window`: it is work that shows
    /// the engine is in use, so the next idle() opens a new window.
    void busy(bool new_window = true);
    /// Bursts started so far.
    int64_t bursts() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::kernels
