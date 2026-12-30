// Host-to-device copies beside the compute stream (STRATA_CPU_ROWS_SIDE).  A copy on the compute stream waits for everything queued there before it.  The rows of
// the CPU's experts are usually ready while the GPU's experts still run, so on a stream of their own they can go up in that time.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>

namespace strata::prefill {

/// Copies `bytes` from pinned host memory on `side`, and makes `cs` wait for it before whatever is queued there next.  Nothing queued on `cs` before may touch those
/// bytes of `dst`.  `done` is made on first use and is the caller's to destroy.  False: no `side`, or CUDA refused; then `cs` waits for nothing.
inline bool side_upload(void* dst, const void* src, size_t bytes, cudaStream_t side, cudaEvent_t& done, cudaStream_t cs) {
    if (side == nullptr) return false;
    if (done == nullptr && cudaEventCreateWithFlags(&done, cudaEventDisableTiming) != cudaSuccess) return false;
    return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, side) == cudaSuccess && cudaEventRecord(done, side) == cudaSuccess &&
           cudaStreamWaitEvent(cs, done, 0) == cudaSuccess;
}

}  // namespace strata::prefill
