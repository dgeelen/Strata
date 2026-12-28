// src/kernels/cuda/null_expert.cuh - what the grouped-expert kernels do with an expert whose weights are missing.  For every file that includes i8_expert.cuh,
// inside its anonymous namespace.  Each such file has counters of its own; those of iq_kernels.cu are the ones that are read.
#pragma once

// #8706 (A24.1): decode null-expert pointer guard.
// Every CUDA grouped-expert decode kernel validates grp_ptr[g] before dereferencing;
// if null, it records the hit and zeros this CTA's slice of the output buffer so
// downstream SwiGLU / routed-combine sees exact 0.0f without an illegal address fault.
__device__ unsigned int g_decode_null_expert_hits = 0u;
#ifdef STRATA_Q4_LITE
__device__ unsigned int* g_decode_null_expert_mapped = nullptr;
#endif

__device__ __forceinline__ void iq_record_null_expert() {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        atomicAdd(&g_decode_null_expert_hits, 1u);
#ifdef STRATA_Q4_LITE
        if (g_decode_null_expert_mapped != nullptr) {
            atomicAdd(g_decode_null_expert_mapped, 1u);
        }
#endif
    }
}

__device__ __forceinline__ void iq_zero_hq_tile(block_q8_1* hq, int hb, int b_col, int e0, int e1,
                                                int tid, int nthreads) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = nthreads >> 5;
    for (int e = e0 + warp; e < e1; e += nwarps) {
        block_q8_1* y = hq + (size_t) e * (size_t) hb + (size_t) b_col;
        y->qs[lane] = 0;
        if (lane == 0) y->ds = __halves2half2(__float2half(0.0f), __float2half(0.0f));
    }
}

__device__ __forceinline__ void iq_zero_down_rows(float* out, const int32_t* ent_dst, int n_embd,
                                                  int row0, int nrow, int e0, int e1, int tid, int nthreads) {
    const int count = (e1 - e0) * nrow;
    for (int i = tid; i < count; i += nthreads) {
        const int e = e0 + i / nrow;
        const int r = row0 + i % nrow;
        if (r < n_embd) out[(size_t) ent_dst[e] * (size_t) n_embd + (size_t) r] = 0.0f;
    }
}

__device__ __forceinline__ void iq_zero_gu_rows(float* gate, float* up, int n_ff,
                                                int row0, int nrow, int e0, int e1, int tid, int nthreads) {
    const int total_rows = 2 * n_ff;
    const int count = (e1 - e0) * nrow;
    for (int i = tid; i < count; i += nthreads) {
        const int e = e0 + i / nrow;
        const int row = row0 + i % nrow;
        if (row < total_rows) {
            const bool is_up = row >= n_ff;
            const int r = is_up ? row - n_ff : row;
            (is_up ? up : gate)[(size_t) e * (size_t) n_ff + (size_t) r] = 0.0f;
        }
    }
}
