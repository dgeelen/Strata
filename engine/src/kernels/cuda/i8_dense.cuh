// src/kernels/cuda/i8_dense.cuh - the int8 dot-product kernel of a large dense projection (native_dense_i8, tile code 9; CUDA only).  Included by
// iq_kernels.cu after i8_expert.cuh, inside its anonymous namespace: it uses that file's block decode (i8_pack, i8_convert), loads and q8_1 image.
//
// i8b_kernel, which native_dense_i8 otherwise borrows from the experts, has every thread load, decode and multiply.  A thread then carries the next
// stage's raw data through the dot loop (more than 128 registers), so an SM holds 8 warps of it, and they stall on instruction latency with the FMA pipe, which
// also runs dp4a on Turing, 53-62% busy (Nsight Compute, GTX 1660 Ti).  Here the 16 warps of a block have two roles:
//   * I8D_LW = 4 warps, one on each of the SM's schedulers, only load: thread t owns weight row t and tokens t and 128 + t of the tile;
//   * the other 12 only multiply: warp c owns I8D_EW tokens, its lane l the weight rows l, l + 32, l + 64, l + 96.  They need the 128 registers a thread may have
//     at 512 threads for the sums (4 rows x 16 tokens), 4 rows of weights and the rows' scales.
// Both walk K in stages of 64 values over two shared-memory buffers, with a barrier a stage: the loaders store stage st + 1 in one while the others multiply
// stage st from the other.  A loader has the raw bytes of a stage in registers before that stage starts, so it waits for no load inside one; loading and storing
// within the same stage made the multiplying warps wait at the barrier (GDN qkv 7-10% slower).
// Shared-memory reads wait behind global loads in the same queue, so the loads are as wide as the data allows: 16 bytes each.
//
// Per 32 values and (token, row): 8 dp4a, and 2 fused multiply-adds (3 with a minimum):
//   s = dp4a chain started at the bits of 1.5 x 2^23 (I8B_MAGIC), which reads as the float 1.5 x 2^23 + sum because |sum| <= 32 x 128 x 127 < 2^22;
//   fma(s, k, -1.5 x 2^23 k) = sum x k, rounded once.  k = base x the integer scale has at most 17 significant bits (fp16's 11 and 6), so the constant is exact.
// i8b_kernel multiplies sum x scale by base x d_x instead, so the two differ in the last bits (relative RMS ~1e-7).
//
// GTX 1660 Ti, Qwen4-35B-A3B's projections, 2,048 tokens, this kernel against i8b_kernel, the quantization of X before either left out: GDN qkv / gate (Q5_K) 0.76-0.80 of the time, IQ4_XS 0.76-0.81, the
// hyper-connection down / up (Q8_0) 0.60 / 0.83.  Other sizes, where i8b_kernel can be faster: i8_dense_rule.hpp.
constexpr int I8D_NT = 512, I8D_LW = 4, I8D_ROWS = 128;
constexpr int I8D_LD = 20;                  // words a row of 16 (two sub-blocks): a warp's 16-byte accesses to consecutive rows meet no bank twice
constexpr int I8D_HR = I8D_ROWS + 16;       // records from a row's first sub-block to its second
// Tokens a multiplying warp owns.  Q5_K's fourth value a row (the minimum) does not fit beside the sums of 16 tokens: the compiler spills (GDN qkv 4% slower).
__host__ __device__ constexpr int i8d_ew(int t) { return i8_min_type(t) ? 12 : 16; }
__host__ __device__ constexpr int i8d_tokens(int t) { return (I8D_NT / 32 - I8D_LW) * i8d_ew(t); }   // of a tile

// shared memory, in words: stage weights x2 | stage activations x2 | row records {k, minimum} x2 | token records {d_x, d_x sum(a)} x2 (the second value for the
// types with a minimum only)
template <int T>
struct I8DSmem {
    static constexpr int BM = i8d_tokens(T), NF = i8_min_type(T) ? 2 : 1, HT = BM + 16;   // HT: I8D_HR of the tokens
    static constexpr int SZ_W = I8D_ROWS * I8D_LD, SZ_A = BM * I8D_LD, SZ_R = NF * (I8D_HR + I8D_ROWS), SZ_T = NF * (HT + BM);
    static constexpr int o_a = 2 * SZ_W, o_r = o_a + 2 * SZ_A, o_t = o_r + 2 * SZ_R;
    static constexpr size_t bytes = (size_t) (o_t + 2 * SZ_T) * 4;
};
static_assert(I8DSmem<8>::bytes <= 64 * 1024 && I8DSmem<13>::bytes <= 64 * 1024 && I8DSmem<23>::bytes <= 64 * 1024, "the most a block may have on Turing");

// The raw bytes a loading thread holds of one stage, and the decode of them into the stage's buffer.
template <int T>
struct I8DLoader {
    using SM = I8DSmem<T>;
    uint32_t* sm;
    I8P w, a0, a1;     // the weight row; the activations of the thread's two tokens
    int tid;
    bool has0, has1;   // the tile has these tokens
    uint32_t kv[4];
    uint32_t r[I8NR<T>];                // a sub-block's words as i8_pack reads them; the block's header stays here through its four stages
    uint32_t rw[20], ra0[20], ra1[20];

    // 80 bytes from p (aligned to 16)
    static __device__ __forceinline__ void load80(I8P p, uint32_t (&v)[20]) {
#pragma unroll
        for (int k = 0; k < 5; ++k) {
            const uint4 c = i8_ld128(p + 16 * k);
            v[4 * k] = c.x; v[4 * k + 1] = c.y; v[4 * k + 2] = c.z; v[4 * k + 3] = c.w;
        }
    }
    __device__ __forceinline__ void load(int st) {
        const int s4 = st & 3;   // the stage's place in its 256-value super-block
        if constexpr (T == 13) {   // both sub-blocks of a stage are in the same 32 code bytes (low and high nibbles)
            I8P const b = w + (size_t) (st >> 2) * 176;
            const uint4 c0 = i8_ld128(b + 48 + 32 * s4), c1 = i8_ld128(b + 64 + 32 * s4);
            r[0] = c0.x; r[1] = c0.y; r[2] = c0.z; r[3] = c0.w;
            r[4] = c1.x; r[5] = c1.y; r[6] = c1.z; r[7] = c1.w;
            if (s4 == 0) {
                const uint4 h = i8_ld128(b), b0 = i8_ld128(b + 16), b1 = i8_ld128(b + 32);
                r[8] = h.x; r[9] = h.y; r[10] = h.z; r[11] = h.w;
                r[12] = b0.x; r[13] = b0.y; r[14] = b0.z; r[15] = b0.w;
                r[16] = b1.x; r[17] = b1.y; r[18] = b1.z; r[19] = b1.w;
            }
        } else if constexpr (T == 23) {   // 136-byte blocks, the codes 8 bytes in: aligned to 16 in every second block
            I8P const b = w + (size_t) (st >> 2) * 136, q = b + 8 + 32 * s4;
            if ((st >> 2) & 1) {
                const uint4 c0 = i8_ld128(q), c1 = i8_ld128(q + 16);
                rw[0] = c0.x; rw[1] = c0.y; rw[2] = c0.z; rw[3] = c0.w;
                rw[4] = c1.x; rw[5] = c1.y; rw[6] = c1.z; rw[7] = c1.w;
            } else {
                const uint2 c0 = i8_ld64(q), c2 = i8_ld64(q + 24);
                const uint4 c1 = i8_ld128(q + 8);
                rw[0] = c0.x; rw[1] = c0.y; rw[2] = c1.x; rw[3] = c1.y;
                rw[4] = c1.z; rw[5] = c1.w; rw[6] = c2.x; rw[7] = c2.y;
            }
            if (s4 == 0) {
                const uint2 h = i8_ld64(b);
                r[4] = h.x; r[5] = h.y;
            }
        } else {
            // Q8_0: the stage's two 34-byte blocks start 4 s4 bytes past a 16-byte boundary; the 80 bytes from there hold them and stay inside the
            // super-block's 272
            load80(w + (size_t) st * 68 - 4 * s4, rw);
        }
        // a token's two 36-byte q8_1 blocks: the same, 8 bytes past a boundary in odd stages
        if (has0) load80(a0 + (size_t) st * 72 - 8 * (st & 1), ra0);
        if (has1) load80(a1 + (size_t) st * 72 - 8 * (st & 1), ra1);
    }
    __device__ __forceinline__ void put_w(int b, int half, int ib) const {
        uint32_t p[I8NW<T>], q[8];
        int m0, m1;
        float base, mn = 0.0f;
        i8_pack<T>(r, ib, p);
        i8_convert<T>(p, nullptr, nullptr, kv, q, m0, m1, base, ib, &mn);
        uint4* const d = (uint4*) (sm + b * SM::SZ_W + tid * I8D_LD + half * 8);
        d[0] = make_uint4(q[0], q[1], q[2], q[3]);
        d[1] = make_uint4(q[4], q[5], q[6], q[7]);
        float* const f = (float*) (sm + SM::o_r + b * SM::SZ_R) + SM::NF * (half * I8D_HR + tid);
        const float k = i8_unit_scale(T) ? base : base * (float) m0;
        if constexpr (i8_min_type(T)) *(float2*) f = make_float2(k, mn);
        else *f = k;
    }
    __device__ __forceinline__ void put_a(int b, int tok, const uint32_t (&v)[20]) const {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint32_t q[9];
#pragma unroll
            for (int k = 0; k < 9; ++k) q[k] = b ? v[9 * half + k + 2] : v[9 * half + k];   // b: the stage's parity, so load's 8 bytes
            uint4* const d = (uint4*) (sm + SM::o_a + b * SM::SZ_A + tok * I8D_LD + half * 8);
            d[0] = make_uint4(q[1], q[2], q[3], q[4]);
            d[1] = make_uint4(q[5], q[6], q[7], q[8]);
            float* const f = (float*) (sm + SM::o_t + b * SM::SZ_T) + SM::NF * (half * SM::HT + tok);
            const float dx = __uint_as_float(q[0]);
            if constexpr (i8_min_type(T)) {
                int sum = 0;
#pragma unroll
                for (int k = 1; k < 9; ++k) sum = ggml_cuda_dp4a((int) q[k], 0x01010101, sum);
                *(float2*) f = make_float2(dx, dx * (float) sum);
            } else *f = dx;
        }
    }
    __device__ __forceinline__ void store(int st) {
        const int b = st & 1, s4 = st & 3;
        if constexpr (T == 13) {
            put_w(b, 0, 2 * s4);
            put_w(b, 1, 2 * s4 + 1);
        } else if constexpr (T == 23) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
#pragma unroll
                for (int k = 0; k < 4; ++k) r[k] = rw[4 * half + k];
                put_w(b, half, 2 * s4 + half);
            }
        } else {
            uint32_t v[17];   // from the first block's first word: scale and two codes; the second block starts 34 bytes on, in the middle of v[8]
#pragma unroll
            for (int k = 0; k < 17; ++k) v[k] = s4 < 2 ? (s4 ? rw[k + 1] : rw[k]) : (s4 == 2 ? rw[k + 2] : rw[k + 3]);
#pragma unroll
            for (int k = 0; k < 8; ++k) r[k] = __funnelshift_r(v[k], v[k + 1], 16);
            r[8] = v[0] & 0xffffu;
            put_w(b, 0, 0);
#pragma unroll
            for (int k = 0; k < 8; ++k) r[k] = v[9 + k];
            r[8] = v[8] >> 16;
            put_w(b, 1, 0);
        }
        if (has0) put_a(b, tid, ra0);
        if (has1) put_a(b, I8D_ROWS + tid, ra1);
    }
};

// Y[t * N + n] = sum_k W[n, k] A[t, k] for the block's tile of tokens (blockIdx.x) and 128 rows (blockIdx.y).  W: rows of `wrb` bytes; A: K / 32 q8_1 blocks a token.
template <int T>
__global__ void __launch_bounds__(I8D_NT)
i8d_kernel(const uint8_t* __restrict__ W, const block_q8_1* __restrict__ A, float* __restrict__ Y, long long N, int K, int n_tok, size_t wrb) {
    using SM = I8DSmem<T>;
    constexpr int EW = i8d_ew(T);
    extern __shared__ uint4 i8d_dyn[];
    uint32_t* const sm = (uint32_t*) i8d_dyn;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, ns = K / 64;
    const int t0 = blockIdx.x * SM::BM, nt = min(n_tok - t0, SM::BM);   // the tile's first token and its tokens

    if (warp < I8D_LW) {
        I8DLoader<T> ld;
        const size_t arb = (size_t) (K / 32) * sizeof(block_q8_1);
        ld.sm = sm;
        ld.tid = tid;
        ld.w = (I8P) W + (size_t) (blockIdx.y * I8D_ROWS + tid) * wrb;
        ld.a0 = (I8P) A + (size_t) (t0 + tid) * arb;
        ld.a1 = ld.a0 + I8D_ROWS * arb;
        ld.has0 = tid < nt;
        ld.has1 = I8D_ROWS + tid < nt;
#pragma unroll
        for (int i = 0; i < 4; ++i) ld.kv[i] = T == 23 ? ((const uint32_t*) kvalues_iq4nl)[i] : 0u;
        ld.load(0);
        ld.store(0);
        ld.load(1);
        __syncthreads();
        for (int st = 1; st < ns; ++st) {
            ld.store(st);
            if (st + 1 < ns) ld.load(st + 1);
            __syncthreads();
        }
        return;
    }

    const int e0 = (warp - I8D_LW) * EW;   // the warp's first token in the tile
    float acc[EW][4];
#pragma unroll
    for (int j = 0; j < EW; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[j][i] = 0.0f;
    __syncthreads();
#pragma unroll 1
    for (int st = 0; st < ns; ++st) {
        if (e0 < nt) {   // a warp with some of its tokens past the tile's last multiplies whatever the buffer holds for them; they are not written to Y
            const int b = st & 1;
#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                const uint4* const Ws = (const uint4*) (sm + b * SM::SZ_W + lane * I8D_LD + half * 8);
                const uint4* const As = (const uint4*) (sm + SM::o_a + b * SM::SZ_A + e0 * I8D_LD + half * 8);
                const float* const Rs = (const float*) (sm + SM::o_r + b * SM::SZ_R) + SM::NF * (half * I8D_HR + lane);
                const float* const Ts = (const float*) (sm + SM::o_t + b * SM::SZ_T) + SM::NF * (half * SM::HT + e0);
                uint4 w[4][2];
                float k[4], c[4], mn[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if constexpr (i8_min_type(T)) {
                        const float2 p = ((const float2*) Rs)[32 * i];
                        k[i] = p.x;
                        mn[i] = p.y;
                    } else k[i] = Rs[32 * i];
                    c[i] = -12582912.0f * k[i];
                    w[i][0] = Ws[32 * I8D_LD / 4 * i];
                    w[i][1] = Ws[32 * I8D_LD / 4 * i + 1];
                }
#pragma unroll
                for (int j = 0; j < EW; ++j) {
                    float dx, ds = 0.0f;
                    if constexpr (i8_min_type(T)) {
                        const float2 p = ((const float2*) Ts)[j];
                        dx = p.x;
                        ds = p.y;
                    } else dx = Ts[j];
                    const uint4 a0 = As[I8D_LD / 4 * j], a1 = As[I8D_LD / 4 * j + 1];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int s = ggml_cuda_dp4a((int) w[i][0].x, (int) a0.x, I8B_MAGIC);
                        s = ggml_cuda_dp4a((int) w[i][0].y, (int) a0.y, s);
                        s = ggml_cuda_dp4a((int) w[i][0].z, (int) a0.z, s);
                        s = ggml_cuda_dp4a((int) w[i][0].w, (int) a0.w, s);
                        s = ggml_cuda_dp4a((int) w[i][1].x, (int) a1.x, s);
                        s = ggml_cuda_dp4a((int) w[i][1].y, (int) a1.y, s);
                        s = ggml_cuda_dp4a((int) w[i][1].z, (int) a1.z, s);
                        s = ggml_cuda_dp4a((int) w[i][1].w, (int) a1.w, s);
                        acc[j][i] = fmaf(fmaf(__int_as_float(s), k[i], c[i]), dx, acc[j][i]);
                        if constexpr (i8_min_type(T)) acc[j][i] = fmaf(mn[i], ds, acc[j][i]);
                    }
                }
            }
        }
        if (st + 1 < ns) __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < EW; ++j)
        if (e0 + j < nt) {
            float* const o = Y + (long long) (t0 + e0 + j) * N + (long long) blockIdx.y * I8D_ROWS + lane;
#pragma unroll
            for (int i = 0; i < 4; ++i) o[32 * i] = acc[j][i];
        }
}

// the dense kernel takes the call: whole tiles of rows, whole super-blocks, every row of both operands aligned to the 16-byte loads (a token's row, 288 bytes
// a super-block, is when A is; an IQ4_XS row only with an even number of its 136-byte blocks), the shared memory allowed
template <int T>
bool i8d_takes(const void* W, const void* A, int64_t N, int64_t K, size_t wrb, size_t smem_limit) {
    return N % I8D_ROWS == 0 && K % 256 == 0 && (((uintptr_t) W | (uintptr_t) A | wrb) & 15u) == 0 && I8DSmem<T>::bytes <= smem_limit;
}
// false: not taken, nothing launched
template <int T>
bool i8d_launch(const void* W, const block_q8_1* A, float* Y, int64_t N, int64_t K, int64_t n_tok, size_t wrb, size_t smem_limit, cudaStream_t s) {
    if (!i8d_takes<T>(W, A, N, K, wrb, smem_limit)) return false;
    constexpr size_t smem = I8DSmem<T>::bytes;
    cudaFuncSetAttribute(i8d_kernel<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
    const dim3 grid((unsigned) ((n_tok + I8DSmem<T>::BM - 1) / I8DSmem<T>::BM), (unsigned) (N / I8D_ROWS));
    i8d_kernel<T><<<grid, I8D_NT, smem, s>>>((const uint8_t*) W, A, Y, (long long) N, (int) K, (int) n_tok, wrb);
    i8_note_launch(false, 9, smem);
    return true;
}
