// nc_mx.cu - fused MXFP4 routed experts for sm_61 (P40) and sm_86 (3060).
//
// Grid (16 chunks, items), 256 threads. A CTA owns 256 hidden units of one expert: it reads those 256 rows of w1
// (thread = row; 24 x 16 B, coalesced thanks to the split layout W1Q[kb][row]) for every token of the item's mask,
// applies ReLU(16 tanh(h/16))^2, quantizes the 256 values to uint8 in shared memory (a warp = one 32 block), then reads
// the matching 8-block column slice of w2 (768 rows x 8 x 16 B, W2Q[kb][row]) and writes the chunk's partial of all 768
// outputs. No intermediate global round trip, no grid sync; each expert byte is read once per window. A second tiny
// kernel adds the 16 chunk partials in order and the items in order (deterministic, == nc_mx_ref_items bit for bit).
// Dots: E2M1 nibbles -> int8 via __byte_perm (ggml's get_int_from_table_16), DP4A s8 x s8 for w1 and u8 x s8
// (dp4a.u32.s32) for w2. Roofline: 3,342,336 B per (expert, window); P40 346 GB/s -> 9.7 us / expert.
#include "nc_kernels.cuh"

#if defined(NC_COUNT_READS)
__device__ unsigned long long g_nc_mx_read_bytes;
#endif

namespace {
using namespace nc;

constexpr int kChunks = kHidden / 256;   // 16
constexpr unsigned kFull = 0xffffffffu;

__device__ __forceinline__ int2 mx_lut(uint32_t q4) {
    const uint32_t t0 = 0x03020100u, t1 = 0x0C080604u, t2 = 0xFDFEFF00u, t3 = 0xF4F8FAFCu;
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    uint32_t tmp[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t sh = 16 * i;
        const uint32_t idx = (q4 >> sh) & 0x7777u;
        const uint32_t lo = __byte_perm(t0, t1, idx);
        const uint32_t hi = __byte_perm(t2, t3, idx);
        tmp[i] = __byte_perm(lo, hi, (sel >> sh) & 0xffffu);
    }
    return make_int2((int) __byte_perm(tmp[0], tmp[1], 0x6420), (int) __byte_perm(tmp[0], tmp[1], 0x7531));
}
__device__ __forceinline__ int dp4a_ss(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    return __dp4a(a, b, c);
#else
    // Register-only fallback for sm_60 (Tesla P100, no hardware DP4A instruction).
    const int a0 = (int)(signed char)(a & 0xff);
    const int a1 = (int)(signed char)((a >> 8) & 0xff);
    const int a2 = (int)(signed char)((a >> 16) & 0xff);
    const int a3 = (int)(signed char)((a >> 24) & 0xff);
    const int b0 = (int)(signed char)(b & 0xff);
    const int b1 = (int)(signed char)((b >> 8) & 0xff);
    const int b2 = (int)(signed char)((b >> 16) & 0xff);
    const int b3 = (int)(signed char)((b >> 24) & 0xff);
    return c + a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
#endif
}
__device__ __forceinline__ int dp4a_us(uint32_t a, int b, int c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    int d;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
#else
    // Register-only mixed-sign u8 x s8 fallback for sm_60 (Tesla P100, no hardware DP4A).
    const int a0 = (int)(a & 0xffu);
    const int a1 = (int)((a >> 8) & 0xffu);
    const int a2 = (int)((a >> 16) & 0xffu);
    const int a3 = (int)((a >> 24) & 0xffu);
    const int b0 = (int)(signed char)(b & 0xff);
    const int b1 = (int)(signed char)((b >> 8) & 0xff);
    const int b2 = (int)(signed char)((b >> 16) & 0xff);
    const int b3 = (int)(signed char)((b >> 24) & 0xff);
    return c + a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
#endif
}
__device__ __forceinline__ int4 ld_nc_v4(const uint8_t* p) { return __ldg((const int4*) p); }

template <int T>
__device__ __forceinline__ void w1_block(const int4 q, float dw, int kb, int j, uint32_t mask, const int* xqi,
                                         const float* xd, float (&acc)[T][8]) {
    const int2 v0 = mx_lut((uint32_t) q.x), v1 = mx_lut((uint32_t) q.y), v2 = mx_lut((uint32_t) q.z),
               v3 = mx_lut((uint32_t) q.w);
#pragma unroll
    for (int t = 0; t < T; ++t) {
        if (!(mask >> t & 1u)) continue;
        const int* xw = xqi + t * (kLatent / 4) + kb * 8;
        int s = 0;
        s = dp4a_ss(v0.x, xw[0], s);
        s = dp4a_ss(v0.y, xw[4], s);
        s = dp4a_ss(v1.x, xw[1], s);
        s = dp4a_ss(v1.y, xw[5], s);
        s = dp4a_ss(v2.x, xw[2], s);
        s = dp4a_ss(v2.y, xw[6], s);
        s = dp4a_ss(v3.x, xw[3], s);
        s = dp4a_ss(v3.y, xw[7], s);
        acc[t][j] = ffma((float) s, fmul(dw, xd[t * kW1Blocks + kb]), acc[t][j]);
    }
}

template <int T>
__device__ __forceinline__ void w2_block(const int4 q, float dw, int j, uint32_t mask, const uint32_t* hqi,
                                         const float* hd, float (&sj)[T][8]) {
    const int2 v0 = mx_lut((uint32_t) q.x), v1 = mx_lut((uint32_t) q.y), v2 = mx_lut((uint32_t) q.z),
               v3 = mx_lut((uint32_t) q.w);
#pragma unroll
    for (int t = 0; t < T; ++t) {
        if (!(mask >> t & 1u)) continue;
        const uint32_t* hw = hqi + t * 64 + j * 8;
        int s = 0;
        s = dp4a_us(hw[0], v0.x, s);
        s = dp4a_us(hw[4], v0.y, s);
        s = dp4a_us(hw[1], v1.x, s);
        s = dp4a_us(hw[5], v1.y, s);
        s = dp4a_us(hw[2], v2.x, s);
        s = dp4a_us(hw[6], v2.y, s);
        s = dp4a_us(hw[3], v3.x, s);
        s = dp4a_us(hw[7], v3.y, s);
        sj[t][j] = fmul((float) s, fmul(dw, hd[t * 8 + j]));
    }
}

// V = 0: loads a group (8 blocks) at a time; V = 1: issues all of a phase's loads first (more bytes in flight, more
// registers)
template <int T, int V>
__global__ void __launch_bounds__(256) mx_fused_kernel(const nc_gpu_mx_item* __restrict__ items,
                                                       const int* __restrict__ n_items, const float* __restrict__ x,
                                                       float* __restrict__ part) {
    const int chunk = blockIdx.x, it = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (n_items && it >= *n_items) return;
    const uint8_t* E = items[it].expert;
    const uint32_t mask = items[it].mask;
    __shared__ __align__(16) int8_t s_xq[T][kLatent];
    __shared__ float s_xd[T][kW1Blocks];
    __shared__ __align__(16) uint8_t s_hq[T][256];
    __shared__ float s_hd[T][8];

    // the input, quantized per 32 (int8): warp w takes blocks w, w + 8, w + 16
#pragma unroll
    for (int t = 0; t < T; ++t) {
        if (!(mask >> t & 1u)) continue;
        for (int b = warp; b < kW1Blocks; b += 8) {
            const float v = x[t * kLatent + b * 32 + lane];
            float am = fabsf(v);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(kFull, am, o));
            const float d = fdiv(am, 127.0f);
            s_xq[t][b * 32 + lane] = am > 0.0f ? (int8_t) __float2int_rn(fdiv(v, d)) : (int8_t) 0;
            if (lane == 0) s_xd[t][b] = d;
        }
    }
    __syncthreads();

    // ---- phase 1: hidden row `row` of w1
    const int row = chunk * 256 + tid;
    float acc[T][8];
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[t][j] = 0.0f;
    const int* xqi = (const int*) &s_xq[0][0];
    const float* xd = &s_xd[0][0];
    if (V == 0) {
#pragma unroll 1
        for (int G = 0; G < kW1Blocks / 8; ++G) {
            int4 q[8];
            uint8_t e[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int kb = G * 8 + j;
                q[j] = ld_nc_v4(E + ((size_t) kb * kHidden + row) * 16);
                e[j] = __ldg(E + kSplitW1S + (size_t) kb * kHidden + row);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) w1_block<T>(q[j], e8m0_half(e[j]), G * 8 + j, j, mask, xqi, xd, acc);
        }
    } else {
        int4 q[kW1Blocks];
        uint8_t e[kW1Blocks];
#pragma unroll
        for (int kb = 0; kb < kW1Blocks; ++kb) {
            q[kb] = ld_nc_v4(E + ((size_t) kb * kHidden + row) * 16);
            e[kb] = __ldg(E + kSplitW1S + (size_t) kb * kHidden + row);
        }
#pragma unroll
        for (int kb = 0; kb < kW1Blocks; ++kb) w1_block<T>(q[kb], e8m0_half(e[kb]), kb, kb & 7, mask, xqi, xd, acc);
    }
    // activation, uint8 per 32 (= this warp's 32 rows)
#pragma unroll
    for (int t = 0; t < T; ++t) {
        if (!(mask >> t & 1u)) continue;
        const float a = sqrelu_clamp16(tree8(acc[t]));
        float am = a;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(kFull, am, o));
        const float d = fdiv(am, 255.0f);
        s_hq[t][tid] = am > 0.0f ? (uint8_t) min(255, __float2int_rn(fdiv(a, d))) : (uint8_t) 0;
        if (lane == 0) s_hd[t][warp] = d;
    }
    __syncthreads();

#if defined(NC_COUNT_READS)
    // this thread's weight bytes: 24 w1 blocks of its row + 8 w2 blocks of 3 rows (17 B each)
    atomicAdd(&g_nc_mx_read_bytes, (unsigned long long) (kW1Blocks + 3 * 8) * kMxBlockBytes);
#endif
    // ---- phase 2: the chunk's 8 blocks of every w2 row (rows tid, tid + 256, tid + 512)
    const uint32_t* hqi = (const uint32_t*) &s_hq[0][0];
    const float* hd = &s_hd[0][0];
    const uint8_t* W2Q = E + kSplitW2Q;
    const uint8_t* W2S = E + kSplitW2S;
    float* pbase = part + (size_t) (it * kChunks + chunk) * 4 * kLatent;
    if (V == 0) {
#pragma unroll 1
        for (int m = 0; m < 3; ++m) {
            const int r = tid + 256 * m;
            int4 q[8];
            uint8_t e[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int kb = chunk * 8 + j;
                q[j] = ld_nc_v4(W2Q + ((size_t) kb * kLatent + r) * 16);
                e[j] = __ldg(W2S + (size_t) kb * kLatent + r);
            }
            float sj[T][8];
#pragma unroll
            for (int j = 0; j < 8; ++j) w2_block<T>(q[j], e8m0_half(e[j]), j, mask, hqi, hd, sj);
#pragma unroll
            for (int t = 0; t < T; ++t)
                if (mask >> t & 1u) pbase[t * kLatent + r] = tree8(sj[t]);
        }
    } else {
        int4 q[3][8];
        uint8_t e[3][8];
#pragma unroll
        for (int m = 0; m < 3; ++m)
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int kb = chunk * 8 + j, r = tid + 256 * m;
                q[m][j] = ld_nc_v4(W2Q + ((size_t) kb * kLatent + r) * 16);
                e[m][j] = __ldg(W2S + (size_t) kb * kLatent + r);
            }
#pragma unroll
        for (int m = 0; m < 3; ++m) {
            float sj[T][8];
#pragma unroll
            for (int j = 0; j < 8; ++j) w2_block<T>(q[m][j], e8m0_half(e[m][j]), j, mask, hqi, hd, sj);
#pragma unroll
            for (int t = 0; t < T; ++t)
                if (mask >> t & 1u) pbase[t * kLatent + tid + 256 * m] = tree8(sj[t]);
        }
    }
}

__global__ void mx_reduce_kernel(const nc_gpu_mx_item* __restrict__ items, int max_items, const int* __restrict__ n_items,
                                 int T, const float* __restrict__ part, float* __restrict__ out, int accumulate) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * kLatent) return;
    const int t = idx / kLatent, r = idx % kLatent;
    const int n = n_items ? *n_items : max_items;
    float o = accumulate ? out[idx] : 0.0f;
    for (int i = 0; i < n; ++i) {
        if (!(items[i].mask >> t & 1u)) continue;
        const float* p = part + ((size_t) i * kChunks * 4 + t) * kLatent + r;
        float y = p[0];
#pragma unroll
        for (int c = 1; c < kChunks; ++c) y = fadd(y, p[(size_t) c * 4 * kLatent]);
        o = ffma(items[i].weight[t], y, o);
    }
    out[idx] = o;
}

__global__ void mx_slots_kernel(const nc_gpu_mx_item* __restrict__ items, int max_items, const int* __restrict__ n_items,
                                int T, const float* __restrict__ part, float* __restrict__ Y, uint8_t* __restrict__ cov) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * kLatent) return;
    const int t = idx / kLatent, r = idx % kLatent;
    const int n = n_items ? *n_items : max_items;
    for (int i = 0; i < n; ++i) {
        if (!(items[i].mask >> t & 1u)) continue;
        const float* p = part + ((size_t) i * kChunks * 4 + t) * kLatent + r;
        float y = p[0];
#pragma unroll
        for (int c = 1; c < kChunks; ++c) y = fadd(y, p[(size_t) c * 4 * kLatent]);
        const int k = items[i].slot[t];
        Y[((size_t) t * kMoeTopK + k) * kLatent + r] = y;
        // a (t, k) slot belongs to one item per call (one expert id per slot): a plain store, no read-modify-write - on the
        // P40 helper lane cov lives in MAPPED host memory, where += was a serialized PCIe read per item (42 -> ~8 us)
        if (r == 0) cov[t * kMoeTopK + k] = 1;
    }
}

__global__ void mx_build_items_kernel(const int32_t* __restrict__ ids, const float* __restrict__ w, int T, int topk,
                                      const uint8_t* const* __restrict__ table, nc_gpu_mx_item* __restrict__ items,
                                      int* __restrict__ n_out, uint8_t* __restrict__ cov_zero, int cov_bytes) {
    if ((int) threadIdx.x < cov_bytes) cov_zero[threadIdx.x] = 0;   // (round 7) the slot-mode coverage, same launch
    if (threadIdx.x != 0) return;
    int n = 0;
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < topk; ++k) {
            const int e = ids[t * topk + k];
            if (e < 0) continue;
            const uint8_t* p = table[e];
            if (!p) continue;
            int i = 0;
            while (i < n && items[i].expert != p) ++i;
            if (i == n) {
                items[n].expert = p;
                items[n].mask = 0;
                for (int u = 0; u < 4; ++u) items[n].weight[u] = 0.0f;
                for (int u = 0; u < 4; ++u) items[n].slot[u] = 0;
                ++n;
            }
            items[i].mask |= 1u << t;
            items[i].weight[t] = w[t * topk + k];
            items[i].slot[t] = (uint8_t) k;
        }
    *n_out = n;
}

template <int V>
void launch_fused(int T, dim3 g, const nc_gpu_mx_item* items, const int* n, const float* x, float* part, cudaStream_t s) {
    switch (T) {
        case 1: mx_fused_kernel<1, V><<<g, 256, 0, s>>>(items, n, x, part); break;
        case 2: mx_fused_kernel<2, V><<<g, 256, 0, s>>>(items, n, x, part); break;
        case 3: mx_fused_kernel<3, V><<<g, 256, 0, s>>>(items, n, x, part); break;
        default: mx_fused_kernel<4, V><<<g, 256, 0, s>>>(items, n, x, part); break;
    }
}

}  // namespace

extern "C" {

size_t nc_mx_gpu_scratch_bytes(int max_items) { return (size_t) (max_items > 0 ? max_items : 1) * kChunks * 4 * kLatent * 4; }

cudaError_t nc_mx_experts_gpu(const nc_gpu_mx_item* d_items, int max_items, const int* d_n_items, int T, const float* d_x,
                              float* d_out, int accumulate, void* d_scratch, int variant, cudaStream_t s) {
    if (T < 1 || T > kMaxT || max_items < 0) return cudaErrorInvalidValue;
    if (max_items == 0) return cudaSuccess;
    if (variant < 0) variant = 0;   // measured 21:30: variant 0 is faster on both (P40 3x, 3060 1.2-2.4x)
    float* part = (float*) d_scratch;
    const dim3 g(kChunks, (unsigned) max_items);
    if (variant == 1) launch_fused<1>(T, g, d_items, d_n_items, d_x, part, s);
    else launch_fused<0>(T, g, d_items, d_n_items, d_x, part, s);
    mx_reduce_kernel<<<(T * kLatent + 255) / 256, 256, 0, s>>>(d_items, max_items, d_n_items, T, part, d_out, accumulate);
    return cudaGetLastError();
}

cudaError_t nc_mx_experts_gpu_slots(const nc_gpu_mx_item* d_items, int max_items, const int* d_n_items, int T,
                                    const float* d_x, float* d_Y, uint8_t* d_cov, void* d_scratch, int variant,
                                    cudaStream_t s) {
    if (T < 1 || T > kMaxT || max_items < 0) return cudaErrorInvalidValue;
    if (max_items == 0) return cudaSuccess;
    if (variant < 0) variant = 0;
    float* part = (float*) d_scratch;
    const dim3 g(kChunks, (unsigned) max_items);
    if (variant == 1) launch_fused<1>(T, g, d_items, d_n_items, d_x, part, s);
    else launch_fused<0>(T, g, d_items, d_n_items, d_x, part, s);
    mx_slots_kernel<<<(T * kLatent + 255) / 256, 256, 0, s>>>(d_items, max_items, d_n_items, T, part, d_Y, d_cov);
    return cudaGetLastError();
}

unsigned long long nc_debug_mx_read_bytes(int reset) {
#if defined(NC_COUNT_READS)
    unsigned long long v = 0;
    cudaMemcpyFromSymbol(&v, g_nc_mx_read_bytes, sizeof v);
    if (reset) {
        const unsigned long long z = 0;
        cudaMemcpyToSymbol(g_nc_mx_read_bytes, &z, sizeof z);
    }
    return v;
#else
    (void) reset;
    return ~0ull;
#endif
}

cudaError_t nc_mx_build_items(const int32_t* d_ids, const float* d_w, int T, int topk, const uint8_t* const* d_table,
                              nc_gpu_mx_item* d_items, int* d_n, cudaStream_t s) {
    if (T < 1 || T > kMaxT || topk < 1) return cudaErrorInvalidValue;
    mx_build_items_kernel<<<1, 32, 0, s>>>(d_ids, d_w, T, topk, d_table, d_items, d_n, nullptr, 0);
    return cudaGetLastError();
}
cudaError_t nc_mx_build_items_zero(const int32_t* d_ids, const float* d_w, int T, int topk, const uint8_t* const* d_table,
                                   nc_gpu_mx_item* d_items, int* d_n, uint8_t* d_cov, int cov_bytes, cudaStream_t s) {
    if (T < 1 || T > kMaxT || topk < 1 || cov_bytes < 0 || cov_bytes > 64) return cudaErrorInvalidValue;
    mx_build_items_kernel<<<1, 64, 0, s>>>(d_ids, d_w, T, topk, d_table, d_items, d_n, d_cov, cov_bytes);
    return cudaGetLastError();
}

}  // extern "C"
