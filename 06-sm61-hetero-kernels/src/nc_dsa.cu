// nc_dsa.cu - round 2: DeepSeek-style sparse attention decode for the 8 `*` layers, T <= 4.
//   append : LayerNorm_128(ik) -> index cache, k / v -> KV cache (F16 default, F32 for parity)
//   scores : lightning indexer, thread per cell: sum_h ReLU(q_h . idx_c) w_h (w pre-scaled by 1/sqrt(512)), causal
//   select : exact top-2048 set per token by 4-pass radix select (ties at the threshold -> lower cells), ascending
//            cells; every visible cell when <= 2048 (the dense path of llama.cpp's build_dsa)
//   attn   : NoPE MQA (16 q heads, 1 KV head, 256) over the selected cells, split into chunks of 64 cells + merge
// Semantics: llama.cpp src/models/nemochonk.cpp build_dsa, ggml_compute_forward_lightning_indexer. One deliberate
// difference: llama.cpp's top-k can pick masked (future) cells when 2048 < n_kv <= 2048 + T - 1; here only visible
// cells are ever selected.
#include <cuda_fp16.h>

#include <cooperative_groups.h>

#include <algorithm>

#include "nc_kernels.cuh"

namespace {
using namespace nc;
// hardware F16 conversions (bit-identical to nc::f32_to_f16 / f16_to_f32: round to nearest even, exact widening)
__device__ __forceinline__ float h2f(uint16_t h) { return __half2float(__ushort_as_half(h)); }
__device__ __forceinline__ uint16_t f2h(float f) { return __half_as_ushort(__float2half_rn(f)); }
constexpr unsigned kFull = 0xffffffffu;
constexpr int kChunk = 64;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(kFull, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(kFull, v, o));
    return v;
}
// 8 consecutive cache values from element offset o (o % 8 == 0)
__device__ __forceinline__ void load8(const void* p, int f32, size_t o, float* v) {
    if (f32) {
        const float4 a = __ldg((const float4*) ((const float*) p + o)), b = __ldg((const float4*) ((const float*) p + o) + 1);
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    } else {
        const uint4 u = __ldg((const uint4*) ((const uint16_t*) p + o));
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[2 * i] = h2f((uint16_t) (w[i] & 0xffffu));
            v[2 * i + 1] = h2f((uint16_t) (w[i] >> 16));
        }
    }
}
__device__ __forceinline__ float load1(const void* p, int f32, size_t o) {
    return f32 ? __ldg((const float*) p + o) : h2f(__ldg((const unsigned short*) p + o));
}
__device__ __forceinline__ void store1(void* p, int f32, size_t o, float v) {
    if (f32) ((float*) p)[o] = v;
    else ((uint16_t*) p)[o] = f2h(v);
}

// grid T, 256 threads
__global__ void __launch_bounds__(256) dsa_append_kernel(nc_dsa_cache c, int pos0, const float* __restrict__ ik_raw,
                                                         const float* __restrict__ kn_w, const float* __restrict__ kn_b,
                                                         float eps, const float* __restrict__ k, const float* __restrict__ v) {
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const size_t cell = (size_t) pos0 + t;
    __shared__ float red[4];
    if (tid < kIdxDim) {
        const float x = ik_raw[(size_t) t * kIdxDim + tid];
        float m = warp_sum(x);
        if (lane == 0) red[warp] = m;
    }
    __syncthreads();
    const float mean = (red[0] + red[1] + red[2] + red[3]) / kIdxDim;
    __syncthreads();
    float dx = 0.0f;
    if (tid < kIdxDim) {
        dx = ik_raw[(size_t) t * kIdxDim + tid] - mean;
        const float q = warp_sum(dx * dx);
        if (lane == 0) red[warp] = q;
    }
    __syncthreads();
    if (tid < kIdxDim) {
        const float inv = 1.0f / sqrtf((red[0] + red[1] + red[2] + red[3]) / kIdxDim + eps);
        store1(c.idx, c.f32, cell * kIdxDim + tid, dx * inv * kn_w[tid] + (kn_b ? kn_b[tid] : 0.0f));
    }
    store1(c.k, c.f32, cell * kDsaHeadDim + tid, k[(size_t) t * kDsaHeadDim + tid]);
    store1(c.v, c.f32, cell * kDsaHeadDim + tid, v[(size_t) t * kDsaHeadDim + tid]);
}

// grid ceil(n_kv / 256), 256 threads: thread per cell, all T tokens and 4 heads at once
__global__ void __launch_bounds__(256) dsa_scores_kernel(nc_dsa_cache c, int pos0, int T, const float* __restrict__ iq,
                                                         const float* __restrict__ iw, float w_scale,
                                                         float* __restrict__ scores, int ld) {
    __shared__ float qs[kMaxT][kIdxHeads][kIdxDim];
    __shared__ float ws[kMaxT][kIdxHeads];
    for (int i = threadIdx.x; i < T * kIdxHeads * kIdxDim; i += 256) (&qs[0][0][0])[i] = iq[i];
    if (threadIdx.x < T * kIdxHeads) (&ws[0][0])[threadIdx.x] = iw[threadIdx.x] * w_scale;
    __syncthreads();
    const int n_kv = pos0 + T;
    const int cell = blockIdx.x * 256 + threadIdx.x;
    if (cell >= n_kv) return;
    float acc[kMaxT][kIdxHeads];
#pragma unroll
    for (int t = 0; t < kMaxT; ++t)
#pragma unroll
        for (int h = 0; h < kIdxHeads; ++h) acc[t][h] = 0.0f;
    for (int i0 = 0; i0 < kIdxDim; i0 += 8) {
        float kv[8];
        load8(c.idx, c.f32, (size_t) cell * kIdxDim + i0, kv);
#pragma unroll
        for (int t = 0; t < kMaxT; ++t) {
            if (t >= T) break;
#pragma unroll
            for (int h = 0; h < kIdxHeads; ++h)
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[t][h] = fmaf(qs[t][h][i0 + e], kv[e], acc[t][h]);
        }
    }
    for (int t = 0; t < T; ++t) {
        float s = 0.0f;
#pragma unroll
        for (int h = 0; h < kIdxHeads; ++h) s += fmaxf(acc[t][h], 0.0f) * ws[t][h];
        scores[(size_t) t * ld + cell] = cell <= pos0 + t ? s : -INFINITY;
    }
}

__device__ __forceinline__ uint32_t okey(float f) {
    if (f != f) f = -INFINITY;
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
// exclusive scan over a 1024-thread block
__device__ unsigned block_excl_scan(unsigned v) {
    __shared__ unsigned ws[32];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    unsigned x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned y = __shfl_up_sync(kFull, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) ws[w] = x;
    __syncthreads();
    if (w == 0) {
        unsigned z = lane < (int) (blockDim.x >> 5) ? ws[lane] : 0u;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const unsigned y = __shfl_up_sync(kFull, z, o);
            if (lane >= o) z += y;
        }
        ws[lane] = z;   // inclusive warp-total prefix
    }
    __syncthreads();
    const unsigned r = x - v + (w > 0 ? ws[w - 1] : 0u);
    __syncthreads();
    return r;
}

// grid T, 1024 threads
__global__ void __launch_bounds__(1024) dsa_select_kernel(const float* __restrict__ scores, int ld, int pos0, int topk,
                                                          int32_t* __restrict__ sel, int32_t* __restrict__ n_sel) {
    const int t = blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
    const int vis = pos0 + t + 1;
    int32_t* o = sel + (size_t) t * topk;
    if (vis <= topk) {
        for (int c = tid; c < vis; c += nt) o[c] = c;
        if (tid == 0) n_sel[t] = vis;
        return;
    }
    const float* s = scores + (size_t) t * ld;
    __shared__ unsigned hist[256];
    __shared__ unsigned s_prefix, s_need;
    if (tid == 0) {
        s_need = (unsigned) topk;
        s_prefix = 0;
    }
    unsigned prefix = 0, pmask = 0;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        for (int b = tid; b < 256; b += nt) hist[b] = 0;
        __syncthreads();
        for (int c = tid; c < vis; c += nt) {
            const uint32_t u = okey(s[c]);
            if ((u & pmask) == prefix) atomicAdd(&hist[(u >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            const unsigned need = s_need;
            unsigned cum = 0;
            for (int b = 255; b >= 0; --b) {
                if (cum + hist[b] >= need) {
                    s_prefix = prefix | ((unsigned) b << shift);
                    s_need = need - cum;
                    break;
                }
                cum += hist[b];
            }
        }
        __syncthreads();
        prefix = s_prefix;
        pmask |= 0xffu << shift;
    }
    const uint32_t kth = prefix;
    const unsigned need_eq = s_need;
    // compaction in cell order: a contiguous segment per thread
    const int seg = (vis + nt - 1) / nt, i0 = min(vis, tid * seg), i1 = min(vis, i0 + seg);
    unsigned neq = 0;
    for (int c = i0; c < i1; ++c) neq += okey(s[c]) == kth;
    unsigned eq_rank = block_excl_scan(neq);
    unsigned ninc = 0;
    {
        unsigned r = eq_rank;
        for (int c = i0; c < i1; ++c) {
            const uint32_t u = okey(s[c]);
            if (u > kth) ++ninc;
            else if (u == kth) ninc += (r++ < need_eq);
        }
    }
    unsigned pos = block_excl_scan(ninc);
    {
        unsigned r = eq_rank;
        for (int c = i0; c < i1; ++c) {
            const uint32_t u = okey(s[c]);
            if (u > kth || (u == kth && r++ < need_eq)) o[pos++] = c;
        }
    }
    if (tid == 0) n_sel[t] = topk;
}

// 16 per-lane partial sums -> lane l holds the warp total of head hmap(l) (l even; l odd holds the same): a transpose
// reduction, 16 shuffles instead of 16 x 5 (round 7)
__device__ __forceinline__ float transpose_reduce16(float (&v)[kDsaHeads], int lane) {
#pragma unroll
    for (int o = 16, n = 16; o >= 2; o >>= 1, n >>= 1) {
        const bool up = lane & o;
#pragma unroll
        for (int i = 0; i < n / 2; ++i) {
            const float send = up ? v[i] : v[i + n / 2];
            const float keep = up ? v[i + n / 2] : v[i];
            v[i] = keep + __shfl_xor_sync(kFull, send, o);
        }
    }
    return v[0] + __shfl_xor_sync(kFull, v[0], 1);
}
__device__ __forceinline__ int hmap(int lane) {
    return ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
}

// grid (n_chunks, T), 256 threads. A CTA covers cells [chunk * per, +per) of its token's list in 64-cell sub-tiles with
// an online softmax (running max / sum per head), so long dense contexts produce ~2 partials per SM instead of n / 64.
// DENSE: the list is implicit (cells 0 .. pos0 + t); else sel [T][topk] with n_sel [T].
template <bool DENSE>
__global__ void __launch_bounds__(256) dsa_attn_kernel(nc_dsa_cache c, const float* __restrict__ q,
                                                       const int32_t* __restrict__ sel, const int32_t* __restrict__ n_sel,
                                                       int topk, int pos0, int per, float* __restrict__ opart,
                                                       float* __restrict__ mlpart) {
    const int ch = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const size_t slot = (size_t) t * gridDim.x + ch;
    float* op = opart + slot * kDsaHeads * kDsaHeadDim;
    float* ml = mlpart + slot * kDsaHeads * 2;
    const int n = DENSE ? pos0 + t + 1 : n_sel[t], c0 = ch * per, c1 = min(n, c0 + per);
    if (c0 >= n) {
        if (tid < kDsaHeads) {
            ml[tid * 2] = -INFINITY;
            ml[tid * 2 + 1] = 0.0f;
        }
        return;
    }
    __shared__ float qs[kDsaHeads][kDsaHeadDim];
    __shared__ float ps[kDsaHeads][kChunk];
    __shared__ int cells[kChunk];
    __shared__ float M[kDsaHeads], Ls[kDsaHeads], al[kDsaHeads];
    for (int i = tid; i < kDsaHeads * kDsaHeadDim; i += 256) (&qs[0][0])[i] = q[(size_t) t * kDsaHeads * kDsaHeadDim + i];
    if (tid < kDsaHeads) {
        M[tid] = -INFINITY;
        Ls[tid] = 0.0f;
    }
    float acc[kDsaHeads];
#pragma unroll
    for (int h = 0; h < kDsaHeads; ++h) acc[h] = 0.0f;
    for (int s0 = c0; s0 < c1; s0 += kChunk) {
        const int m = min(kChunk, c1 - s0);
        __syncthreads();   // q / previous sub-tile consumed
        if (tid < m) cells[tid] = DENSE ? s0 + tid : sel[(size_t) t * topk + s0 + tid];
        __syncthreads();
        for (int i = warp; i < m; i += 8) {
            float kv[8];
            load8(c.k, c.f32, (size_t) cells[i] * kDsaHeadDim + lane * 8, kv);
            float part[kDsaHeads];
#pragma unroll
            for (int h = 0; h < kDsaHeads; ++h) {
                float a = 0.0f;
#pragma unroll
                for (int e = 0; e < 8; ++e) a = fmaf(qs[h][lane * 8 + e], kv[e], a);
                part[h] = a;
            }
            const float tot = transpose_reduce16(part, lane);
            if (!(lane & 1)) ps[hmap(lane)][i] = tot * 0.0625f;
        }
        __syncthreads();
        for (int h = warp; h < kDsaHeads; h += 8) {
            const float a = lane < m ? ps[h][lane] : -INFINITY, b = lane + 32 < m ? ps[h][lane + 32] : -INFINITY;
            const float mx = warp_max(fmaxf(a, b));
            const float nm = fmaxf(M[h], mx);
            const float pa = lane < m ? expf(a - nm) : 0.0f, pb = lane + 32 < m ? expf(b - nm) : 0.0f;
            const float l = warp_sum(pa + pb);
            if (lane < m) ps[h][lane] = pa;
            if (lane + 32 < m) ps[h][lane + 32] = pb;
            if (lane == 0) {
                const float f = M[h] == -INFINITY ? 0.0f : expf(M[h] - nm);
                al[h] = f;
                Ls[h] = fmaf(Ls[h], f, l);
                M[h] = nm;
            }
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < kDsaHeads; ++h) acc[h] *= al[h];
        for (int i = 0; i < m; ++i) {
            const float vv = load1(c.v, c.f32, (size_t) cells[i] * kDsaHeadDim + tid);
#pragma unroll
            for (int h = 0; h < kDsaHeads; ++h) acc[h] = fmaf(ps[h][i], vv, acc[h]);
        }
    }
#pragma unroll
    for (int h = 0; h < kDsaHeads; ++h) op[h * kDsaHeadDim + tid] = acc[h];
    __syncthreads();
    if (tid < kDsaHeads) {
        ml[tid * 2] = M[tid];
        ml[tid * 2 + 1] = Ls[tid];
    }
}

// grid (T, 16 heads), 256 threads (thread = dim): chunks merged in order, heads in parallel (round 7)
__global__ void __launch_bounds__(256) dsa_merge_kernel(int nch, const float* __restrict__ opart,
                                                        const float* __restrict__ mlpart, float* __restrict__ out) {
    const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    float M = -INFINITY;
    for (int c = 0; c < nch; ++c) M = fmaxf(M, mlpart[(((size_t) t * nch + c) * kDsaHeads + h) * 2]);
    float L = 0.0f, o = 0.0f;
    for (int c = 0; c < nch; ++c) {
        const size_t sl = (size_t) t * nch + c;
        const float m = mlpart[(sl * kDsaHeads + h) * 2];
        if (m == -INFINITY) continue;
        const float f = expf(m - M);
        L = fmaf(mlpart[(sl * kDsaHeads + h) * 2 + 1], f, L);
        o = fmaf(opart[(sl * kDsaHeads + h) * kDsaHeadDim + d], f, o);
    }
    out[((size_t) t * kDsaHeads + h) * kDsaHeadDim + d] = o / L;
}

int dense_chunks(int n_max) {   // ~2 CTAs per SM per token, sub-tiles of 64 cells
    static int sms = 0;
    if (!sms) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    }
    const int tiles = (n_max + kChunk - 1) / kChunk;
    return std::max(1, std::min(tiles, 2 * sms));
}


// ================================================================ round 8: long-context kernels
// per-component kernel choice (bit set = the round-7 kernel): default = round-8 scores + round-7 select + round-8 dense
int g_attn_impl = 0;

// ---------------------------------------------------------------- dense MQA on tensor cores (sm_80+)
// One CTA streams its cell range [c0, c1) ONCE for all T tokens x 16 heads (rows of an m16 tile per token): 32-cell K/V
// tiles double-buffered with cp.async in shared memory; per token a warp pair splits the S = Q K^T columns (16 cells
// each), exchanges row max / sum / P through shared memory, and each warp accumulates O = P V for half of the 256 dims
// (mma.m16n8k16 f16 x f16 -> f32; Q scaled by the exact 1/16 then rounded to f16, P in f16). Partials (unnormalized O,
// running max, sum) go to the same fixed-order merge as the CUDA-core path.
constexpr int kTcTile = 32;           // cells per stage
constexpr int kTcRow = 256 + 8;       // padded K / V row in halves (528 B): conflict-free fragment loads
constexpr size_t kTcStage = (size_t) kTcTile * kTcRow;   // halves per K (or V) stage
constexpr size_t kTcSmem = 4 * kTcStage * 2 + 4 * 2 * 16 * 4 * 2 + 4 * 2 * 32 * 16;   // K/V x 2 stages, rmax/rsum, P

__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *(const uint32_t*) &h;
}
__device__ __forceinline__ void mma16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
#if __CUDA_ARCH__ >= 800
    const uint32_t sa = (uint32_t) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(sa), "l"(gmem));
#endif
}
__device__ __forceinline__ void cp_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;");
#endif
}
template <int N>
__device__ __forceinline__ void cp_wait() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;" ::"n"(N));
#endif
}

template <int T>
__global__ void __launch_bounds__(64 * T) mqa_tc_kernel(const __half* __restrict__ K, const __half* __restrict__ V, int pos0,
                                                        const float* __restrict__ q, int per, float* __restrict__ opart,
                                                        float* __restrict__ mlpart) {
#if __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) unsigned char smraw[];
    __half* Ks = (__half*) smraw;                              // [2][kTcTile][kTcRow]
    __half* Vs = Ks + 2 * kTcStage;                           // [2][kTcTile][kTcRow]
    float* rmax = (float*) (Vs + 2 * kTcStage);               // [4][2][16]
    float* rsum = rmax + 4 * 2 * 16;                          // [4][2][16]
    uint32_t* Ps = (uint32_t*) (rsum + 4 * 2 * 16);           // [4][2][32 lanes][4]
    const int nthr = 64 * T, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tg = lane & 3;
    const int t = warp >> 1, h2 = warp & 1;
    const int nch = gridDim.x, ch = blockIdx.x;
    const int n_all = pos0 + T, c0 = ch * per, c1 = min(n_all, c0 + per), vis = pos0 + t + 1;
    const size_t slot = (size_t) t * nch + ch;
    if (c0 >= c1) {
        if (h2 == 0 && tg == 0) {
            mlpart[(slot * kDsaHeads + g) * 2] = -INFINITY;
            mlpart[(slot * kDsaHeads + g) * 2 + 1] = 0.0f;
            mlpart[(slot * kDsaHeads + g + 8) * 2] = -INFINITY;
            mlpart[(slot * kDsaHeads + g + 8) * 2 + 1] = 0.0f;
        }
        return;
    }
    // Q fragments of this token (16 heads x 256), x 1/16 (exact), f16
    uint32_t qa[16][4];
    {
        const float* qt = q + (size_t) t * kDsaHeads * kDsaHeadDim;
#pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const int d = ks * 16 + 2 * tg;
            qa[ks][0] = pack_h2(qt[g * 256 + d] * 0.0625f, qt[g * 256 + d + 1] * 0.0625f);
            qa[ks][1] = pack_h2(qt[(g + 8) * 256 + d] * 0.0625f, qt[(g + 8) * 256 + d + 1] * 0.0625f);
            qa[ks][2] = pack_h2(qt[g * 256 + d + 8] * 0.0625f, qt[g * 256 + d + 9] * 0.0625f);
            qa[ks][3] = pack_h2(qt[(g + 8) * 256 + d + 8] * 0.0625f, qt[(g + 8) * 256 + d + 9] * 0.0625f);
        }
    }
    float o[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    auto load_tile = [&](int st, int cb) {
        for (int i = tid; i < kTcTile * 32; i += nthr) {
            const int r = i >> 5, cc = i & 31, cell = cb + r;
            __half* dk = Ks + st * kTcStage + (size_t) r * kTcRow + cc * 8;
            __half* dv = Vs + st * kTcStage + (size_t) r * kTcRow + cc * 8;
            if (cell < c1) {
                cp_async16(dk, K + (size_t) cell * 256 + cc * 8);
                cp_async16(dv, V + (size_t) cell * 256 + cc * 8);
            } else {
                *(uint4*) dk = make_uint4(0, 0, 0, 0);
                *(uint4*) dv = make_uint4(0, 0, 0, 0);
            }
        }
        cp_commit();
    };
    const int ntiles = (c1 - c0 + kTcTile - 1) / kTcTile;
    load_tile(0, c0);
    for (int it = 0; it < ntiles; ++it) {
        const int st = it & 1, cb = c0 + it * kTcTile;
        if (it + 1 < ntiles) {
            load_tile(st ^ 1, cb + kTcTile);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();
        // 1. S for this warp's 16 cells (n8 tiles 2 h2, 2 h2 + 1)
        float s[2][4];
#pragma unroll
        for (int u = 0; u < 2; ++u) s[u][0] = s[u][1] = s[u][2] = s[u][3] = 0.0f;
        const __half* kb = Ks + st * kTcStage;
#pragma unroll
        for (int ks = 0; ks < 16; ++ks)
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const __half* kr = kb + (size_t) ((2 * h2 + u) * 8 + g) * kTcRow + ks * 16 + 2 * tg;
                mma16816(s[u], qa[ks], *(const uint32_t*) kr, *(const uint32_t*) (kr + 8));
            }
        // 2. mask, local row max
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int u = 0; u < 2; ++u)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int cell = cb + (2 * h2 + u) * 8 + 2 * tg + e;
                const bool ok = cell < c1 && cell < vis;
                if (!ok) {
                    s[u][e] = -INFINITY;
                    s[u][2 + e] = -INFINITY;
                }
                mx0 = fmaxf(mx0, s[u][e]);
                mx1 = fmaxf(mx1, s[u][2 + e]);
            }
#pragma unroll
        for (int o_ = 1; o_ <= 2; o_ <<= 1) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(kFull, mx0, o_));
            mx1 = fmaxf(mx1, __shfl_xor_sync(kFull, mx1, o_));
        }
        float* rm = rmax + (t * 2 + h2) * 16;
        if (tg == 0) {
            rm[g] = mx0;
            rm[g + 8] = mx1;
        }
        __syncthreads();
        // 3. tile max over both halves, p, partial sums, P fragments
        const float* rmA = rmax + (t * 2) * 16;
        const float* rmB = rmA + 16;
        const float nm0 = fmaxf(m0, fmaxf(rmA[g], rmB[g])), nm1 = fmaxf(m1, fmaxf(rmA[g + 8], rmB[g + 8]));
        float ps0 = 0.0f, ps1 = 0.0f;
#pragma unroll
        for (int u = 0; u < 2; ++u)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                s[u][e] = nm0 == -INFINITY ? 0.0f : __expf(s[u][e] - nm0);
                s[u][2 + e] = nm1 == -INFINITY ? 0.0f : __expf(s[u][2 + e] - nm1);
                ps0 += s[u][e];
                ps1 += s[u][2 + e];
            }
#pragma unroll
        for (int o_ = 1; o_ <= 2; o_ <<= 1) {
            ps0 += __shfl_xor_sync(kFull, ps0, o_);
            ps1 += __shfl_xor_sync(kFull, ps1, o_);
        }
        float* rs = rsum + (t * 2 + h2) * 16;
        if (tg == 0) {
            rs[g] = ps0;
            rs[g + 8] = ps1;
        }
        uint32_t* pw = Ps + ((t * 2 + h2) * 32 + lane) * 4;   // A fragment of k16 step kk = h2
        pw[0] = pack_h2(s[0][0], s[0][1]);
        pw[1] = pack_h2(s[0][2], s[0][3]);
        pw[2] = pack_h2(s[1][0], s[1][1]);
        pw[3] = pack_h2(s[1][2], s[1][3]);
        __syncthreads();
        // 4. stats (both warps of the pair compute the same values), rescale, O += P V for this warp's 128 dims
        const float a0 = m0 == -INFINITY ? 0.0f : __expf(m0 - nm0), a1 = m1 == -INFINITY ? 0.0f : __expf(m1 - nm1);
        const float* rsA = rsum + (t * 2) * 16;
        l0 = l0 * a0 + (rsA[g] + rsA[16 + g]);
        l1 = l1 * a1 + (rsA[g + 8] + rsA[16 + g + 8]);
        m0 = nm0;
        m1 = nm1;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            o[j][0] *= a0;
            o[j][1] *= a0;
            o[j][2] *= a1;
            o[j][3] *= a1;
        }
        const __half* vb = Vs + st * kTcStage;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            uint32_t pa[4];
            const uint32_t* pr = Ps + ((t * 2 + kk) * 32 + lane) * 4;
            pa[0] = pr[0];
            pa[1] = pr[1];
            pa[2] = pr[2];
            pa[3] = pr[3];
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const __half* vr = vb + (size_t) (kk * 16 + (lane & 15)) * kTcRow + h2 * 128 + j * 8;
                const uint32_t addr = (uint32_t) __cvta_generic_to_shared(vr);
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(addr));
                mma16816(o[j], pa, b0, b1);
            }
        }
        __syncthreads();   // every warp is done with stage st and the exchange buffers
    }
    float* op = opart + slot * kDsaHeads * kDsaHeadDim;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int d = h2 * 128 + j * 8 + 2 * tg;
        op[g * 256 + d] = o[j][0];
        op[g * 256 + d + 1] = o[j][1];
        op[(g + 8) * 256 + d] = o[j][2];
        op[(g + 8) * 256 + d + 1] = o[j][3];
    }
    if (h2 == 0 && tg == 0) {
        mlpart[(slot * kDsaHeads + g) * 2] = m0;
        mlpart[(slot * kDsaHeads + g) * 2 + 1] = l0;
        mlpart[(slot * kDsaHeads + g + 8) * 2] = m1;
        mlpart[(slot * kDsaHeads + g + 8) * 2 + 1] = l1;
    }
#endif
}

// ---------------------------------------------------------------- indexer scores, keys staged in shared memory
// 128 cells per CTA: the F16 index rows are copied coalesced (cp.async, 16-B padded rows), then thread = cell with the
// same arithmetic order as dsa_scores_kernel (bit-identical scores).
constexpr int kScRows = 128, kScRow = kIdxDim + 8;   // halves
__global__ void __launch_bounds__(128) dsa_scores2_kernel(const __half* __restrict__ idx, int pos0, int T,
                                                          const float* __restrict__ iq, const float* __restrict__ iw,
                                                          float w_scale, float* __restrict__ scores, int ld) {
    __shared__ __align__(16) __half rows[kScRows * kScRow];
    __shared__ float qs[kMaxT][kIdxHeads][kIdxDim];
    __shared__ float ws[kMaxT][kIdxHeads];
    const int n_kv = pos0 + T, base = blockIdx.x * kScRows, tid = threadIdx.x;
    for (int i = tid; i < T * kIdxHeads * kIdxDim; i += 128) (&qs[0][0][0])[i] = iq[i];
    if (tid < T * kIdxHeads) (&ws[0][0])[tid] = iw[tid] * w_scale;
    for (int i = tid; i < kScRows * 16; i += 128) {
        const int r = i >> 4, cc = i & 15, cell = base + r;
        __half* d = rows + r * kScRow + cc * 8;
        if (cell < n_kv) {
#if __CUDA_ARCH__ >= 800
            cp_async16(d, idx + (size_t) cell * kIdxDim + cc * 8);
#else
            *(uint4*) d = __ldg((const uint4*) (idx + (size_t) cell * kIdxDim + cc * 8));
#endif
        }
    }
#if __CUDA_ARCH__ >= 800
    cp_commit();
    cp_wait<0>();
#endif
    __syncthreads();
    const int cell = base + tid;
    if (cell >= n_kv) return;
    float acc[kMaxT][kIdxHeads];
#pragma unroll
    for (int t = 0; t < kMaxT; ++t)
#pragma unroll
        for (int h = 0; h < kIdxHeads; ++h) acc[t][h] = 0.0f;
    const __half* row = rows + tid * kScRow;
    for (int i0 = 0; i0 < kIdxDim; i0 += 8) {
        const uint4 u = *(const uint4*) (row + i0);
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
        float kv[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            kv[2 * i] = h2f((uint16_t) (w[i] & 0xffffu));
            kv[2 * i + 1] = h2f((uint16_t) (w[i] >> 16));
        }
#pragma unroll
        for (int t = 0; t < kMaxT; ++t) {
            if (t >= T) break;
#pragma unroll
            for (int h = 0; h < kIdxHeads; ++h)
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[t][h] = fmaf(qs[t][h][i0 + e], kv[e], acc[t][h]);
        }
    }
    for (int t = 0; t < T; ++t) {
        float sc = 0.0f;
#pragma unroll
        for (int h = 0; h < kIdxHeads; ++h) sc += fmaxf(acc[t][h], 0.0f) * ws[t][h];
        scores[(size_t) t * ld + cell] = cell <= pos0 + t ? sc : -INFINITY;
    }
}

// ---------------------------------------------------------------- multi-block top-k select (cooperative)
// The single-block algorithm of dsa_select_kernel spread over every SM: 3 radix passes (11 / 11 / 10 bits) whose
// histograms all blocks build together, then the same cell-order compaction (block counts -> scan -> ordered writes),
// the same set (ties at the threshold -> lower cells) and the same ascending output. One launch, 8 grid barriers.
constexpr int kSelBins = 2048;
__device__ unsigned g_sel_hist[kMaxT][kSelBins];
__device__ unsigned g_sel_prefix[kMaxT], g_sel_mask[kMaxT], g_sel_need[kMaxT];
__device__ unsigned g_sel_cnt[kMaxT][256][2];    // per block: > kth, == kth
__device__ unsigned g_sel_base[kMaxT][256][2];   // per block: eq rank base, output base

__global__ void __launch_bounds__(1024) dsa_select2_kernel(const float* __restrict__ scores, int ld, int pos0, int T, int topk,
                                                           int32_t* __restrict__ sel, int32_t* __restrict__ n_sel) {
    namespace cg = cooperative_groups;
    cg::grid_group grid = cg::this_grid();
    __shared__ unsigned hist[kMaxT][kSelBins];   // 32 KB
    const int nb = gridDim.x, b = blockIdx.x, tid = threadIdx.x;
    const int shifts[3] = {21, 10, 0}, widths[3] = {11, 11, 10};
    // dense tokens: identity lists, shared by the blocks
    for (int t = 0; t < T; ++t) {
        const int vis = pos0 + t + 1;
        if (vis > topk) continue;
        for (int c = b * blockDim.x + tid; c < vis; c += nb * blockDim.x) sel[(size_t) t * topk + c] = c;
        if (b == 0 && tid == 0) n_sel[t] = vis;
    }
    if (b == 0 && tid < T) {
        g_sel_prefix[tid] = 0;
        g_sel_mask[tid] = 0;
        g_sel_need[tid] = (unsigned) topk;
    }
    for (int i = b * blockDim.x + tid; i < T * kSelBins; i += nb * blockDim.x) (&g_sel_hist[0][0])[i] = 0;
    grid.sync();
    for (int pass = 0; pass < 3; ++pass) {
        const int sh = shifts[pass];
        const unsigned bins = 1u << widths[pass];
        for (int i = tid; i < T * kSelBins; i += blockDim.x) (&hist[0][0])[i] = 0;
        __syncthreads();
        for (int t = 0; t < T; ++t) {
            const int vis = pos0 + t + 1;
            if (vis <= topk) continue;
            const unsigned pre = g_sel_prefix[t], msk = g_sel_mask[t];
            const float* s = scores + (size_t) t * ld;
            for (int c = b * blockDim.x + tid; c < vis; c += nb * blockDim.x) {
                const uint32_t u = okey(s[c]);
                if ((u & msk) == pre) atomicAdd(&hist[t][(u >> sh) & (bins - 1)], 1u);
            }
        }
        __syncthreads();
        for (int i = tid; i < T * kSelBins; i += blockDim.x) {
            const unsigned v = (&hist[0][0])[i];
            if (v) atomicAdd(&(&g_sel_hist[0][0])[i], v);
        }
        grid.sync();
        if (b == 0 && tid < T && pos0 + tid + 1 > topk) {   // one thread per token: walk the bins from the top
            const int t = tid;
            const unsigned need = g_sel_need[t];
            unsigned cum = 0;
            for (int bin = (int) bins - 1; bin >= 0; --bin) {
                const unsigned h = g_sel_hist[t][bin];
                if (cum + h >= need) {
                    g_sel_prefix[t] |= (unsigned) bin << sh;
                    g_sel_mask[t] |= (bins - 1) << sh;
                    g_sel_need[t] = need - cum;
                    break;
                }
                cum += h;
            }
        }
        if (b == 0) {   // the next pass starts from zero (other blocks only read the histogram before this barrier)
            __syncthreads();
            for (int i = tid; i < T * kSelBins; i += blockDim.x) (&g_sel_hist[0][0])[i] = 0;
        }
        grid.sync();
    }
    // compaction in cell order: block b owns a contiguous slice of each token's visible cells
    __shared__ unsigned ws[32];
    auto block_scan = [&](unsigned v) -> unsigned {   // exclusive scan over the block
        const int ln = tid & 31, w = tid >> 5;
        unsigned x = v;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const unsigned y = __shfl_up_sync(kFull, x, o);
            if (ln >= o) x += y;
        }
        if (ln == 31) ws[w] = x;
        __syncthreads();
        if (w == 0) {
            unsigned z = ln < (int) (blockDim.x >> 5) ? ws[ln] : 0u;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned y = __shfl_up_sync(kFull, z, o);
                if (ln >= o) z += y;
            }
            ws[ln] = z;
        }
        __syncthreads();
        const unsigned r = x - v + (w > 0 ? ws[w - 1] : 0u);
        __syncthreads();
        return r;
    };
    for (int t = 0; t < T; ++t) {
        const int vis = pos0 + t + 1;
        if (vis <= topk) continue;
        const int bs = (vis + nb - 1) / nb, b0 = min(vis, b * bs), b1 = min(vis, b0 + bs);
        const int seg = (b1 - b0 + (int) blockDim.x - 1) / (int) blockDim.x;
        const int i0 = min(b1, b0 + tid * seg), i1 = min(b1, i0 + seg);
        const uint32_t kth = g_sel_prefix[t];
        const float* s = scores + (size_t) t * ld;
        unsigned gt = 0, eq = 0;
        for (int c = i0; c < i1; ++c) {
            const uint32_t u = okey(s[c]);
            gt += u > kth;
            eq += u == kth;
        }
        const unsigned egt = block_scan(gt), eeq = block_scan(eq);
        if (tid == (int) blockDim.x - 1) {
            g_sel_cnt[t][b][0] = egt + gt;
            g_sel_cnt[t][b][1] = eeq + eq;
        }
    }
    grid.sync();
    if (b == 0 && tid < T && pos0 + tid + 1 > topk) {
        const int t = tid;
        const unsigned need = g_sel_need[t];
        unsigned eqb = 0, outb = 0;
        for (int k = 0; k < nb; ++k) {
            g_sel_base[t][k][0] = eqb;
            g_sel_base[t][k][1] = outb;
            const unsigned e = g_sel_cnt[t][k][1], take = eqb >= need ? 0u : min(e, need - eqb);
            outb += g_sel_cnt[t][k][0] + take;
            eqb += e;
        }
        n_sel[t] = topk;
    }
    grid.sync();
    for (int t = 0; t < T; ++t) {
        const int vis = pos0 + t + 1;
        if (vis <= topk) continue;
        const int bs = (vis + nb - 1) / nb, b0 = min(vis, b * bs), b1 = min(vis, b0 + bs);
        const int seg = (b1 - b0 + (int) blockDim.x - 1) / (int) blockDim.x;
        const int i0 = min(b1, b0 + tid * seg), i1 = min(b1, i0 + seg);
        const uint32_t kth = g_sel_prefix[t];
        const unsigned need = g_sel_need[t];
        const float* s = scores + (size_t) t * ld;
        unsigned eq = 0;
        for (int c = i0; c < i1; ++c) eq += okey(s[c]) == kth;
        unsigned r = g_sel_base[t][b][0] + block_scan(eq);
        unsigned inc = 0;
        {
            unsigned rr = r;
            for (int c = i0; c < i1; ++c) {
                const uint32_t u = okey(s[c]);
                if (u > kth) ++inc;
                else if (u == kth) inc += (rr++ < need);
            }
        }
        unsigned pos = g_sel_base[t][b][1] + block_scan(inc);
        int32_t* o = sel + (size_t) t * topk;
        for (int c = i0; c < i1; ++c) {
            const uint32_t u = okey(s[c]);
            if (u > kth || (u == kth && r++ < need)) o[pos++] = c;
        }
    }
}
int coop_blocks() {
    static int nb[16] = {0};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 16 && nb[dev]) return nb[dev];
    int sms = 0, per = 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, dsa_select2_kernel, 1024, 0);
    const int v = std::max(1, std::min(256, sms * std::max(1, per)));
    if (dev < 16) nb[dev] = v;
    return v;
}
int sm_major() {
    int dev = 0, mj = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&mj, cudaDevAttrComputeCapabilityMajor, dev);
    return mj;
}


// ---------------------------------------------------------------- two-pass threshold select (round 8b)
// The round-7 select spends its time in contended shared atomics: scores of one token share sign / exponent, so its
// first 8-bit radix pass sends ~every cell to 2-3 bins. Here: (1) every block of every token adds an 11-bit histogram
// of its cells (warp-aggregated atomics) into a global [T][2048]; (2) one block per token finds the boundary bin with a
// parallel suffix scan, refines only inside that bin (11 + 10 bits, warp-aggregated), and compacts in cell order exactly
// like dsa_select_kernel: same kth key, same ties (lower cells first), same ascending output.
constexpr int kTpCells = 2048;   // cells per pass-1 block
__device__ unsigned g_tp_hist[kMaxT][kSelBins];   // zeroed by pass 2 after use (and once before the first use)
__device__ __forceinline__ void agg_add(unsigned* h, unsigned bin, bool act) {
#if __CUDA_ARCH__ >= 700
    const unsigned am = __ballot_sync(kFull, act);
    if (act) {
        const unsigned peers = __match_any_sync(am, bin);
        if ((threadIdx.x & 31) == __ffs(peers) - 1) atomicAdd(h + bin, __popc(peers));
    }
#else
    if (act) atomicAdd(h + bin, 1u);
#endif
}
__global__ void __launch_bounds__(256) dsa_tp_hist_kernel(const float* __restrict__ scores, int ld, int pos0, int topk) {
    __shared__ unsigned h[kSelBins];
    const int t = blockIdx.y, vis = pos0 + t + 1;
    if (vis <= topk) return;
    const int c0 = blockIdx.x * kTpCells;
    if (c0 >= vis) return;
    for (int i = threadIdx.x; i < kSelBins; i += 256) h[i] = 0;
    __syncthreads();
    const float* s = scores + (size_t) t * ld;
    for (int base = c0; base < c0 + kTpCells; base += 256) {   // warp-uniform trip count
        const int c = base + threadIdx.x;
        const bool ok = c < vis;
        const uint32_t u = ok ? okey(s[c]) : 0u;
        agg_add(h, u >> 21, ok);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < kSelBins; i += 256)
        if (h[i]) atomicAdd(&g_tp_hist[t][i], h[i]);
}
__global__ void __launch_bounds__(1024) dsa_tp_select_kernel(const float* __restrict__ scores, int ld, int pos0, int topk,
                                                             int32_t* __restrict__ sel, int32_t* __restrict__ n_sel) {
    const int t = blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
    const int vis = pos0 + t + 1;
    int32_t* o = sel + (size_t) t * topk;
    if (vis <= topk) {
        for (int c = tid; c < vis; c += nt) o[c] = c;
        if (tid == 0) n_sel[t] = vis;
        return;
    }
    const float* s = scores + (size_t) t * ld;
    __shared__ unsigned hist[kSelBins];
    __shared__ unsigned s_prefix, s_need;
    // boundary bin of the 11-bit global histogram, 2 bins per thread (1024 x 2 = 2048): cells above thread tid's bins
    // = total - exclusive prefix - own
    {
        __shared__ unsigned s_total;
        const unsigned ha = g_tp_hist[t][2 * tid], hb = g_tp_hist[t][2 * tid + 1], v = ha + hb;
        const unsigned ex = block_excl_scan(v);
        if (tid == nt - 1) s_total = ex + v;
        __syncthreads();
        const unsigned above = s_total - ex - v, need = (unsigned) topk;
        if (above < need && above + hb >= need) {   // bin 2 tid + 1 is the higher one
            s_prefix = (unsigned) (2 * tid + 1) << 21;
            s_need = need - above;
        } else if (above + hb < need && above + hb + ha >= need) {
            s_prefix = (unsigned) (2 * tid) << 21;
            s_need = need - above - hb;
        }
        __syncthreads();
        g_tp_hist[t][2 * tid] = 0;   // ready for the next call
        g_tp_hist[t][2 * tid + 1] = 0;
    }
    unsigned prefix = s_prefix, pmask = 0xffe00000u;
    const int shifts[2] = {10, 0}, widths[2] = {11, 10};
    for (int pass = 0; pass < 2; ++pass) {
        const int sh = shifts[pass];
        const unsigned bins = 1u << widths[pass];
        for (int b = tid; b < (int) bins; b += nt) hist[b] = 0;
        __syncthreads();
        for (int base = 0; base < vis; base += nt) {
            const int c = base + tid;
            const uint32_t u = c < vis ? okey(s[c]) : 0u;
            const bool act = c < vis && (u & pmask) == prefix;
            agg_add(hist, (u >> sh) & (bins - 1), act);
        }
        __syncthreads();
        if (tid == 0) {
            const unsigned need = s_need;
            unsigned cum = 0;
            for (int b = (int) bins - 1; b >= 0; --b) {
                if (cum + hist[b] >= need) {
                    s_prefix = prefix | ((unsigned) b << sh);
                    s_need = need - cum;
                    break;
                }
                cum += hist[b];
            }
        }
        __syncthreads();
        prefix = s_prefix;
        pmask |= (bins - 1) << sh;
    }
    const uint32_t kth = prefix;
    const unsigned need_eq = s_need;
    // compaction in cell order (as dsa_select_kernel)
    const int seg = (vis + nt - 1) / nt, i0 = min(vis, tid * seg), i1 = min(vis, i0 + seg);
    unsigned neq = 0;
    for (int c = i0; c < i1; ++c) neq += okey(s[c]) == kth;
    const unsigned eq_rank = block_excl_scan(neq);
    unsigned ninc = 0;
    {
        unsigned r = eq_rank;
        for (int c = i0; c < i1; ++c) {
            const uint32_t u = okey(s[c]);
            if (u > kth) ++ninc;
            else if (u == kth) ninc += (r++ < need_eq);
        }
    }
    unsigned pos = block_excl_scan(ninc);
    {
        unsigned r = eq_rank;
        for (int c = i0; c < i1; ++c) {
            const uint32_t u = okey(s[c]);
            if (u > kth || (u == kth && r++ < need_eq)) o[pos++] = c;
        }
    }
    if (tid == 0) n_sel[t] = topk;
}
bool g_tp_init[16] = {false};


// ---------------------------------------------------------------- register-resident select (round 9)
// One block (1024 threads) per token as the round-7 select, but: each thread loads its contiguous segment of KPT keys once
// into registers; 4 radix passes of 8 bits build per-warp PRIVATE histograms with warp-aggregated increments (round 7:
// one block-wide histogram, and a token's scores share sign / exponent, so ~all cells hit 2-3 bins -> serialized shared
// atomics); the digit is found by one warp scanning 8 bins per lane; the compaction is round 7's (segments in cell order),
// so the kth key, the ties (lower cells first) and the ascending output are identical.
template <int KPT>
__global__ void __launch_bounds__(1024, 1) dsa_select_reg_kernel(const float* __restrict__ scores, int ld, int pos0, int topk,
                                                                int32_t* __restrict__ sel, int32_t* __restrict__ n_sel) {
    __shared__ unsigned hw[32][256];   // 32 KB: one histogram per warp
    __shared__ unsigned s_prefix, s_need;
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int vis = pos0 + t + 1;
    int32_t* o = sel + (size_t) t * topk;
    if (vis <= topk) {
        for (int c = tid; c < vis; c += 1024) o[c] = c;
        if (tid == 0) n_sel[t] = vis;
        return;
    }
    const float* s = scores + (size_t) t * ld;
    const int i0 = tid * KPT, cnt = max(0, min(KPT, vis - i0));
    uint32_t key[KPT];
#pragma unroll
    for (int j = 0; j < KPT; ++j) key[j] = j < cnt ? okey(s[i0 + j]) : 0u;
    if (tid == 0) {
        s_prefix = 0;
        s_need = (unsigned) topk;
    }
    unsigned prefix = 0, pmask = 0;
#pragma unroll 1
    for (int pass = 0; pass < 4; ++pass) {
        const int sh = 24 - 8 * pass;
#pragma unroll
        for (int b = lane; b < 256; b += 32) hw[warp][b] = 0;
        __syncwarp();
#pragma unroll
        for (int j = 0; j < KPT; ++j) agg_add(hw[warp], (key[j] >> sh) & 255u, j < cnt && (key[j] & pmask) == prefix);
        __syncthreads();
        if (warp == 0) {   // bins 8 lane .. 8 lane + 7, summed over the 32 warps
            unsigned v[8], tot = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                unsigned a = 0;
                for (int w = 0; w < 32; ++w) a += hw[w][8 * lane + i];
                v[i] = a;
                tot += a;
            }
            // cells in bins above this lane's 8: suffix over higher lanes
            unsigned above = tot;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const unsigned y = __shfl_down_sync(kFull, above, off);
                if (lane + off < 32) above += y;
            }
            above -= tot;
            const unsigned need = s_need;
            if (above < need && above + tot >= need) {
                unsigned cum = above;
                for (int i = 7; i >= 0; --i) {
                    if (cum + v[i] >= need) {
                        s_prefix = prefix | ((unsigned) (8 * lane + i) << sh);
                        s_need = need - cum;
                        break;
                    }
                    cum += v[i];
                }
            }
        }
        __syncthreads();
        prefix = s_prefix;
        pmask |= 0xffu << sh;
    }
    const uint32_t kth = prefix;
    const unsigned need_eq = s_need;
    unsigned neq = 0;
#pragma unroll
    for (int j = 0; j < KPT; ++j) neq += j < cnt && key[j] == kth;
    const unsigned eq_rank = block_excl_scan(neq);
    unsigned ninc = 0;
    {
        unsigned r = eq_rank;
#pragma unroll
        for (int j = 0; j < KPT; ++j) {
            if (j >= cnt) continue;
            if (key[j] > kth) ++ninc;
            else if (key[j] == kth) ninc += (r++ < need_eq);
        }
    }
    unsigned pos = block_excl_scan(ninc);
    {
        unsigned r = eq_rank;
#pragma unroll
        for (int j = 0; j < KPT; ++j) {
            if (j >= cnt) continue;
            if (key[j] > kth || (key[j] == kth && r++ < need_eq)) o[pos++] = i0 + j;
        }
    }
    if (tid == 0) n_sel[t] = topk;
}

// ---------------------------------------------------------------- sparse MQA on tensor cores (round 9, opt-in)
// mqa_tc_kernel's pipeline for ONE token per CTA over its gathered cell list (grid (chunks, T)): each selected cell's K / V
// row (512 B F16) is gathered into the shared tiles with cp.async, so every selected cell is read once for all 16 heads.
// Numerics as the dense tensor-core path (Q / P in F16, F32 accumulate: ~1e-3 rel vs the CUDA-core path).
__global__ void __launch_bounds__(64) mqa_tc_gather_kernel(const __half* __restrict__ K, const __half* __restrict__ V,
                                                           const int32_t* __restrict__ sel, const int32_t* __restrict__ n_sel,
                                                           int topk, const float* __restrict__ q, int per,
                                                           float* __restrict__ opart, float* __restrict__ mlpart) {
#if __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) unsigned char smraw[];
    __half* Ks = (__half*) smraw;
    __half* Vs = Ks + 2 * kTcStage;
    float* rmax = (float*) (Vs + 2 * kTcStage);
    float* rsum = rmax + 2 * 16;
    uint32_t* Ps = (uint32_t*) (rsum + 2 * 16);
    __shared__ int cells[2][kTcTile];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tg = lane & 3, h2 = warp;
    const int tok = blockIdx.y, nch = gridDim.x, ch = blockIdx.x;
    const int n = n_sel[tok], c0 = ch * per, c1 = min(n, c0 + per);
    const size_t slot = (size_t) tok * nch + ch;
    const int32_t* list = sel + (size_t) tok * topk;
    if (c0 >= c1) {
        if (h2 == 0 && tg == 0) {
            mlpart[(slot * kDsaHeads + g) * 2] = -INFINITY;
            mlpart[(slot * kDsaHeads + g) * 2 + 1] = 0.0f;
            mlpart[(slot * kDsaHeads + g + 8) * 2] = -INFINITY;
            mlpart[(slot * kDsaHeads + g + 8) * 2 + 1] = 0.0f;
        }
        return;
    }
    uint32_t qa[16][4];
    {
        const float* qt = q + (size_t) tok * kDsaHeads * kDsaHeadDim;
#pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const int d = ks * 16 + 2 * tg;
            qa[ks][0] = pack_h2(qt[g * 256 + d] * 0.0625f, qt[g * 256 + d + 1] * 0.0625f);
            qa[ks][1] = pack_h2(qt[(g + 8) * 256 + d] * 0.0625f, qt[(g + 8) * 256 + d + 1] * 0.0625f);
            qa[ks][2] = pack_h2(qt[g * 256 + d + 8] * 0.0625f, qt[g * 256 + d + 9] * 0.0625f);
            qa[ks][3] = pack_h2(qt[(g + 8) * 256 + d + 8] * 0.0625f, qt[(g + 8) * 256 + d + 9] * 0.0625f);
        }
    }
    float o[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    auto load_tile = [&](int st, int cb) {
        if (tid < kTcTile) cells[st][tid] = cb + tid < c1 ? list[cb + tid] : -1;
        __syncthreads();
        for (int i = tid; i < kTcTile * 32; i += 64) {
            const int r = i >> 5, cc = i & 31, cell = cells[st][r];
            __half* dk = Ks + st * kTcStage + (size_t) r * kTcRow + cc * 8;
            __half* dv = Vs + st * kTcStage + (size_t) r * kTcRow + cc * 8;
            if (cell >= 0) {
                cp_async16(dk, K + (size_t) cell * 256 + cc * 8);
                cp_async16(dv, V + (size_t) cell * 256 + cc * 8);
            } else {
                *(uint4*) dk = make_uint4(0, 0, 0, 0);
                *(uint4*) dv = make_uint4(0, 0, 0, 0);
            }
        }
        cp_commit();
    };
    const int ntiles = (c1 - c0 + kTcTile - 1) / kTcTile;
    load_tile(0, c0);
    for (int it = 0; it < ntiles; ++it) {
        const int st = it & 1, cb = c0 + it * kTcTile;
        if (it + 1 < ntiles) {
            load_tile(st ^ 1, cb + kTcTile);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();
        float s[2][4];
#pragma unroll
        for (int u = 0; u < 2; ++u) s[u][0] = s[u][1] = s[u][2] = s[u][3] = 0.0f;
        const __half* kb = Ks + st * kTcStage;
#pragma unroll
        for (int ks = 0; ks < 16; ++ks)
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const __half* kr = kb + (size_t) ((2 * h2 + u) * 8 + g) * kTcRow + ks * 16 + 2 * tg;
                mma16816(s[u], qa[ks], *(const uint32_t*) kr, *(const uint32_t*) (kr + 8));
            }
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int u = 0; u < 2; ++u)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                if (cb + (2 * h2 + u) * 8 + 2 * tg + e >= c1) {
                    s[u][e] = -INFINITY;
                    s[u][2 + e] = -INFINITY;
                }
                mx0 = fmaxf(mx0, s[u][e]);
                mx1 = fmaxf(mx1, s[u][2 + e]);
            }
#pragma unroll
        for (int o_ = 1; o_ <= 2; o_ <<= 1) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(kFull, mx0, o_));
            mx1 = fmaxf(mx1, __shfl_xor_sync(kFull, mx1, o_));
        }
        if (tg == 0) {
            rmax[h2 * 16 + g] = mx0;
            rmax[h2 * 16 + g + 8] = mx1;
        }
        __syncthreads();
        const float nm0 = fmaxf(m0, fmaxf(rmax[g], rmax[16 + g])), nm1 = fmaxf(m1, fmaxf(rmax[g + 8], rmax[16 + g + 8]));
        float ps0 = 0.0f, ps1 = 0.0f;
#pragma unroll
        for (int u = 0; u < 2; ++u)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                s[u][e] = nm0 == -INFINITY ? 0.0f : __expf(s[u][e] - nm0);
                s[u][2 + e] = nm1 == -INFINITY ? 0.0f : __expf(s[u][2 + e] - nm1);
                ps0 += s[u][e];
                ps1 += s[u][2 + e];
            }
#pragma unroll
        for (int o_ = 1; o_ <= 2; o_ <<= 1) {
            ps0 += __shfl_xor_sync(kFull, ps0, o_);
            ps1 += __shfl_xor_sync(kFull, ps1, o_);
        }
        if (tg == 0) {
            rsum[h2 * 16 + g] = ps0;
            rsum[h2 * 16 + g + 8] = ps1;
        }
        uint32_t* pw = Ps + (h2 * 32 + lane) * 4;
        pw[0] = pack_h2(s[0][0], s[0][1]);
        pw[1] = pack_h2(s[0][2], s[0][3]);
        pw[2] = pack_h2(s[1][0], s[1][1]);
        pw[3] = pack_h2(s[1][2], s[1][3]);
        __syncthreads();
        const float a0 = m0 == -INFINITY ? 0.0f : __expf(m0 - nm0), a1 = m1 == -INFINITY ? 0.0f : __expf(m1 - nm1);
        l0 = l0 * a0 + (rsum[g] + rsum[16 + g]);
        l1 = l1 * a1 + (rsum[g + 8] + rsum[16 + g + 8]);
        m0 = nm0;
        m1 = nm1;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            o[j][0] *= a0;
            o[j][1] *= a0;
            o[j][2] *= a1;
            o[j][3] *= a1;
        }
        const __half* vb = Vs + st * kTcStage;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            uint32_t pa[4];
            const uint32_t* pr = Ps + (kk * 32 + lane) * 4;
            pa[0] = pr[0];
            pa[1] = pr[1];
            pa[2] = pr[2];
            pa[3] = pr[3];
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const __half* vr = vb + (size_t) (kk * 16 + (lane & 15)) * kTcRow + h2 * 128 + j * 8;
                const uint32_t addr = (uint32_t) __cvta_generic_to_shared(vr);
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(addr));
                mma16816(o[j], pa, b0, b1);
            }
        }
        __syncthreads();
    }
    float* op = opart + slot * kDsaHeads * kDsaHeadDim;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int d = h2 * 128 + j * 8 + 2 * tg;
        op[g * 256 + d] = o[j][0];
        op[g * 256 + d + 1] = o[j][1];
        op[(g + 8) * 256 + d] = o[j][2];
        op[(g + 8) * 256 + d + 1] = o[j][3];
    }
    if (h2 == 0 && tg == 0) {
        mlpart[(slot * kDsaHeads + g) * 2] = m0;
        mlpart[(slot * kDsaHeads + g) * 2 + 1] = l0;
        mlpart[(slot * kDsaHeads + g + 8) * 2] = m1;
        mlpart[(slot * kDsaHeads + g + 8) * 2 + 1] = l1;
    }
#endif
}

}  // namespace

extern "C" {

cudaError_t nc_dsa_append_gpu(nc_dsa_cache c, int pos0, int T, const float* ik_raw, const float* kn_w, const float* kn_b,
                              float eps, const float* k, const float* v, cudaStream_t s) {
    if (T < 1 || T > kMaxT || pos0 < 0 || pos0 + T > c.capacity) return cudaErrorInvalidValue;
    dsa_append_kernel<<<T, 256, 0, s>>>(c, pos0, ik_raw, kn_w, kn_b, eps, k, v);
    return cudaGetLastError();
}
cudaError_t nc_dsa_scores_gpu(nc_dsa_cache c, int pos0, int T, const float* iq, const float* iw, float w_scale,
                              float* scores, int ld, cudaStream_t s) {
    if (T < 1 || T > kMaxT || ld < pos0 + T) return cudaErrorInvalidValue;
    if (!(g_attn_impl & NC_ATTN_R7_SCORES) && !c.f32) {
        dsa_scores2_kernel<<<(pos0 + T + kScRows - 1) / kScRows, kScRows, 0, s>>>((const __half*) c.idx, pos0, T, iq, iw, w_scale,
                                                                              scores, ld);
        return cudaGetLastError();
    }
    dsa_scores_kernel<<<(pos0 + T + 255) / 256, 256, 0, s>>>(c, pos0, T, iq, iw, w_scale, scores, ld);
    return cudaGetLastError();
}
cudaError_t nc_dsa_select_gpu(const float* scores, int ld, int pos0, int T, int topk, int32_t* sel, int32_t* n_sel,
                              cudaStream_t s) {
    if (T < 1 || T > kMaxT || topk < 1) return cudaErrorInvalidValue;
    // the cooperative multi-block select pays off once the scan is long; short / dense windows keep one block per token
    const int nmax = pos0 + T;
    if (!(g_attn_impl & NC_ATTN_R7_SELECT) && nmax > topk && nmax <= 40 * 1024 && sm_major() >= 7) {
        const int kpt = (nmax + 1023) / 1024;
        if (kpt <= 8) dsa_select_reg_kernel<8><<<T, 1024, 0, s>>>(scores, ld, pos0, topk, sel, n_sel);
        else if (kpt <= 16) dsa_select_reg_kernel<16><<<T, 1024, 0, s>>>(scores, ld, pos0, topk, sel, n_sel);
        else if (kpt <= 32) dsa_select_reg_kernel<32><<<T, 1024, 0, s>>>(scores, ld, pos0, topk, sel, n_sel);
        else dsa_select_reg_kernel<40><<<T, 1024, 0, s>>>(scores, ld, pos0, topk, sel, n_sel);
        return cudaGetLastError();
    }
    if (g_attn_impl & NC_ATTN_TWOPASS_SELECT) {   // round 8b, measured slower: test only
        int dev = 0;
        cudaGetDevice(&dev);
        if (dev < 16 && !g_tp_init[dev]) {
            void* h = nullptr;
            cudaGetSymbolAddress(&h, g_tp_hist);
            cudaMemsetAsync(h, 0, sizeof(unsigned) * kMaxT * kSelBins, s);
            g_tp_init[dev] = true;
        }
        dsa_tp_hist_kernel<<<dim3((pos0 + T + kTpCells - 1) / kTpCells, T), 256, 0, s>>>(scores, ld, pos0, topk);
        dsa_tp_select_kernel<<<T, 1024, 0, s>>>(scores, ld, pos0, topk, sel, n_sel);
        return cudaGetLastError();
    }
    dsa_select_kernel<<<T, 1024, 0, s>>>(scores, ld, pos0, topk, sel, n_sel);
    return cudaGetLastError();
}
size_t nc_dsa_attn_scratch_bytes(int topk, int T) {
    const size_t nch = (size_t) (topk + kChunk - 1) / kChunk;
    return (size_t) T * nch * kDsaHeads * (kDsaHeadDim + 2) * 4;
}
cudaError_t nc_dsa_attn_gpu(nc_dsa_cache c, const float* q, const int32_t* sel, const int32_t* n_sel, int topk, int T,
                            float* out, void* scratch, cudaStream_t s) {
    if (T < 1 || T > kMaxT || topk < 1) return cudaErrorInvalidValue;
    float* opart = (float*) scratch;
    if ((g_attn_impl & NC_ATTN_TC_SPARSE) && !c.f32 && sm_major() >= 8) {
        // batch invariance (round 11): the chunking of a token's list depends on topk only, never on T (a token verified
        // alone and inside a window gets the same partials and merge); 16 chunks <= the CUDA-core scratch (topk / 64)
        const int nch = std::max(1, std::min((topk + kChunk - 1) / kChunk, 16));
        const int per = ((topk + nch - 1) / nch + kTcTile - 1) / kTcTile * kTcTile;
        float* ml = opart + (size_t) T * nch * kDsaHeads * kDsaHeadDim;
        static bool attr = false;
        if (!attr) {
            cudaFuncSetAttribute(mqa_tc_gather_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kTcSmem);
            attr = true;
        }
        mqa_tc_gather_kernel<<<dim3(nch, T), 64, kTcSmem, s>>>((const __half*) c.k, (const __half*) c.v, sel, n_sel, topk, q,
                                                               per, opart, ml);
        dsa_merge_kernel<<<dim3(T, kDsaHeads), 256, 0, s>>>(nch, opart, ml, out);
        return cudaGetLastError();
    }
    const int nch = (topk + kChunk - 1) / kChunk;
    float* ml = opart + (size_t) T * nch * kDsaHeads * kDsaHeadDim;
    dsa_attn_kernel<false><<<dim3(nch, T), 256, 0, s>>>(c, q, sel, n_sel, topk, 0, kChunk, opart, ml);
    dsa_merge_kernel<<<dim3(T, kDsaHeads), 256, 0, s>>>(nch, opart, ml, out);
    return cudaGetLastError();
}
size_t nc_mqa_dense_scratch_bytes(int T) {
    return (size_t) T * 2 * 128 * kDsaHeads * (kDsaHeadDim + 2) * 4;   // up to 2 x 128 SMs
}
cudaError_t nc_mqa_dense_gpu(nc_dsa_cache c, int pos0, int T, const float* q, float* out, void* scratch, cudaStream_t s) {
    if (T < 1 || T > kMaxT || pos0 < 0 || pos0 + T > c.capacity) return cudaErrorInvalidValue;
    const int n_max = pos0 + T;
    float* opart = (float*) scratch;
    if (!(g_attn_impl & NC_ATTN_R7_DENSE) && !c.f32 && sm_major() >= 8) {
        // tensor-core path: ~1 CTA per SM (72 KB of shared memory each), cells split evenly, K / V read once for all T
        static int sms = 0;
        if (!sms) {
            int dev = 0;
            cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        }
        const int tiles = (n_max + kTcTile - 1) / kTcTile;
        const int nch = std::max(1, std::min(tiles, std::min(2 * 128, sms)));
        const int per = (tiles + nch - 1) / nch * kTcTile;
        float* ml = opart + (size_t) T * nch * kDsaHeads * kDsaHeadDim;
        static bool attr[5] = {false, false, false, false, false};
        auto launch = [&](auto kern) {
            if (!attr[T]) {
                cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kTcSmem);
                attr[T] = true;
            }
            kern<<<nch, 64 * T, kTcSmem, s>>>((const __half*) c.k, (const __half*) c.v, pos0, q, per, opart, ml);
        };
        switch (T) {
            case 1: launch(mqa_tc_kernel<1>); break;
            case 2: launch(mqa_tc_kernel<2>); break;
            case 3: launch(mqa_tc_kernel<3>); break;
            default: launch(mqa_tc_kernel<4>); break;
        }
        dsa_merge_kernel<<<dim3(T, kDsaHeads), 256, 0, s>>>(nch, opart, ml, out);
        return cudaGetLastError();
    }
    const int nch = dense_chunks(n_max);
    const int per = ((n_max + nch - 1) / nch + kChunk - 1) / kChunk * kChunk;
    float* ml = opart + (size_t) T * nch * kDsaHeads * kDsaHeadDim;
    dsa_attn_kernel<true><<<dim3(nch, T), 256, 0, s>>>(c, q, nullptr, nullptr, 0, pos0, per, opart, ml);
    dsa_merge_kernel<<<dim3(T, kDsaHeads), 256, 0, s>>>(nch, opart, ml, out);
    return cudaGetLastError();
}
void nc_attn_set_impl(int mask) { g_attn_impl = mask; }
int nc_attn_get_impl(void) { return g_attn_impl; }

}  // extern "C"
