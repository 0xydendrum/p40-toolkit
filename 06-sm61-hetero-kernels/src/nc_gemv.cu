// nc_gemv.cu - trunk GEMV for T <= 4 tokens: BF16 (2 B / weight) and repacked E4M3 + block scale
// (1.125 B / weight with F32 scales, 1.03 B with E8M0 scales). A warp owns 4 rows and walks K with 16-byte coalesced
// loads per lane per row; the 4 rows share every x load (x through L1), F32 FMA accumulation, one warp reduction per
// (row, token) at the end. E4M3 -> F16 bits by shifts (exact, subnormals included; the F16 value is 2^-8 of the E4M3
// one, folded into the block scale), then cvt to F32 - no FP16 arithmetic, so it runs on the P40 too.
#include <cuda_fp16.h>

#include <cstdio>
#include <cstdlib>

#include "nc_kernels.cuh"

#if defined(NC_COUNT_READS)
__device__ unsigned long long g_nc_gemv_read_bytes;
#define NC_COUNT(n) atomicAdd(&g_nc_gemv_read_bytes, (unsigned long long) (n))
#else
#define NC_COUNT(n) ((void) 0)
#endif

namespace {
using namespace nc;
constexpr int kRowsPerWarp = 4;
constexpr unsigned kFull = 0xffffffffu;

__device__ __forceinline__ float2 bf16x2_to_f2(uint32_t u) {
    return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u));
}
// 2 E4M3 bytes (b0, b1 of w, selected by sel) -> 2 floats of value / 256
__device__ __forceinline__ float2 e4m3x2_to_f2(uint32_t w, uint32_t sel) {
    const uint32_t sp = __byte_perm(w, 0, sel);   // b0 | b1 << 16
    const uint32_t h = ((sp & 0x00800080u) << 8) | ((sp & 0x007f007fu) << 7);
    __half2 hh;
    memcpy(&hh, &h, 4);
    return __half22float2(hh);
}

struct GemvArgs {
    size_t ldw;              // row stride of W in elements (>= K; a column slice passes W + col0)
    int rows, K;
    const int32_t* row_idx;  // optional gather: output row r reads W row row_idx[r] (sub-vocabulary head)
    const float* x;
    int ldx;                 // x [T][ldx]
    float* y;
    int ldy;                 // y [T][ldy]
    int flags;               // NC_GEMV_ACCUMULATE: y +=;  NC_GEMV_SQRELU16: y = ReLU(16 tanh(dot / 16))^2
};

template <int T, int R>
__device__ __forceinline__ void warp_store(float (&acc)[R][T], int row0, const GemvArgs& a, int lane) {
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = acc[r][t];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(kFull, v, o);
            if (lane == 0 && row0 + r < a.rows) {
                float* yp = a.y + (size_t) t * a.ldy + row0 + r;
                if (a.flags & NC_GEMV_ACCUMULATE) v += *yp;
                if (a.flags & NC_GEMV_SQRELU16) v = sqrelu_clamp16(v);
                *yp = v;
            }
        }
}
__device__ __forceinline__ size_t src_row(const GemvArgs& a, int r) {
    r = min(r, a.rows - 1);
    return (size_t) (a.row_idx ? __ldg(a.row_idx + r) : r);
}

// ---------------------------------------------------------------- tiled GEMV (round 6: configurable tile)
// R rows per warp; P = 1 keeps the next k-step's weight vectors in flight while the current ones are consumed; X = 1
// stages x [T][K] in shared memory once per CTA (on Pascal 48 KB of x at T = 4 does not fit the 24 KB L1/tex, so every
// warp re-streamed all of x from L2 - the round-5 P40 drop to ~50% at T = 4). The per-row arithmetic is identical for
// every (R, P, X), so the configuration never changes a bit.
template <int X>
__device__ __forceinline__ float4 ldx4(const float* p) {
    if (X) return *(const float4*) p;
    return __ldg((const float4*) p);
}

template <int T, int R, int P, int X>
__device__ __forceinline__ void gemv_bf16_rows(const uint16_t* __restrict__ W, const GemvArgs& a, int row0, int lane,
                                               const float* __restrict__ xb, int ldx) {
    const int K = a.K;
    float acc[R][T];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) acc[r][t] = 0.0f;
    const uint16_t* wr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) wr[r] = W + src_row(a, row0 + r) * a.ldw;
    unsigned long long nread = 0;
    auto ld = [&](uint4 (&v)[R], int k) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const bool ok = row0 + r < a.rows;
            v[r] = ok ? __ldg((const uint4*) (wr[r] + k)) : make_uint4(0, 0, 0, 0);
            nread += ok ? 16 : 0;
        }
    };
    auto use = [&](const uint4 (&wv)[R], int k) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 xa = ldx4<X>(xb + (size_t) t * ldx + k);
            const float4 xc = ldx4<X>(xb + (size_t) t * ldx + k + 4);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float2 w0 = bf16x2_to_f2(wv[r].x), w1 = bf16x2_to_f2(wv[r].y), w2 = bf16x2_to_f2(wv[r].z),
                             w3 = bf16x2_to_f2(wv[r].w);
                float v = acc[r][t];
                v = fmaf(w0.x, xa.x, v);
                v = fmaf(w0.y, xa.y, v);
                v = fmaf(w1.x, xa.z, v);
                v = fmaf(w1.y, xa.w, v);
                v = fmaf(w2.x, xc.x, v);
                v = fmaf(w2.y, xc.y, v);
                v = fmaf(w3.x, xc.z, v);
                v = fmaf(w3.y, xc.w, v);
                acc[r][t] = v;
            }
        }
    };
    int k = lane * 8;
    if (P) {
        if (k < K) {
            uint4 cur[R];
            ld(cur, k);
            for (; k < K; k += 256) {
                uint4 nxt[R];
                const bool more = k + 256 < K;
                if (more) ld(nxt, k + 256);
                use(cur, k);
                if (more)
#pragma unroll
                    for (int r = 0; r < R; ++r) cur[r] = nxt[r];
            }
        }
    } else {
        for (; k < K; k += 256) {
            uint4 wv[R];
            ld(wv, k);
            use(wv, k);
        }
    }
    if (nread) NC_COUNT(nread);
    warp_store<T, R>(acc, row0, a, lane);
}

// SC = 0: F32 scales [rows][K/32]; SC = 1: E8M0 bytes [rows][K/32]
template <int T, int SC, int R, int P, int X>
__device__ __forceinline__ void gemv_e4m3_rows(const uint8_t* __restrict__ Q, const void* __restrict__ S, const GemvArgs& a,
                                               int row0, int lane, const float* __restrict__ xb, int ldx) {
    const int K = a.K;
    const size_t lds = a.ldw / 32;   // scale row stride (S passed at the slice's first block)
    float acc[R][T];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) acc[r][t] = 0.0f;
    size_t rr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) rr[r] = src_row(a, row0 + r);
    unsigned long long nread = 0;
    auto ld = [&](uint4 (&wv)[R], float (&sc)[R], int k) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r >= a.rows) {
                wv[r] = make_uint4(0, 0, 0, 0);
                sc[r] = 0.0f;
                continue;
            }
            wv[r] = __ldg((const uint4*) (Q + rr[r] * a.ldw + k));
            const size_t si = rr[r] * lds + (k >> 5);
            // the scale is shared by the lane pair (2 x 16 codes per 32 block): count it once, on the even lane
            if (SC == 0) {
                sc[r] = __ldg((const float*) S + si) * 256.0f;
                nread += 16 + ((lane & 1) ? 0 : 4);
            } else {
                const uint32_t e = __ldg((const uint8_t*) S + si);
                sc[r] = e ? __uint_as_float((e + 8u) << 23) : 0.0f;   // 2^(e - 127) * 256; e = 0 (2^-127) -> ~0
                nread += 16 + ((lane & 1) ? 0 : 1);
            }
        }
    };
    auto use = [&](const uint4 (&wv)[R], const float (&sc)[R], int k) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float* xp = xb + (size_t) t * ldx + k;
            const float4 x0 = ldx4<X>(xp), x1 = ldx4<X>(xp + 4), x2 = ldx4<X>(xp + 8), x3 = ldx4<X>(xp + 12);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float2 f;
                float s = 0.0f;
                f = e4m3x2_to_f2(wv[r].x, 0x4140); s = fmaf(f.x, x0.x, s); s = fmaf(f.y, x0.y, s);
                f = e4m3x2_to_f2(wv[r].x, 0x4342); s = fmaf(f.x, x0.z, s); s = fmaf(f.y, x0.w, s);
                f = e4m3x2_to_f2(wv[r].y, 0x4140); s = fmaf(f.x, x1.x, s); s = fmaf(f.y, x1.y, s);
                f = e4m3x2_to_f2(wv[r].y, 0x4342); s = fmaf(f.x, x1.z, s); s = fmaf(f.y, x1.w, s);
                f = e4m3x2_to_f2(wv[r].z, 0x4140); s = fmaf(f.x, x2.x, s); s = fmaf(f.y, x2.y, s);
                f = e4m3x2_to_f2(wv[r].z, 0x4342); s = fmaf(f.x, x2.z, s); s = fmaf(f.y, x2.w, s);
                f = e4m3x2_to_f2(wv[r].w, 0x4140); s = fmaf(f.x, x3.x, s); s = fmaf(f.y, x3.y, s);
                f = e4m3x2_to_f2(wv[r].w, 0x4342); s = fmaf(f.x, x3.z, s); s = fmaf(f.y, x3.w, s);
                acc[r][t] = fmaf(s, sc[r], acc[r][t]);
            }
        }
    };
    int k = lane * 16;
    if (P) {
        if (k < K) {
            uint4 cw[R];
            float cs[R];
            ld(cw, cs, k);
            for (; k < K; k += 512) {
                uint4 nw[R];
                float ns[R];
                const bool more = k + 512 < K;
                if (more) ld(nw, ns, k + 512);
                use(cw, cs, k);
                if (more)
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        cw[r] = nw[r];
                        cs[r] = ns[r];
                    }
            }
        }
    } else {
        for (; k < K; k += 512) {
            uint4 wv[R];
            float sc[R];
            ld(wv, sc, k);
            use(wv, sc, k);
        }
    }
    if (nread) NC_COUNT(nread);
    warp_store<T, R>(acc, row0, a, lane);
}

// x [T][K] (row stride ldx) -> shared [T][K]; every thread of the CTA (K % 4 == 0)
__device__ __forceinline__ void stage_x(float* xs, const float* __restrict__ x, int ldx, int TK, int K) {
    for (int i = threadIdx.x * 4; i < TK; i += blockDim.x * 4) {
        const int t = i / K, k = i - t * K;
        *(float4*) (xs + i) = __ldg((const float4*) (x + (size_t) t * ldx + k));
    }
    __syncthreads();
}

template <int T, int R, int P, int X, int FMT>
__global__ void __launch_bounds__(256) gemv_kernel(const void* __restrict__ W, const void* __restrict__ S, const GemvArgs a) {
    extern __shared__ float4 xs4[];
    const float* xb = a.x;
    int ldx = a.ldx;
    if (X) {
        stage_x((float*) xs4, a.x, a.ldx, T * a.K, a.K);
        xb = (const float*) xs4;
        ldx = a.K;
    }
    const int row0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * R;
    if (row0 >= a.rows) return;
    if (FMT == NC_W_BF16) gemv_bf16_rows<T, R, P, X>((const uint16_t*) W, a, row0, threadIdx.x & 31, xb, ldx);
    else gemv_e4m3_rows<T, FMT == NC_W_E4M3_F32 ? 0 : 1, R, P, X>((const uint8_t*) W, S, a, row0, threadIdx.x & 31, xb, ldx);
}

// ---------------------------------------------------------------- several row segments, one launch (round 5)
struct MultiArgs {
    int n, K, ldx;
    const float* x;
    int cta0[NC_GEMV_MAX_SEGS + 1];   // first CTA of each segment
    nc_gemv_seg seg[NC_GEMV_MAX_SEGS];
};
template <int T, int R, int P, int X, int FMT>
__global__ void __launch_bounds__(256) gemv_multi_kernel(const MultiArgs m) {
    extern __shared__ float4 xs4[];
    const float* xb = m.x;
    int ldx = m.ldx;
    if (X) {
        stage_x((float*) xs4, m.x, m.ldx, T * m.K, m.K);
        xb = (const float*) xs4;
        ldx = m.K;
    }
    // constant-index parameter reads (a dynamic index into the parameter struct would copy it to local memory)
    int g = 0;
#pragma unroll
    for (int i = 1; i < NC_GEMV_MAX_SEGS; ++i)
        if (i < m.n && (int) blockIdx.x >= m.cta0[i]) g = i;
    nc_gemv_seg sg = m.seg[0];
    int c0 = 0;
#pragma unroll
    for (int i = 1; i < NC_GEMV_MAX_SEGS; ++i)
        if (i == g) {
            sg = m.seg[i];
            c0 = m.cta0[i];
        }
    const int row0 = (((int) blockIdx.x - c0) * 8 + (threadIdx.x >> 5)) * R;
    if (row0 >= sg.rows) return;
    const GemvArgs a{sg.ldw, sg.rows, m.K, nullptr, m.x, m.ldx, sg.y, sg.ldy, sg.flags};
    if (FMT == NC_W_BF16) gemv_bf16_rows<T, R, P, X>((const uint16_t*) sg.w, a, row0, threadIdx.x & 31, xb, ldx);
    else gemv_e4m3_rows<T, FMT == NC_W_E4M3_F32 ? 0 : 1, R, P, X>((const uint8_t*) sg.w, sg.s, a, row0, threadIdx.x & 31, xb, ldx);
}

// launch tables: [fmt][T - 1][cfg], cfg = (R == 8) << 2 | P << 1 | X
template <int T, int C, int FMT>
void launch_plain(const void* W, const void* S, const GemvArgs& a, unsigned grid, size_t smem, cudaStream_t s) {
    gemv_kernel<T, (C & 4) ? 8 : 4, (C >> 1) & 1, C & 1, FMT><<<grid, 256, smem, s>>>(W, S, a);
}
template <int T, int C, int FMT>
void launch_multi(const MultiArgs& m, unsigned grid, size_t smem, cudaStream_t s) {
    gemv_multi_kernel<T, (C & 4) ? 8 : 4, (C >> 1) & 1, C & 1, FMT><<<grid, 256, smem, s>>>(m);
}
using PlainFn = void (*)(const void*, const void*, const GemvArgs&, unsigned, size_t, cudaStream_t);
using MultiFn = void (*)(const MultiArgs&, unsigned, size_t, cudaStream_t);
#define NC_CFGS(F, T, FMT) {F<T, 0, FMT>, F<T, 1, FMT>, F<T, 2, FMT>, F<T, 3, FMT>, F<T, 4, FMT>, F<T, 5, FMT>, F<T, 6, FMT>, F<T, 7, FMT>}
#define NC_TS(F, FMT) {NC_CFGS(F, 1, FMT), NC_CFGS(F, 2, FMT), NC_CFGS(F, 3, FMT), NC_CFGS(F, 4, FMT)}
const PlainFn kPlain[3][4][8] = {NC_TS(launch_plain, NC_W_BF16), NC_TS(launch_plain, NC_W_E4M3_F32), NC_TS(launch_plain, NC_W_E4M3_E8)};
const MultiFn kMulti[3][4][8] = {NC_TS(launch_multi, NC_W_BF16), NC_TS(launch_multi, NC_W_E4M3_F32), NC_TS(launch_multi, NC_W_E4M3_E8)};
#undef NC_TS
#undef NC_CFGS

// ---------------------------------------------------------------- top-k of logits (vocab-parallel head exchange)
// order: larger value first, ties -> smaller index; NaN counts as -inf. k <= 32.
__device__ __forceinline__ bool better(float va, int ia, float vb, int ib) { return va > vb || (va == vb && ia < ib); }
__device__ __forceinline__ void warp_best(float& v, int& i) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(kFull, v, o);
        const int oi = __shfl_xor_sync(kFull, i, o);
        if (better(ov, oi, v, i)) { v = ov; i = oi; }
    }
}
// one CTA (256 threads) selects the top k of cand[0..n) (values, indices) by k rounds of block arg-best + removal
__device__ void block_topk(float* sv, int* si, int n, int k, float* ov, int* oi) {
    __shared__ float wv[32];   // one per warp: up to 1024 threads (the router launches up to 1024)
    __shared__ int wi[32], wpos[32];
    __shared__ int best_pos;
    for (int r = 0; r < k; ++r) {
        float bv = -INFINITY;
        int bi = 0x7fffffff, bp = -1;
        for (int j = threadIdx.x; j < n; j += blockDim.x)
            if (better(sv[j], si[j], bv, bi)) { bv = sv[j]; bi = si[j]; bp = j; }
        float v = bv;
        int i = bi;
        warp_best(v, i);
        // the lane that owned the winner reports its position
        const unsigned m = __ballot_sync(kFull, bp >= 0 && bi == i && bv == v);
        const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
        if (lane == 0) { wv[w] = v; wi[w] = i; }
        if (m && lane == __ffs(m) - 1) wpos[w] = bp;
        if (!m && lane == 0) wpos[w] = -1;
        __syncthreads();
        if (threadIdx.x == 0) {
            int b = 0;
            for (int q = 1; q < (int) (blockDim.x >> 5); ++q)
                if (better(wv[q], wi[q], wv[b], wi[b])) b = q;
            ov[r] = wv[b];
            oi[r] = wi[b];
            best_pos = wpos[b];
            if (best_pos >= 0) { sv[best_pos] = -INFINITY; si[best_pos] = 0x7fffffff; }
        }
        __syncthreads();
    }
}
constexpr int kTopkChunk = 4096;
__global__ void __launch_bounds__(256) topk_stage1(const float* __restrict__ y, int ldy, int n, int k, int idx_base,
                                                   float* __restrict__ cv, int* __restrict__ ci) {
    __shared__ float sv[kTopkChunk];
    __shared__ int si[kTopkChunk];
    const int t = blockIdx.y, c = blockIdx.x, base = c * kTopkChunk, m = min(kTopkChunk, n - base);
    for (int j = threadIdx.x; j < m; j += blockDim.x) {
        const float v = y[(size_t) t * ldy + base + j];
        sv[j] = v == v ? v : -INFINITY;
        si[j] = idx_base + base + j;
    }
    __syncthreads();
    const size_t o = ((size_t) t * gridDim.x + c) * k;
    block_topk(sv, si, m, min(k, m), cv + o, ci + o);
    if (threadIdx.x == 0)
        for (int r = min(k, m); r < k; ++r) { cv[o + r] = -INFINITY; ci[o + r] = 0x7fffffff; }
}
__global__ void __launch_bounds__(256) topk_stage2(const float* __restrict__ cv, const int* __restrict__ ci, int nc_, int k,
                                                   float* __restrict__ vals, int32_t* __restrict__ idx) {
    extern __shared__ unsigned char smem[];
    float* sv = (float*) smem;
    int* si = (int*) (sv + nc_ * k);
    const int t = blockIdx.x, n = nc_ * k;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        sv[j] = cv[(size_t) t * n + j];
        si[j] = ci[(size_t) t * n + j];
    }
    __syncthreads();
    block_topk(sv, si, n, k, vals + (size_t) t * k, idx + (size_t) t * k);
}

__global__ void sqrelu_kernel(float* __restrict__ x, size_t n) {
    const size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x;
    if (i < n) x[i] = sqrelu_clamp16(x[i]);
}

// ---------------------------------------------------------------- MoE router (normalized sigmoid, selection bias)
// one CTA per token, n_expert <= 1024 threads
__global__ void __launch_bounds__(1024) router_kernel(const float* __restrict__ logits, int ldl, const float* __restrict__ bias,
                                                      int n_expert, int topk, float scale, int bias_on_logits,
                                                      int32_t* __restrict__ ids, float* __restrict__ w) {
    __shared__ float sv[1024], sp[1024];
    __shared__ int si[1024];
    __shared__ float ov[32];
    __shared__ int oi[32];
    const int t = blockIdx.x, e = threadIdx.x;
    if (e < n_expert) {
        const float l = logits[(size_t) t * ldl + e];
        const float p = 1.0f / (1.0f + expf(-l));
        const float b = bias ? bias[e] : 0.0f;
        const float sel = bias_on_logits ? l + b : p + b;
        sp[e] = p;
        sv[e] = sel == sel ? sel : -INFINITY;
        si[e] = e;
    }
    __syncthreads();
    block_topk(sv, si, n_expert, topk, ov, oi);
    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int k = 0; k < topk; ++k) sum += sp[oi[k]];
        sum = fmaxf(sum, 6.103515625e-5f);
        for (int k = 0; k < topk; ++k) {
            ids[t * topk + k] = oi[k];
            w[t * topk + k] = sp[oi[k]] / sum * scale;
        }
    }
}

// ---------------------------------------------------------------- head-blocked output projection (GDP wo, round 4)
// y[t][r] = fold_j p_j,  p_j = sum over head j's 64 inputs in the canonical order: 8 lanes x 8 consecutive elements,
// each lane an fma chain from 0, then the xor-4/2/1 tree; the fold is in head order, continuing from y_in when given.
// A head range on another device folds first and hands its partial over: any split reproduces the unsplit bits.
template <int T>
__global__ void __launch_bounds__(256) headfold_bf16_kernel(const uint16_t* __restrict__ W, size_t ldw, int rows, int nh,
                                                            const float* __restrict__ x, int ldx,
                                                            const float* __restrict__ y_in, int ldyi,
                                                            float* __restrict__ y, int ldy) {
    // round 6: x slice staged in shared memory once per CTA; per-head partials parked in shared memory and folded at
    // the end (same partial values, same head order: the same bits as before, without 4 broadcast shuffles per head
    // group per (row, token))
    extern __shared__ float4 hx4[];
    __shared__ float pb[8][kRowsPerWarp][T][kGdpHeads];
    const int nk = nh * 64;
    float* xs = (float*) hx4;
    stage_x(xs, x, ldx, T * nk, nk);
    const int lane = threadIdx.x & 31, grp = lane >> 3, sub = lane & 7, warp = threadIdx.x >> 5;
    const int row0 = (blockIdx.x * 8 + warp) * kRowsPerWarp;
    if (row0 >= rows) return;
    unsigned long long nread = 0;
    for (int hb = 0; hb < nh; hb += 4) {
        const int head = hb + grp;
        const bool act = head < nh;
        const int k = head * 64 + sub * 8;
        uint4 wv[kRowsPerWarp];
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            const bool ok = act && row0 + r < rows;
            wv[r] = ok ? __ldg((const uint4*) (W + (size_t) (row0 + r) * ldw + k)) : make_uint4(0, 0, 0, 0);
            nread += ok ? 16 : 0;
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float xv[8];
            if (act) {
                const float4 xa = *(const float4*) (xs + t * nk + k), xc = *(const float4*) (xs + t * nk + k + 4);
                xv[0] = xa.x; xv[1] = xa.y; xv[2] = xa.z; xv[3] = xa.w; xv[4] = xc.x; xv[5] = xc.y; xv[6] = xc.z; xv[7] = xc.w;
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) xv[e] = 0.0f;
            }
#pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                const uint32_t w4[4] = {wv[r].x, wv[r].y, wv[r].z, wv[r].w};
                float p = 0.0f;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float w = __uint_as_float(e & 1 ? (w4[e >> 1] & 0xffff0000u) : (w4[e >> 1] << 16));
                    p = __fmaf_rn(w, xv[e], p);
                }
                p = __fadd_rn(p, __shfl_xor_sync(kFull, p, 4));
                p = __fadd_rn(p, __shfl_xor_sync(kFull, p, 2));
                p = __fadd_rn(p, __shfl_xor_sync(kFull, p, 1));
                if (sub == 0 && act) pb[warp][r][t][head] = p;
            }
        }
    }
    if (nread) NC_COUNT(nread);
    __syncwarp();
    if (lane < kRowsPerWarp * T) {
        const int r = lane / T, t = lane % T;
        if (row0 + r < rows) {
            float f = y_in ? y_in[(size_t) t * ldyi + row0 + r] : pb[warp][r][t][0];
            for (int j = y_in ? 0 : 1; j < nh; ++j) f = __fadd_rn(f, pb[warp][r][t][j]);
            y[(size_t) t * ldy + row0 + r] = f;
        }
    }
}

inline unsigned grid_for(int rows, int R = kRowsPerWarp) { return (unsigned) ((rows + 8 * R - 1) / (8 * R)); }
// tile configuration per (GPU class, T): R rows / warp, P prefetch, X staged x. Defaults from the round-6 sweep
// (test_gemv_sweep); NC_GEMV_CFG="R,P,X" forces one for every launch, nc_gemv_set_config sets one entry (tests).
struct GemvCfg {
    int R, P, X;
};
GemvCfg g_cfg[2][2][4] = {   // [pascal][e4m3][T - 1]; round-6 sweep winners (P40/3060 sweep defaults)
    {{{4, 0, 0}, {4, 0, 0}, {4, 0, 0}, {8, 0, 0}},    // sm_70+ (3060) BF16: 366 / 363 / 361 / 330 GB/s
     {{4, 0, 0}, {4, 0, 0}, {4, 0, 0}, {4, 0, 1}}},   // sm_70+ E4M3
    {{{4, 0, 0}, {4, 0, 0}, {4, 1, 0}, {4, 0, 0}},    // sm_6x (P40) BF16: 303 / 303 / 288 / 287 GB/s (R8P1X1 was 63-69%)
     {{4, 0, 0}, {4, 0, 0}, {4, 0, 0}, {4, 0, 1}}},   // sm_6x E4M3
};
inline int is_pascal() {
    int dev = 0;
    cudaGetDevice(&dev);
    static int major[16] = {0};
    if (dev >= 16) return 0;
    if (!major[dev]) cudaDeviceGetAttribute(&major[dev], cudaDevAttrComputeCapabilityMajor, dev);
    return major[dev] < 7;
}
// NC_GEMV_TABLE_<pascal>_<e4m3>="R,P,X/R,P,X/R,P,X/R,P,X" (T = 1..4) replaces a row of g_cfg (test_gemv_sweep prints them)
inline void load_env_tables() {
    static bool done = [] {
        for (int p = 0; p < 2; ++p)
            for (int e = 0; e < 2; ++e) {
                char name[32];
                std::snprintf(name, sizeof name, "NC_GEMV_TABLE_%d_%d", p, e);
                const char* v = getenv(name);
                if (!v) continue;
                int r[4], pp[4], x[4];
                if (std::sscanf(v, "%d,%d,%d/%d,%d,%d/%d,%d,%d/%d,%d,%d", &r[0], &pp[0], &x[0], &r[1], &pp[1], &x[1], &r[2], &pp[2],
                                &x[2], &r[3], &pp[3], &x[3]) != 12)
                    continue;
                for (int t = 0; t < 4; ++t)
                    if (r[t] == 4 || r[t] == 8) g_cfg[p][e][t] = {r[t], pp[t] != 0, x[t] != 0};
            }
        return true;
    }();
    (void) done;
}
inline int cfg_index(int T, int K, int fmt) {
    load_env_tables();
    static int forced = [] {
        const char* e = getenv("NC_GEMV_CFG");
        int r = 0, p = 0, x = 0;
        if (!e || std::sscanf(e, "%d,%d,%d", &r, &p, &x) != 3) return -1;
        return (r == 8) << 2 | (p != 0) << 1 | (x != 0);
    }();
    int c;
    if (forced >= 0) c = forced;
    else {
        const GemvCfg g = g_cfg[is_pascal()][fmt != NC_W_BF16][T - 1];
        c = (g.R == 8) << 2 | (g.P != 0) << 1 | (g.X != 0);
    }
    if ((c & 1) && (size_t) T * K * 4 > 48 * 1024) c &= ~1;   // x does not fit: read it through L1 / L2
    return c;
}

inline bool al16(const void* p) { return ((uintptr_t) p & 15) == 0; }

cudaError_t gemv_launch(int fmt, const void* w, const void* sc, const GemvArgs& a, int T, cudaStream_t s) {
    if (T < 1 || T > 4 || a.rows <= 0 || a.ldx % 4 || !al16(w) || !al16(a.x)) return cudaErrorInvalidValue;
    if (fmt == NC_W_BF16 ? (a.K % 8 || a.ldw % 8) : (a.K % 32 || a.ldw % 32)) return cudaErrorInvalidValue;
    if (fmt < 0 || fmt > 2) return cudaErrorInvalidValue;
    const int c = cfg_index(T, a.K, fmt);
    const int R = (c & 4) ? 8 : 4;
    kPlain[fmt][T - 1][c](w, sc, a, grid_for(a.rows, R), (c & 1) ? (size_t) T * a.K * 4 : 0, s);
    return cudaGetLastError();
}

}  // namespace

extern "C" {

cudaError_t nc_gemv_bf16(const uint16_t* W, int rows, int K, const float* x, int T, float* y, cudaStream_t s) {
    return gemv_launch(NC_W_BF16, W, nullptr, GemvArgs{(size_t) K, rows, K, nullptr, x, K, y, rows, 0}, T, s);
}
cudaError_t nc_gemv_e4m3(const uint8_t* q, const float* sc, int rows, int K, const float* x, int T, float* y,
                         cudaStream_t s) {
    return gemv_launch(NC_W_E4M3_F32, q, sc, GemvArgs{(size_t) K, rows, K, nullptr, x, K, y, rows, 0}, T, s);
}
cudaError_t nc_gemv_e4m3_e8(const uint8_t* q, const uint8_t* e8, int rows, int K, const float* x, int T, float* y,
                            cudaStream_t s) {
    return gemv_launch(NC_W_E4M3_E8, q, e8, GemvArgs{(size_t) K, rows, K, nullptr, x, K, y, rows, 0}, T, s);
}
cudaError_t nc_gemv_ex(int fmt, const void* w, const void* scales, size_t ldw, int rows, int K, const int32_t* row_idx,
                       const float* x, int ldx, int T, float* y, int ldy, int flags, cudaStream_t s) {
    return gemv_launch(fmt, w, scales, GemvArgs{ldw, rows, K, row_idx, x, ldx, y, ldy, flags}, T, s);
}

cudaError_t nc_sqrelu16(float* x, size_t n, cudaStream_t s) {
    if (n == 0) return cudaSuccess;
    sqrelu_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(x, n);
    return cudaGetLastError();
}

cudaError_t nc_router_gpu(const float* logits, int ldl, const float* bias, int n_expert, int T, int topk, float scale,
                          int bias_on_logits, int32_t* ids, float* w, cudaStream_t s) {
    if (n_expert < 1 || n_expert > 1024 || topk < 1 || topk > 32 || topk > n_expert || T < 1) return cudaErrorInvalidValue;
    const int threads = (n_expert + 31) / 32 * 32;
    router_kernel<<<T, threads, 0, s>>>(logits, ldl, bias, n_expert, topk, scale, bias_on_logits, ids, w);
    return cudaGetLastError();
}

cudaError_t nc_gemv_headfold_bf16(const uint16_t* W, size_t ldw, int rows, int nh, const float* x, int ldx, int T,
                                  const float* y_in, int ldyi, float* y, int ldy, cudaStream_t s) {
    if (T < 1 || T > 4 || rows <= 0 || nh < 0 || ldw % 8 || ldx % 4 || !al16(W) || !al16(x)) return cudaErrorInvalidValue;
    if (nh == 0) {   // nothing on this side: pass the partial through (or zeros)
        for (int t = 0; t < T; ++t) {
            cudaError_t e = y_in ? cudaMemcpyAsync(y + (size_t) t * ldy, y_in + (size_t) t * ldyi, rows * 4, cudaMemcpyDefault, s)
                                 : cudaMemsetAsync(y + (size_t) t * ldy, 0, rows * 4, s);
            if (e) return e;
        }
        return cudaSuccess;
    }
    const unsigned g = grid_for(rows);
    const size_t sm = (size_t) T * nh * 64 * 4;   // the staged x slice (<= 24 KB)
    switch (T) {
        case 1: headfold_bf16_kernel<1><<<g, 256, sm, s>>>(W, ldw, rows, nh, x, ldx, y_in, ldyi, y, ldy); break;
        case 2: headfold_bf16_kernel<2><<<g, 256, sm, s>>>(W, ldw, rows, nh, x, ldx, y_in, ldyi, y, ldy); break;
        case 3: headfold_bf16_kernel<3><<<g, 256, sm, s>>>(W, ldw, rows, nh, x, ldx, y_in, ldyi, y, ldy); break;
        default: headfold_bf16_kernel<4><<<g, 256, sm, s>>>(W, ldw, rows, nh, x, ldx, y_in, ldyi, y, ldy); break;
    }
    return cudaGetLastError();
}

unsigned long long nc_debug_gemv_read_bytes(int reset) {
#if defined(NC_COUNT_READS)
    unsigned long long v = 0;
    cudaMemcpyFromSymbol(&v, g_nc_gemv_read_bytes, sizeof v);
    if (reset) {
        const unsigned long long z = 0;
        cudaMemcpyToSymbol(g_nc_gemv_read_bytes, &z, sizeof z);
    }
    return v;
#else
    (void) reset;
    return ~0ull;
#endif
}

cudaError_t nc_gemv_multi(int fmt, const nc_gemv_seg* segs, int n, int K, const float* x, int ldx, int T, cudaStream_t s) {
    if (n < 1 || n > NC_GEMV_MAX_SEGS || T < 1 || T > 4 || ldx % 4 || !al16(x) || fmt < 0 || fmt > 2) return cudaErrorInvalidValue;
    if (fmt == NC_W_BF16 ? K % 8 : K % 32) return cudaErrorInvalidValue;
    MultiArgs m{};
    m.n = n; m.K = K; m.ldx = ldx; m.x = x;
    const int cf = cfg_index(T, K, fmt);
    const int R = (cf & 4) ? 8 : 4;
    int c = 0;
    for (int i = 0; i < n; ++i) {
        const nc_gemv_seg& g = segs[i];
        if (g.rows < 1 || !al16(g.w) || g.ldw % (fmt == NC_W_BF16 ? 8 : 32)) return cudaErrorInvalidValue;
        m.seg[i] = g;
        m.cta0[i] = c;
        c += (int) grid_for(g.rows, R);
    }
    m.cta0[n] = c;
    for (int i = n + 1; i <= NC_GEMV_MAX_SEGS; ++i) m.cta0[i] = c;
    kMulti[fmt][T - 1][cf](m, (unsigned) c, (cf & 1) ? (size_t) T * K * 4 : 0, s);
    return cudaGetLastError();
}
void nc_gemv_set_config(int pascal, int e4m3, int T, int R, int P, int X) {
    if (pascal < 0 || pascal > 1 || T < 1 || T > 4 || (R != 4 && R != 8)) return;
    g_cfg[pascal][e4m3 != 0][T - 1] = {R, P != 0, X != 0};
}
void nc_gemv_get_config(int pascal, int e4m3, int T, int* R, int* P, int* X) {
    const GemvCfg g = g_cfg[pascal != 0][e4m3 != 0][(T < 1 ? 1 : T > 4 ? 4 : T) - 1];
    *R = g.R; *P = g.P; *X = g.X;
}
int nc_gdp_proj_segs(int h0, int h1, const uint16_t* wq, const uint16_t* wk, const uint16_t* wv, const uint16_t* wbeta,
                     const uint16_t* wz, const uint16_t* walpha, float* raw, float* beta, float* z, float* alpha,
                     nc_gemv_seg* g) {
    const int nh = h1 - h0;
    if (nh <= 0) return 0;
    const size_t K = kEmbd;
    int n = 0;
    auto add = [&](const uint16_t* w, int r0, int rows, float* y, int ldy) { g[n++] = {w + (size_t) r0 * K, nullptr, K, rows, y, ldy, 0}; };
    add(wq, h0 * kGdpDk, nh * kGdpDk, raw + h0 * kGdpDk, kGdpCh);
    for (int u = 0; u < kGdpR; ++u) add(wk, (u * kGdpHeads + h0) * kGdpDk, nh * kGdpDk, raw + kGdpQ + (u * kGdpHeads + h0) * kGdpDk, kGdpCh);
    for (int u = 0; u < kGdpR; ++u)
        add(wv, (u * kGdpHeads + h0) * kGdpDv, nh * kGdpDv, raw + kGdpQ + kGdpK + (u * kGdpHeads + h0) * kGdpDv, kGdpCh);
    for (int u = 0; u < kGdpR; ++u) add(wbeta, u * kGdpHeads + h0, nh, beta + u * kGdpHeads + h0, kGdpR * kGdpHeads);
    add(wz, h0 * kGdpDv, nh * kGdpDv, z + h0 * kGdpDv, kGdpHeads * kGdpDv);
    add(walpha, h0, nh, alpha + h0, kGdpHeads);
    return n;
}

size_t nc_topk_scratch_bytes(int n, int T, int k) {
    return (size_t) T * ((n + kTopkChunk - 1) / kTopkChunk) * k * 8;
}
cudaError_t nc_topk_rows(const float* y, int ldy, int n, int T, int k, int idx_base, void* scratch, float* vals,
                         int32_t* idx, cudaStream_t s) {
    if (k < 1 || k > 32 || n < 1 || T < 1) return cudaErrorInvalidValue;
    const int nch = (n + kTopkChunk - 1) / kTopkChunk;
    const size_t smem2 = (size_t) nch * k * 8;
    if (smem2 > 48 * 1024) return cudaErrorInvalidValue;   // n * k / 4096 <= 6144 candidates
    float* cv = (float*) scratch;
    int* ci = (int*) (cv + (size_t) T * nch * k);
    topk_stage1<<<dim3(nch, T), 256, 0, s>>>(y, ldy, n, k, idx_base, cv, ci);
    topk_stage2<<<T, 256, smem2, s>>>(cv, ci, nch, k, vals, idx);
    return cudaGetLastError();
}

}  // extern "C"
