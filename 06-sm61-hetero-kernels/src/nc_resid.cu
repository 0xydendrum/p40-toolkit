// nc_resid.cu - round 2: RMS / Layer norms, the wide residual (3 streams), the MoE lane
// reduction (placement-independent, audited) and the MTP KV catch-up.
#include <cuda_fp16.h>

#include "nc_kernels.cuh"

namespace {
using namespace nc;
// hardware F16 conversions (bit-identical to nc::f32_to_f16 / f16_to_f32: round to nearest even, exact widening)
__device__ __forceinline__ float h2f(uint16_t h) { return __half2float(__ushort_as_half(h)); }
__device__ __forceinline__ uint16_t f2h(float f) { return __half_as_ushort(__float2half_rn(f)); }
constexpr unsigned kFull = 0xffffffffu;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(kFull, v, o);
    return v;
}
// sum over a 256-thread block (any order; tolerance paths)
template <int NV>
__device__ __forceinline__ void block_sum256(float (&v)[NV]) {
    __shared__ float red[NV][8];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
#pragma unroll
    for (int i = 0; i < NV; ++i) {
        v[i] = warp_sum(v[i]);
        if (lane == 0) red[i][w] = v[i];
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < NV; ++i) {
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) s += red[i][k];
        v[i] = s;
    }
    __syncthreads();
}

// ---------------------------------------------------------------- norms (grid T, 256 threads)
__global__ void __launch_bounds__(256) rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ w, float eps,
                                                      int n, float* __restrict__ out) {
    const float* xr = x + (size_t) blockIdx.x * n;
    float ss[1] = {0.0f};
    for (int i = threadIdx.x; i < n; i += 256) ss[0] = fmaf(xr[i], xr[i], ss[0]);
    block_sum256<1>(ss);
    const float inv = 1.0f / sqrtf(ss[0] / n + eps);
    for (int i = threadIdx.x; i < n; i += 256) out[(size_t) blockIdx.x * n + i] = xr[i] * inv * (w ? w[i] : 1.0f);
}
__global__ void __launch_bounds__(256) layernorm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                                        const float* __restrict__ b, float eps, int n, float* __restrict__ out) {
    const float* xr = x + (size_t) blockIdx.x * n;
    float m[1] = {0.0f};
    for (int i = threadIdx.x; i < n; i += 256) m[0] += xr[i];
    block_sum256<1>(m);
    const float mean = m[0] / n;
    float v[1] = {0.0f};
    for (int i = threadIdx.x; i < n; i += 256) v[0] = fmaf(xr[i] - mean, xr[i] - mean, v[0]);
    block_sum256<1>(v);
    const float inv = 1.0f / sqrtf(v[0] / n + eps);
    for (int i = threadIdx.x; i < n; i += 256)
        out[(size_t) blockIdx.x * n + i] = (xr[i] - mean) * inv * w[i] + (b ? b[i] : 0.0f);
}

// ---------------------------------------------------------------- MoE lane reduction (canonical, == the CPU ref)
__global__ void __launch_bounds__(256) moe_combine_kernel(nc_moe_lanes L, const float* __restrict__ w,
                                                          const float* __restrict__ norm_w, float eps,
                                                          float* __restrict__ out, int32_t* __restrict__ audit,
                                                          int* __restrict__ err) {
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ int owner[kMoeTopK];
    __shared__ float wsum[8];
    if (tid < kMoeTopK) {
        int tot = 0, own = -1;
        for (int l = 0; l < L.n; ++l) {
            const int c = L.cov[l][t * kMoeTopK + tid];
            tot += c;
            if (c && own < 0) own = l;
        }
        owner[tid] = own;
        if (audit) audit[t * kMoeTopK + tid] = tot;
        if (tot != 1 && err) atomicAdd(err, 1);
    }
    __syncthreads();
    float a[3];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int r = tid + 256 * i;
        float acc = 0.0f;
        for (int k = 0; k < kMoeTopK; ++k) {
            const int l = owner[k];
            if (l >= 0) acc = ffma(w[t * kMoeTopK + k], L.y[l][((size_t) t * kMoeTopK + k) * kLatent + r], acc);
        }
        a[i] = acc;
    }
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < 3; ++i) s = fadd(s, fmul(a[i], a[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s = fadd(s, __shfl_xor_sync(kFull, s, o));
    if (lane == 0) wsum[warp] = s;
    __syncthreads();
    float tot = wsum[0];
    for (int k = 1; k < 8; ++k) tot = fadd(tot, wsum[k]);
    const float inv = fdiv(1.0f, __fsqrt_rn(fadd(fdiv(tot, (float) kLatent), eps)));
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int r = tid + 256 * i;
        out[(size_t) t * kLatent + r] = fmul(fmul(a[i], inv), norm_w[r]);
    }
}

// ---------------------------------------------------------------- wide residual
struct HcArgs {
    int has_w;
    nc_hc_write w;
    int n_reads;
    nc_hc_read r[2];
    float eps;
};
constexpr int kHcPer = kEmbd / 256;   // 12 elements per thread
__global__ void __launch_bounds__(256) hc_update_kernel(float* __restrict__ R, HcArgs a) {
    const int t = blockIdx.x, tid = threadIdx.x;
    float* Rt = R + (size_t) t * kHcStreams * kEmbd;
    float sum[2][kHcPer];
    float ss[2] = {0.0f, 0.0f};
#pragma unroll
    for (int j = 0; j < kHcPer; ++j) {
        const int i = tid + 256 * j;
        float r[kHcStreams];
#pragma unroll
        for (int st = 0; st < kHcStreams; ++st) r[st] = Rt[st * kEmbd + i];
        if (a.has_w) {
            const float y = a.w.y[(size_t) t * kEmbd + i];
#pragma unroll
            for (int st = 0; st < kHcStreams; ++st) {
                r[st] = fmaf(a.w.ww[st], y, a.w.keep[st] * r[st]);
                Rt[st * kEmbd + i] = r[st];
            }
        }
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            if (q >= a.n_reads) break;
            float v = 0.0f;
#pragma unroll
            for (int st = 0; st < kHcStreams; ++st) v = fmaf(a.r[q].rw[st], r[st], v);
            sum[q][j] = v;
            ss[q] = fmaf(v, v, ss[q]);
        }
    }
    if (a.n_reads == 0) return;
    block_sum256<2>(ss);
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        if (q >= a.n_reads) break;
        const float inv = 1.0f / sqrtf(ss[q] / kEmbd + a.eps);
#pragma unroll
        for (int j = 0; j < kHcPer; ++j) {
            const int i = tid + 256 * j;
            a.r[q].out[(size_t) t * kEmbd + i] = sum[q][j] * inv * a.r[q].norm_w[i];
        }
    }
}
__global__ void hc_init_kernel(float* __restrict__ R, const float* __restrict__ x, int T) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * kEmbd) return;
    const int t = i / kEmbd, d = i % kEmbd;
    const float v = x[i];
#pragma unroll
    for (int st = 0; st < kHcStreams; ++st) R[((size_t) t * kHcStreams + st) * kEmbd + d] = v;
}

// ---------------------------------------------------------------- MTP
// grid (T, 2): y = 0 the embedding row (BF16), y = 1 the trunk hidden; RMSNorm each into its half of out [T][6144]
__global__ void __launch_bounds__(256) mtp_prep_kernel(const uint16_t* __restrict__ embd, const int32_t* __restrict__ tokens,
                                                       const float* __restrict__ h, const float* __restrict__ enorm,
                                                       const float* __restrict__ hnorm, float eps, float* __restrict__ out) {
    const int t = blockIdx.x, half = blockIdx.y, tid = threadIdx.x;
    float v[kHcPer];
    float ss[1] = {0.0f};
#pragma unroll
    for (int j = 0; j < kHcPer; ++j) {
        const int i = tid + 256 * j;
        v[j] = half == 0 ? __uint_as_float((uint32_t) embd[(size_t) tokens[t] * kEmbd + i] << 16) : h[(size_t) t * kEmbd + i];
        ss[0] = fmaf(v[j], v[j], ss[0]);
    }
    block_sum256<1>(ss);
    const float inv = 1.0f / sqrtf(ss[0] / kEmbd + eps);
    const float* g = half == 0 ? enorm : hnorm;
#pragma unroll
    for (int j = 0; j < kHcPer; ++j) {
        const int i = tid + 256 * j;
        out[(size_t) t * kMtpIn + half * kEmbd + i] = v[j] * inv * g[i];
    }
}
__global__ void kv_append_kernel(void* __restrict__ kc, void* __restrict__ vc, int f32, int pos0, int T,
                                 const float* __restrict__ k, const float* __restrict__ v, int dim) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * dim) return;
    const size_t o = (size_t) pos0 * dim + i;
    if (f32) {
        ((float*) kc)[o] = k[i];
        ((float*) vc)[o] = v[i];
    } else {
        ((uint16_t*) kc)[o] = f2h(k[i]);
        ((uint16_t*) vc)[o] = f2h(v[i]);
    }
}

}  // namespace

extern "C" {

cudaError_t nc_rmsnorm_gpu(const float* x, const float* w, float eps, int T, int n, float* out, cudaStream_t s) {
    if (T < 1 || n < 1) return cudaErrorInvalidValue;
    rmsnorm_kernel<<<T, 256, 0, s>>>(x, w, eps, n, out);
    return cudaGetLastError();
}
cudaError_t nc_layernorm_gpu(const float* x, const float* w, const float* b, float eps, int T, int n, float* out,
                             cudaStream_t s) {
    if (T < 1 || n < 1) return cudaErrorInvalidValue;
    layernorm_kernel<<<T, 256, 0, s>>>(x, w, b, eps, n, out);
    return cudaGetLastError();
}
cudaError_t nc_moe_combine_norm_gpu(nc_moe_lanes lanes, const float* w, const float* norm_w, float eps, int T, float* out,
                                    int32_t* audit, int* d_err, cudaStream_t s) {
    if (T < 1 || T > kMaxT || lanes.n < 1 || lanes.n > 3) return cudaErrorInvalidValue;
    moe_combine_kernel<<<T, 256, 0, s>>>(lanes, w, norm_w, eps, out, audit, d_err);
    return cudaGetLastError();
}
cudaError_t nc_hc_init_gpu(float* R, const float* x, int T, cudaStream_t s) {
    hc_init_kernel<<<(T * kEmbd + 255) / 256, 256, 0, s>>>(R, x, T);
    return cudaGetLastError();
}
cudaError_t nc_hc_update_gpu(float* R, int T, const nc_hc_write* wr, int n_reads, const nc_hc_read* reads, float eps,
                             cudaStream_t s) {
    if (T < 1 || n_reads < 0 || n_reads > 2 || (!wr && n_reads == 0)) return cudaErrorInvalidValue;
    HcArgs a{};
    a.has_w = wr != nullptr;
    if (wr) a.w = *wr;
    a.n_reads = n_reads;
    for (int q = 0; q < n_reads; ++q) a.r[q] = reads[q];
    a.eps = eps;
    hc_update_kernel<<<T, 256, 0, s>>>(R, a);
    return cudaGetLastError();
}
cudaError_t nc_mtp_prep_gpu(const uint16_t* embd, const int32_t* tokens, const float* h, const float* enorm,
                            const float* hnorm, float eps, int T, float* out, cudaStream_t s) {
    if (T < 1) return cudaErrorInvalidValue;
    mtp_prep_kernel<<<dim3(T, 2), 256, 0, s>>>(embd, tokens, h, enorm, hnorm, eps, out);
    return cudaGetLastError();
}
cudaError_t nc_kv_append_gpu(void* kc, void* vc, int f32, int pos0, int T, const float* k, const float* v, int dim,
                             cudaStream_t s) {
    if (T < 1 || dim < 1) return cudaErrorInvalidValue;
    kv_append_kernel<<<(T * dim + 255) / 256, 256, 0, s>>>(kc, vc, f32, pos0, T, k, v, dim);
    return cudaGetLastError();
}
size_t nc_mtp_catchup_scratch_bytes(int T) { return (size_t) T * (kMtpIn + 2 * kEmbd + 2 * kDsaHeadDim) * 4; }
cudaError_t nc_mtp_catchup_gpu(const nc_mtp_weights* W, const int32_t* tokens, const float* h, int T, int pos0, void* kc,
                               void* vc, int f32, void* scratch, cudaStream_t s) {
    if (T < 1 || T > kMaxT || W->eh.K != kMtpIn || W->eh.rows != kEmbd || W->wk.K != kEmbd || W->wv.K != kEmbd ||
        W->wk.rows != W->wv.rows)
        return cudaErrorInvalidValue;
    float* in = (float*) scratch;              // [T][6144]
    float* x = in + (size_t) T * kMtpIn;       // [T][3072]
    float* a = x + (size_t) T * kEmbd;         // [T][3072]
    float* k = a + (size_t) T * kEmbd;         // [T][256]
    float* v = k + (size_t) T * kDsaHeadDim;   // [T][256]
    const int dim = W->wk.rows;
    if (dim != kDsaHeadDim) return cudaErrorInvalidValue;
    cudaError_t e;
    if ((e = nc_mtp_prep_gpu(W->embd, tokens, h, W->enorm, W->hnorm, W->eps, T, in, s))) return e;
    auto mv = [&](const nc_mat& m, const float* xx, float* yy) {
        return nc_gemv_ex(m.fmt, m.w, m.s, (size_t) m.K, m.rows, m.K, nullptr, xx, m.K, T, yy, m.rows, 0, s);
    };
    if ((e = mv(W->eh, in, x))) return e;
    if ((e = nc_rmsnorm_gpu(x, W->attn_norm, W->eps, T, kEmbd, a, s))) return e;
    if ((e = mv(W->wk, a, k))) return e;
    if ((e = mv(W->wv, a, v))) return e;
    return nc_kv_append_gpu(kc, vc, f32, pos0, T, k, v, dim, s);
}

}  // extern "C"
