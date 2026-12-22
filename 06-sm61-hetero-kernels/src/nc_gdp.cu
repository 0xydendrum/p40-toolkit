// nc_gdp.cu - Gated DeltaProduct decode (3 Householder / delta updates per token), T <= 4, with
// replay-based rollback: a call replays the accepted prefix of the previous (uncommitted) window from its kept inputs,
// then runs the new window for its outputs, and writes the state ONCE (post-replay, or post-window with commit_new).
// Adapted from Maya's gdn.cu / native_gdn.cu decode recurrence (same transposed state, delta rule, scale 1/sqrt(dk)),
// made rectangular (128 key x 64 value instead of the padded 128 x 128: half the state traffic), with r = 3 updates per
// token (decay on the first, q read on the last) and the mamba2-style gate + per-head RMSNorm fused at the end.
//
// Round 4 (head tensor parallelism): every kernel works on a contiguous head range [h0, h0 + nh); all per-head math is
// independent of the range and uses only correctly rounded ops (nc_common.hpp: __f*_rn, nc_exp / nc_log1p, IEEE sqrt
// and div, fixed shuffle trees), so a head computed on the P40 (sm_61) has the same bits as on the 3060 (sm_86) and any
// split point reproduces the unsplit path exactly. The unsplit entry points are the (0, 24) case.
#include "nc_kernels.cuh"

namespace {
using namespace nc;
constexpr unsigned kFull = 0xffffffffu;

__device__ __forceinline__ float warp_sum_rn(float v) {
#pragma unroll
    for (int k = 16; k > 0; k >>= 1) v = fadd(v, __shfl_xor_sync(kFull, v, k));
    return v;
}
__device__ __forceinline__ float dot4(const float4& a, const float4& b) {
    return ffma(a.x, b.x, ffma(a.y, b.y, ffma(a.z, b.z, fmul(a.w, b.w))));
}

// grid (7 nh + 1, T), 128 threads. Block g: [0, nh) q heads; [nh, 4 nh) k (update u, head); [4 nh, 7 nh) v (u, head);
// 7 nh: gates of the range. Head indices are absolute (full-layout buffers, only the range's channels touched).
// round 14: rep / n_rep = the previous window's accepted raw rows not yet in the conv history (virtual sequence
// [hist (3) | rep (n_rep) | raw (T)]); hist_out (optional, != hist) receives the committed history = the 3 rows before raw.
// n_rep = 0, hist_out = null: the original prep. Same arithmetic in every case (bit-identical to commit-then-prep).
__global__ void __launch_bounds__(128) gdp_prep_kernel(int h0, int nh, const float* __restrict__ raw,
                                                       const float* __restrict__ hist, const float* __restrict__ conv_w,
                                                       const float* __restrict__ alpha, const float* __restrict__ beta_raw,
                                                       const float* __restrict__ dt_b, const float* __restrict__ ssm_a,
                                                       float decay_min, nc_gdp_tok* __restrict__ out,
                                                       const float* __restrict__ rep, int n_rep, float* __restrict__ hist_out) {
    const int g = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    nc_gdp_tok& o = out[t];
    if (g == 7 * nh) {
        if (tid < 3 * nh) {
            const int u = tid / nh, h = h0 + tid % nh;
            o.beta[u][h] = nc_sigmoid(beta_raw[t * 72 + u * kGdpHeads + h]);
        } else if (tid < 4 * nh) {
            const int h = h0 + tid - 3 * nh;
            float gg = fmul(nc_softplus(fadd(alpha[t * kGdpHeads + h], dt_b[h])), ssm_a[h]);
            if (decay_min < 0.0f) gg = fminf(0.0f, fmaxf(decay_min, gg));
            o.g[h] = gg;
        }
        return;
    }
    int kind, u = 0, h, c;
    if (g < nh) {
        kind = 0;
        h = h0 + g;
        c = h * kGdpDk + tid;
    } else if (g < 4 * nh) {
        kind = 1;
        u = (g - nh) / nh;
        h = h0 + (g - nh) % nh;
        c = kGdpQ + (u * kGdpHeads + h) * kGdpDk + tid;
    } else {
        kind = 2;
        u = (g - 4 * nh) / nh;
        h = h0 + (g - 4 * nh) % nh;
        c = kGdpQ + kGdpK + (u * kGdpHeads + h) * kGdpDv + tid;
    }
    if (kind == 2 && tid >= kGdpDv) return;   // v blocks: 64 threads, no reduction
    auto vin = [&](int v) {   // virtual sequence [hist | rep | raw]
        return v < 3 ? hist[(size_t) c * 3 + v]
                     : v < 3 + n_rep ? rep[(size_t) (v - 3) * kGdpCh + c] : raw[(size_t) (v - 3 - n_rep) * kGdpCh + c];
    };
    if (hist_out && t == 0)
        for (int p = 0; p < 3; ++p) hist_out[(size_t) c * 3 + p] = vin(n_rep + p);
    float s = 0.0f;
#pragma unroll
    for (int j = 0; j < kGdpConv; ++j) s = ffma(vin(n_rep + t + j), conv_w[(size_t) c * kGdpConv + j], s);
    const float m = nc_silu(s);
    if (kind == 2) {
        o.v[u][h * kGdpDv + tid] = m;
        return;
    }
    __shared__ float red[4];
    const float ss = warp_sum_rn(fmul(m, m));
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    const float tot = fadd(fadd(red[0], red[1]), fadd(red[2], red[3]));
    const float inv = fdiv(1.0f, fsqrt(fadd(tot, 1e-6f)));
    if (kind == 0) o.q[h * kGdpDk + tid] = fmul(m, inv);
    else o.k[u][h * kGdpDk + tid] = fmul(m, inv);
}

// conv history commit over the range's 704 nh channels (q nh x 128, k 3 x nh x 128, v 3 x nh x 64)
__device__ __forceinline__ int range_channel(int h0, int nh, int i) {
    if (i < nh * kGdpDk) return h0 * kGdpDk + i;
    i -= nh * kGdpDk;
    if (i < 3 * nh * kGdpDk) {
        const int u = i / (nh * kGdpDk), r = i % (nh * kGdpDk);
        return kGdpQ + (u * kGdpHeads + h0) * kGdpDk + r;
    }
    i -= 3 * nh * kGdpDk;
    const int u = i / (nh * kGdpDv), r = i % (nh * kGdpDv);
    return kGdpQ + kGdpK + (u * kGdpHeads + h0) * kGdpDv + r;
}
__global__ void gdp_conv_commit_kernel(int h0, int nh, float* __restrict__ hist, const float* __restrict__ raw, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nh * (kGdpDk + kGdpR * (kGdpDk + kGdpDv))) return;
    const int c = range_channel(h0, nh, i);
    float v[3 + kMaxT];
    for (int p = 0; p < 3; ++p) v[p] = hist[(size_t) c * 3 + p];
    for (int p = 0; p < n; ++p) v[3 + p] = raw[(size_t) p * kGdpCh + c];
    for (int p = 0; p < 3; ++p) hist[(size_t) c * 3 + p] = v[n + p];
}

struct Reg {
    float4 s[4];
};

__device__ __forceinline__ void gdp_token(Reg& R, const nc_gdp_tok& tk, int h, int j0, int lane, float* o_smem) {
    const float dec = nc_exp(tk.g[h]);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        R.s[c].x = fmul(R.s[c].x, dec);
        R.s[c].y = fmul(R.s[c].y, dec);
        R.s[c].z = fmul(R.s[c].z, dec);
        R.s[c].w = fmul(R.s[c].w, dec);
    }
#pragma unroll
    for (int u = 0; u < kGdpR; ++u) {
        const float4 k = *(const float4*) &tk.k[u][h * kGdpDk + lane * 4];
        const float beta = tk.beta[u][h];
        float sk[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) sk[c] = dot4(R.s[c], k);
#pragma unroll
        for (int c = 0; c < 4; ++c) sk[c] = warp_sum_rn(sk[c]);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float d = fmul(beta, fadd(tk.v[u][h * kGdpDv + j0 + c], -sk[c]));
            R.s[c].x = ffma(k.x, d, R.s[c].x);
            R.s[c].y = ffma(k.y, d, R.s[c].y);
            R.s[c].z = ffma(k.z, d, R.s[c].z);
            R.s[c].w = ffma(k.w, d, R.s[c].w);
        }
    }
    if (o_smem) {
        const float4 q = *(const float4*) &tk.q[h * kGdpDk + lane * 4];
        float oc[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) oc[c] = dot4(R.s[c], q);
#pragma unroll
        for (int c = 0; c < 4; ++c) oc[c] = warp_sum_rn(oc[c]);
        if (lane == 0)
#pragma unroll
            for (int c = 0; c < 4; ++c) o_smem[j0 + c] = fmul(oc[c], 0.08838834764831845f);   // 1/sqrt(128)
    }
}

// one warp: out[j] = RMSNorm_64(o * silu(z)) * w for one (token, head); lane holds j = lane, lane + 32
__device__ __forceinline__ void gate_norm_warp(const float* o, const float* z, const float* w, float eps, float* out, int lane) {
    float y[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) y[e] = fmul(o[lane + 32 * e], nc_silu(z[lane + 32 * e]));
    const float ss = warp_sum_rn(fadd(fmul(y[0], y[0]), fmul(y[1], y[1])));
    const float inv = fdiv(1.0f, fsqrt(fadd(fdiv(ss, (float) kGdpDv), eps)));
#pragma unroll
    for (int e = 0; e < 2; ++e) out[lane + 32 * e] = fmul(fmul(y[e], inv), w[lane + 32 * e]);
}

// NW warps per CTA, 4 value columns per warp: NW = 16 -> one CTA per head (gate + RMSNorm fused); NW = 4 -> 4 CTAs per
// head, o_raw written, gate-norm in gdp_gate_norm_kernel. S points at head h0's block ([nh][64][128]).
template <int NW>
__global__ void __launch_bounds__(NW * 32) gdp_step_kernel(int h0, float* __restrict__ S, const nc_gdp_tok* __restrict__ replay,
                                                           int n_replay, const nc_gdp_tok* __restrict__ toks, int T,
                                                           int commit_new, const float* __restrict__ z,
                                                           const float* __restrict__ norm_w, float eps,
                                                           float* __restrict__ o_raw, float* __restrict__ out) {
    const int hl = blockIdx.x, h = h0 + hl, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int j0 = (blockIdx.y * NW + warp) * 4;
    __shared__ float so[kMaxT][kGdpDv];
    float* Sh = S + (size_t) hl * kGdpDv * kGdpDk;
    Reg R;
#pragma unroll
    for (int c = 0; c < 4; ++c) R.s[c] = *(const float4*) &Sh[(j0 + c) * kGdpDk + lane * 4];
    for (int t = 0; t < n_replay; ++t) gdp_token(R, replay[t], h, j0, lane, nullptr);
    auto store = [&] {
#pragma unroll
        for (int c = 0; c < 4; ++c) *(float4*) &Sh[(j0 + c) * kGdpDk + lane * 4] = R.s[c];
    };
    if (n_replay > 0 && !(commit_new && T > 0)) store();
    for (int t = 0; t < T; ++t) gdp_token(R, toks[t], h, j0, lane, so[t]);
    if (commit_new && T > 0) store();
    if (T == 0) return;
    __syncthreads();
    if (NW * 4 < kGdpDv) {   // split: this CTA's columns of o_raw
        const int c0 = blockIdx.y * NW * 4;
        for (int i = tid; i < T * NW * 4; i += NW * 32) {
            const int t = i / (NW * 4), j = c0 + i % (NW * 4);
            o_raw[(size_t) t * kGdpHeads * kGdpDv + h * kGdpDv + j] = so[t][j];
        }
        return;
    }
    if (warp < T) {
        const size_t b = (size_t) warp * kGdpHeads * kGdpDv + h * kGdpDv;
        if (o_raw) {
            o_raw[b + lane] = so[warp][lane];
            o_raw[b + lane + 32] = so[warp][lane + 32];
        }
        if (out) gate_norm_warp(so[warp], z + b, norm_w + h * kGdpDv, eps, out + b, lane);
    }
}

// grid (nh, T), one warp
__global__ void gdp_gate_norm_kernel(int h0, const float* __restrict__ o, const float* __restrict__ z,
                                     const float* __restrict__ norm_w, float eps, float* __restrict__ out) {
    const int h = h0 + blockIdx.x, t = blockIdx.y;
    const size_t b = (size_t) t * kGdpHeads * kGdpDv + h * kGdpDv;
    gate_norm_warp(o + b, z + b, norm_w + h * kGdpDv, eps, out + b, threadIdx.x);
}

inline bool bad_range(int h0, int h1) { return h0 < 0 || h1 > kGdpHeads || h0 > h1; }

}  // namespace

extern "C" {

cudaError_t nc_gdp_prep_heads(int h0, int h1, const float* raw, const float* hist, const float* conv_w, const float* alpha,
                              const float* beta_raw, const float* dt_b, const float* ssm_a, float decay_min, int T,
                              nc_gdp_tok* out, cudaStream_t s) {
    if (T < 1 || T > kMaxT || bad_range(h0, h1)) return cudaErrorInvalidValue;
    if (h1 == h0) return cudaSuccess;
    const int nh = h1 - h0;
    gdp_prep_kernel<<<dim3(7 * nh + 1, T), 128, 0, s>>>(h0, nh, raw, hist, conv_w, alpha, beta_raw, dt_b, ssm_a, decay_min, out,
                                                       nullptr, 0, nullptr);
    return cudaGetLastError();
}
cudaError_t nc_gdp_prep_replay_heads(int h0, int h1, const float* raw, const float* hist_in, const float* replay_raw,
                                     int n_replay, float* hist_out, const float* conv_w, const float* alpha,
                                     const float* beta_raw, const float* dt_b, const float* ssm_a, float decay_min, int T,
                                     nc_gdp_tok* out, cudaStream_t s) {
    if (T < 1 || T > kMaxT || n_replay < 0 || n_replay > kMaxT || bad_range(h0, h1) || !hist_out || hist_out == hist_in ||
        (n_replay > 0 && !replay_raw))
        return cudaErrorInvalidValue;
    if (h1 == h0) return cudaSuccess;
    const int nh = h1 - h0;
    gdp_prep_kernel<<<dim3(7 * nh + 1, T), 128, 0, s>>>(h0, nh, raw, hist_in, conv_w, alpha, beta_raw, dt_b, ssm_a, decay_min,
                                                       out, replay_raw, n_replay, hist_out);
    return cudaGetLastError();
}
cudaError_t nc_gdp_prep(const float* raw, const float* hist, const float* conv_w, const float* alpha, const float* beta_raw,
                        const float* dt_b, const float* ssm_a, float decay_min, int T, nc_gdp_tok* out, cudaStream_t s) {
    return nc_gdp_prep_heads(0, kGdpHeads, raw, hist, conv_w, alpha, beta_raw, dt_b, ssm_a, decay_min, T, out, s);
}

cudaError_t nc_gdp_conv_commit_heads(int h0, int h1, float* hist, const float* raw, int n, cudaStream_t s) {
    if (n < 0 || n > kMaxT || bad_range(h0, h1)) return cudaErrorInvalidValue;
    if (n == 0 || h1 == h0) return cudaSuccess;
    const int nch = (h1 - h0) * (kGdpDk + kGdpR * (kGdpDk + kGdpDv));
    gdp_conv_commit_kernel<<<(nch + 255) / 256, 256, 0, s>>>(h0, h1 - h0, hist, raw, n);
    return cudaGetLastError();
}
cudaError_t nc_gdp_conv_commit(float* hist, const float* raw, int n, cudaStream_t s) {
    return nc_gdp_conv_commit_heads(0, kGdpHeads, hist, raw, n, s);
}

cudaError_t nc_gdp_step_heads(int h0, int h1, float* S_h0, const nc_gdp_tok* replay, int n_replay, const nc_gdp_tok* toks, int T,
                              int commit_new, const float* z, const float* norm_w, float eps, float* o_raw, float* out,
                              cudaStream_t s) {
    if (T < 0 || T > kMaxT || n_replay < 0 || n_replay > kMaxT || bad_range(h0, h1)) return cudaErrorInvalidValue;
    if (out && (!z || !norm_w)) return cudaErrorInvalidValue;
    if (h1 == h0) return cudaSuccess;
    gdp_step_kernel<16><<<h1 - h0, 512, 0, s>>>(h0, S_h0, replay, n_replay, toks, T, commit_new, z, norm_w, eps, o_raw, out);
    return cudaGetLastError();
}
cudaError_t nc_gdp_step(float* S, const nc_gdp_tok* replay, int n_replay, const nc_gdp_tok* toks, int T, int commit_new,
                        const float* z, const float* norm_w, float eps, float* o_raw, float* out, cudaStream_t s) {
    return nc_gdp_step_heads(0, kGdpHeads, S, replay, n_replay, toks, T, commit_new, z, norm_w, eps, o_raw, out, s);
}

cudaError_t nc_gdp_step_split_heads(int h0, int h1, float* S_h0, const nc_gdp_tok* replay, int n_replay, const nc_gdp_tok* toks,
                                    int T, int commit_new, const float* z, const float* norm_w, float eps, float* o_raw,
                                    float* out, cudaStream_t s) {
    if (T < 0 || T > kMaxT || n_replay < 0 || n_replay > kMaxT || bad_range(h0, h1)) return cudaErrorInvalidValue;
    if ((T > 0 && !o_raw) || (out && (!z || !norm_w))) return cudaErrorInvalidValue;
    if (h1 == h0) return cudaSuccess;
    gdp_step_kernel<4><<<dim3(h1 - h0, 4), 128, 0, s>>>(h0, S_h0, replay, n_replay, toks, T, commit_new, nullptr, nullptr,
                                                        0.0f, o_raw, nullptr);
    if (out && T > 0) gdp_gate_norm_kernel<<<dim3(h1 - h0, T), 32, 0, s>>>(h0, o_raw, z, norm_w, eps, out);
    return cudaGetLastError();
}
cudaError_t nc_gdp_step_split(float* S, const nc_gdp_tok* replay, int n_replay, const nc_gdp_tok* toks, int T,
                              int commit_new, const float* z, const float* norm_w, float eps, float* o_raw, float* out,
                              cudaStream_t s) {
    return nc_gdp_step_split_heads(0, kGdpHeads, S, replay, n_replay, toks, T, commit_new, z, norm_w, eps, o_raw, out, s);
}

}  // extern "C"
