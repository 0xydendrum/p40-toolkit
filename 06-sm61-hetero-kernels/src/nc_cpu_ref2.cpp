// nc_cpu_ref2.cpp - round 2 host references: MoE lane reduction (bit-identical to the
// GPU kernel), norms, wide residual, DSA (indexer, selection, MQA), MTP catch-up. Build with -ffp-contract=off.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <vector>

#include "nc_cpu_kernels.hpp"

namespace {
using namespace nc;

inline float sigm(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float cache_get(const void* p, int f32, size_t i) {
    return f32 ? ((const float*) p)[i] : f16_to_f32(((const uint16_t*) p)[i]);
}
inline void cache_put(void* p, int f32, size_t i, float v) {
    if (f32) ((float*) p)[i] = v;
    else ((uint16_t*) p)[i] = f32_to_f16(v);
}

// the canonical 768-wide sum of squares of nc_resid.cu (256 threads x 3 values, warp butterflies, warps in order)
float ss768_canonical(const float* x) {
    float th[256];
    for (int j = 0; j < 256; ++j) {
        float s = 0.0f;
        for (int i = 0; i < 3; ++i) s = fadd(s, fmul(x[j + 256 * i], x[j + 256 * i]));
        th[j] = s;
    }
    float tot = 0.0f;
    for (int w = 0; w < 8; ++w) {
        float v[32];
        for (int l = 0; l < 32; ++l) v[l] = th[32 * w + l];
        for (int o = 16; o > 0; o >>= 1) {
            float nv[32];
            for (int l = 0; l < 32; ++l) nv[l] = fadd(v[l], v[l ^ o]);
            std::memcpy(v, nv, sizeof v);
        }
        tot = w == 0 ? v[0] : fadd(tot, v[0]);
    }
    return tot;
}
}  // namespace

extern "C" {

int nc_moe_combine_norm_ref(nc_moe_lanes L, const float* w, const float* norm_w, float eps, int T, float* out,
                            int32_t* audit) {
    int bad = 0;
    std::vector<float> acc(kLatent);
    for (int t = 0; t < T; ++t) {
        int owner[kMoeTopK];
        for (int k = 0; k < kMoeTopK; ++k) {
            int tot = 0;
            owner[k] = -1;
            for (int l = 0; l < L.n; ++l) {
                const int c = L.cov[l][t * kMoeTopK + k];
                tot += c;
                if (c && owner[k] < 0) owner[k] = l;
            }
            if (tot != 1) ++bad;
            if (audit) audit[t * kMoeTopK + k] = tot;
        }
        for (int r = 0; r < kLatent; ++r) {
            float a = 0.0f;
            for (int k = 0; k < kMoeTopK; ++k)
                if (owner[k] >= 0)
                    a = ffma(w[t * kMoeTopK + k], L.y[owner[k]][((size_t) t * kMoeTopK + k) * kLatent + r], a);
            acc[r] = a;
        }
        const float mean = fdiv(ss768_canonical(acc.data()), (float) kLatent);
        const float inv = fdiv(1.0f, std::sqrt(fadd(mean, eps)));
        for (int r = 0; r < kLatent; ++r) out[(size_t) t * kLatent + r] = fmul(fmul(acc[r], inv), norm_w[r]);
    }
    return bad;
}

void nc_gemv_headfold_bf16_ref(const uint16_t* W, size_t ldw, int rows, int nh, const float* x, int ldx, int T,
                               const float* y_in, int ldyi, float* y, int ldy) {
    for (int t = 0; t < T; ++t)
        for (int r = 0; r < rows; ++r) {
            bool st = y_in != nullptr;
            float f = y_in ? y_in[(size_t) t * ldyi + r] : 0.0f;
            for (int j = 0; j < nh; ++j) {
                float a[8];
                for (int l = 0; l < 8; ++l) {
                    float p = 0.0f;
                    for (int e = 0; e < 8; ++e) {
                        const int k = j * 64 + l * 8 + e;
                        p = ffma(as_float((uint32_t) W[(size_t) r * ldw + k] << 16), x[(size_t) t * ldx + k], p);
                    }
                    a[l] = p;
                }
                for (int o = 4; o > 0; o >>= 1) {
                    float b[8];
                    for (int l = 0; l < 8; ++l) b[l] = fadd(a[l], a[l ^ o]);
                    std::memcpy(a, b, sizeof a);
                }
                f = st ? fadd(f, a[0]) : a[0];
                st = true;
            }
            y[(size_t) t * ldy + r] = f;
        }
}

void nc_rmsnorm_ref(const float* x, const float* w, float eps, int T, int n, float* out) {
    for (int t = 0; t < T; ++t) {
        const float* xr = x + (size_t) t * n;
        double ss = 0;
        for (int i = 0; i < n; ++i) ss += (double) xr[i] * xr[i];
        const float inv = (float) (1.0 / std::sqrt(ss / n + eps));
        for (int i = 0; i < n; ++i) out[(size_t) t * n + i] = xr[i] * inv * (w ? w[i] : 1.0f);
    }
}

void nc_layernorm_ref(const float* x, const float* w, const float* b, float eps, int T, int n, float* out) {
    for (int t = 0; t < T; ++t) {
        const float* xr = x + (size_t) t * n;
        double m = 0, v = 0;
        for (int i = 0; i < n; ++i) m += xr[i];
        m /= n;
        for (int i = 0; i < n; ++i) v += (xr[i] - m) * (xr[i] - m);
        v /= n;
        const double inv = 1.0 / std::sqrt(v + eps);
        for (int i = 0; i < n; ++i) out[(size_t) t * n + i] = (float) ((xr[i] - m) * inv) * w[i] + (b ? b[i] : 0.0f);
    }
}

void nc_hc_read_coeffs(const float* read_logit, float* rw) {
    for (int s = 0; s < kHcStreams; ++s) rw[s] = sigm(read_logit[s]);
}
void nc_hc_write_coeffs(const float* write_logit, const float* ret, float max_forget, float* keep, float* ww) {
    for (int s = 0; s < kHcStreams; ++s) {
        ww[s] = 2.0f * sigm(write_logit[s]);
        keep[s] = 1.0f - max_forget * sigm(-ret[s]);
    }
}

void nc_hc_update_ref(float* R, int T, const nc_hc_write* wr, int n_reads, const nc_hc_read* reads, float eps) {
    std::vector<float> sum(kEmbd);
    for (int t = 0; t < T; ++t) {
        float* Rt = R + (size_t) t * kHcStreams * kEmbd;
        if (wr)
            for (int s = 0; s < kHcStreams; ++s)
                for (int i = 0; i < kEmbd; ++i)
                    Rt[s * kEmbd + i] = wr->keep[s] * Rt[s * kEmbd + i] + wr->ww[s] * wr->y[(size_t) t * kEmbd + i];
        for (int q = 0; q < n_reads; ++q) {
            for (int i = 0; i < kEmbd; ++i) {
                float a = 0;
                for (int s = 0; s < kHcStreams; ++s) a += reads[q].rw[s] * Rt[s * kEmbd + i];
                sum[i] = a;
            }
            nc_rmsnorm_ref(sum.data(), reads[q].norm_w, eps, 1, kEmbd, reads[q].out + (size_t) t * kEmbd);
        }
    }
}

void nc_dsa_append_ref(nc_dsa_cache c, int pos0, int T, const float* ik_raw, const float* kn_w, const float* kn_b, float eps,
                       const float* k, const float* v) {
    std::vector<float> ln(kIdxDim);
    for (int t = 0; t < T; ++t) {
        const size_t cell = (size_t) pos0 + t;
        nc_layernorm_ref(ik_raw + (size_t) t * kIdxDim, kn_w, kn_b, eps, 1, kIdxDim, ln.data());
        for (int i = 0; i < kIdxDim; ++i) cache_put(c.idx, c.f32, cell * kIdxDim + i, ln[i]);
        for (int i = 0; i < kDsaHeadDim; ++i) {
            cache_put(c.k, c.f32, cell * kDsaHeadDim + i, k[(size_t) t * kDsaHeadDim + i]);
            cache_put(c.v, c.f32, cell * kDsaHeadDim + i, v[(size_t) t * kDsaHeadDim + i]);
        }
    }
}

void nc_dsa_scores_ref(nc_dsa_cache c, int pos0, int T, const float* iq, const float* iw, float w_scale, float* scores,
                       int ld) {
    const int n_kv = pos0 + T;
    for (int t = 0; t < T; ++t)
        for (int cell = 0; cell < n_kv; ++cell) {
            if (cell > pos0 + t) {
                scores[(size_t) t * ld + cell] = -INFINITY;
                continue;
            }
            double s = 0;
            for (int h = 0; h < kIdxHeads; ++h) {
                double d = 0;
                for (int i = 0; i < kIdxDim; ++i)
                    d += (double) iq[((size_t) t * kIdxHeads + h) * kIdxDim + i] * cache_get(c.idx, c.f32, (size_t) cell * kIdxDim + i);
                s += std::max(d, 0.0) * (iw[t * kIdxHeads + h] * w_scale);
            }
            scores[(size_t) t * ld + cell] = (float) s;
        }
}

void nc_dsa_select_ref(const float* scores, int ld, int pos0, int T, int topk, int32_t* sel, int32_t* n_sel) {
    for (int t = 0; t < T; ++t) {
        const int vis = pos0 + t + 1;
        int32_t* o = sel + (size_t) t * topk;
        if (vis <= topk) {
            for (int c = 0; c < vis; ++c) o[c] = c;
            n_sel[t] = vis;
            continue;
        }
        std::vector<int> ord(vis);
        std::iota(ord.begin(), ord.end(), 0);
        const float* s = scores + (size_t) t * ld;
        auto key = [&](int c) { return s[c] == s[c] ? s[c] : -INFINITY; };
        std::nth_element(ord.begin(), ord.begin() + topk - 1, ord.end(),
                         [&](int a, int b) { return key(a) > key(b) || (key(a) == key(b) && a < b); });
        std::sort(ord.begin(), ord.begin() + topk);
        std::copy(ord.begin(), ord.begin() + topk, o);
        n_sel[t] = topk;
    }
}

void nc_dsa_attn_ref(nc_dsa_cache c, const float* q, const int32_t* sel, const int32_t* n_sel, int topk, int T, float* out) {
    for (int t = 0; t < T; ++t) {
        const int n = n_sel[t];
        const int32_t* cells = sel + (size_t) t * topk;
        std::vector<double> sc(n);
        for (int h = 0; h < kDsaHeads; ++h) {
            const float* qh = q + ((size_t) t * kDsaHeads + h) * kDsaHeadDim;
            double mx = -INFINITY;
            for (int i = 0; i < n; ++i) {
                double d = 0;
                for (int e = 0; e < kDsaHeadDim; ++e) d += (double) qh[e] * cache_get(c.k, c.f32, (size_t) cells[i] * kDsaHeadDim + e);
                sc[i] = d / 16.0;
                mx = std::max(mx, sc[i]);
            }
            double l = 0;
            for (int i = 0; i < n; ++i) l += (sc[i] = std::exp(sc[i] - mx));
            for (int e = 0; e < kDsaHeadDim; ++e) {
                double o = 0;
                for (int i = 0; i < n; ++i) o += sc[i] * cache_get(c.v, c.f32, (size_t) cells[i] * kDsaHeadDim + e);
                out[((size_t) t * kDsaHeads + h) * kDsaHeadDim + e] = (float) (o / l);
            }
        }
    }
}

void nc_mtp_prep_ref(const uint16_t* embd, const int32_t* tokens, const float* h, const float* enorm, const float* hnorm,
                     float eps, int T, float* out) {
    std::vector<float> e(kEmbd);
    for (int t = 0; t < T; ++t) {
        const uint16_t* row = embd + (size_t) tokens[t] * kEmbd;
        for (int i = 0; i < kEmbd; ++i) e[i] = as_float((uint32_t) row[i] << 16);
        nc_rmsnorm_ref(e.data(), enorm, eps, 1, kEmbd, out + (size_t) t * kMtpIn);
        nc_rmsnorm_ref(h + (size_t) t * kEmbd, hnorm, eps, 1, kEmbd, out + (size_t) t * kMtpIn + kEmbd);
    }
}

void nc_kv_append_ref(void* kc, void* vc, int f32, int pos0, int T, const float* k, const float* v, int dim) {
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < dim; ++i) {
            cache_put(kc, f32, (size_t) (pos0 + t) * dim + i, k[(size_t) t * dim + i]);
            cache_put(vc, f32, (size_t) (pos0 + t) * dim + i, v[(size_t) t * dim + i]);
        }
}

}  // extern "C"
