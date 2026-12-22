// nc_cpu_ref.cpp - host references: FP8-grid trunk repack + GEMVs, GDP decode step.
#include "nc_cpu_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
using namespace nc;

inline float bf16_to_f32(uint16_t b) { return as_float((uint32_t) b << 16); }
inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = as_u32(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x40);   // NaN
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

// the reference's E4M3 rounding of x (already divided by the scale and clamped to +-448): torch float32 math,
//   step = 2^(max(floor(log2|x|), -6) - 3); round(x / step) * step (half to even)
// floor(log2|x|) taken exactly from the exponent (frexp) - equal to torch's log2 for any x = bf16 / 2^k, whose 8
// significant bits keep log2 far from an integer unless x is a power of two (then log2 is exact)
inline float fp8_round(float x) {
    if (x == 0.0f) return x;
    int E;
    std::frexp(x, &E);   // |x| in [2^(E-1), 2^E)
    const int lg = std::max(E - 1, -6);
    const float step = std::ldexp(1.0f, lg - 3);
    return std::nearbyint(x / step) * step;   // torch.round: half to even
}
// E4M3 code of a value on the grid (asserts)
inline uint8_t e4m3_encode(float q) {
    const uint8_t sign = std::signbit(q) ? 0x80 : 0;
    const float a = std::fabs(q);
    uint8_t code;
    if (a == 0.0f) {
        code = 0;
    } else if (a < 0.015625f) {   // subnormal: m 2^-9
        code = (uint8_t) (a / 0.001953125f);
    } else {
        int E;
        const float m = std::frexp(a, &E);   // a = m 2^E, m in [0.5, 1)
        const int e = E - 1 + 7, mm = (int) (m * 16.0f) - 8;
        code = (uint8_t) ((e << 3) | mm);
    }
    code |= sign;
    if (e4m3_to_float(code) != q || (code & 0x7f) == 0x7f) {
        std::fprintf(stderr, "nc_fp8: %g is not on the E4M3 grid\n", (double) q);
        std::abort();
    }
    return code;
}

inline float sigmoidf_(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float softplusf_(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

}  // namespace

extern "C" {

// ---------------------------------------------------------------- FP8 trunk
nc_fp8_report nc_fp8_repack(const uint16_t* w, const float* qs, int rows, int K, uint8_t* q_out, uint8_t* e8_out) {
    nc_fp8_report rep{};
    const int nb = K / 32;
    rep.n = (uint64_t) rows * K;
    rep.n_scales = (uint64_t) rows * nb;
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < nb; ++b) {
            const float s = qs[(size_t) r * nb + b];
            uint8_t e8 = 0;
            const bool pow2 = nc_fp8_scale_e8m0(s, &e8) != 0;
            if (!pow2) ++rep.nonpow2_scales;
            if (e8_out) {
                if (!pow2) {
                    std::fprintf(stderr, "nc_fp8_repack: scale %g (row %d block %d) is not a power of two\n", (double) s, r, b);
                    std::abort();
                }
                e8_out[(size_t) r * nb + b] = e8;
            }
            for (int i = 0; i < 32; ++i) {
                const size_t idx = (size_t) r * K + b * 32 + i;
                const float wf = bf16_to_f32(w[idx]);
                float x = wf / s;
                if (std::fabs(x) > 448.0f) {
                    ++rep.clamped;
                    x = std::min(448.0f, std::max(-448.0f, x));
                }
                const float q = fp8_round(x);
                const uint8_t code = e4m3_encode(q);
                if (q_out) q_out[idx] = code;
                const float W = e4m3_to_float(code) * s;   // the reference weight, one F32 rounding
                if (bf16_to_f32(f32_to_bf16_rne(W)) != W) ++rep.not_bf16;
                if (f32_to_bf16_rne(W) != w[idx]) ++rep.changed;
            }
        }
    return rep;
}

void nc_fp8_dequant_bf16(const uint8_t* q, const uint8_t* e8, int rows, int K, uint16_t* out) {
    const int nb = K / 32;
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < nb; ++b) {
            const uint8_t e = e8[(size_t) r * nb + b];
            const float s = e ? as_float((uint32_t) e << 23) : as_float(0x00400000u);   // 2^(e - 127)
            for (int i = 0; i < 32; ++i) {
                const size_t idx = (size_t) r * K + b * 32 + i;
                out[idx] = f32_to_bf16_rne(e4m3_to_float(q[idx]) * s);
            }
        }
}

int nc_fp8_scale_e8m0(float s, uint8_t* e) {
    int ex;
    if (!(s > 0.0f) || std::frexp(s, &ex) != 0.5f) return 0;
    const int b = ex - 1 + 127;   // s = 2^(ex - 1); E8M0 bias 127
    if (b < 0 || b > 254) return 0;
    *e = (uint8_t) b;
    return 1;
}

void nc_gemv_bf16_ref(const uint16_t* w, int rows, int K, const float* x, int T, float* y) {
    for (int t = 0; t < T; ++t)
        for (int r = 0; r < rows; ++r) {
            double s = 0;
            for (int k = 0; k < K; ++k) s += (double) bf16_to_f32(w[(size_t) r * K + k]) * x[(size_t) t * K + k];
            y[(size_t) t * rows + r] = (float) s;
        }
}

void nc_gemv_e4m3_ref(const uint8_t* q, const float* s, int rows, int K, const float* x, int T, float* y) {
    const int nb = K / 32;
    for (int t = 0; t < T; ++t)
        for (int r = 0; r < rows; ++r) {
            double acc = 0;
            for (int k = 0; k < K; ++k) {
                const float W = e4m3_to_float(q[(size_t) r * K + k]) * s[(size_t) r * nb + k / 32];
                acc += (double) W * x[(size_t) t * K + k];
            }
            y[(size_t) t * rows + r] = (float) acc;
        }
}

void nc_router_ref(const float* logits, int ldl, const float* bias, int n_expert, int T, int topk, float scale,
                   int bias_on_logits, int32_t* ids, float* w) {
    std::vector<float> p(n_expert), sel(n_expert);
    std::vector<int> ord(n_expert);
    for (int t = 0; t < T; ++t) {
        for (int e = 0; e < n_expert; ++e) {
            const float l = logits[(size_t) t * ldl + e];
            p[e] = 1.0f / (1.0f + std::exp(-l));
            const float s = (bias_on_logits ? l : p[e]) + (bias ? bias[e] : 0.0f);
            sel[e] = s == s ? s : -INFINITY;
            ord[e] = e;
        }
        std::partial_sort(ord.begin(), ord.begin() + topk, ord.end(),
                          [&](int a, int b) { return sel[a] > sel[b] || (sel[a] == sel[b] && a < b); });
        float sum = 0.0f;
        for (int k = 0; k < topk; ++k) sum += p[ord[k]];
        sum = std::max(sum, 6.103515625e-5f);
        for (int k = 0; k < topk; ++k) {
            ids[t * topk + k] = ord[k];
            w[t * topk + k] = p[ord[k]] / sum * scale;
        }
    }
}

// ---------------------------------------------------------------- GDP
void nc_gdp_prep_ref(const float* raw, const float* hist, const float* conv_w, const float* alpha, const float* beta_raw,
                     const float* dt_b, const float* ssm_a, float decay_min, int T, nc_gdp_tok* out) {
    std::vector<float> m(kGdpCh);
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < kGdpCh; ++c) {
            float s = 0;
            for (int j = 0; j < kGdpConv; ++j) {
                const int p = t + j;   // position in [hist(3) ; raw(T)]
                const float in = p < 3 ? hist[(size_t) c * 3 + p] : raw[(size_t) (p - 3) * kGdpCh + c];
                s += in * conv_w[(size_t) c * kGdpConv + j];
            }
            m[c] = s * sigmoidf_(s);
        }
        nc_gdp_tok& o = out[t];
        auto l2 = [](const float* a, float* dst, int n) {
            double ss = 0;
            for (int i = 0; i < n; ++i) ss += (double) a[i] * a[i];
            const double inv = 1.0 / std::sqrt(ss + 1e-6);
            for (int i = 0; i < n; ++i) dst[i] = (float) (a[i] * inv);
        };
        for (int h = 0; h < kGdpHeads; ++h) l2(&m[h * kGdpDk], &o.q[h * kGdpDk], kGdpDk);
        for (int u = 0; u < kGdpR; ++u)
            for (int h = 0; h < kGdpHeads; ++h) {
                l2(&m[kGdpQ + (u * kGdpHeads + h) * kGdpDk], &o.k[u][h * kGdpDk], kGdpDk);
                for (int j = 0; j < kGdpDv; ++j)
                    o.v[u][h * kGdpDv + j] = m[kGdpQ + kGdpK + (u * kGdpHeads + h) * kGdpDv + j];
                o.beta[u][h] = sigmoidf_(beta_raw[(size_t) t * kGdpR * kGdpHeads + u * kGdpHeads + h]);
            }
        for (int h = 0; h < kGdpHeads; ++h) {
            float g = softplusf_(alpha[(size_t) t * kGdpHeads + h] + dt_b[h]) * ssm_a[h];
            if (decay_min < 0.0f) g = std::min(0.0f, std::max(decay_min, g));
            o.g[h] = g;
        }
    }
}

void nc_gdp_conv_commit_ref(float* hist, const float* raw, int n) {
    if (n <= 0) return;
    for (int c = 0; c < kGdpCh; ++c) {
        float v[3 + kMaxT];
        for (int p = 0; p < 3; ++p) v[p] = hist[(size_t) c * 3 + p];
        for (int p = 0; p < n; ++p) v[3 + p] = raw[(size_t) p * kGdpCh + c];
        for (int p = 0; p < 3; ++p) hist[(size_t) c * 3 + p] = v[n + p];
    }
}

static void gdp_token(float* S, const nc_gdp_tok& tk, float* o) {
    const float scale = 1.0f / std::sqrt((float) kGdpDk);
    for (int h = 0; h < kGdpHeads; ++h) {
        float* Sh = S + (size_t) h * kGdpDv * kGdpDk;
        const float dec = std::exp(tk.g[h]);
        for (int x = 0; x < kGdpDv * kGdpDk; ++x) Sh[x] *= dec;
        for (int u = 0; u < kGdpR; ++u) {
            const float* k = &tk.k[u][h * kGdpDk];
            for (int j = 0; j < kGdpDv; ++j) {
                float* row = Sh + j * kGdpDk;
                double sk = 0;
                for (int i = 0; i < kGdpDk; ++i) sk += (double) row[i] * k[i];
                const float d = tk.beta[u][h] * (tk.v[u][h * kGdpDv + j] - (float) sk);
                for (int i = 0; i < kGdpDk; ++i) row[i] += k[i] * d;
            }
        }
        if (o)
            for (int j = 0; j < kGdpDv; ++j) {
                const float* row = Sh + j * kGdpDk;
                double s = 0;
                for (int i = 0; i < kGdpDk; ++i) s += (double) row[i] * tk.q[h * kGdpDk + i];
                o[h * kGdpDv + j] = (float) s * scale;
            }
    }
}

void nc_gdp_step_ref(float* S, const nc_gdp_tok* replay, int n_replay, const nc_gdp_tok* toks, int T, int commit_new,
                     float* o) {
    for (int t = 0; t < n_replay; ++t) gdp_token(S, replay[t], nullptr);
    if (T <= 0) return;
    std::vector<float> W(S, S + kGdpStateFloats);
    for (int t = 0; t < T; ++t) gdp_token(W.data(), toks[t], o + (size_t) t * kGdpHeads * kGdpDv);
    if (commit_new) std::memcpy(S, W.data(), sizeof(float) * kGdpStateFloats);
}

void nc_gdp_gate_norm_ref(const float* o, const float* z, const float* norm_w, float eps, int T, float* out) {
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < kGdpHeads; ++h) {
            const size_t b = (size_t) t * kGdpHeads * kGdpDv + h * kGdpDv;
            float y[kGdpDv];
            double ss = 0;
            for (int j = 0; j < kGdpDv; ++j) {
                const float zz = z[b + j];
                y[j] = o[b + j] * (zz * sigmoidf_(zz));
                ss += (double) y[j] * y[j];
            }
            const float inv = (float) (1.0 / std::sqrt(ss / kGdpDv + eps));
            for (int j = 0; j < kGdpDv; ++j) out[b + j] = y[j] * inv * norm_w[h * kGdpDv + j];
        }
}

}  // extern "C"
