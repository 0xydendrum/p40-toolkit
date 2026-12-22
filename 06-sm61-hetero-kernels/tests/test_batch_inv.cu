// tests/test_batch_inv.cu - round 11: BATCH INVARIANCE of the decode / verify kernels. For every
// kernel the per-token result must be bit-identical whether the token is computed alone (T = 1) or at any position of a
// window of T = 2..4 (other tokens of the window random / different routing / different lists).
//  stateless (rows in -> rows out): trunk GEMV (BF16, E4M3 F32 / E8M0 scales, accumulate, sqrelu16, row gather), multi-
//    segment GEMV, GDP headfold (unsplit and split chain), router, head top-1, RMSNorm, LayerNorm, MoE combine + norm,
//    wide-residual update, routed experts (slot mode, items built per window)
//  stateful: GDP (prep / step / conv commit) under speculative schedules with rejections and replay vs token-by-token;
//    DSA layer (append, indexer scores, top-2048 select, sparse MQA; default kernels, round 7, tensor-core sparse) at
//    positions around the dense / sparse boundary and with stale cells of rejected drafts, vs token-by-token
//  informational: MTP dense MQA (draft path only: its chunking follows pos0 + T; greedy outputs never depend on it)
//   test_batch_inv [--dev 0] [--seed 1]
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "../include/nc_kernels.cuh"
#include "nc_test_util.hpp"

using namespace nc;

#define CK(x)                                                                                           \
    do {                                                                                                \
        cudaError_t e_ = (x);                                                                           \
        if (e_ != cudaSuccess) {                                                                        \
            std::printf("CUDA error %s at %s:%d: %s\n", cudaGetErrorString(e_), __FILE__, __LINE__, #x); \
            std::exit(2);                                                                               \
        }                                                                                               \
    } while (0)
static int g_fail = 0;

template <class X>
static X* dalloc(size_t n) {
    X* p;
    CK(cudaMalloc(&p, n * sizeof(X) + 64));
    CK(cudaMemset(p, 0, n * sizeof(X) + 64));
    return p;
}
template <class X>
static void up(X* d, const std::vector<X>& h) { CK(cudaMemcpy(d, h.data(), h.size() * sizeof(X), cudaMemcpyHostToDevice)); }
template <class X>
static std::vector<X> down(const X* d, size_t n) {
    std::vector<X> h(n);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(h.data(), d, n * sizeof(X), cudaMemcpyDeviceToHost));
    return h;
}
static std::vector<float> randv(Rng& g, size_t n, float sc = 1.0f) {
    std::vector<float> v(n);
    for (auto& x : v) x = g.normal() * sc;
    return v;
}
static std::vector<uint16_t> rand_bf16(Rng& g, size_t n) {
    std::vector<uint16_t> h(n);
    for (auto& v : h) v = (uint16_t) (0x3c00 + (g.u32() & 0x3ff)) ^ (uint16_t) ((g.u32() & 1) << 15);
    return h;
}

// Stateless harness: N token rows of input (in_row floats each, plus optional per-token extra inputs handled by the
// closure), run(first, T) computes rows first .. first + T - 1 into the output buffer at rows 0 .. T - 1; out_row floats
// per token. Reference: each token alone. Checks every T in 1..4 and every start.
static void stateless(const char* name, int N, size_t out_row, const std::function<void(int first, int T)>& run,
                      const std::function<std::vector<float>(int T)>& read) {
    std::vector<std::vector<float>> ref(N);
    for (int i = 0; i < N; ++i) {
        run(i, 1);
        ref[i] = read(1);
    }
    int bad = 0, cmp = 0;
    for (int T = 2; T <= 4; ++T)
        for (int s = 0; s + T <= N; ++s) {
            run(s, T);
            const auto o = read(T);
            for (int t = 0; t < T; ++t, ++cmp)
                if (std::memcmp(o.data() + t * out_row, ref[s + t].data(), out_row * 4)) {
                    if (++bad <= 2) std::printf("    %s: token %d differs at T=%d position %d\n", name, s + t, T, t);
                }
        }
    std::printf("%-44s %s (%d window positions vs alone)\n", name, bad ? "NOT INVARIANT" : "invariant", cmp);
    g_fail += bad != 0;
}

int main(int argc, char** argv) {
    int dev = 0, seed = 1;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--dev") && i + 1 < argc) dev = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--seed") && i + 1 < argc) seed = std::atoi(argv[++i]);
    }
    CK(cudaSetDevice(dev));
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, dev));
    std::printf("device %d: %s (sm_%d%d) - batch invariance, T = 1..4\n", dev, prop.name, prop.major, prop.minor);
    Rng g(seed);
    const int N = 7;   // tokens of the stateless tests

    // ---------------------------------------------------------------- trunk GEMV
    {
        const int K = 3072, rows = 1000, K8 = 4096;
        auto hw = rand_bf16(g, (size_t) rows * K);
        uint16_t* W = dalloc<uint16_t>(hw.size());
        up(W, hw);
        std::vector<uint8_t> hq((size_t) rows * K8), he((size_t) rows * K8 / 32);
        for (auto& v : hq) v = (uint8_t) (g.u32() % 0x7e) | (uint8_t) ((g.u32() & 1) << 7);   // no E4M3 NaN codes
        for (auto& v : he) v = (uint8_t) (115 + g.u32() % 8);
        std::vector<float> hs((size_t) rows * K8 / 32);
        for (auto& v : hs) v = 0.01f + 0.01f * g.uniform();
        uint8_t* Q = dalloc<uint8_t>(hq.size());
        uint8_t* E8 = dalloc<uint8_t>(he.size());
        float* SC = dalloc<float>(hs.size());
        up(Q, hq);
        up(E8, he);
        up(SC, hs);
        float* x = dalloc<float>((size_t) N * K8);
        up(x, randv(g, (size_t) N * K8, 0.5f));
        float* y = dalloc<float>((size_t) 4 * rows);
        const auto y0 = randv(g, (size_t) N * rows);   // accumulate base per token
        float* y0d = dalloc<float>(y0.size());
        up(y0d, y0);
        std::vector<int32_t> hidx(rows);
        for (auto& v : hidx) v = (int32_t) (g.u32() % rows);
        int32_t* idx = dalloc<int32_t>(rows);
        up(idx, hidx);
        auto rd = [&](int T) { return down(y, (size_t) T * rows); };
        for (int fmt = 0; fmt < 3; ++fmt)
            for (int flags : {0, (int) NC_GEMV_ACCUMULATE, (int) NC_GEMV_SQRELU16, -1}) {
                const int Kf = fmt == NC_W_BF16 ? K : K8;
                const void* w = fmt == NC_W_BF16 ? (const void*) W : (const void*) Q;
                const void* sc = fmt == NC_W_E4M3_F32 ? (const void*) SC : fmt == NC_W_E4M3_E8 ? (const void*) E8 : nullptr;
                const bool gather = flags < 0;
                const int fl = gather ? 0 : flags;
                std::string name = std::string("gemv ") + (fmt == 0 ? "bf16" : fmt == 1 ? "e4m3/f32" : "e4m3/e8m0") +
                                   (fl & NC_GEMV_ACCUMULATE ? " +accumulate" : fl & NC_GEMV_SQRELU16 ? " +sqrelu16" : gather ? " +row gather" : "");
                stateless(name.c_str(), N, rows,
                          [&](int s, int T) {
                              if (fl & NC_GEMV_ACCUMULATE) CK(cudaMemcpy(y, y0d + (size_t) s * rows, (size_t) T * rows * 4, cudaMemcpyDeviceToDevice));
                              CK(nc_gemv_ex(fmt, w, sc, Kf, rows, Kf, gather ? idx : nullptr, x + (size_t) s * Kf, Kf, T, y, rows, fl, 0));
                          },
                          rd);
            }
        // multi-segment (the GDP projection launch shape): two segments
        float* y2 = dalloc<float>((size_t) 4 * rows);
        stateless("gemv_multi bf16 (2 segments)", N, 2 * 300,
                  [&](int s, int T) {
                      nc_gemv_seg sg[2] = {{W, nullptr, (size_t) K, 300, y, 600, 0}, {W + (size_t) 500 * K, nullptr, (size_t) K, 300, y + 300, 600, 0}};
                      CK(nc_gemv_multi(NC_W_BF16, sg, 2, K, x + (size_t) s * K, K, T, 0));
                  },
                  [&](int T) { return down(y, (size_t) T * 600); });
        (void) y2;
        // headfold: unsplit, and the split chain [0, 9) -> y_in -> [9, 24)
        const int fr = 3072;
        auto hwo = rand_bf16(g, (size_t) fr * 1536);
        uint16_t* WO = dalloc<uint16_t>(hwo.size());
        up(WO, hwo);
        float* o = dalloc<float>((size_t) N * 1536);
        up(o, randv(g, (size_t) N * 1536));
        float* yf = dalloc<float>((size_t) 4 * fr);
        float* part = dalloc<float>((size_t) 4 * fr);
        stateless("gdp headfold (24 heads)", N, fr,
                  [&](int s, int T) { CK(nc_gemv_headfold_bf16(WO, 1536, fr, 24, o + (size_t) s * 1536, 1536, T, nullptr, fr, yf, fr, 0)); },
                  [&](int T) { return down(yf, (size_t) T * fr); });
        stateless("gdp headfold split 9 | 15 (P40 | lead chain)", N, fr,
                  [&](int s, int T) {
                      CK(nc_gemv_headfold_bf16(WO, 1536, fr, 9, o + (size_t) s * 1536, 1536, T, nullptr, fr, part, fr, 0));
                      CK(nc_gemv_headfold_bf16(WO + 9 * 64, 1536, fr, 15, o + (size_t) s * 1536 + 9 * 64, 1536, T, part, fr, yf, fr, 0));
                  },
                  [&](int T) { return down(yf, (size_t) T * fr); });
    }
    // ---------------------------------------------------------------- router, head top-1, norms, combine, wide residual
    {
        const int ne = 512, V = 131072, D = 3072;
        float* lg = dalloc<float>((size_t) N * ne);
        up(lg, randv(g, (size_t) N * ne, 2.0f));
        float* bias = dalloc<float>(ne);
        up(bias, randv(g, ne, 0.05f));
        int32_t* ids = dalloc<int32_t>(4 * 10);
        float* w = dalloc<float>(4 * 10);
        stateless("router (sigmoid + bias, top-10)", N, 20,
                  [&](int s, int T) { CK(nc_router_gpu(lg + (size_t) s * ne, ne, bias, ne, T, 10, 3.16f, 0, ids, w, 0)); },
                  [&](int T) {
                      const auto a = down(ids, (size_t) T * 10);
                      const auto b = down(w, (size_t) T * 10);
                      std::vector<float> r((size_t) T * 20);
                      for (int t = 0; t < T; ++t)
                          for (int k = 0; k < 10; ++k) {
                              std::memcpy(&r[t * 20 + k], &a[t * 10 + k], 4);
                              r[t * 20 + 10 + k] = b[t * 10 + k];
                          }
                      return r;
                  });
        float* hl = dalloc<float>((size_t) N * V);
        up(hl, randv(g, (size_t) N * V, 3.0f));
        void* tsc = dalloc<char>(nc_topk_scratch_bytes(V, 4, 1));
        float* tv = dalloc<float>(4);
        int32_t* ti = dalloc<int32_t>(4);
        stateless("head shard top-1 (131072 rows)", N, 2,
                  [&](int s, int T) { CK(nc_topk_rows(hl + (size_t) s * V, V, V, T, 1, 1000, tsc, tv, ti, 0)); },
                  [&](int T) {
                      const auto a = down(tv, T);
                      const auto b = down(ti, T);
                      std::vector<float> r(2 * T);
                      for (int t = 0; t < T; ++t) {
                          r[2 * t] = a[t];
                          std::memcpy(&r[2 * t + 1], &b[t], 4);
                      }
                      return r;
                  });
        float* x = dalloc<float>((size_t) N * D);
        up(x, randv(g, (size_t) N * D));
        float* gw = dalloc<float>(D);
        up(gw, randv(g, D));
        float* gb = dalloc<float>(D);
        up(gb, randv(g, D));
        float* out = dalloc<float>((size_t) 4 * D);
        auto rd = [&](int T) { return down(out, (size_t) T * D); };
        stateless("rmsnorm 3072", N, D, [&](int s, int T) { CK(nc_rmsnorm_gpu(x + (size_t) s * D, gw, 1e-5f, T, D, out, 0)); }, rd);
        stateless("layernorm 3072 (indexer q)", N, D,
                  [&](int s, int T) { CK(nc_layernorm_gpu(x + (size_t) s * D, gw, gb, 1e-6f, T, D, out, 0)); }, rd);
        // MoE combine + norm: 3 lanes, every (t, k) covered by exactly one lane
        float* Y[3];
        uint8_t* C[3];
        std::vector<std::vector<uint8_t>> hc(3, std::vector<uint8_t>((size_t) N * 10, 0));
        for (int t = 0; t < N; ++t)
            for (int k = 0; k < 10; ++k) hc[g.u32() % 3][t * 10 + k] = 1;
        for (int l = 0; l < 3; ++l) {
            Y[l] = dalloc<float>((size_t) N * 10 * kLatent);
            up(Y[l], randv(g, (size_t) N * 10 * kLatent));
            C[l] = dalloc<uint8_t>((size_t) N * 10);
            up(C[l], hc[l]);
        }
        float* rw = dalloc<float>((size_t) N * 10);
        up(rw, randv(g, (size_t) N * 10, 0.3f));
        float* nw = dalloc<float>(kLatent);
        up(nw, randv(g, kLatent));
        int* err = dalloc<int>(1);
        stateless("moe combine + norm (3 lanes)", N, kLatent,
                  [&](int s, int T) {
                      nc_moe_lanes L{};
                      for (int l = 0; l < 3; ++l) {
                          L.y[l] = Y[l] + (size_t) s * 10 * kLatent;
                          L.cov[l] = C[l] + (size_t) s * 10;
                      }
                      L.n = 3;
                      CK(nc_moe_combine_norm_gpu(L, rw + (size_t) s * 10, nw, 1e-5f, T, out, nullptr, err, 0));
                  },
                  [&](int T) { return down(out, (size_t) T * kLatent); });
        // wide residual: R [T][3][3072], one write + one read
        float* R0 = dalloc<float>((size_t) N * 3 * D);
        up(R0, randv(g, (size_t) N * 3 * D));
        float* R = dalloc<float>((size_t) 4 * 3 * D);
        float* yy = dalloc<float>((size_t) N * D);
        up(yy, randv(g, (size_t) N * D));
        float* ro = dalloc<float>((size_t) 4 * D);
        stateless("wide residual update (write + read)", N, 4 * D,
                  [&](int s, int T) {
                      CK(cudaMemcpy(R, R0 + (size_t) s * 3 * D, (size_t) T * 3 * D * 4, cudaMemcpyDeviceToDevice));
                      nc_hc_write wr{{0.9f, 0.8f, 0.7f}, {0.3f, 0.2f, 0.1f}, yy + (size_t) s * D};
                      nc_hc_read rd1{{0.5f, 0.3f, 0.2f}, gw, ro};
                      CK(nc_hc_update_gpu(R, T, &wr, 1, &rd1, 1e-5f, 0));
                  },
                  [&](int T) {
                      const auto a = down(R, (size_t) T * 3 * D);
                      const auto b = down(ro, (size_t) T * D);
                      std::vector<float> r((size_t) T * 4 * D);
                      for (int t = 0; t < T; ++t) {
                          std::memcpy(&r[(size_t) t * 4 * D], &a[(size_t) t * 3 * D], (size_t) 3 * D * 4);
                          std::memcpy(&r[(size_t) t * 4 * D + 3 * D], &b[(size_t) t * D], (size_t) D * 4);
                      }
                      return r;
                  });
    }
    // ---------------------------------------------------------------- routed experts, slot mode (items per window)
    {
        const int ne = 16;
        uint8_t* pool = dalloc<uint8_t>((size_t) ne * kExpertBytes);
        {
            std::vector<uint8_t> e(kExpertBytes), sp(kExpertBytes);
            for (int i = 0; i < ne; ++i) {
                fill_mx_expert(g, e.data());
                nc_mx_repack_expert(e.data(), e.data() + kW1Bytes, sp.data());
                CK(cudaMemcpy(pool + (size_t) i * kExpertBytes, sp.data(), kExpertBytes, cudaMemcpyHostToDevice));
            }
        }
        std::vector<const uint8_t*> tab(64, nullptr);
        for (int e = 0; e < 64; ++e) tab[e] = e % 4 == 3 ? nullptr : pool + (size_t) (e % ne) * kExpertBytes;   // some elsewhere
        const uint8_t** dtab = dalloc<const uint8_t*>(64);
        up(dtab, tab);
        std::vector<int32_t> hid((size_t) N * 10);
        for (int t = 0; t < N; ++t) {   // 10 distinct experts per token out of 24 ids: windows share some
            int used = 0;
            while (used < 10) {
                const int e = (int) (g.u32() % 24);
                bool dup = false;
                for (int k = 0; k < used; ++k) dup |= hid[t * 10 + k] == e;
                if (!dup) hid[t * 10 + used++] = e;
            }
        }
        int32_t* ids = dalloc<int32_t>(hid.size());
        up(ids, hid);
        float* w = dalloc<float>(hid.size());
        up(w, randv(g, hid.size(), 0.3f));
        float* lat = dalloc<float>((size_t) N * kLatent);
        up(lat, randv(g, (size_t) N * kLatent));
        nc_gpu_mx_item* items = dalloc<nc_gpu_mx_item>(40);
        int* nit = dalloc<int>(1);
        float* Ys = dalloc<float>((size_t) 4 * 10 * kLatent);
        uint8_t* cov = dalloc<uint8_t>(64);
        void* scr = dalloc<char>(nc_mx_gpu_scratch_bytes(40));
        stateless("routed experts MXFP4, slot mode", N, 10 * kLatent,
                  [&](int s, int T) {
                      CK(cudaMemset(Ys, 0, (size_t) 4 * 10 * kLatent * 4));
                      CK(cudaMemset(cov, 0, 64));
                      CK(nc_mx_build_items(ids + s * 10, w + s * 10, T, 10, dtab, items, nit, 0));
                      CK(nc_mx_experts_gpu_slots(items, T * 10, nit, T, lat + (size_t) s * kLatent, Ys, cov, scr, -1, 0));
                  },
                  [&](int T) { return down(Ys, (size_t) T * 10 * kLatent); });
    }
    // ---------------------------------------------------------------- GDP under speculative schedules
    {
        const int L = 24;   // tokens
        const auto hraw = randv(g, (size_t) L * kGdpCh, 0.5f), halpha = randv(g, (size_t) L * 24), hbeta = randv(g, (size_t) L * 72),
                   hz = randv(g, (size_t) L * 1536), hconv = randv(g, (size_t) kGdpCh * 4, 0.5f), hdtb = randv(g, 24, 0.1f),
                   hnw = randv(g, 1536);
        std::vector<float> hssma(24);
        for (auto& v : hssma) v = -0.5f - g.uniform();
        float *raw = dalloc<float>(hraw.size()), *alpha = dalloc<float>(halpha.size()), *beta = dalloc<float>(hbeta.size()),
              *z = dalloc<float>(hz.size()), *conv = dalloc<float>(hconv.size()), *dtb = dalloc<float>(24), *ssma = dalloc<float>(24),
              *nw = dalloc<float>(1536), *hist = dalloc<float>((size_t) kGdpCh * 3), *S = dalloc<float>(kGdpStateFloats),
              *out = dalloc<float>((size_t) L * 1536);
        up(raw, hraw); up(alpha, halpha); up(beta, hbeta); up(z, hz); up(conv, hconv); up(dtb, hdtb); up(ssma, hssma); up(nw, hnw);
        nc_gdp_tok* cur = dalloc<nc_gdp_tok>(4);
        nc_gdp_tok* rep = dalloc<nc_gdp_tok>(4);
        const auto hist0 = randv(g, (size_t) kGdpCh * 3, 0.5f), S0 = randv(g, kGdpStateFloats, 0.05f);
        auto reset = [&] {
            up(hist, hist0);
            up(S, S0);
            CK(cudaMemset(out, 0, (size_t) L * 1536 * 4));
        };
        // the engine's window (gpu_gdp_window): commit the replayed raw rows to the conv history, prep, step with replay
        // of the accepted tokens' prepared inputs and the new ones (no commit), outputs for every window token
        auto run_sched = [&](const std::vector<std::pair<int, int>>& sched, bool split) {   // (T, accepted)
            reset();
            int p = 0, n_rep = 0, rep_from = 0;
            for (auto [T, acc] : sched) {
                if (p >= L) break;
                T = std::min(T, L - p);
                acc = std::min(acc, T);
                if (n_rep) CK(nc_gdp_conv_commit(hist, raw + (size_t) rep_from * kGdpCh, n_rep, 0));
                CK(nc_gdp_prep(raw + (size_t) p * kGdpCh, hist, conv, alpha + p * 24, beta + p * 72, dtb, ssma, 0.0f, T, cur, 0));
                if (split) {
                    static float* oraw = dalloc<float>((size_t) 4 * 1536);
                    CK(nc_gdp_step_split(S, rep, n_rep, cur, T, 0, z + (size_t) p * 1536, nw, 1e-5f, oraw, out + (size_t) p * 1536, 0));
                } else {
                    CK(nc_gdp_step(S, rep, n_rep, cur, T, 0, z + (size_t) p * 1536, nw, 1e-5f, nullptr, out + (size_t) p * 1536, 0));
                }
                // accepted tokens (>= 1: the window's first input is always committed) are replayed next window
                CK(cudaMemcpy(rep, cur, sizeof(nc_gdp_tok) * acc, cudaMemcpyDeviceToDevice));
                n_rep = acc;
                rep_from = p;
                p += acc;
            }
            return down(out, (size_t) L * 1536);
        };
        std::vector<std::pair<int, int>> one(L, {1, 1});
        const auto ref = run_sched(one, false);
        Rng sg(77);
        int bad = 0, cmp = 0;
        for (int trial = 0; trial < 12; ++trial) {
            std::vector<std::pair<int, int>> sc;
            for (int i = 0; i < 40; ++i) {
                const int T = 1 + (int) (sg.u32() % 4);
                sc.push_back({T, 1 + (int) (sg.u32() % T)});
            }
            const auto o = run_sched(sc, trial & 1);
            // every token position some window computed: the LAST window that covered it computed it with the true prefix
            for (int t = 0; t < L; ++t, ++cmp)
                if (std::memcmp(o.data() + (size_t) t * 1536, ref.data() + (size_t) t * 1536, 1536 * 4)) {
                    if (++bad <= 2) std::printf("    gdp: trial %d token %d differs from token-by-token\n", trial, t);
                }
        }
        std::printf("%-44s %s (%d tokens, 12 schedules, step + split step)\n", "GDP layer: speculative windows + replay",
                    bad ? "NOT INVARIANT" : "invariant", cmp);
        g_fail += bad != 0;
    }
    // ---------------------------------------------------------------- DSA layer
    {
        const int cap = 4096, P0 = 2040, L = 24, K = 2048;   // positions 2040 .. 2063: across the dense / sparse edge
        nc_dsa_cache c{dalloc<uint16_t>((size_t) cap * kIdxDim), dalloc<uint16_t>((size_t) cap * 256), dalloc<uint16_t>((size_t) cap * 256), 0, cap};
        const auto hik = randv(g, (size_t) cap * kIdxDim), hk = randv(g, (size_t) cap * 256, 0.5f), hv = randv(g, (size_t) cap * 256),
                   hq = randv(g, (size_t) cap * 16 * 256, 0.3f), hiq = randv(g, (size_t) cap * 4 * kIdxDim, 0.3f), hiw = randv(g, (size_t) cap * 4);
        float *ik = dalloc<float>(hik.size()), *k = dalloc<float>(hk.size()), *v = dalloc<float>(hv.size()), *q = dalloc<float>(hq.size()),
              *iq = dalloc<float>(hiq.size()), *iw = dalloc<float>(hiw.size()), *knw = dalloc<float>(kIdxDim), *knb = dalloc<float>(kIdxDim);
        up(ik, hik); up(k, hk); up(v, hv); up(q, hq); up(iq, hiq); up(iw, hiw);
        up(knw, randv(g, kIdxDim)); up(knb, randv(g, kIdxDim, 0.1f));
        float* scores = dalloc<float>((size_t) 4 * cap);
        int32_t* sel = dalloc<int32_t>((size_t) 4 * K);
        int32_t* nsel = dalloc<int32_t>(4);
        float* out = dalloc<float>((size_t) L * 16 * 256);
        void* scr = dalloc<char>(nc_dsa_attn_scratch_bytes(K, 4));
        // history up to P0 once (appended in windows of 4, as decode would)
        for (int p = 0; p < P0; p += 4) {
            const int T = std::min(4, P0 - p);
            CK(nc_dsa_append_gpu(c, p, T, ik + (size_t) p * kIdxDim, knw, knb, 1e-6f, k + (size_t) p * 256, v + (size_t) p * 256, 0));
        }
        // stale garbage beyond: rejected drafts leave cells written ahead of the accepted position
        auto stale = [&] {
            const auto junk = randv(g, (size_t) 8 * 256, 9.0f);
            float* j = dalloc<float>(junk.size());
            up(j, junk);
            for (int o = 0; o < 8; o += 4)   // appends take at most kMaxT tokens
                CK(nc_dsa_append_gpu(c, P0 + o, 4, j + o * 256, knw, knb, 1e-6f, j + o * 256, j + o * 256, 0));
            CK(cudaFree(j));
        };
        auto run_sched = [&](const std::vector<std::pair<int, int>>& sched) {
            stale();
            CK(cudaMemset(out, 0, (size_t) L * 16 * 256 * 4));
            int p = 0;
            for (auto [T, acc] : sched) {
                if (p >= L) break;
                T = std::min(T, L - p);
                acc = std::min(acc, T);
                const int pos = P0 + p;
                CK(nc_dsa_append_gpu(c, pos, T, ik + (size_t) pos * kIdxDim, knw, knb, 1e-6f, k + (size_t) pos * 256, v + (size_t) pos * 256, 0));
                CK(nc_dsa_scores_gpu(c, pos, T, iq + (size_t) pos * 4 * kIdxDim, iw + (size_t) pos * 4, 0.0441941738f, scores, cap, 0));
                CK(nc_dsa_select_gpu(scores, cap, pos, T, K, sel, nsel, 0));
                CK(nc_dsa_attn_gpu(c, q + (size_t) pos * 16 * 256, sel, nsel, K, T, out + (size_t) p * 16 * 256, scr, 0));
                // a rejected tail: overwrite the cells after the accepted tokens with junk (the next window re-appends)
                if (acc < T) {
                    const auto junk = randv(g, (size_t) (T - acc) * 256, 9.0f);
                    float* j = dalloc<float>(junk.size());
                    up(j, junk);
                    CK(nc_dsa_append_gpu(c, pos + acc, T - acc, j, knw, knb, 1e-6f, j, j, 0));
                    CK(cudaFree(j));
                }
                p += acc;
            }
            return down(out, (size_t) L * 16 * 256);
        };
        const char* names[] = {"DSA layer (default kernels)", "DSA layer (round-7 kernels)", "DSA layer (tensor-core sparse MQA)"};
        const int impls[] = {0, NC_ATTN_R7_ALL, NC_ATTN_TC_SPARSE};
        for (int m = 0; m < 3; ++m) {
            if (m == 2 && prop.major < 8) continue;
            nc_attn_set_impl(impls[m]);
            std::vector<std::pair<int, int>> one(L, {1, 1});
            const auto ref = run_sched(one);
            Rng sg(99 + m);
            int bad = 0, cmp = 0;
            for (int trial = 0; trial < 10; ++trial) {
                std::vector<std::pair<int, int>> sc;
                for (int i = 0; i < 40; ++i) {
                    const int T = 1 + (int) (sg.u32() % 4);
                    sc.push_back({T, 1 + (int) (sg.u32() % T)});
                }
                const auto o = run_sched(sc);
                for (int t = 0; t < L; ++t, ++cmp)
                    if (std::memcmp(o.data() + (size_t) t * 4096, ref.data() + (size_t) t * 4096, 4096 * 4)) {
                        if (++bad <= 2) std::printf("    %s: trial %d position %d differs\n", names[m], trial, P0 + t);
                    }
            }
            std::printf("%-44s %s (%d tokens at positions %d..%d, 10 schedules)\n", names[m], bad ? "NOT INVARIANT" : "invariant",
                        cmp, P0, P0 + L - 1);
            g_fail += bad != 0;
        }
        nc_attn_set_impl(0);
        // informational: MTP dense MQA (drafts only)
        {
            float* od = dalloc<float>((size_t) 4 * 16 * 256);
            void* sd = dalloc<char>((size_t) 4 * 512 * 16 * (256 + 2) * 4);
            const int pos = P0 + 4;
            CK(nc_mqa_dense_gpu(c, pos, 1, q + (size_t) pos * 4096, od, sd, 0));
            const auto a = down(od, 4096);
            CK(nc_mqa_dense_gpu(c, pos, 4, q + (size_t) pos * 4096, od, sd, 0));
            const auto b = down(od, 4096);
            std::printf("%-44s %s (draft path only; not on the verify path)\n", "MTP dense MQA (informational)",
                        std::memcmp(a.data(), b.data(), 4096 * 4) ? "varies with T" : "same bits at T=1 / 4");
        }
    }
    std::printf(g_fail ? "BATCH INVARIANCE: %d KERNELS NOT INVARIANT\n" : "BATCH INVARIANCE: ALL INVARIANT\n", g_fail);
    return g_fail != 0;
}
