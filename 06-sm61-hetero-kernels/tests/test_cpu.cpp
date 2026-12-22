// tests/test_cpu.cpp - CPU tests (no GPU, < 200 MB RAM).
#include "../include/nc_cpu_kernels.hpp"
#include "nc_test_util.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace nc;

static int g_fail = 0;
#define CHECK(c, ...)                                   \
    do {                                                \
        if (!(c)) {                                     \
            std::printf("FAIL %s:%d ", __FILE__, __LINE__); \
            std::printf(__VA_ARGS__);                   \
            std::printf("\n");                          \
            ++g_fail;                                   \
        }                                               \
    } while (0)

static void test_act() {
    double maxe = 0, maxrel = 0;
    for (int i = -2000; i <= 20000; ++i) {
        const float h = i * 0.01f;
        const float a = sqrelu_clamp16(h);
        const double c = h > 0 ? 16.0 * std::tanh(h / 16.0) : 0.0, ref = c * c;
        maxe = std::max(maxe, std::fabs(a - ref));
        if (ref > 1e-6) maxrel = std::max(maxrel, std::fabs(a - ref) / ref);
    }
    std::printf("act: max abs err %.3g, max rel err %.3g\n", maxe, maxrel);
    CHECK(maxrel < 2e-6, "activation rel err %g", maxrel);
}


// host emulation of nc_mx.cu mx_lut (CUDA __byte_perm: result byte n = byte (s >> 4n) & 7 of {y, x}) over all words
static uint32_t byte_perm(uint32_t x, uint32_t y, uint32_t s) {
    const uint64_t v = ((uint64_t) y << 32) | x;
    uint32_t r = 0;
    for (int n = 0; n < 4; ++n) r |= (uint32_t) ((v >> (8 * ((s >> (4 * n)) & 7))) & 0xff) << (8 * n);
    return r;
}
static void test_lut() {
    const uint32_t t0 = 0x03020100u, t1 = 0x0C080604u, t2 = 0xFDFEFF00u, t3 = 0xF4F8FAFCu;
    int bad = 0;
    for (uint64_t q4 = 0; q4 < (1ull << 32); q4 += 0x10001ull * 7 + 1) {   // a sweep plus the edge words below
        for (uint32_t qq : {(uint32_t) q4, 0xffffffffu, 0x88888888u, 0x77777777u, 0x0u, 0xf0f0f0f0u}) {
            const uint32_t sel = 0x32103210u | ((qq & 0x88888888u) >> 1);
            uint32_t tmp[2];
            for (int i = 0; i < 2; ++i) {
                const uint32_t sh = 16 * i, idx = (qq >> sh) & 0x7777u;
                tmp[i] = byte_perm(byte_perm(t0, t1, idx), byte_perm(t2, t3, idx), (sel >> sh) & 0xffffu);
            }
            const uint32_t lo = byte_perm(tmp[0], tmp[1], 0x6420), hi = byte_perm(tmp[0], tmp[1], 0x7531);
            for (int b = 0; b < 4; ++b) {
                const uint8_t byte = (uint8_t) (qq >> (8 * b));
                bad += (int8_t) (lo >> (8 * b)) != kMxValues[byte & 15];
                bad += (int8_t) (hi >> (8 * b)) != kMxValues[byte >> 4];
            }
        }
    }
    std::printf("mx device nibble LUT (byte_perm emulation): %s\n", bad ? "MISMATCH" : "OK");
    CHECK(bad == 0, "lut");
}

static void test_mx() {
    const int NE = 5, T = 4;
    std::vector<uint8_t> w(NE * kExpertBytes);
    Rng rng(42);
    for (int e = 0; e < NE; ++e) fill_mx_expert(rng, w.data() + e * kExpertBytes);
    // two layers: A (T tokens) and B
    std::vector<float> xA(T * kLatent), xB(T * kLatent);
    for (auto& v : xA) v = rng.normal();
    for (auto& v : xB) v = 2.0f * rng.normal();
    std::vector<float> outA(T * kLatent, 0.25f), outB(T * kLatent, 0.0f);
    std::vector<float> rA = outA, rB = outB;
    auto W1 = [&](int e) { return w.data() + e * kExpertBytes; };
    auto W2 = [&](int e) { return w.data() + e * kExpertBytes + kW1Bytes; };
    std::vector<nc_mx_item> items = {
        {W1(0), W2(0), xA.data(), outA.data(), 0xF, {0.3f, 0.5f, 0.7f, 0.9f}},
        {W1(1), W2(1), xA.data(), outA.data(), 0x5, {1.1f, 0, 0.2f, 0}},
        {W1(2), W2(2), xA.data(), outA.data(), 0x2, {0, 0.4f, 0, 0}},
        {W1(3), W2(3), xB.data(), outB.data(), 0x8, {0, 0, 0, 3.16f}},
        {W1(4), W2(4), xB.data(), outB.data(), 0x7, {0.1f, 0.2f, 0.3f, 0}},
        {W1(0), W2(0), xB.data(), outB.data(), 0x1, {0.6f, 0, 0, 0}},
    };
    std::vector<nc_mx_item> ritems = items;
    for (auto& it : ritems) it.out = it.out == outA.data() ? rA.data() : rB.data();
    nc_mx_ref_items(ritems.data(), (int) ritems.size(), T);

    for (int nth : {1, 3, 8}) {
        std::fill(outA.begin(), outA.end(), 0.25f);
        std::fill(outB.begin(), outB.end(), 0.0f);
        std::vector<uint8_t> scratch(nc_cpu_mx_scratch_bytes((int) items.size()) + 64);
        void* sp = (void*) (((uintptr_t) scratch.data() + 63) & ~(uintptr_t) 63);
        nc_cpu_mx_ctx c;
        nc_cpu_mx_begin(&c, items.data(), (int) items.size(), T, sp);
        c.prefetch = nth == 3 ? 512 : 0;
        nc_cpu_mx_run(&c, nth);
        const bool ea = std::memcmp(outA.data(), rA.data(), outA.size() * 4) == 0;
        const bool eb = std::memcmp(outB.data(), rB.data(), outB.size() * 4) == 0;
        int bad = 0;
        for (size_t i = 0; i < outA.size(); ++i) bad += outA[i] != rA[i];
        std::printf("mx avx2 (%d threads) vs canonical ref: %s (A %d mismatches)\n", nth, ea && eb ? "BIT-EXACT" : "MISMATCH",
                    bad);
        CHECK(ea && eb, "avx2 != canonical");
    }
    // canonical vs float64 (the quantization error of the int8 / uint8 activations)
    std::vector<float> y(kLatent);
    std::vector<double> yd(kLatent);
    double num = 0, den = 0, maxrel_row = 0;
    for (int e = 0; e < NE; ++e)
        for (int t = 0; t < T; ++t) {
            nc_mx_ref_expert(W1(e), W2(e), xA.data() + t * kLatent, y.data());
            nc_mx_ref_expert_f64(W1(e), W2(e), xA.data() + t * kLatent, yd.data());
            for (int r = 0; r < kLatent; ++r) {
                num += (y[r] - yd[r]) * (y[r] - yd[r]);
                den += yd[r] * yd[r];
            }
        }
    const double rel = std::sqrt(num / den);
    (void) maxrel_row;
    std::printf("mx canonical vs f64: rel L2 err %.3e\n", rel);
    CHECK(rel < 2e-2, "quantized expert too far from f64: %g", rel);

    // split repack round trip
    std::vector<uint8_t> split(kExpertBytes), back(kExpertBytes);
    nc_mx_repack_expert(W1(1), W2(1), split.data());
    nc_mx_unpack_expert(split.data(), back.data(), back.data() + kW1Bytes);
    const bool rt = std::memcmp(back.data(), W1(1), kExpertBytes) == 0;
    std::printf("mx split repack round trip: %s\n", rt ? "OK" : "FAIL");
    CHECK(rt, "repack round trip");
}

// the converter's formula literally (conversion/nemochonk.py _fp8_round, float32 torch ops), BF16 out
static uint16_t ref_fp8_round_bf16(uint16_t wb, float s) {
    float x = as_float((uint32_t) wb << 16) / s;
    x = std::min(448.0f, std::max(-448.0f, x));
    float lg = std::floor(std::log2(std::fabs(x)));
    if (!(lg >= -6.0f)) lg = -6.0f;   // clamp(min=-6), -inf -> -6
    const float step = std::exp2(lg - 3.0f);
    const float W = std::nearbyint(x / step) * step * s;
    uint32_t u = as_u32(W);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

static void test_fp8() {
    Rng rng(7);
    const int rows = 128, K = 512, nb = K / 32;
    std::vector<uint8_t> q(rows * K), e8(rows * nb);
    std::vector<float> s(rows * nb);
    std::vector<uint16_t> w(rows * K), deq(rows * K);
    for (int pass = 0; pass < 3; ++pass) {   // 0: raw bf16 (off grid), 1: values on the grid, 2: saturation
        for (int i = 0; i < rows * nb; ++i) s[i] = std::ldexp(1.0f, -14 + (int) (rng.u32() % 10));
        for (int i = 0; i < rows * K; ++i) {
            float v;
            if (pass == 1) {
                uint8_t c = (uint8_t) rng.u32();
                if ((c & 0x7f) == 0x7f) c ^= 1;
                v = e4m3_to_float(c) * s[i / 32];
            } else {
                v = rng.normal() * s[i / 32] * (pass == 2 ? 400.0f : 60.0f) * (i % 97 == 0 ? 1e-3f : 1.0f);
            }
            uint32_t u = as_u32(v);
            u += 0x7fffu + ((u >> 16) & 1u);
            w[i] = (uint16_t) (u >> 16);
        }
        const nc_fp8_report r = nc_fp8_repack(w.data(), s.data(), rows, K, q.data(), e8.data());
        nc_fp8_dequant_bf16(q.data(), e8.data(), rows, K, deq.data());
        int mis = 0;
        for (int i = 0; i < rows * K; ++i) mis += deq[i] != ref_fp8_round_bf16(w[i], s[i / 32]);
        std::printf("fp8 repack pass %d: n %llu changed %llu not_bf16 %llu clamped %llu nonpow2 %llu/%llu; "
                    "dequant(repack) vs converter formula: %d mismatches\n",
                    pass, (unsigned long long) r.n, (unsigned long long) r.changed, (unsigned long long) r.not_bf16,
                    (unsigned long long) r.clamped, (unsigned long long) r.nonpow2_scales,
                    (unsigned long long) r.n_scales, mis);
        CHECK(mis == 0 && r.not_bf16 == 0 && r.nonpow2_scales == 0, "repack must reproduce the converter bit for bit");
        if (pass == 0) CHECK(r.changed > r.n / 2, "raw bf16 should mostly change");
        if (pass == 1) CHECK(r.changed == 0, "on-grid values must not change");
        if (pass == 2) CHECK(r.clamped > 0, "saturation expected");
    }
    uint8_t e;
    CHECK(nc_fp8_scale_e8m0(0.125f, &e) && e == 124, "e8m0 of 0.125");
    CHECK(!nc_fp8_scale_e8m0(0.3f, &e), "0.3 is not pow2");
}

// ggml's formulation (llama.cpp build_gdp + ggml_compute_forward_gated_delta_net): square 128 x 128 transposed state,
// value padded to 128, q zero before the last update, g only on the first, scale 1/sqrt(128); 3 T steps
static void gdp_ggml_style(std::vector<float>& S128 /* [24][128][128] */, const nc_gdp_tok* toks, int T, float* o) {
    const int D = 128;
    const float scale = 1.0f / std::sqrt((float) D);
    for (int t = 0; t < T; ++t)
        for (int u = 0; u < 3; ++u)
            for (int h = 0; h < 24; ++h) {
                float* M = &S128[(size_t) h * D * D];
                float qv[128], kv[128], vv[128], delta[128];
                for (int i = 0; i < D; ++i) {
                    qv[i] = u == 2 ? toks[t].q[h * D + i] : 0.0f;
                    kv[i] = toks[t].k[u][h * D + i];
                    vv[i] = i < 64 ? toks[t].v[u][h * 64 + i] : 0.0f;
                }
                const float g = u == 0 ? toks[t].g[h] : 0.0f, beta = toks[t].beta[u][h];
                const float eg = std::exp(g);
                for (int x = 0; x < D * D; ++x) M[x] *= eg;
                for (int j = 0; j < D; ++j) {
                    double sum = 0;
                    for (int i = 0; i < D; ++i) sum += (double) M[j * D + i] * kv[i];
                    delta[j] = (vv[j] - (float) sum) * beta;
                }
                for (int j = 0; j < D; ++j)
                    for (int i = 0; i < D; ++i) M[j * D + i] += kv[i] * delta[j];
                if (u == 2)
                    for (int j = 0; j < 64; ++j) {
                        double sum = 0;
                        for (int i = 0; i < D; ++i) sum += (double) M[j * D + i] * qv[i];
                        o[(size_t) t * 24 * 64 + h * 64 + j] = (float) sum * scale;
                    }
            }
}

static void test_gdp() {
    Rng rng(11);
    const int T = 4;
    std::vector<float> raw(T * kGdpCh), hist(3 * kGdpCh), convw(kGdpCh * 4), alpha(T * 24), beta(T * 72), dtb(24), ssma(24);
    for (auto& v : raw) v = rng.normal();
    for (auto& v : hist) v = rng.normal();
    for (auto& v : convw) v = 0.5f * rng.normal();
    for (auto& v : alpha) v = rng.normal();
    for (auto& v : beta) v = rng.normal();
    for (auto& v : dtb) v = rng.normal();
    for (auto& v : ssma) v = -std::exp(rng.normal());
    std::vector<nc_gdp_tok> tk(T);
    nc_gdp_prep_ref(raw.data(), hist.data(), convw.data(), alpha.data(), beta.data(), dtb.data(), ssma.data(), 0.0f, T, tk.data());

    std::vector<float> S(kGdpStateFloats);
    for (auto& v : S) v = 0.1f * rng.normal();
    std::vector<float> S128((size_t) 24 * 128 * 128, 0.0f);
    for (int h = 0; h < 24; ++h)
        for (int j = 0; j < 64; ++j)
            for (int i = 0; i < 128; ++i) S128[((size_t) h * 128 + j) * 128 + i] = S[((size_t) h * 64 + j) * 128 + i];

    std::vector<float> o(T * 1536), og(T * 1536);
    std::vector<float> S0 = S;
    nc_gdp_step_ref(S.data(), nullptr, 0, tk.data(), T, 1, o.data());
    gdp_ggml_style(S128, tk.data(), T, og.data());
    double mo = 0, ms = 0, pad = 0;
    for (int i = 0; i < T * 1536; ++i) mo = std::max(mo, (double) std::fabs(o[i] - og[i]));
    for (int h = 0; h < 24; ++h)
        for (int j = 0; j < 128; ++j)
            for (int i = 0; i < 128; ++i) {
                const float a = S128[((size_t) h * 128 + j) * 128 + i];
                if (j < 64) ms = std::max(ms, (double) std::fabs(a - S[((size_t) h * 64 + j) * 128 + i]));
                else pad = std::max(pad, (double) std::fabs(a));
            }
    std::printf("gdp rectangular vs ggml-style padded: max |do| %.3g, max |dS| %.3g, padded rows max %.3g\n", mo, ms, pad);
    CHECK(mo < 1e-5 && ms < 1e-5 && pad == 0.0, "gdp formulation mismatch");

    // rollback: window of 4 not committed, 2 accepted -> replay; equals committing the 2 directly
    std::vector<float> Sa = S0, Sb = S0, ow(T * 1536), o2(2 * 1536);
    nc_gdp_step_ref(Sa.data(), nullptr, 0, tk.data(), T, 0, ow.data());
    CHECK(std::memcmp(Sa.data(), S0.data(), S0.size() * 4) == 0, "uncommitted window changed the state");
    nc_gdp_step_ref(Sa.data(), tk.data(), 2, nullptr, 0, 0, nullptr);
    nc_gdp_step_ref(Sb.data(), nullptr, 0, tk.data(), 2, 1, o2.data());
    const bool rb = std::memcmp(Sa.data(), Sb.data(), S0.size() * 4) == 0 && std::memcmp(ow.data(), o2.data(), 2 * 1536 * 4) == 0;
    std::printf("gdp rollback/replay == direct commit: %s\n", rb ? "BIT-EXACT" : "MISMATCH");
    CHECK(rb, "replay");

    // conv commit
    std::vector<float> h2 = hist;
    nc_gdp_conv_commit_ref(h2.data(), raw.data(), 2);
    bool cc = true;
    for (int c = 0; c < kGdpCh; ++c)
        cc &= h2[c * 3 + 0] == hist[c * 3 + 2] && h2[c * 3 + 1] == raw[c] && h2[c * 3 + 2] == raw[kGdpCh + c];
    CHECK(cc, "conv commit");
    std::printf("gdp conv commit: %s\n", cc ? "OK" : "FAIL");
}


// ================================================================ round 2
static void test_f16() {
    int bad = 0;
    for (uint32_t h = 0; h < 65536; ++h) {
        const float f = f16_to_f32((uint16_t) h);
        const float hw = _cvtsh_ss((uint16_t) h);
        if (std::memcmp(&f, &hw, 4) && !(f != f && hw != hw)) ++bad;
        if (f == f && f32_to_f16(f) != (uint16_t) h) ++bad;
    }
    Rng rng(5);
    for (int i = 0; i < 4000000; ++i) {
        uint32_t u = rng.u32() ^ (rng.u32() << 16);
        if (i % 4 == 0) u = (u & 0x80000000u) | (0x33000000u + (u % 0x14800000u));   // dense near the f16 range
        const float f = as_float(u);
        if (f != f) continue;
        if (f32_to_f16(f) != _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT)) ++bad;
    }
    std::printf("f16 conversions vs F16C hardware: %s (%d)\n", bad ? "MISMATCH" : "BIT-EXACT", bad);
    CHECK(bad == 0, "f16");
}

// placement independence: the same window computed with every expert on one lane, and split over 3 lanes, combines
// to the same bits; the audit catches double ownership and gaps
static void test_moe_lanes() {
    const int NE = 14, T = 4;
    std::vector<uint8_t> w((size_t) NE * kExpertBytes);
    Rng rng(9);
    for (int e = 0; e < NE; ++e) fill_mx_expert(rng, w.data() + (size_t) e * kExpertBytes);
    std::vector<float> x(T * kLatent), logits(T * NE), nw(kLatent);
    for (auto& v : x) v = rng.normal();
    for (auto& v : logits) v = rng.normal();
    for (auto& v : nw) v = 1.0f + 0.1f * rng.normal();
    std::vector<int32_t> ids(T * kMoeTopK);
    std::vector<float> rw(T * kMoeTopK);
    nc_router_ref(logits.data(), NE, nullptr, NE, T, kMoeTopK, 3.16f, 0, ids.data(), rw.data());
    // items: one per distinct expert, slots per token (as nc_mx_build_items)
    struct It { int e; uint32_t mask; uint8_t slot[4]; };
    std::vector<It> items;
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < kMoeTopK; ++k) {
            const int e = ids[t * kMoeTopK + k];
            auto f = std::find_if(items.begin(), items.end(), [&](const It& i) { return i.e == e; });
            if (f == items.end()) { items.push_back({e, 0, {0, 0, 0, 0}}); f = items.end() - 1; }
            f->mask |= 1u << t;
            f->slot[t] = (uint8_t) k;
        }
    auto run = [&](const std::vector<int>& owner_of_item, int nlanes, std::vector<float>& out, int extra_dup) {
        std::vector<std::vector<float>> Y(3, std::vector<float>((size_t) T * kMoeTopK * kLatent, 0.0f));
        std::vector<std::vector<uint8_t>> C(3, std::vector<uint8_t>(T * kMoeTopK, 0));
        for (int l = 0; l < nlanes; ++l) {
            std::vector<nc_mx_item> li;
            for (size_t i = 0; i < items.size(); ++i) {
                if (owner_of_item[i] != l && !(extra_dup && i == 0)) continue;
                nc_mx_item m{};
                m.w1 = w.data() + (size_t) items[i].e * kExpertBytes;
                m.w2 = m.w1 + kW1Bytes;
                m.x = x.data();
                m.mask = items[i].mask;
                m.yslots = Y[l].data();
                m.cov = C[l].data();
                std::memcpy(m.slot, items[i].slot, 4);
                li.push_back(m);
            }
            std::vector<uint8_t> scratch(nc_cpu_mx_scratch_bytes((int) li.size()) + 64);
            nc_cpu_mx_ctx c;
            nc_cpu_mx_begin(&c, li.data(), (int) li.size(), T, (void*) (((uintptr_t) scratch.data() + 63) & ~(uintptr_t) 63));
            nc_cpu_mx_run(&c, 4);
        }
        nc_moe_lanes L{};
        L.n = nlanes;
        for (int l = 0; l < nlanes; ++l) { L.y[l] = Y[l].data(); L.cov[l] = C[l].data(); }
        out.assign(T * kLatent, 0.0f);
        return nc_moe_combine_norm_ref(L, rw.data(), nw.data(), 1e-5f, T, out.data(), nullptr);
    };
    std::vector<int> one(items.size(), 0), three(items.size());
    for (size_t i = 0; i < items.size(); ++i) three[i] = (int) ((i * 7) % 3);
    std::vector<float> o1, o3, od;
    const int b1 = run(one, 1, o1, 0), b3 = run(three, 3, o3, 0);
    const bool same = std::memcmp(o1.data(), o3.data(), o1.size() * 4) == 0;
    const int bd = run(three, 3, od, 1);   // item 0 computed by every lane
    std::vector<int> gap = three;
    gap[1] = 7;                            // owned by no lane
    std::vector<float> og;
    const int bg = run(gap, 3, og, 0);
    std::printf("moe lanes: %zu items; 1 lane vs 3 lanes %s (audit %d / %d); dup audit %d, gap audit %d\n", items.size(),
                same ? "BIT-IDENTICAL" : "DIFFER", b1, b3, bd, bg);
    CHECK(same && b1 == 0 && b3 == 0 && bd > 0 && bg > 0, "moe lanes");
}

static void test_hc() {
    Rng rng(13);
    const int T = 3;
    std::vector<float> R(T * 3 * kEmbd), y(T * kEmbd), g1(kEmbd), g2(kEmbd);
    for (auto& v : R) v = rng.normal();
    for (auto& v : y) v = rng.normal();
    for (auto& v : g1) v = 1 + 0.1f * rng.normal();
    for (auto& v : g2) v = 1 + 0.1f * rng.normal();
    const float wl[3] = {0.3f, -1.0f, 2.0f}, rl[3] = {1.0f, 0.5f, -0.2f}, rd1[3] = {0.1f, 0.2f, -2.0f}, rd2[3] = {-1, 0, 1};
    nc_hc_write wr;
    nc_hc_write_coeffs(wl, rl, 0.1f, wr.keep, wr.ww);
    wr.y = y.data();
    std::vector<float> o1(T * kEmbd), o2(T * kEmbd), p1(T * kEmbd), p2(T * kEmbd);
    nc_hc_read rd[2];
    nc_hc_read_coeffs(rd1, rd[0].rw);
    nc_hc_read_coeffs(rd2, rd[1].rw);
    rd[0].norm_w = g1.data(); rd[0].out = o1.data();
    rd[1].norm_w = g2.data(); rd[1].out = o2.data();
    std::vector<float> Ra = R, Rb = R;
    nc_hc_update_ref(Ra.data(), T, &wr, 2, rd, 1e-5f);   // fused
    nc_hc_update_ref(Rb.data(), T, &wr, 0, nullptr, 1e-5f);
    rd[0].out = p1.data(); rd[1].out = p2.data();
    nc_hc_update_ref(Rb.data(), T, nullptr, 2, rd, 1e-5f);
    // independent formula for stream 1 of token 2
    const float keep1 = 1.0f - 0.1f / (1.0f + std::exp(0.5f)), ww1 = 2.0f / (1.0f + std::exp(1.0f));
    const float exp1 = keep1 * R[(2 * 3 + 1) * kEmbd + 5] + ww1 * y[2 * kEmbd + 5];
    const bool ok = Ra == Rb && o1 == p1 && o2 == p2 && std::fabs(Ra[(2 * 3 + 1) * kEmbd + 5] - exp1) < 1e-6f;
    std::printf("hc fused write+2 reads == separate, formula check: %s\n", ok ? "OK" : "FAIL");
    CHECK(ok, "hc");
}

static void test_dsa_select() {
    Rng rng(17);
    const int pos0 = 5000, T = 4, ld = pos0 + T, K = 2048;
    std::vector<float> s((size_t) T * ld);
    for (auto& v : s) v = std::floor(rng.normal() * 30.0f);   // heavy ties
    std::vector<int32_t> sel(T * K), ns(T);
    nc_dsa_select_ref(s.data(), ld, pos0, T, K, sel.data(), ns.data());
    int bad = 0;
    for (int t = 0; t < T; ++t) {
        const int vis = pos0 + t + 1;
        std::vector<std::pair<float, int>> all;
        for (int c = 0; c < vis; ++c) all.push_back({s[(size_t) t * ld + c], c});
        std::sort(all.begin(), all.end(), [](auto& a, auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        std::vector<int> want;
        for (int i = 0; i < K; ++i) want.push_back(all[i].second);
        std::sort(want.begin(), want.end());
        bad += ns[t] != K || !std::equal(want.begin(), want.end(), sel.begin() + (size_t) t * K);
    }
    std::vector<int32_t> sd(T * K), nd(T);
    nc_dsa_select_ref(s.data(), ld, 100, T, K, sd.data(), nd.data());   // dense: visible <= 2048
    bad += nd[3] != 104 || sd[3 * K + 103] != 103;
    std::printf("dsa select ref vs full sort (ties), dense path: %s\n", bad ? "FAIL" : "OK");
    CHECK(bad == 0, "dsa select");
}


// ================================================================ round 4
static void test_canon_math() {
    double e_exp = 0, e_log1p = 0, e_sig = 0, e_sp = 0;
    for (int i = -100000; i <= 100000; ++i) {
        const float x = i * 0.00087f;   // [-87, 87]
        const double r = std::exp((double) x);
        e_exp = std::max(e_exp, std::fabs(nc_exp(x) - r) / r);
        const double s = 1.0 / (1.0 + std::exp(-(double) x));
        e_sig = std::max(e_sig, std::fabs(nc_sigmoid(x) - s) / s);
        if (x < 30) {
            const double sp = x > 20 ? x : std::log1p(std::exp((double) x));
            e_sp = std::max(e_sp, std::fabs(nc_softplus(x) - sp) / std::max(sp, 1e-30));
        }
        if (x >= 0) {
            const float y = x * x * 1e3f + 1e-30f;
            e_log1p = std::max(e_log1p, std::fabs(nc_log1p(y) - std::log1p((double) y)) / std::log1p((double) y));
        }
    }
    std::printf("canonical math max rel err: exp %.1e sigmoid %.1e softplus %.1e log1p %.1e\n", e_exp, e_sig, e_sp, e_log1p);
    CHECK(e_exp < 3e-7 && e_sig < 4e-7 && e_sp < 4e-7 && e_log1p < 4e-7, "canonical math");
}

static void test_headfold() {
    Rng rng(29);
    const int rows = 3072, K = 1536, T = 4, ldx = K;
    std::vector<uint16_t> W((size_t) rows * K);
    for (auto& v : W) { uint32_t u = as_u32(rng.normal() * 0.02f); v = (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); }
    std::vector<float> x((size_t) T * K), yu((size_t) T * rows), ya((size_t) T * rows), yb((size_t) T * rows), yd((size_t) T * rows);
    for (auto& v : x) v = rng.normal();
    nc_gemv_headfold_bf16_ref(W.data(), K, rows, 24, x.data(), ldx, T, nullptr, 0, yu.data(), rows);
    nc_gemv_bf16_ref(W.data(), rows, K, x.data(), T, yd.data());
    double num = 0, den = 0;
    for (size_t i = 0; i < yu.size(); ++i) { num += (yu[i] - yd[i]) * (yu[i] - yd[i]); den += yd[i] * yd[i]; }
    int bad = 0;
    for (int s : {0, 1, 7, 12, 23, 24}) {
        // [0, s) first, then [s, 24) continuing from it
        if (s > 0) nc_gemv_headfold_bf16_ref(W.data(), K, rows, s, x.data(), ldx, T, nullptr, 0, ya.data(), rows);
        nc_gemv_headfold_bf16_ref(W.data() + s * 64, K, rows, 24 - s, x.data() + s * 64, ldx, T, s > 0 ? ya.data() : nullptr, rows,
                                  yb.data(), rows);
        if (std::memcmp(yb.data(), yu.data(), yu.size() * 4)) ++bad;
    }
    std::printf("headfold canonical: split 0/1/7/12/23/24 == unsplit %s; vs f64 GEMV rel %.1e\n", bad ? "NO" : "BIT-IDENTICAL",
                std::sqrt(num / den));
    CHECK(bad == 0 && std::sqrt(num / den) < 1e-6, "headfold");
}

int main() {
    test_act();
    test_lut();
    test_mx();
    test_fp8();
    test_gdp();
    test_f16();
    test_moe_lanes();
    test_hc();
    test_dsa_select();
    test_canon_math();
    test_headfold();
    std::printf(g_fail ? "CPU TESTS: %d FAILURES\n" : "CPU TESTS: ALL PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
