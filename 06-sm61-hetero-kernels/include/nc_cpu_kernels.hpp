// nc_cpu_kernels.hpp - Standalone Pascal/Ampere host-side kernels and references.
//
// Plain C-style entry points (caller owns the loader / forward pass and calls these). Everything is in nc_cpu_*.cpp in
// this directory; build them with -O2 -mavx2 -mfma -ffp-contract=off (no -ffast-math: the canonical arithmetic of
// nc_common.hpp must stay IEEE).
#pragma once
#include "nc_common.hpp"

extern "C" {

// ================================================================ MXFP4 routed experts
// One expert = w1 (GGUF bytes: 4096 rows x 24 blocks of 17 B, ne = (768, 4096)) and w2 (768 rows x 128 blocks).
// y_e(x) = W2 . q_u8( ReLU(16 tanh(W1 . q_s8(x) / 16))^2 )  in the canonical arithmetic (nc_common.hpp):
//   x quantized per 32: d = amax / 127, q = rint(x / d) (int8);  the hidden quantized per 32: d = amax / 255, q = rint(a / d)
//   (uint8 - the activation is >= 0, one more bit than Q8_1); w1 rows: acc[kb % 8] = fma(sum_int, dw * dx, acc[kb % 8]),
//   then tree8; w2 rows: per group of 8 blocks p_g = tree8(sum_int * (dw * dh)), y = p_0 + p_1 + ... + p_15 in order.
// A list of items is combined in list order: out[t][r] = fma(weight[t], y_e[t][r], out[t][r]) (out is NOT zeroed).
struct nc_mx_item {
    const uint8_t* w1;    // CPU: GGUF layout (mmap ok).  GPU (nc_kernels.cuh) uses nc_gpu_mx_item instead
    const uint8_t* w2;
    const float* x;       // [T][768] the latent input of the item's layer (token t at x + 768 t)
    float* out;           // [T][768] the item's layer's routed sum (before ffn_routed_norm)
    uint32_t mask;        // bit t: token t of the window routed to this expert
    float weight[4];      // normalized sigmoid weight x routed_scale, per token
    // slot mode (round 2, placement-independent MoE): when yslots is set, combine writes the UNWEIGHTED canonical y_e
    // to yslots[(t * 10 + slot[t]) * 768 ..] and adds 1 to cov[t * 10 + slot[t]] instead of accumulating into out;
    // nc_moe_combine_norm then adds the slots in router order (see below). out / weight are ignored in slot mode.
    float* yslots;        // [T][10][768] this lane's slot buffer
    uint8_t* cov;         // [T][10] this lane's coverage counts (zeroed by the caller per window)
    uint8_t slot[4];      // router slot k of this expert for token t
};

// the CPU work list runs in phases; a phase's tasks are independent (any thread, any order), with a barrier between
// phases:  begin (1 thread) | run1 x tasks1 | run2 x tasks2 | combine (row ranges, any split)
struct nc_cpu_mx_ctx {
    const nc_mx_item* items;
    int n_items;
    int T;
    uint8_t* scratch;     // nc_cpu_mx_scratch_bytes(n_items), 64-byte aligned
    int prefetch;         // bytes ahead to prefetch in a weight row (0: none)
};
size_t nc_cpu_mx_scratch_bytes(int n_items);
void nc_cpu_mx_begin(nc_cpu_mx_ctx* c, const nc_mx_item* items, int n_items, int T, void* scratch);
int nc_cpu_mx_tasks1(const nc_cpu_mx_ctx* c);   // n_items x 16 (256 hidden rows each)
void nc_cpu_mx_run1(const nc_cpu_mx_ctx* c, int task);
int nc_cpu_mx_tasks2(const nc_cpu_mx_ctx* c);   // n_items x 8 (96 output rows each)
void nc_cpu_mx_run2(const nc_cpu_mx_ctx* c, int task);
void nc_cpu_mx_combine(const nc_cpu_mx_ctx* c, int r0, int r1);   // rows [r0, r1) of 768, every item in order
// convenience: all phases on nthreads std::threads (tests / bench; the engine should use its own pool)
void nc_cpu_mx_run(nc_cpu_mx_ctx* c, int nthreads);

// references: the canonical arithmetic, scalar, one expert one token (bit-exact target for AVX2 and CUDA), and the
// float64 math with no activation quantization (tolerance target)
void nc_mx_ref_expert(const uint8_t* w1, const uint8_t* w2, const float* x, float* y);
void nc_mx_ref_expert_f64(const uint8_t* w1, const uint8_t* w2, const float* x, double* y);
void nc_mx_ref_items(const nc_mx_item* items, int n_items, int T);   // same contract as the kernels

// GGUF expert <-> GPU split layout (nc_common.hpp), lossless; split is kExpertBytes
void nc_mx_repack_expert(const uint8_t* w1, const uint8_t* w2, uint8_t* split);
void nc_mx_unpack_expert(const uint8_t* split, uint8_t* w1, uint8_t* w2);

// ---------------------------------------------------------------- MoE lane reduction (round 2)
// Up to 3 lanes (3060, P40 copy, CPU copy) each hold [T][10][768] unweighted expert outputs + [T][10] coverage.
// out[t] = RMSNorm_768( sum_k fma(w[t][k], y[t][k], .) in k order ) * norm_w: the slot order is the router's, so the
// result does not depend on which lane owned which expert (bit-identical CPU ref and GPU kernel). Audit: every
// (t, k < 10) must be covered exactly once over all lanes (count, and per-lane cov value 1); violations are counted in
// the return value (CPU) / *d_err (GPU) and audit[t][k] (optional) gets the total coverage.
struct nc_moe_lanes {
    const float* y[3];
    const uint8_t* cov[3];
    int n;
};
int nc_moe_combine_norm_ref(nc_moe_lanes lanes, const float* w /* [T][10] */, const float* norm_w, float eps, int T,
                            float* out /* [T][768] */, int32_t* audit /* [T][10] or null */);

// ================================================================ trunk weights: fake-quant FP8 (MXFP8 repack)
// Original Maya-L: W_bf16 [rows][K] plus F32 qscale [rows][K / 32] (power-of-two, UE8M0). The reference
// (conversion/nemochonk.py _fp8_round, what the llama.cpp converter writes as BF16) uses
//   W = round_e4m3(clamp(W_bf16 / s, -448, 448)) * s,  round-half-even on the E4M3 grid (subnormal step 2^-9).
// The raw BF16 values are NOT on that grid (reference: 94.1% change), so the forward pass must use W. nc_fp8_repack
// writes the E4M3 code of round_e4m3(W_bf16 / s) (1 byte, row-major [rows][K]) and, when e8_out is given, the E8M0
// byte of s per 32 ([rows][K / 32], s = 2^(e - 127); aborts on a non-power-of-two scale): the MXFP8 layout, lossless
// w.r.t. the reference BY CONSTRUCTION. nc_fp8_dequant_bf16 gives back exactly the BF16 the reference converter writes.
struct nc_fp8_report {
    uint64_t n;            // elements
    uint64_t changed;      // raw bf16 != the reference weight (expected ~94% on Maya-L; informational)
    uint64_t not_bf16;     // the reference weight e4m3 * s is not a BF16 value (0 with power-of-two scales)
    uint64_t clamped;      // |W_bf16 / s| > 448 (saturated to 448, as the reference)
    uint64_t nonpow2_scales;
    uint64_t n_scales;
};
nc_fp8_report nc_fp8_repack(const uint16_t* w_bf16, const float* qscale, int rows, int K, uint8_t* q_out,
                            uint8_t* e8_out);
void nc_fp8_dequant_bf16(const uint8_t* q, const uint8_t* e8, int rows, int K, uint16_t* out);
// E8M0 byte of a power-of-two F32 scale (s = 2^(e - 127)); 0 if s is not one
int nc_fp8_scale_e8m0(float s, uint8_t* e);
// reference GEMVs, T tokens, x [T][K], y [T][rows] (F64 accumulate, F32 out)
void nc_gemv_bf16_ref(const uint16_t* w, int rows, int K, const float* x, int T, float* y);
void nc_gemv_e4m3_ref(const uint8_t* q, const float* s, int rows, int K, const float* x, int T, float* y);

// MoE router reference (same contract as nc_router_gpu)
void nc_router_ref(const float* logits, int ldl, const float* bias, int n_expert, int T, int topk, float scale,
                   int bias_on_logits, int32_t* ids, float* w);

// round 4: the canonical head-blocked GDP output projection (bit-exact emulation of nc_gemv_headfold_bf16)
void nc_gemv_headfold_bf16_ref(const uint16_t* W, size_t ldw, int rows, int nh, const float* x, int ldx, int T,
                               const float* y_in, int ldyi, float* y, int ldy);

// ================================================================ GDP (Gated DeltaProduct) decode, CPU reference
// Per layer state S [24 h][64 j][128 i] (F32; = ggml's transposed square state minus the 64 zero-padded value rows).
// One token: S *= exp(g_h); for u in 0..2: d_j = beta_u (v_u,j - sum_i S[j][i] k_u,i); S[j][i] += k_u,i d_j;
// o_j = (1/sqrt(128)) sum_i S[j][i] q_i.   Then out = RMSNorm_64(o * silu(z)) * ssm_norm.
// Window semantics (rollback without recompute): a call first REPLAYS n_replay pending tokens (the accepted prefix of
// the previous window, inputs kept by the caller), then runs T new tokens for their outputs; the state written back is
// the post-replay state, or (commit_new) the state after the T new tokens too.
struct nc_gdp_tok {        // the prepared inputs of one token (nc_gdp_prep output), F32
    float q[24 * 128];     // l2-normalized
    float k[3][24 * 128];  // l2-normalized, [update][head][d]
    float v[3][24 * 64];
    float beta[3][24];     // sigmoid applied
    float g[24];           // log decay (<= 0) of update 0
};
// prep: conv (4 taps, hist [16896][3] = each channel's 3 previous raw inputs, oldest first - ggml's conv state
// layout) + SiLU + L2 (eps 1e-6) + gates, for T tokens.
// raw [T][16896] = [q 3072 | k 9216 | v 4608] projections; conv_w [16896][4] (ggml ssm_conv1d, tap 3 = current);
// alpha [T][24], beta_raw [T][72] ([update][head]); dt_b, ssm_a [24]; decay_min < 0 clamps g to [decay_min, 0].
void nc_gdp_prep_ref(const float* raw, const float* hist, const float* conv_w, const float* alpha, const float* beta_raw,
                     const float* dt_b, const float* ssm_a, float decay_min, int T, nc_gdp_tok* out);
// commit n accepted raw inputs into the conv history (per channel: last 3 of hist ++ raw[0..n))
void nc_gdp_conv_commit_ref(float* hist, const float* raw, int n);
void nc_gdp_step_ref(float* S, const nc_gdp_tok* replay, int n_replay, const nc_gdp_tok* toks, int T, int commit_new,
                     float* o /* [T][24*64] */);
// out = RMSNorm_64(o * silu(z)) * norm_w, z [T][1536], norm_w [1536]
void nc_gdp_gate_norm_ref(const float* o, const float* z, const float* norm_w, float eps, int T, float* out);

// ================================================================ round 2: norms, wide residual, DSA, MTP (CPU refs)
void nc_rmsnorm_ref(const float* x, const float* w, float eps, int T, int n, float* out);
void nc_layernorm_ref(const float* x, const float* w, const float* b, float eps, int T, int n, float* out);

// wide residual, R [T][3][3072] (token, stream, dim). Coefficients from the GGUF logits (as the converter does):
//   read rw_s = sigmoid(read_logit_s); write ww_s = 2 sigmoid(write_logit_s); keep_s = 1 - max_forget sigmoid(-ret_s)
struct nc_hc_write {
    float keep[3];
    float ww[3];
    const float* y;   // [T][3072] the mixer / FFN output
};
struct nc_hc_read {
    float rw[3];
    const float* norm_w;   // [3072] RMSNorm gamma
    float* out;            // [T][3072]
};
void nc_hc_read_coeffs(const float* read_logit, float* rw);
void nc_hc_write_coeffs(const float* write_logit, const float* retention_logit, float max_forget, float* keep, float* ww);
// one pass: optional write (R = keep R + ww y), then up to 2 reads (sum_s rw_s R_s -> RMSNorm * gamma)
void nc_hc_update_ref(float* R, int T, const nc_hc_write* wr, int n_reads, const nc_hc_read* reads, float eps);

// DSA (the 8 `*` layers). Caches per layer, one cell per position: idx [cap][128], K [cap][256], V [cap][256], F16
// (default) or F32 (f32 = 1). The window's tokens sit at cells pos0 .. pos0 + T - 1 and see cells <= their own.
struct nc_dsa_cache {
    void* idx;
    void* k;
    void* v;
    int f32;
    int capacity;
};
// append: idx <- LayerNorm_128(ik_raw) (affine, eps), K <- k, V <- v at cells pos0 .. pos0 + T - 1
void nc_dsa_append_ref(nc_dsa_cache c, int pos0, int T, const float* ik_raw, const float* kn_w, const float* kn_b, float eps,
                       const float* k, const float* v);
// scores[t][c] = sum_h ReLU(iq[t][h] . idx[c]) * iw[t][h] * w_scale (w_scale = 1/sqrt(512)), c <= pos0 + t, else -inf
void nc_dsa_scores_ref(nc_dsa_cache c, int pos0, int T, const float* iq /* [T][4][128] */, const float* iw /* [T][4] */,
                       float w_scale, float* scores, int ld);
// selection: all visible cells if <= topk, else the topk best (ties -> lower cell); sel[t][..] ascending cells
void nc_dsa_select_ref(const float* scores, int ld, int pos0, int T, int topk, int32_t* sel, int32_t* n_sel);
// MQA over the selected cells: out[t][h * 256 + d], scale 1/16
void nc_dsa_attn_ref(nc_dsa_cache c, const float* q /* [T][16][256] */, const int32_t* sel, const int32_t* n_sel, int topk,
                     int T, float* out /* [T][4096] */);

// MTP catch-up, per committed token: x = eh_proj([RMSNorm(embd[tok]) * enorm ; RMSNorm(h) * hnorm]),
// a = RMSNorm(x) * attn_norm, K/V cells pos0 + t <- wk a, wv a (dense MTP cache [cap][256], F16 or F32)
void nc_mtp_prep_ref(const uint16_t* embd_bf16, const int32_t* tokens, const float* h, const float* enorm,
                     const float* hnorm, float eps, int T, float* out /* [T][6144] */);
void nc_kv_append_ref(void* kc, void* vc, int f32, int pos0, int T, const float* k, const float* v, int dim);

}  // extern "C"
