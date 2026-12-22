// nc_kernels.cuh - Standalone Pascal/Ampere CUDA kernels (sm_61 P40 and sm_86 3060), plain C launchers.
// Sources: nc_mx.cu (routed experts), nc_gemv.cu (trunk GEMV), nc_gdp.cu (Gated DeltaProduct decode).
// All launchers are asynchronous on `s`, take device pointers, allocate nothing and are CUDA-graph capturable.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "nc_common.hpp"
#include "nc_cpu_kernels.hpp"   // nc_gdp_tok and the shared contracts

extern "C" {

// ================================================================ MXFP4 routed experts (fused w1 -> act -> w2)
// expert: the GPU split layout (nc_common.hpp, made by nc_mx_repack_expert on the host while uploading). One item per
// distinct expert of the window; mask = the tokens routed to it, so its 3.34 MB are read once per window.
struct nc_gpu_mx_item {
    const uint8_t* expert;
    uint32_t mask;
    float weight[4];
    uint8_t slot[4];   // router slot k of this expert for token t (nc_mx_build_items fills it; slot mode)
};
static_assert(sizeof(nc_gpu_mx_item) == 32, "item size");

size_t nc_mx_gpu_scratch_bytes(int max_items);   // chunk partials: max_items x 16 x 4 x 768 F32
// out[t][r] (T x 768) = (accumulate ? out : 0) then fma(weight, y_e, .) over the items in order (== nc_mx_ref_items).
// d_n_items: optional device count (<= max_items, e.g. from nc_mx_build_items); null = max_items.
// variant: 0 = baseline (per-group loads, the default: fastest on both GPUs), 1 = deep prefetch (all loads of a phase
// issued first; 1.2-2.4x slower on the 3060, 3x on the P40). -1 = default.
cudaError_t nc_mx_experts_gpu(const nc_gpu_mx_item* d_items, int max_items, const int* d_n_items, int T, const float* d_x,
                              float* d_out, int accumulate, void* d_scratch, int variant, cudaStream_t s);
// slot mode (placement-independent MoE): writes the UNWEIGHTED canonical y_e of every (item, token) to
// Y[(t * 10 + slot[t]) * 768 ..] and sets cov[t * 10 + slot[t]] = 1 (round 13: a store, not +=, so the P40's MAPPED
// cov costs no PCIe reads; a slot belongs to one item per call; the caller zeroes cov per window); combine with
// nc_moe_combine_norm_gpu. Same bits as the CPU lane's slot mode.
cudaError_t nc_mx_experts_gpu_slots(const nc_gpu_mx_item* d_items, int max_items, const int* d_n_items, int T,
                                    const float* d_x, float* d_Y, uint8_t* d_cov, void* d_scratch, int variant,
                                    cudaStream_t s);
// device-side item list from the router: ids / weights [T][topk] (weights already normalized x routed_scale);
// table [n_expert] = this device's split expert pointers (null: not resident here - skipped, the CPU takes it).
// Items appear in order of first use (t, then k); writes items[0..*d_n) and *d_n. One CTA.
cudaError_t nc_mx_build_items(const int32_t* d_ids, const float* d_w, int T, int topk, const uint8_t* const* d_table,
                              nc_gpu_mx_item* d_items, int* d_n, cudaStream_t s);
// round 7: the same, also zeroing a slot-mode coverage buffer (<= 64 bytes) in the same launch (saves the memset)
cudaError_t nc_mx_build_items_zero(const int32_t* d_ids, const float* d_w, int T, int topk, const uint8_t* const* d_table,
                                   nc_gpu_mx_item* d_items, int* d_n, uint8_t* d_cov, int cov_bytes, cudaStream_t s);

// ================================================================ trunk GEMV, T <= 4 (y [T][rows], x [T][K], F32)
// BF16 row-major [rows][K] (K % 256 == 0)
cudaError_t nc_gemv_bf16(const uint16_t* W, int rows, int K, const float* x, int T, float* y, cudaStream_t s);
// E4M3 row-major [rows][K] + F32 block scale [rows][K/32]: W = e4m3 * s (nc_fp8_repack); 1.125 B / weight
cudaError_t nc_gemv_e4m3(const uint8_t* q, const float* sc, int rows, int K, const float* x, int T, float* y,
                         cudaStream_t s);
// same with E8M0 block scales (every scale a power of two; nc_fp8_scale_e8m0): 1.03 B / weight
cudaError_t nc_gemv_e4m3_e8(const uint8_t* q, const uint8_t* e8, int rows, int K, const float* x, int T, float* y,
                            cudaStream_t s);

// General form for multi-GPU slices and the MTP sub-vocabulary head:
//   y[t * ldy + r] (+)= sum_{k < K} W[src(r)][k] x[t * ldx + k],  r < rows,  src(r) = row_idx ? row_idx[r] : r
// w points at the slice's first element (row slice: + row0 * ldw; column slice: + col0, col0 % 32 == 0 for E4M3 and the
// scales pointer then at + col0 / 32), ldw = the full row stride in elements; scales row stride = ldw / 32.
// Alignment: w and x 16-byte aligned, ldw % 8 (BF16) / % 32 (E4M3), ldx % 4. accumulate: y += (column-split partials
// on one device; across devices add the partial vectors). flags: NC_GEMV_ACCUMULATE (y +=), NC_GEMV_SQRELU16 (epilogue
// y = ReLU(16 tanh(y/16))^2 after the optional accumulate: the dense / shared FFN up projection; with a column split
// set it only on the last slice's call).
enum { NC_W_BF16 = 0, NC_W_E4M3_F32 = 1, NC_W_E4M3_E8 = 2 };
enum { NC_GEMV_ACCUMULATE = 1, NC_GEMV_SQRELU16 = 2 };
cudaError_t nc_gemv_ex(int fmt, const void* w, const void* scales, size_t ldw, int rows, int K, const int32_t* row_idx,
                       const float* x, int ldx, int T, float* y, int ldy, int flags, cudaStream_t s);
// GDP output projection, head-blocked canonical reduction (round 4 TP): y[t][r] = fold over the nh heads (64 inputs
// each, W / x pointing at the first head's columns) in head order, continuing from y_in [T][ldyi] if given (the partial
// of the heads before this range, possibly from the other GPU), else starting with the first head. nh = 0 passes y_in
// through. The unsplit wo (24 heads, y_in null) and any [0,s) -> [s,24) chain give identical bits. BF16 weights.
cudaError_t nc_gemv_headfold_bf16(const uint16_t* W, size_t ldw, int rows, int nh, const float* x, int ldx, int T,
                                  const float* y_in, int ldyi, float* y, int ldy, cudaStream_t s);
// debug builds (-DNC_COUNT_READS): weight bytes loaded by the GEMV / MXFP4 kernels since the last reset (else ~0)
unsigned long long nc_debug_gemv_read_bytes(int reset);
unsigned long long nc_debug_mx_read_bytes(int reset);
// round 5: up to 16 row segments sharing x / K in ONE launch (e.g. all GDP projections of a head range); every row is
// computed exactly as by nc_gemv_ex (same per-row code), so the bits do not change. flags per segment as nc_gemv_ex.
#define NC_GEMV_MAX_SEGS 16
struct nc_gemv_seg {
    const void* w;   // first row of the segment
    const void* s;   // scales (E4M3 formats), at the segment's first row
    size_t ldw;
    int rows;
    float* y;        // y[t * ldy + r]
    int ldy;
    int flags;
};
cudaError_t nc_gemv_multi(int fmt, const nc_gemv_seg* segs, int n, int K, const float* x, int ldx, int T, cudaStream_t s);
// round 6: GEMV tile configuration per GPU class (pascal = sm_6x), weight class (e4m3 = the E4M3 formats) and T: R rows/warp (4|8), P prefetch the next k-step,
// X stage x in shared memory (auto-off when T*K*4 > 48 KB). Bits never depend on it. Env NC_GEMV_CFG="R,P,X" forces one.
void nc_gemv_set_config(int pascal, int e4m3, int T, int R, int P, int X);
void nc_gemv_get_config(int pascal, int e4m3, int T, int* R, int* P, int* X);
// the 12 GDP projection segments of head range [h0, h1) (q, k u0..2, v u0..2, beta u0..2, z, alpha) as nc_gemv_seg,
// into the full-layout raw [T][16896] / beta [T][72] / z [T][1536] / alpha [T][24] buffers (BF16 weights, K = 3072)
int nc_gdp_proj_segs(int h0, int h1, const uint16_t* wq, const uint16_t* wk, const uint16_t* wv, const uint16_t* wbeta,
                     const uint16_t* wz, const uint16_t* walpha, float* raw, float* beta, float* z, float* alpha,
                     nc_gemv_seg* segs);
// elementwise ReLU(16 tanh(x/16))^2 in place (canonical nc_common.hpp arithmetic)
cudaError_t nc_sqrelu16(float* x, size_t n, cudaStream_t s);

// per-token top-k (k <= 32) of logits y [T][ldy] over n entries, indices reported as idx_base + j (vocab slice start);
// order: value desc, index asc (deterministic; NaN = -inf). vals / idx [T][k]. n * k / 4096 <= 6144.
// For the vocab-parallel head: each GPU runs it on its slice, exchange T*k pairs, run again on the union (n = 2k).
size_t nc_topk_scratch_bytes(int n, int T, int k);
cudaError_t nc_topk_rows(const float* y, int ldy, int n, int T, int k, int idx_base, void* scratch, float* vals,
                         int32_t* idx, cudaStream_t s);

// MoE router per token (llama.cpp build_moe_ffn, sigmoid gating, norm_w, w_scale): p = sigmoid(logit); selection =
// (bias_on_logits ? logit : p) + bias; top-k by selection (desc, ties -> lower id); w = p / max(sum p, 2^-14) * scale.
// ids / w [T][topk] feed nc_mx_build_items (and the host for CPU-resident experts). n_expert <= 1024, topk <= 32.
cudaError_t nc_router_gpu(const float* logits, int ldl, const float* bias, int n_expert, int T, int topk, float scale,
                          int bias_on_logits, int32_t* ids, float* w, cudaStream_t s);

// ================================================================ GDP decode (see nc_cpu_kernels.hpp for the math)
cudaError_t nc_gdp_prep(const float* raw, const float* hist, const float* conv_w, const float* alpha, const float* beta_raw,
                        const float* dt_b, const float* ssm_a, float decay_min, int T, nc_gdp_tok* out, cudaStream_t s);
cudaError_t nc_gdp_conv_commit(float* hist, const float* raw, int n, cudaStream_t s);
// round 4: the same on a contiguous head range [h0, h1) of the 24 heads (full-layout raw / hist / alpha / beta / z /
// o / out buffers, only the range's channels touched; S_h0 = the range's state block [h1 - h0][64][128]). Per-head bits
// are independent of the range and of the GPU arch; (0, 24) == the unsplit entry points.
cudaError_t nc_gdp_prep_heads(int h0, int h1, const float* raw, const float* hist, const float* conv_w, const float* alpha,
                              const float* beta_raw, const float* dt_b, const float* ssm_a, float decay_min, int T,
                              nc_gdp_tok* out, cudaStream_t s);
cudaError_t nc_gdp_conv_commit_heads(int h0, int h1, float* hist, const float* raw, int n, cudaStream_t s);
// round 14 (deferred commit): prep of the next window with the previous window's n_replay accepted raw rows folded in -
// the conv input is [hist_in | replay_raw | raw] and hist_out (!= hist_in, ping-pong) receives the committed history.
// == nc_gdp_conv_commit_heads(hist_in, replay_raw, n_replay) then nc_gdp_prep_heads, bit for bit, in one launch; with
// nc_gdp_step_heads(replay = the previous window's prepared tokens, n_replay) the separate commit pass disappears.
cudaError_t nc_gdp_prep_replay_heads(int h0, int h1, const float* raw, const float* hist_in, const float* replay_raw,
                                     int n_replay, float* hist_out, const float* conv_w, const float* alpha,
                                     const float* beta_raw, const float* dt_b, const float* ssm_a, float decay_min, int T,
                                     nc_gdp_tok* out, cudaStream_t s);
cudaError_t nc_gdp_step_heads(int h0, int h1, float* S_h0, const nc_gdp_tok* replay, int n_replay, const nc_gdp_tok* toks, int T,
                              int commit_new, const float* z, const float* norm_w, float eps, float* o_raw, float* out,
                              cudaStream_t s);
cudaError_t nc_gdp_step_split_heads(int h0, int h1, float* S_h0, const nc_gdp_tok* replay, int n_replay, const nc_gdp_tok* toks,
                                    int T, int commit_new, const float* z, const float* norm_w, float eps, float* o_raw,
                                    float* out, cudaStream_t s);
// S [24][64][128]; replays n_replay accepted tokens, then T new ones; writes o_raw [T][1536] (optional) and
// out = RMSNorm_64(o * silu(z)) * norm_w [T][1536] (optional, needs z, norm_w). commit_new: keep the new tokens too.
cudaError_t nc_gdp_step(float* S, const nc_gdp_tok* replay, int n_replay, const nc_gdp_tok* toks, int T, int commit_new,
                        const float* z, const float* norm_w, float eps, float* o_raw, float* out, cudaStream_t s);
// same contract, 4 CTAs per head (96 CTAs) + a separate gate-norm launch; o_raw is required (scratch [T][1536])
cudaError_t nc_gdp_step_split(float* S, const nc_gdp_tok* replay, int n_replay, const nc_gdp_tok* toks, int T,
                              int commit_new, const float* z, const float* norm_w, float eps, float* o_raw, float* out,
                              cudaStream_t s);

// ================================================================ round 2 (nc_resid.cu, nc_dsa.cu)
cudaError_t nc_rmsnorm_gpu(const float* x, const float* w, float eps, int T, int n, float* out, cudaStream_t s);
cudaError_t nc_layernorm_gpu(const float* x, const float* w, const float* b, float eps, int T, int n, float* out,
                             cudaStream_t s);

// MoE lane reduction: lanes = device pointers (P40 / CPU lanes copied to this device first); w [T][10] router weights.
// out [T][768] = RMSNorm(sum_k fma(w, y_k)) * norm_w, bit-identical to nc_moe_combine_norm_ref. Audit: *d_err (if
// set) += number of (t, k) not covered exactly once; audit [T][10] (if set) = coverage count.
cudaError_t nc_moe_combine_norm_gpu(nc_moe_lanes lanes, const float* w, const float* norm_w, float eps, int T, float* out,
                                    int32_t* audit, int* d_err, cudaStream_t s);

// wide residual R [T][3][3072]: init replicates the embedding into the 3 streams; update = optional write then up to
// 2 reads + RMSNorm in ONE pass over R (write->read fusion: after a mixer, write + the FFN read; after an FFN, write +
// the next layer's attention read + MoE shortcut read; the final read + output_norm before the head)
cudaError_t nc_hc_init_gpu(float* R, const float* x, int T, cudaStream_t s);
cudaError_t nc_hc_update_gpu(float* R, int T, const nc_hc_write* wr, int n_reads, const nc_hc_read* reads, float eps,
                             cudaStream_t s);

// DSA (nc_cpu_kernels.hpp for the math). scores [T][ld], ld >= pos0 + T.
cudaError_t nc_dsa_append_gpu(nc_dsa_cache c, int pos0, int T, const float* ik_raw, const float* kn_w, const float* kn_b,
                              float eps, const float* k, const float* v, cudaStream_t s);
cudaError_t nc_dsa_scores_gpu(nc_dsa_cache c, int pos0, int T, const float* iq, const float* iw, float w_scale,
                              float* scores, int ld, cudaStream_t s);
// exact top-k set by radix select (ties at the threshold -> lower cells), output ascending; dense when visible <= topk
cudaError_t nc_dsa_select_gpu(const float* scores, int ld, int pos0, int T, int topk, int32_t* sel, int32_t* n_sel,
                              cudaStream_t s);
size_t nc_dsa_attn_scratch_bytes(int topk, int T);
cudaError_t nc_dsa_attn_gpu(nc_dsa_cache c, const float* q, const int32_t* sel, const int32_t* n_sel, int topk, int T,
                            float* out, void* scratch, cudaStream_t s);
// round 7: DENSE NoPE MQA over all visible cells (token t sees cells 0 .. pos0 + t) - the MTP block's attention - without
// a selection list: ~2 CTAs per SM per token, each over many 64-cell sub-tiles with an online softmax, merge parallel over
// (token, head). K / V as nc_dsa_cache.k / .v (idx unused). out [T][16][256].
size_t nc_mqa_dense_scratch_bytes(int T);
cudaError_t nc_mqa_dense_gpu(nc_dsa_cache c, int pos0, int T, const float* q, float* out, void* scratch, cudaStream_t s);
// Attention kernel choice per component (round 9). Default 0 = round-8 indexer scores (smem-staged, same bits) +
// round-9 register-resident select (<= 40,960 cells; same set and order; round 7 beyond) + round-8 tensor-core dense MQA
// (sm_80+ F16: Q / P in F16, ~1e-3 rel) + CUDA-core sparse MQA. Bits: R7_* = use the round-7 kernel of that component;
// NC_ATTN_TC_SPARSE = sparse MQA on tensor cores over the gathered cells (opt-in: F16 Q / P numerics on the verify path);
// NC_ATTN_TWOPASS_SELECT = the round-8b two-pass select (slower; tests only).
enum { NC_ATTN_R7_SCORES = 1, NC_ATTN_R7_SELECT = 2, NC_ATTN_R7_DENSE = 4, NC_ATTN_R7_ALL = 7, NC_ATTN_TC_SPARSE = 8,
       NC_ATTN_TWOPASS_SELECT = 16 };
void nc_attn_set_impl(int mask);
int nc_attn_get_impl(void);

// MTP catch-up
struct nc_mat {          // a projection: fmt NC_W_* (w, scales as nc_gemv_ex), rows x K row-major
    int fmt;
    const void* w;
    const void* s;
    int rows, K;
};
struct nc_mtp_weights {
    const uint16_t* embd;   // BF16 [vocab][3072]
    const float* enorm;
    const float* hnorm;
    const float* attn_norm;
    nc_mat eh;              // mtp_linear 6144 -> 3072 (MXFP8)
    nc_mat wk, wv;          // mtp_attention.wk / wv 3072 -> 256 (MXFP8)
    float eps;              // RMS eps (1e-5)
};
cudaError_t nc_mtp_prep_gpu(const uint16_t* embd, const int32_t* tokens, const float* h, const float* enorm,
                            const float* hnorm, float eps, int T, float* out, cudaStream_t s);
cudaError_t nc_kv_append_gpu(void* kc, void* vc, int f32, int pos0, int T, const float* k, const float* v, int dim,
                             cudaStream_t s);
size_t nc_mtp_catchup_scratch_bytes(int T);
// tokens / h: device [T], [T][3072] (the pairs the draft head pairs: B's convention); K/V of cells pos0 .. pos0 + T - 1
cudaError_t nc_mtp_catchup_gpu(const nc_mtp_weights* W, const int32_t* tokens, const float* h, int T, int pos0, void* kc,
                               void* vc, int f32, void* scratch, cudaStream_t s);

}  // extern "C"
