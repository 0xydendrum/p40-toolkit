// nc_cpu_mx.cpp - MXFP4 routed experts on the CPU (AVX2 + FMA), the scalar canonical reference,
// the float64 reference and the GGUF <-> GPU split repack. The int8 dot structure is Maya's ds4_mx_kern.inc (pshufb
// nibble -> int8 lookup, vpmaddubsw + vpmaddwd, the hadd tree that leaves a group's 8 block totals in lanes
// 0 2 4 6 1 3 5 7); the fused w1 -> act -> w2 and the uint8 hidden are new.
#include "nc_cpu_kernels.hpp"

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

namespace {

using namespace nc;

struct E8Table {
    float v[256];
    E8Table() {
        for (int i = 0; i < 256; ++i) v[i] = e8m0_half((uint8_t) i);
    }
};
const E8Table g_e8;

inline int lane_of(int j) { return (j & 1) * 4 + (j >> 1); }   // block j of a group of 8 -> its lane

// ---------------------------------------------------------------- canonical quantizers (scalar, == the CUDA ones)
inline void quant_s8_block(const float* x, int8_t* q, float* d) {
    float am = 0.0f;
    for (int i = 0; i < 32; ++i) am = std::max(am, std::fabs(x[i]));
    const float sc = fdiv(am, 127.0f);
    for (int i = 0; i < 32; ++i) q[i] = am > 0.0f ? (int8_t) frint(fdiv(x[i], sc)) : 0;
    *d = sc;
}
inline void quant_u8_block(const float* a, uint8_t* q, float* d) {
    float am = 0.0f;
    for (int i = 0; i < 32; ++i) am = std::max(am, a[i]);
    const float sc = fdiv(am, 255.0f);
    for (int i = 0; i < 32; ++i) q[i] = am > 0.0f ? (uint8_t) std::min(255.0f, frint(fdiv(a[i], sc))) : 0;
    *d = sc;
}

// ---------------------------------------------------------------- per-item scratch
// pair layout of a group of 8 blocks (256 bytes): pair p (blocks 2p, 2p + 1) at 64 p: [2p 0..15 | 2p+1 0..15] then
// [2p 16..31 | 2p+1 16..31]; scales / corrections per group in lane order
constexpr size_t A64(size_t n) { return (n + 63) & ~(size_t) 63; }
constexpr size_t kXq = 0;                                         // int8 [4][768]
constexpr size_t kXd = A64(kXq + 4 * kLatent);                    // f32 [4][24]
constexpr size_t kXc = A64(kXd + 4 * kW1Blocks * 4);              // i32 [4][24]  -12 * sum(q)
constexpr size_t kHq = A64(kXc + 4 * kW1Blocks * 4);              // u8 [4][4096]
constexpr size_t kHd = A64(kHq + 4 * kHidden);                    // f32 [4][128]
constexpr size_t kY = A64(kHd + 4 * kW2Blocks * 4);               // f32 [4][768]
constexpr size_t kItemScratch = A64(kY + 4 * kLatent * 4);

inline size_t pair_pos(int blk, int i) {   // byte position of element i (0..31) of block blk in a pair layout
    const int G = blk >> 3, j = blk & 7, p = j >> 1;
    return (size_t) G * 256 + p * 64 + (i >= 16 ? 32 : 0) + (j & 1) * 16 + (i & 15);
}

struct ItemBuf {
    int8_t* xq;
    float* xd;
    int32_t* xc;
    uint8_t* hq;
    float* hd;
    float* y;
};
inline ItemBuf item_buf(const nc_cpu_mx_ctx* c, int i) {
    uint8_t* b = c->scratch + (size_t) i * kItemScratch;
    return {(int8_t*) (b + kXq), (float*) (b + kXd), (int32_t*) (b + kXc), b + kHq, (float*) (b + kHd), (float*) (b + kY)};
}

// ---------------------------------------------------------------- AVX2
__attribute__((target("avx2,fma"))) inline float hsum256(__m256 v) {
    const __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 b = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(b, _mm_shuffle_ps(b, b, 1)));
}
__attribute__((target("avx2,fma"))) inline __m256 group_dw(const uint8_t* p) {
    const float* e8 = g_e8.v;
    constexpr int B = kMxBlockBytes;
    return _mm256_setr_ps(e8[p[0]], e8[p[2 * B]], e8[p[4 * B]], e8[p[6 * B]], e8[p[B]], e8[p[3 * B]], e8[p[5 * B]],
                          e8[p[7 * B]]);
}
__attribute__((target("avx2,fma"))) inline __m256i pair_codes(const uint8_t* pb) {   // blocks at pb, pb + 17
    return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*) (pb + 1))),
                                   _mm_loadu_si128((const __m128i*) (pb + 18)), 1);
}
// u8 x s8 pair dot: 8 int32 (block A's 4 partials, block B's 4)
__attribute__((target("avx2,fma"))) inline __m256i pair_dot(__m256i u1, __m256i s1, __m256i u2, __m256i s2) {
    const __m256i p = _mm256_add_epi16(_mm256_maddubs_epi16(u1, s1), _mm256_maddubs_epi16(u2, s2));
    return _mm256_madd_epi16(p, _mm256_set1_epi16(1));
}

// w1: rows [r0, r1) for N tokens (their activations at xq[i] etc.), h[i][r - r0]
template <int N>
__attribute__((target("avx2,fma"))) void w1_rows(const uint8_t* w1, int r0, int r1, const int8_t* const* xq,
                                                 const float* const* xd, const int32_t* const* xc, float* const* h,
                                                 int pf) {
    const __m256i lut = _mm256_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,   //
                                         12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0);
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    constexpr size_t rb = (size_t) kW1Blocks * kMxBlockBytes;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* p = w1 + (size_t) r * rb;
        if (pf > 0) _mm_prefetch((const char*) p + pf, _MM_HINT_T0);
        __m256 acc[N];
        for (int i = 0; i < N; ++i) acc[i] = _mm256_setzero_ps();
        for (int G = 0; G < kW1Blocks / 8; ++G, p += 8 * kMxBlockBytes) {
            const __m256 dw = group_dw(p);
            __m256i a1[4], a2[4];
            for (int q = 0; q < 4; ++q) {
                const __m256i c = pair_codes(p + 2 * q * kMxBlockBytes);
                a1[q] = _mm256_shuffle_epi8(lut, _mm256_and_si256(c, m4));
                a2[q] = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(c, 4), m4));
            }
            for (int i = 0; i < N; ++i) {
                const int8_t* x = xq[i] + G * 256;
                const __m256i s0 = pair_dot(a1[0], _mm256_load_si256((const __m256i*) (x + 0)), a2[0],
                                            _mm256_load_si256((const __m256i*) (x + 32)));
                const __m256i s1 = pair_dot(a1[1], _mm256_load_si256((const __m256i*) (x + 64)), a2[1],
                                            _mm256_load_si256((const __m256i*) (x + 96)));
                const __m256i s2 = pair_dot(a1[2], _mm256_load_si256((const __m256i*) (x + 128)), a2[2],
                                            _mm256_load_si256((const __m256i*) (x + 160)));
                const __m256i s3 = pair_dot(a1[3], _mm256_load_si256((const __m256i*) (x + 192)), a2[3],
                                            _mm256_load_si256((const __m256i*) (x + 224)));
                const __m256i u = _mm256_hadd_epi32(_mm256_hadd_epi32(s0, s1), _mm256_hadd_epi32(s2, s3));
                const __m256i tot = _mm256_add_epi32(u, _mm256_loadu_si256((const __m256i*) (xc[i] + 8 * G)));
                acc[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(tot), _mm256_mul_ps(dw, _mm256_loadu_ps(xd[i] + 8 * G)),
                                         acc[i]);
            }
        }
        for (int i = 0; i < N; ++i) h[i][r - r0] = hsum256(acc[i]);
    }
}

// w2: rows [r0, r1), hidden u8 (pair layout) times signed codes; y[i][r]
template <int N>
__attribute__((target("avx2,fma"))) void w2_rows(const uint8_t* w2, int r0, int r1, const uint8_t* const* hq,
                                                 const float* const* hd, float* const* y, int pf) {
    const __m256i lut = _mm256_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,   //
                                         0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    constexpr size_t rb = (size_t) kW2Blocks * kMxBlockBytes;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* p = w2 + (size_t) r * rb;
        float yr[N];
        for (int G = 0; G < kW2Blocks / 8; ++G, p += 8 * kMxBlockBytes) {
            if (pf > 0) _mm_prefetch((const char*) p + pf, _MM_HINT_T0);
            const __m256 dw = group_dw(p);
            __m256i a1[4], a2[4];
            for (int q = 0; q < 4; ++q) {
                const __m256i c = pair_codes(p + 2 * q * kMxBlockBytes);
                a1[q] = _mm256_shuffle_epi8(lut, _mm256_and_si256(c, m4));
                a2[q] = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(c, 4), m4));
            }
            for (int i = 0; i < N; ++i) {
                const uint8_t* x = hq[i] + G * 256;
                const __m256i s0 = pair_dot(_mm256_load_si256((const __m256i*) (x + 0)), a1[0],
                                            _mm256_load_si256((const __m256i*) (x + 32)), a2[0]);
                const __m256i s1 = pair_dot(_mm256_load_si256((const __m256i*) (x + 64)), a1[1],
                                            _mm256_load_si256((const __m256i*) (x + 96)), a2[1]);
                const __m256i s2 = pair_dot(_mm256_load_si256((const __m256i*) (x + 128)), a1[2],
                                            _mm256_load_si256((const __m256i*) (x + 160)), a2[2]);
                const __m256i s3 = pair_dot(_mm256_load_si256((const __m256i*) (x + 192)), a1[3],
                                            _mm256_load_si256((const __m256i*) (x + 224)), a2[3]);
                const __m256i tot = _mm256_hadd_epi32(_mm256_hadd_epi32(s0, s1), _mm256_hadd_epi32(s2, s3));
                const float pg = hsum256(
                    _mm256_mul_ps(_mm256_cvtepi32_ps(tot), _mm256_mul_ps(dw, _mm256_loadu_ps(hd[i] + 8 * G))));
                yr[i] = G == 0 ? pg : yr[i] + pg;
            }
        }
        for (int i = 0; i < N; ++i) y[i][r] = yr[i];
    }
}


// the canonical sqrelu_clamp16 (nc_common.hpp) on 8 lanes: the same IEEE ops in the same order, so the same bits
__attribute__((target("avx2,fma"))) inline __m256 act8(__m256 h) {
    const __m256 x = _mm256_mul_ps(h, _mm256_set1_ps(-0.125f));
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fmadd_ps(n, _mm256_set1_ps(-0.693145751953125f), x);
    r = _mm256_fmadd_ps(n, _mm256_set1_ps(-1.428606765330187e-6f), r);
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    const __m256 q = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), r);
    const __m256i ni = _mm256_cvtps_epi32(n);   // exact (n is an integer)
    const __m256 two_n = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ni, _mm256_set1_epi32(127)), 23));
    const __m256 big = _mm256_sub_ps(_mm256_mul_ps(_mm256_add_ps(q, _mm256_set1_ps(1.0f)), two_n), _mm256_set1_ps(1.0f));
    __m256 em = _mm256_blendv_ps(big, q, _mm256_cmp_ps(n, _mm256_setzero_ps(), _CMP_EQ_OQ));
    em = _mm256_blendv_ps(em, _mm256_set1_ps(-1.0f), _mm256_cmp_ps(x, _mm256_set1_ps(-87.0f), _CMP_LT_OQ));
    const __m256 th = _mm256_div_ps(_mm256_sub_ps(_mm256_setzero_ps(), em), _mm256_add_ps(_mm256_set1_ps(2.0f), em));
    const __m256 c = _mm256_mul_ps(_mm256_set1_ps(16.0f), th);
    return _mm256_and_ps(_mm256_mul_ps(c, c), _mm256_cmp_ps(h, _mm256_setzero_ps(), _CMP_GT_OQ));
}
// 32 hidden values -> uint8 block (canonical quant_u8_block), codes in natural order
__attribute__((target("avx2,fma"))) inline float quant_u8_x32(const float* h, uint8_t* q) {
    __m256 a[4];
    for (int i = 0; i < 4; ++i) a[i] = act8(_mm256_loadu_ps(h + 8 * i));
    __m256 m = _mm256_max_ps(_mm256_max_ps(a[0], a[1]), _mm256_max_ps(a[2], a[3]));
    __m128 m2 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
    m2 = _mm_max_ps(m2, _mm_movehl_ps(m2, m2));
    m2 = _mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 1));
    const float am = _mm_cvtss_f32(m2);
    const float sc = am / 255.0f;
    if (!(am > 0.0f)) {
        std::memset(q, 0, 32);
        return sc;
    }
    const __m256 vs = _mm256_set1_ps(sc), cap = _mm256_set1_ps(255.0f);
    __m256i qi[4];
    for (int i = 0; i < 4; ++i)
        qi[i] = _mm256_cvtps_epi32(_mm256_min_ps(cap, _mm256_round_ps(_mm256_div_ps(a[i], vs),
                                                                       _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
    // 32 x int32 (0..255) -> 32 bytes in order
    const __m256i w01 = _mm256_packus_epi32(qi[0], qi[1]), w23 = _mm256_packus_epi32(qi[2], qi[3]);
    const __m256i b = _mm256_packus_epi16(w01, w23);   // lanes: [0-3 4-7 8-11 12-15 | ...] interleaved by 128-bit lane
    const __m256i ord = _mm256_permutevar8x32_epi32(b, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
    _mm256_storeu_si256((__m256i*) q, ord);
    return sc;
}

// the tokens of a mask
inline int mask_tokens(uint32_t mask, int T, int* t) {
    int n = 0;
    for (int i = 0; i < T; ++i)
        if (mask >> i & 1u) t[n++] = i;
    return n;
}

}  // namespace

extern "C" {

size_t nc_cpu_mx_scratch_bytes(int n_items) { return (size_t) std::max(n_items, 1) * kItemScratch; }

void nc_cpu_mx_begin(nc_cpu_mx_ctx* c, const nc_mx_item* items, int n_items, int T, void* scratch) {
    c->items = items;
    c->n_items = n_items;
    c->T = T;
    c->scratch = (uint8_t*) scratch;
    for (int i = 0; i < n_items; ++i) {
        const ItemBuf b = item_buf(c, i);
        // a repeat of the previous item's x and mask: copy its quantized input
        if (i > 0 && items[i].x == items[i - 1].x) {
            const ItemBuf pb = item_buf(c, i - 1);
            std::memcpy(b.xq, pb.xq, kHq - kXq);
            continue;
        }
        for (int t = 0; t < T; ++t) {
            const float* x = items[i].x + (size_t) t * kLatent;
            for (int blk = 0; blk < kW1Blocks; ++blk) {
                int8_t q[32];
                float d;
                quant_s8_block(x + blk * 32, q, &d);
                int s = 0;
                for (int e = 0; e < 32; ++e) {
                    b.xq[t * kLatent + pair_pos(blk, e)] = q[e];
                    s += q[e];
                }
                const int ln = (blk >> 3) * 8 + lane_of(blk & 7);
                b.xd[t * kW1Blocks + ln] = d;
                b.xc[t * kW1Blocks + ln] = -12 * s;
            }
        }
    }
}

int nc_cpu_mx_tasks1(const nc_cpu_mx_ctx* c) { return c->n_items * (kHidden / 256); }
int nc_cpu_mx_tasks2(const nc_cpu_mx_ctx* c) { return c->n_items * (kLatent / 96); }

void nc_cpu_mx_run1(const nc_cpu_mx_ctx* c, int task) {
    const int it = task / (kHidden / 256), ch = task % (kHidden / 256);
    const nc_mx_item& item = c->items[it];
    const ItemBuf b = item_buf(c, it);
    int tok[4];
    const int n = mask_tokens(item.mask, c->T, tok);
    if (n == 0) return;
    alignas(64) float h[4][256];
    const int8_t* xq[4];
    const float* xd[4];
    const int32_t* xc[4];
    float* hp[4];
    for (int i = 0; i < n; ++i) {
        xq[i] = b.xq + tok[i] * kLatent;
        xd[i] = b.xd + tok[i] * kW1Blocks;
        xc[i] = b.xc + tok[i] * kW1Blocks;
        hp[i] = h[i];
    }
    const int r0 = ch * 256, r1 = r0 + 256;
    switch (n) {
        case 1: w1_rows<1>(item.w1, r0, r1, xq, xd, xc, hp, c->prefetch); break;
        case 2: w1_rows<2>(item.w1, r0, r1, xq, xd, xc, hp, c->prefetch); break;
        case 3: w1_rows<3>(item.w1, r0, r1, xq, xd, xc, hp, c->prefetch); break;
        default: w1_rows<4>(item.w1, r0, r1, xq, xd, xc, hp, c->prefetch); break;
    }
    for (int i = 0; i < n; ++i) {
        uint8_t* hq = b.hq + tok[i] * kHidden;
        float* hd = b.hd + tok[i] * kW2Blocks;
        for (int k = 0; k < 8; ++k) {
            uint8_t q[32];
            const float d = quant_u8_x32(&h[i][k * 32], q);
            const int blk = ch * 8 + k;
            for (int e = 0; e < 32; ++e) hq[pair_pos(blk, e)] = q[e];
            hd[(blk >> 3) * 8 + lane_of(blk & 7)] = d;
        }
    }
}

void nc_cpu_mx_run2(const nc_cpu_mx_ctx* c, int task) {
    const int it = task / (kLatent / 96), part = task % (kLatent / 96);
    const nc_mx_item& item = c->items[it];
    const ItemBuf b = item_buf(c, it);
    int tok[4];
    const int n = mask_tokens(item.mask, c->T, tok);
    if (n == 0) return;
    const uint8_t* hq[4];
    const float* hd[4];
    float* y[4];
    for (int i = 0; i < n; ++i) {
        hq[i] = b.hq + tok[i] * kHidden;
        hd[i] = b.hd + tok[i] * kW2Blocks;
        y[i] = b.y + tok[i] * kLatent;
    }
    const int r0 = part * 96, r1 = r0 + 96;
    switch (n) {
        case 1: w2_rows<1>(item.w2, r0, r1, hq, hd, y, c->prefetch); break;
        case 2: w2_rows<2>(item.w2, r0, r1, hq, hd, y, c->prefetch); break;
        case 3: w2_rows<3>(item.w2, r0, r1, hq, hd, y, c->prefetch); break;
        default: w2_rows<4>(item.w2, r0, r1, hq, hd, y, c->prefetch); break;
    }
}

void nc_cpu_mx_combine(const nc_cpu_mx_ctx* c, int r0, int r1) {
    for (int it = 0; it < c->n_items; ++it) {
        const nc_mx_item& item = c->items[it];
        const ItemBuf b = item_buf(c, it);
        for (int t = 0; t < c->T; ++t) {
            if (!(item.mask >> t & 1u)) continue;
            const float* y = b.y + t * kLatent;
            if (item.yslots) {   // slot mode: unweighted y into the router slot, coverage once (by the r0 == 0 range)
                const int k = item.slot[t];
                std::memcpy(item.yslots + ((size_t) t * kMoeTopK + k) * kLatent + r0, y + r0, sizeof(float) * (r1 - r0));
                if (r0 == 0) item.cov[t * kMoeTopK + k] += 1;
                continue;
            }
            float* o = item.out + (size_t) t * kLatent;
            const float w = item.weight[t];
            for (int r = r0; r < r1; ++r) o[r] = ffma(w, y[r], o[r]);
        }
    }
}

void nc_cpu_mx_run(nc_cpu_mx_ctx* c, int nthreads) {
    auto phase = [&](int ntask, auto&& fn) {
        std::atomic<int> next{0};
        auto worker = [&] {
            for (int t; (t = next.fetch_add(1)) < ntask;) fn(t);
        };
        std::vector<std::thread> th;
        for (int i = 1; i < nthreads; ++i) th.emplace_back(worker);
        worker();
        for (auto& x : th) x.join();
    };
    phase(nc_cpu_mx_tasks1(c), [&](int t) { nc_cpu_mx_run1(c, t); });
    phase(nc_cpu_mx_tasks2(c), [&](int t) { nc_cpu_mx_run2(c, t); });
    nc_cpu_mx_combine(c, 0, kLatent);
}

// ---------------------------------------------------------------- references
void nc_mx_ref_expert(const uint8_t* w1, const uint8_t* w2, const float* x, float* y) {
    int8_t xq[kLatent];
    float xd[kW1Blocks];
    for (int b = 0; b < kW1Blocks; ++b) quant_s8_block(x + 32 * b, xq + 32 * b, xd + b);
    std::vector<float> a(kHidden);
    for (int r = 0; r < kHidden; ++r) {
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int kb = 0; kb < kW1Blocks; ++kb) {
            const uint8_t* blk = w1 + ((size_t) r * kW1Blocks + kb) * kMxBlockBytes;
            int tot = 0;
            for (int i = 0; i < 16; ++i) {
                tot += kMxValues[blk[1 + i] & 15] * xq[kb * 32 + i];
                tot += kMxValues[blk[1 + i] >> 4] * xq[kb * 32 + 16 + i];
            }
            acc[kb & 7] = ffma((float) tot, fmul(e8m0_half(blk[0]), xd[kb]), acc[kb & 7]);
        }
        a[r] = sqrelu_clamp16(tree8(acc));
    }
    uint8_t hq[kHidden];
    float hd[kW2Blocks];
    for (int b = 0; b < kW2Blocks; ++b) quant_u8_block(a.data() + 32 * b, hq + 32 * b, hd + b);
    for (int r = 0; r < kLatent; ++r) {
        float yr = 0.0f;
        for (int g = 0; g < kW2Blocks / 8; ++g) {
            float s[8];
            for (int j = 0; j < 8; ++j) {
                const int kb = g * 8 + j;
                const uint8_t* blk = w2 + ((size_t) r * kW2Blocks + kb) * kMxBlockBytes;
                int tot = 0;
                for (int i = 0; i < 16; ++i) {
                    tot += kMxValues[blk[1 + i] & 15] * hq[kb * 32 + i];
                    tot += kMxValues[blk[1 + i] >> 4] * hq[kb * 32 + 16 + i];
                }
                s[j] = fmul((float) tot, fmul(e8m0_half(blk[0]), hd[kb]));
            }
            const float p = tree8(s);
            yr = g == 0 ? p : fadd(yr, p);
        }
        y[r] = yr;
    }
}

void nc_mx_ref_expert_f64(const uint8_t* w1, const uint8_t* w2, const float* x, double* y) {
    std::vector<double> a(kHidden);
    for (int r = 0; r < kHidden; ++r) {
        double h = 0;
        for (int kb = 0; kb < kW1Blocks; ++kb) {
            const uint8_t* blk = w1 + ((size_t) r * kW1Blocks + kb) * kMxBlockBytes;
            const double d = e8m0_half(blk[0]);
            for (int i = 0; i < 16; ++i) {
                h += d * kMxValues[blk[1 + i] & 15] * x[kb * 32 + i];
                h += d * kMxValues[blk[1 + i] >> 4] * x[kb * 32 + 16 + i];
            }
        }
        const double c = h > 0 ? 16.0 * std::tanh(h / 16.0) : 0.0;
        a[r] = c * c;
    }
    for (int r = 0; r < kLatent; ++r) {
        double s = 0;
        for (int kb = 0; kb < kW2Blocks; ++kb) {
            const uint8_t* blk = w2 + ((size_t) r * kW2Blocks + kb) * kMxBlockBytes;
            const double d = e8m0_half(blk[0]);
            for (int i = 0; i < 16; ++i) {
                s += d * kMxValues[blk[1 + i] & 15] * a[kb * 32 + i];
                s += d * kMxValues[blk[1 + i] >> 4] * a[kb * 32 + 16 + i];
            }
        }
        y[r] = s;
    }
}

void nc_mx_ref_items(const nc_mx_item* items, int n_items, int T) {
    std::vector<float> y(kLatent);
    for (int it = 0; it < n_items; ++it)
        for (int t = 0; t < T; ++t) {
            if (!(items[it].mask >> t & 1u)) continue;
            nc_mx_ref_expert(items[it].w1, items[it].w2, items[it].x + (size_t) t * kLatent, y.data());
            if (items[it].yslots) {
                const int k = items[it].slot[t];
                std::memcpy(items[it].yslots + ((size_t) t * kMoeTopK + k) * kLatent, y.data(), sizeof(float) * kLatent);
                items[it].cov[t * kMoeTopK + k] += 1;
                continue;
            }
            float* o = items[it].out + (size_t) t * kLatent;
            for (int r = 0; r < kLatent; ++r) o[r] = ffma(items[it].weight[t], y[r], o[r]);
        }
}

void nc_mx_repack_expert(const uint8_t* w1, const uint8_t* w2, uint8_t* s) {
    for (int r = 0; r < kHidden; ++r)
        for (int kb = 0; kb < kW1Blocks; ++kb) {
            const uint8_t* blk = w1 + ((size_t) r * kW1Blocks + kb) * kMxBlockBytes;
            std::memcpy(s + ((size_t) kb * kHidden + r) * 16, blk + 1, 16);
            s[kSplitW1S + (size_t) kb * kHidden + r] = blk[0];
        }
    for (int r = 0; r < kLatent; ++r)
        for (int kb = 0; kb < kW2Blocks; ++kb) {
            const uint8_t* blk = w2 + ((size_t) r * kW2Blocks + kb) * kMxBlockBytes;
            std::memcpy(s + kSplitW2Q + ((size_t) kb * kLatent + r) * 16, blk + 1, 16);
            s[kSplitW2S + (size_t) kb * kLatent + r] = blk[0];
        }
}

void nc_mx_unpack_expert(const uint8_t* s, uint8_t* w1, uint8_t* w2) {
    for (int r = 0; r < kHidden; ++r)
        for (int kb = 0; kb < kW1Blocks; ++kb) {
            uint8_t* blk = w1 + ((size_t) r * kW1Blocks + kb) * kMxBlockBytes;
            std::memcpy(blk + 1, s + ((size_t) kb * kHidden + r) * 16, 16);
            blk[0] = s[kSplitW1S + (size_t) kb * kHidden + r];
        }
    for (int r = 0; r < kLatent; ++r)
        for (int kb = 0; kb < kW2Blocks; ++kb) {
            uint8_t* blk = w2 + ((size_t) r * kW2Blocks + kb) * kMxBlockBytes;
            std::memcpy(blk + 1, s + kSplitW2Q + ((size_t) kb * kLatent + r) * 16, 16);
            blk[0] = s[kSplitW2S + (size_t) kb * kLatent + r];
        }
}

}  // extern "C"
