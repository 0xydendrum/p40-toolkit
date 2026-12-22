// nc_common.hpp - Standalone Pascal/Ampere helper library: shapes and the ONE canonical arithmetic shared by the CPU
// reference, the AVX2 kernel and the CUDA kernels (sm_61 / sm_86). Every op here is a single IEEE-rounded op (mul, add,
// fma, div, rint), so host and device give the same bits: build host code with -ffp-contract=off and no -ffast-math,
// device code without --use_fast_math (the device path uses the explicit __f*_rn intrinsics anyway).
#pragma once
#include <cstdint>
#include <cstddef>
#include <cmath>
#include <cstring>

#if defined(__CUDACC__)
#define NC_HD __host__ __device__ __forceinline__
#else
#define NC_HD inline
#endif

namespace nc {

// ---------------------------------------------------------------- routed expert shapes (Maya-L)
constexpr int kLatent = 768;              // expert input / output width (latent space)
constexpr int kHidden = 4096;             // expert hidden width
constexpr int kQK = 32;                   // MXFP4 block
constexpr int kMxBlockBytes = 17;         // 1 byte E8M0 + 16 bytes of E2M1 nibbles (ggml type 39)
constexpr int kW1Blocks = kLatent / kQK;  // 24 blocks per w1 row (a row = one hidden unit)
constexpr int kW2Blocks = kHidden / kQK;  // 128 blocks per w2 row (a row = one latent output)
constexpr size_t kW1Bytes = (size_t) kHidden * kW1Blocks * kMxBlockBytes;   // 1,671,168
constexpr size_t kW2Bytes = (size_t) kLatent * kW2Blocks * kMxBlockBytes;   // 1,671,168
constexpr size_t kExpertBytes = kW1Bytes + kW2Bytes;                        // 3,342,336
constexpr int kMaxT = 4;                  // verification window

// GPU ("split") expert layout, same 3,342,336 bytes, lossless permutation of the GGUF blocks (nc_mx_repack_expert):
//   [0, 1572864)          W1Q[kb 24][row 4096][16]   nibble bytes, GGUF order (byte i: lo = elem i, hi = elem i + 16)
//   [1572864, 1671168)    W1S[kb 24][row 4096]       E8M0
//   [1671168, 3244032)    W2Q[kb 128][row 768][16]
//   [3244032, 3342336)    W2S[kb 128][row 768]
constexpr size_t kSplitW1S = (size_t) kW1Blocks * kHidden * 16;
constexpr size_t kSplitW2Q = kSplitW1S + (size_t) kW1Blocks * kHidden;
constexpr size_t kSplitW2S = kSplitW2Q + (size_t) kW2Blocks * kLatent * 16;
static_assert(kSplitW2S + (size_t) kW2Blocks * kLatent == kExpertBytes, "split layout size");

// ggml kvalues_mxfp4: E2M1 values doubled (the E8M0 scale is taken as 2^(e - 128) to compensate)
constexpr int8_t kMxValues[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

// ---------------------------------------------------------------- GDP shapes
constexpr int kGdpHeads = 24, kGdpDk = 128, kGdpDv = 64, kGdpR = 3, kGdpConv = 4;
constexpr int kGdpQ = kGdpHeads * kGdpDk;                    // 3072
constexpr int kGdpK = kGdpR * kGdpHeads * kGdpDk;            // 9216, order [update][head][d]
constexpr int kGdpV = kGdpR * kGdpHeads * kGdpDv;            // 4608, order [update][head][d]
constexpr int kGdpCh = kGdpQ + kGdpK + kGdpV;                // 16896 conv channels: [q | k | v]
constexpr size_t kGdpStateFloats = (size_t) kGdpHeads * kGdpDv * kGdpDk;   // 196,608 (768 KB F32), [h][v j][k i]

// ---------------------------------------------------------------- round 2: MoE slots, wide residual, DSA, MTP
constexpr int kMoeTopK = 10;               // routed experts per token (slot k = the router's k-th pick)
constexpr int kEmbd = 3072;
constexpr int kHcStreams = 3;
constexpr int kDsaHeads = 16, kDsaHeadDim = 256;            // NoPE MQA: 16 q heads, 1 KV head
constexpr int kIdxHeads = 4, kIdxDim = 128, kDsaTopK = 2048; // lightning indexer
constexpr int kMtpIn = 2 * kEmbd;                            // [enorm(e) ; hnorm(h)]

// ---------------------------------------------------------------- bit helpers
NC_HD float as_float(uint32_t u) {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(u);
#else
    float f;
    std::memcpy(&f, &u, 4);
    return f;
#endif
}
NC_HD uint32_t as_u32(float f) {
#if defined(__CUDA_ARCH__)
    return __float_as_uint(f);
#else
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
#endif
}

// F32 -> F16 bits, round to nearest even (== __float2half_rn), and back (exact)
NC_HD uint16_t f32_to_f16(float f) {
    const uint32_t x = as_u32(f);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t ax = x & 0x7fffffffu;
    if (ax >= 0x7f800000u) return (uint16_t) (sign | 0x7c00u | (ax > 0x7f800000u ? 0x200u : 0u));
    if (ax >= 0x477ff000u) return (uint16_t) (sign | 0x7c00u);   // rounds to >= 65520 -> inf
    if (ax < 0x38800000u) {                                      // below 2^-14: subnormal / zero
        if (ax < 0x33000000u) return (uint16_t) sign;            // < 2^-25 -> 0 (2^-25 exactly ties to 0, even)
        const uint32_t e = ax >> 23, m = (ax & 0x7fffffu) | 0x800000u;
        const uint32_t shift = 126 - e;                          // 14 .. 24 (value = m 2^(e - 150); unit 2^-24)
        uint32_t r = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (r & 1u))) ++r;
        return (uint16_t) (sign | r);
    }
    uint32_t r = ((ax - 0x38000000u) >> 13);                     // rebias 127 -> 15
    const uint32_t rem = ax & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) ++r;
    return (uint16_t) (sign | r);
}
NC_HD float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 0x3ffu;
    if (e == 31) return as_float(sign | 0x7f800000u | (m << 13));
    if (e == 0) {
        const float v = (float) m * 5.9604644775390625e-8f;   // m 2^-24, exact
        return sign ? -v : v;
    }
    return as_float(sign | ((e + 112u) << 23) | (m << 13));
}

// ---------------------------------------------------------------- the single-rounding ops
NC_HD float fmul(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}
NC_HD float fadd(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}
NC_HD float fdiv(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fdiv_rn(a, b);
#else
    return a / b;
#endif
}
NC_HD float ffma(float a, float b, float c) {
#if defined(__CUDA_ARCH__)
    return __fmaf_rn(a, b, c);
#else
    return std::fma(a, b, c);
#endif
}
NC_HD float frint(float a) {
#if defined(__CUDA_ARCH__)
    return rintf(a);
#else
    return std::nearbyint(a);   // round half to even in the default rounding mode
#endif
}

// E8M0 scale as ggml's GGML_E8M0_TO_FP32_HALF: 2^(e - 128) (e < 2: the subnormals)
NC_HD float e8m0_half(uint8_t e) { return as_float(e < 2 ? (0x00200000u << e) : ((uint32_t) (e - 1) << 23)); }

// expm1(x) for x <= 0, deterministic (Cody-Waite + the cephes expf polynomial, fma Horner), ~1-2 ulp
NC_HD float expm1_neg(float x) {
    if (x < -87.0f) return -1.0f;   // exp(-87) < 2^-125: -1 exactly; keeps n >= -126 (a normal 2^n below)
    const float n = frint(fmul(x, 1.44269504088896341f));
    float r = ffma(n, -0.693145751953125f, x);
    r = ffma(n, -1.428606765330187e-6f, r);
    float p = 1.9875691500e-4f;
    p = ffma(p, r, 1.3981999507e-3f);
    p = ffma(p, r, 8.3334519073e-3f);
    p = ffma(p, r, 4.1665795894e-2f);
    p = ffma(p, r, 1.6666665459e-1f);
    p = ffma(p, r, 5.0000001201e-1f);
    const float q = ffma(p, fmul(r, r), r);   // exp(r) - 1
    if (n == 0.0f) return q;
    const int ni = (int) n;                    // in [-127, -1]
    const float e = fmul(fadd(q, 1.0f), as_float((uint32_t) (ni + 127) << 23));
    return fadd(e, -1.0f);
}

// ---- round 4: deterministic transcendental functions (same bits on CPU, sm_61 and sm_86: no MUFU approximations)
NC_HD float fsqrt(float a) {
#if defined(__CUDA_ARCH__)
    return __fsqrt_rn(a);
#else
    return std::sqrt(a);
#endif
}
NC_HD float pow2i(int n) { return as_float((uint32_t) (n + 127) << 23); }   // n in [-126, 127]
// exp(x), ~1-2 ulp; 0 below -104, inf above 88.73
NC_HD float nc_exp(float x) {
    if (x != x) return x;
    if (x > 88.72283905f) return as_float(0x7f800000u);
    if (x < -104.0f) return 0.0f;
    const float n = frint(fmul(x, 1.44269504088896341f));
    float r = ffma(n, -0.693145751953125f, x);
    r = ffma(n, -1.428606765330187e-6f, r);
    float p = 1.9875691500e-4f;
    p = ffma(p, r, 1.3981999507e-3f);
    p = ffma(p, r, 8.3334519073e-3f);
    p = ffma(p, r, 4.1665795894e-2f);
    p = ffma(p, r, 1.6666665459e-1f);
    p = ffma(p, r, 5.0000001201e-1f);
    const float e = fadd(ffma(p, fmul(r, r), r), 1.0f);
    const int ni = (int) n, n1 = ni / 2, n2 = ni - n1;   // two normal factors: subnormal / near-overflow results too
    return fmul(fmul(e, pow2i(n1)), pow2i(n2));
}
// natural log of a positive normal float (cephes logf), ~1-2 ulp
NC_HD float nc_log(float u) {
    const uint32_t b = as_u32(u);
    int e = (int) ((b >> 23) & 255u) - 126;
    float m = as_float((b & 0x807fffffu) | 0x3f000000u);   // [0.5, 1)
    if (m < 0.707106781186547524f) {
        e -= 1;
        m = fadd(m, m);
    }
    const float x = fadd(m, -1.0f), z = fmul(x, x);
    float y = 7.0376836292e-2f;
    y = ffma(y, x, -1.1514610310e-1f);
    y = ffma(y, x, 1.1676998740e-1f);
    y = ffma(y, x, -1.2420140846e-1f);
    y = ffma(y, x, 1.4249322787e-1f);
    y = ffma(y, x, -1.6668057665e-1f);
    y = ffma(y, x, 2.0000714765e-1f);
    y = ffma(y, x, -2.4999993993e-1f);
    y = ffma(y, x, 3.3333331174e-1f);
    y = fmul(fmul(y, x), z);
    const float fe = (float) e;
    y = ffma(fe, -2.12194440e-4f, y);
    y = ffma(z, -0.5f, y);
    return ffma(fe, 0.693359375f, fadd(x, y));
}
// log1p(y), y >= 0 (the classic u = 1 + y correction)
NC_HD float nc_log1p(float y) {
    const float u = fadd(1.0f, y);
    if (u == 1.0f) return y;
    return fmul(nc_log(u), fdiv(y, fadd(u, -1.0f)));
}
NC_HD float nc_sigmoid(float x) { return fdiv(1.0f, fadd(1.0f, nc_exp(-x))); }
NC_HD float nc_silu(float x) { return fmul(x, nc_sigmoid(x)); }
NC_HD float nc_softplus(float x) { return x > 20.0f ? x : nc_log1p(nc_exp(x)); }

// the routed / shared expert activation: ReLU(16 tanh(h / 16))^2 (llama-graph.cpp build_relu_clamp + sqr)
NC_HD float sqrelu_clamp16(float h) {
    if (!(h > 0.0f)) return 0.0f;
    const float em = expm1_neg(fmul(h, -0.125f));   // expm1(-2 h / 16)
    const float th = fdiv(-em, fadd(2.0f, em));        // tanh(h / 16)
    const float c = fmul(16.0f, th);
    return fmul(c, c);
}

// the 8-lane block-sum tree (= Maya's hsum256 of lanes in block order 0 2 4 6 1 3 5 7)
NC_HD float tree8(const float* s) {
    return fadd(fadd(fadd(s[0], s[1]), fadd(s[4], s[5])), fadd(fadd(s[2], s[3]), fadd(s[6], s[7])));
}

// ---------------------------------------------------------------- FP8 E4M3 (OCP, finite: max 448, 0x7f/0xff NaN)
NC_HD float e4m3_to_float(uint8_t b) {
    if ((b & 0x7fu) == 0x7fu) return as_float(0x7fc00000u);  // quiet NaN
    const uint32_t e = (b >> 3) & 15u, m = b & 7u;
    float v = e == 0 ? fmul((float) m, 0.001953125f /* 2^-9 */) : as_float(((e + 120u) << 23) | (m << 20));
    return (b & 0x80) ? -v : v;
}

}  // namespace nc
