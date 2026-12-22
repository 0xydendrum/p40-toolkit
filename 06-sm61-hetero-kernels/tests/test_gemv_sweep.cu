// tests/test_gemv_sweep.cu - round 6: GEMV tile sweep on one GPU. For every tile config
// (R rows/warp 4|8, P prefetch 0|1, X staged x 0|1) and T = 1..4: the GDP projection launch (nc_gemv_multi, 12 segments)
// for head counts 6..24, plain BF16 / MXFP8 3072 x 3072 and 9216 x 3072, and the wo head-fold. Every config's output
// must be bit-identical to R4P0X0; prints GB/s (% of the read probe), the best config per (format, T) and the table
// line for nc_gemv.cu.   test_gemv_sweep [--dev N] [--iters 30]
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../include/nc_kernels.cuh"
#include "nc_test_util.hpp"

using namespace nc;

#define CK(x)                                                                                                     \
    do {                                                                                                          \
        cudaError_t e_ = (x);                                                                                     \
        if (e_ != cudaSuccess) {                                                                                  \
            std::printf("CUDA error %s at %s:%d: %s\n", cudaGetErrorString(e_), __FILE__, __LINE__, #x);           \
            std::exit(2);                                                                                         \
        }                                                                                                         \
    } while (0)
static int g_fail = 0;

__global__ void probe(const int4* p, size_t n, int* sink) {
    int acc = 0;
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const int4 v = __ldg(p + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x7fffffff) *sink = acc;
}
template <class F>
static float time_ms(F&& f, int it) {
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    f();
    cudaEventRecord(a);
    for (int i = 0; i < it; ++i) f();
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return ms / it;
}

int main(int argc, char** argv) {
    int dev = 0, iters = 30;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--dev") && i + 1 < argc) dev = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--iters") && i + 1 < argc) iters = std::atoi(argv[++i]);
    }
    CK(cudaSetDevice(dev));
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, dev));
    const int pascal = prop.major < 7;
    // read probe
    double peak;
    {
        const size_t bytes = (size_t) 512 << 20;
        int4* d;
        int* sink;
        CK(cudaMalloc(&d, bytes));
        CK(cudaMalloc(&sink, 4));
        CK(cudaMemset(d, 1, bytes));
        const float ms = time_ms([&] { probe<<<prop.multiProcessorCount * 8, 512>>>(d, bytes / 16, sink); }, 10);
        peak = bytes / (ms * 1e-3) / 1e9;
        cudaFree(d);
        cudaFree(sink);
    }
    std::printf("=== %s sm_%d%d, read probe %.1f GB/s, iters %d\n", prop.name, prop.major, prop.minor, peak, iters);
    // weights: the GDP projections (BF16, 18528 x 3072) + wo (3072 x 1536); random bits in the BF16 normal range
    Rng rng(5);
    const size_t nproj = (size_t) 18528 * kEmbd;
    std::vector<uint16_t> hw(nproj);
    for (auto& v : hw) v = (uint16_t) (0x3c00 + (rng.u32() & 0x03ff)) ^ (uint16_t) ((rng.u32() & 1) << 15);
    uint16_t* W;
    CK(cudaMalloc(&W, nproj * 2));
    CK(cudaMemcpy(W, hw.data(), nproj * 2, cudaMemcpyHostToDevice));
    const uint16_t* wq = W;
    const uint16_t* wk = wq + (size_t) kGdpQ * kEmbd;
    const uint16_t* wv = wk + (size_t) kGdpK * kEmbd;
    const uint16_t* wz = wv + (size_t) kGdpV * kEmbd;
    const uint16_t* wa = wz + (size_t) 1536 * kEmbd;
    const uint16_t* wb = wa + (size_t) 24 * kEmbd;
    uint8_t *Q, *E8;   // MXFP8 view: reuse the BF16 bytes as codes, scale bytes in range
    CK(cudaMalloc(&Q, (size_t) 9216 * kEmbd));
    CK(cudaMemcpy(Q, hw.data(), (size_t) 9216 * kEmbd, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&E8, (size_t) 9216 * kEmbd / 32));
    CK(cudaMemset(E8, 120, (size_t) 9216 * kEmbd / 32));
    std::vector<float> hx(4 * kEmbd);
    for (auto& v : hx) v = rng.normal();
    float *x, *raw, *beta, *z, *alpha, *y, *y0;
    CK(cudaMalloc(&x, hx.size() * 4));
    CK(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&raw, 4 * kGdpCh * 4)); CK(cudaMalloc(&beta, 4 * 72 * 4)); CK(cudaMalloc(&z, 4 * 1536 * 4));
    CK(cudaMalloc(&alpha, 4 * 24 * 4)); CK(cudaMalloc(&y, 4 * 9216 * 4)); CK(cudaMalloc(&y0, 4 * 9216 * 4));
    CK(cudaDeviceSynchronize());
    const char* cn[8] = {"R4P0X0", "R4P0X1", "R4P1X0", "R4P1X1", "R8P0X0", "R8P0X1", "R8P1X0", "R8P1X1"};
    auto setcfg = [&](int e4, int T, int c) { nc_gemv_set_config(pascal, e4, T, (c & 4) ? 8 : 4, (c >> 1) & 1, c & 1); };
    int best_cfg[2][4];
    double best_gbs[2][4];
    // ---- (1) GDP projections, BF16, nc_gemv_multi
    for (int T = 1; T <= 4; ++T) {
        double score[8] = {};
        std::printf("gdp proj BF16 T=%d (GB/s per heads; %% of probe)\n", T);
        for (int nh : {6, 8, 10, 12, 14, 16, 24}) {
            nc_gemv_seg sg[16];
            const int n = nc_gdp_proj_segs(0, nh, wq, wk, wv, wb, wz, wa, raw, beta, z, alpha, sg);
            const double bytes = 2.0 * kEmbd * nh * (kGdpDk + kGdpR * (kGdpDk + kGdpDv) + kGdpDv + 1 + kGdpR);
            std::vector<float> ref;
            std::printf("  heads %2d:", nh);
            for (int c = 0; c < 8; ++c) {
                setcfg(0, T, c);
                CK(cudaMemset(raw, 0, 4 * kGdpCh * 4));
                auto run = [&] { CK(nc_gemv_multi(NC_W_BF16, sg, n, kEmbd, x, kEmbd, T, 0)); };
                run();
                CK(cudaDeviceSynchronize());
                std::vector<float> got((size_t) T * kGdpCh);
                CK(cudaMemcpy(got.data(), raw, got.size() * 4, cudaMemcpyDeviceToHost));
                if (c == 0) ref = got;
                else if (std::memcmp(got.data(), ref.data(), got.size() * 4)) {
                    std::printf(" [%s NOT BIT-IDENTICAL]", cn[c]);
                    ++g_fail;
                }
                const float ms = time_ms(run, iters);
                const double gbs = bytes / (ms * 1e-3) / 1e9;
                score[c] += gbs * nh;   // weight the larger shapes
                std::printf(" %s %5.0f(%3.0f%%)", cn[c], gbs, 100 * gbs / peak);
            }
            std::printf("\n");
        }
        int b = 0;
        for (int c = 1; c < 8; ++c)
            if (score[c] > score[b]) b = c;
        best_cfg[0][T - 1] = b;
        best_gbs[0][T - 1] = score[b];
    }
    // ---- (2) plain matrices: BF16 and MXFP8
    for (int e4 = 0; e4 < 2; ++e4)
        for (int T = 1; T <= 4; ++T) {
            double score[8] = {};
            std::printf("plain %s T=%d:", e4 ? "MXFP8" : "BF16 ", T);
            for (int rows : {3072, 9216}) {
                std::vector<float> ref;
                std::printf("  [%d x 3072]", rows);
                for (int c = 0; c < 8; ++c) {
                    setcfg(e4, T, c);
                    auto run = [&] {
                        CK(e4 ? nc_gemv_ex(NC_W_E4M3_E8, Q, E8, kEmbd, rows, kEmbd, nullptr, x, kEmbd, T, y, rows, 0, 0)
                              : nc_gemv_ex(NC_W_BF16, W, nullptr, kEmbd, rows, kEmbd, nullptr, x, kEmbd, T, y, rows, 0, 0));
                    };
                    run();
                    CK(cudaDeviceSynchronize());
                    std::vector<float> got((size_t) T * rows);
                    CK(cudaMemcpy(got.data(), y, got.size() * 4, cudaMemcpyDeviceToHost));
                    if (c == 0) ref = got;
                    else if (std::memcmp(got.data(), ref.data(), got.size() * 4)) {
                        std::printf(" [%s NOT BIT-IDENTICAL]", cn[c]);
                        ++g_fail;
                    }
                    const float ms = time_ms(run, iters);
                    const double bytes = (double) rows * kEmbd * (e4 ? 1.03125 : 2.0);
                    const double gbs = bytes / (ms * 1e-3) / 1e9;
                    score[c] += gbs;
                    std::printf(" %s %3.0f%%", cn[c], 100 * gbs / peak);
                }
            }
            std::printf("\n");
            if (e4) {
                int b = 0;
                for (int c = 1; c < 8; ++c)
                    if (score[c] > score[b]) b = c;
                best_cfg[1][T - 1] = b;
                best_gbs[1][T - 1] = score[b] / 2;
            }
        }
    // ---- (2b) the vocab-parallel head shard (BF16, 128512 x 3072; the engine's P40 share)
    {
        const int rows = 128512;
        uint16_t* H;
        CK(cudaMalloc(&H, (size_t) rows * kEmbd * 2));
        CK(cudaMemset(H, 0x3c, (size_t) rows * kEmbd * 2));
        float* yh;
        CK(cudaMalloc(&yh, (size_t) 4 * rows * 4));
        for (int T = 1; T <= 4; ++T) {
            std::printf("head shard BF16 %d x 3072 T=%d:", rows, T);
            float best = 1e30f;
            int bc = 0;
            for (int c = 0; c < 8; ++c) {
                setcfg(0, T, c);
                const float ms = time_ms([&] { CK(nc_gemv_ex(NC_W_BF16, H, nullptr, kEmbd, rows, kEmbd, nullptr, x, kEmbd, T, yh, rows, 0, 0)); },
                                         std::max(5, iters / 3));
                if (ms < best) { best = ms; bc = c; }
                std::printf(" %s %.0fus(%2.0f%%)", cn[c], ms * 1e3, 100.0 * rows * kEmbd * 2 / (ms * 1e-3) / 1e9 / peak);
            }
            std::printf("  -> best %s\n", cn[bc]);
        }
        // restore the projection winners for the tables below
        for (int T = 1; T <= 4; ++T) setcfg(0, T, best_cfg[0][T - 1]);
        cudaFree(H);
        cudaFree(yh);
    }
    // ---- (3) wo head-fold
    for (int T = 1; T <= 4; ++T) {
        std::printf("wo headfold T=%d:", T);
        for (int nh : {8, 10, 14, 24}) {
            auto run = [&] { CK(nc_gemv_headfold_bf16(W, 1536, kEmbd, nh, x, 1536, T, nullptr, 0, y, kEmbd, 0)); };
            const float ms = time_ms(run, iters);
            const double gbs = 2.0 * kEmbd * nh * 64 / (ms * 1e-3) / 1e9;
            std::printf("  heads %2d %5.1f us %3.0f%%", nh, ms * 1e3, 100 * gbs / peak);
        }
        std::printf("\n");
    }
    std::printf("best tile per T (GDP proj BF16 / plain MXFP8):\n");
    for (int T = 1; T <= 4; ++T)
        std::printf("  T=%d  BF16 %s (%.0f GB/s weighted)   E4M3 %s (%.0f GB/s)\n", T, cn[best_cfg[0][T - 1]],
                    best_gbs[0][T - 1] / (6 + 8 + 10 + 12 + 14 + 16 + 24), cn[best_cfg[1][T - 1]], best_gbs[1][T - 1]);
    std::printf("export NC_GEMV_TABLE_%d_0=", pascal);
    for (int T = 0; T < 4; ++T) {
        const int c = best_cfg[0][T];
        std::printf("%d,%d,%d%s", (c & 4) ? 8 : 4, (c >> 1) & 1, c & 1, T < 3 ? "/" : "\n");
    }
    std::printf("export NC_GEMV_TABLE_%d_1=", pascal);
    for (int T = 0; T < 4; ++T) {
        const int c = best_cfg[1][T];
        std::printf("%d,%d,%d%s", (c & 4) ? 8 : 4, (c >> 1) & 1, c & 1, T < 3 ? "/" : "\n");
    }
    std::printf("table line for nc_gemv.cu g_cfg[%d]: BF16 {", pascal);
    for (int T = 0; T < 4; ++T) {
        const int c = best_cfg[0][T];
        std::printf("{%d, %d, %d}%s", (c & 4) ? 8 : 4, (c >> 1) & 1, c & 1, T < 3 ? ", " : "}");
    }
    std::printf("  E4M3 {");
    for (int T = 0; T < 4; ++T) {
        const int c = best_cfg[1][T];
        std::printf("{%d, %d, %d}%s", (c & 4) ? 8 : 4, (c >> 1) & 1, c & 1, T < 3 ? ", " : "}\n");
    }
    std::printf(g_fail ? "GEMV SWEEP: %d BIT-IDENTITY FAILURES\n" : "GEMV SWEEP: every tile bit-identical\n", g_fail);
    return g_fail ? 1 : 0;
}
