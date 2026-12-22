// Host <-> device PCIe bandwidth probe (pinned + pageable) and GPU0 <-> GPU1
// peer-to-peer capability & copy bandwidth check.
//
// Build: make pcie-bench   (or: nvcc -O2 -gencode arch=compute_61,code=sm_61 -gencode arch=compute_86,code=sm_86 -o pcie-bench pcie-bench.cu)
// Usage: ./pcie-bench [--size-mib 256] [--reps 20]
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

#define CK(x)                                                                         \
    do {                                                                              \
        cudaError_t e_ = (x);                                                         \
        if (e_ != cudaSuccess) {                                                      \
            std::fprintf(stderr, "CUDA error %s at line %d\n",                        \
                         cudaGetErrorString(e_), __LINE__);                           \
            return 1;                                                                 \
        }                                                                             \
    } while (0)

static float timed_copy(void* dst, const void* src, size_t n, int reps, cudaMemcpyKind kind) {
    cudaEvent_t a = nullptr, b = nullptr;
    if (cudaEventCreate(&a) != cudaSuccess || cudaEventCreate(&b) != cudaSuccess) {
        if (a) cudaEventDestroy(a);
        return -1.0f;
    }
    if (cudaMemcpy(dst, src, n, kind) != cudaSuccess) {
        cudaEventDestroy(a);
        cudaEventDestroy(b);
        return -1.0f;
    }
    cudaEventRecord(a);
    for (int i = 0; i < reps; ++i) {
        if (cudaMemcpy(dst, src, n, kind) != cudaSuccess) {
            cudaEventDestroy(a);
            cudaEventDestroy(b);
            return -1.0f;
        }
    }
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return ms > 0.0f ? (float) ((double) n * reps / (ms / 1e3) / 1e9) : -1.0f;
}

int main(int argc, char** argv) {
    size_t size_mib = 256;
    int reps = 20;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--size-mib") == 0 && i + 1 < argc) {
            size_mib = (size_t) std::strtoull(argv[++i], nullptr, 10);
        } else if (std::strcmp(argv[i], "--reps") == 0 && i + 1 < argc) {
            reps = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) {
            std::printf("Usage: %s [--size-mib N] [--reps R]\n", argv[0]);
            return 0;
        }
    }
    if (size_mib == 0 || reps <= 0) {
        std::fprintf(stderr, "error: --size-mib and --reps must be positive\n");
        return 2;
    }
    const size_t sz = size_mib << 20;
    int n = 0;
    CK(cudaGetDeviceCount(&n));
    void* pin = nullptr;
    CK(cudaMallocHost(&pin, sz));
    void* pg = std::malloc(sz);
    if (!pg) {
        cudaFreeHost(pin);
        std::fprintf(stderr, "error: malloc(%zu) failed\n", sz);
        return 1;
    }
    std::memset(pin, 1, sz);
    std::memset(pg, 1, sz);

    for (int g = 0; g < n; ++g) {
        cudaDeviceProp prop{};
        CK(cudaGetDeviceProperties(&prop, g));
        CK(cudaSetDevice(g));
        void* d = nullptr;
        CK(cudaMalloc(&d, sz));
        const float h2d_pin = timed_copy(d, pin, sz, reps, cudaMemcpyHostToDevice);
        const float d2h_pin = timed_copy(pin, d, sz, reps, cudaMemcpyDeviceToHost);
        const float h2d_pg = timed_copy(d, pg, sz, reps, cudaMemcpyHostToDevice);
        const float d2h_pg = timed_copy(pg, d, sz, reps, cudaMemcpyDeviceToHost);
        std::printf("gpu=%d name=\"%s\" H2D_pinned_GBps=%.2f D2H_pinned_GBps=%.2f "
                    "H2D_pageable_GBps=%.2f D2H_pageable_GBps=%.2f\n",
                    g, prop.name, h2d_pin, d2h_pin, h2d_pg, d2h_pg);
        cudaFree(d);
    }

    if (n >= 2) {
        int a01 = 0, a10 = 0;
        CK(cudaDeviceCanAccessPeer(&a01, 0, 1));
        CK(cudaDeviceCanAccessPeer(&a10, 1, 0));
        void *d0 = nullptr, *d1 = nullptr;
        CK(cudaSetDevice(0));
        CK(cudaMalloc(&d0, sz));
        CK(cudaSetDevice(1));
        CK(cudaMalloc(&d1, sz));
        CK(cudaSetDevice(0));
        if (a01) {
            cudaError_t pe = cudaDeviceEnablePeerAccess(1, 0);
            if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) CK(pe);
        }
        cudaEvent_t a = nullptr, b = nullptr;
        CK(cudaEventCreate(&a));
        CK(cudaEventCreate(&b));
        CK(cudaMemcpyPeer(d1, 1, d0, 0, sz));
        cudaEventRecord(a);
        for (int i = 0; i < reps; ++i) CK(cudaMemcpyPeer(d1, 1, d0, 0, sz));
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, a, b);
        const float bw = ms > 0.0f ? (float) ((double) sz * reps / (ms / 1e3) / 1e9) : -1.0f;
        std::printf("peer_access_0to1=%d peer_access_1to0=%d memcpyPeer_0to1_GBps=%.2f\n", a01, a10, bw);
        cudaEventDestroy(a);
        cudaEventDestroy(b);
        cudaSetDevice(0);
        cudaFree(d0);
        cudaSetDevice(1);
        cudaFree(d1);
    }

    std::free(pg);
    cudaFreeHost(pin);
    return 0;
}
