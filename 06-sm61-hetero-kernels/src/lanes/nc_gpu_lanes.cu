// lanes/nc_gpu_lanes.cu - flags, the input mirror and the helper (P40) lane (see the header).
#include <cuda.h>

#include <cstring>
#include <new>

#include "lanes/nc_gpu_lanes.cuh"

namespace {
using namespace nc;

struct DevGuard {   // restore the caller's current device
    int prev = 0;
    explicit DevGuard(int d) {
        cudaGetDevice(&prev);
        if (d != prev) cudaSetDevice(d);
    }
    ~DevGuard() { cudaSetDevice(prev); }
};

__global__ void signal_kernel(uint32_t* f, uint32_t v) {
    __threadfence_system();
    *(volatile uint32_t*) f = v;
    __threadfence_system();
}
__global__ void wait_kernel(const uint32_t* f, uint32_t v) {
    const long long t0 = clock64();
    while ((int32_t) (*(const volatile uint32_t*) f - v) < 0)
        if (clock64() - t0 > 3000000000ll) break;   // ~2 s: never hang the device
}

// inputs block: x [maxT][768] | ids [maxT][10] | w [maxT][10]
inline size_t in_bytes(int maxT) { return (size_t) maxT * (kLatent + 2 * kMoeTopK) * 4; }
// outputs block: cov [64 B] | Y [maxT][10][768]
constexpr size_t kCovPad = 64;
inline size_t out_bytes(int T) { return kCovPad + (size_t) T * kMoeTopK * kLatent * 4; }

__global__ void publish_kernel(float* __restrict__ dx, int32_t* __restrict__ dids, float* __restrict__ dw,
                               const float* __restrict__ x, const int32_t* __restrict__ ids, const float* __restrict__ w,
                               int T, uint32_t* flag, uint32_t seq) {
    for (int i = threadIdx.x; i < T * kLatent; i += blockDim.x) dx[i] = x[i];
    for (int i = threadIdx.x; i < T * kMoeTopK; i += blockDim.x) {
        dids[i] = ids[i];
        dw[i] = w[i];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        *(volatile uint32_t*) flag = seq;
        __threadfence_system();
    }
}
__global__ void zero_kernel(uint8_t* p, int n) {
    if ((int) threadIdx.x < n) p[threadIdx.x] = 0;
}
// MAPPED helper prologue: the window's x rows + ids + w from the mapped mirror (only T rows of x), cov zeroed, then the
// item list (as nc_mx_build_items) - one launch on the P40 instead of three. Round 13: 16-byte mapped reads (a quarter of
// the PCIe round trips) and the T x 10 table lookups issued in parallel into shared memory; thread 0 only dedups in
// shared memory, in the same first-use order (same item list, same bits). 60 -> ~10 us per MoE layer on the P40.
__global__ void helper_prologue_kernel(uint32_t* __restrict__ d_in, const uint32_t* __restrict__ mir, size_t words,
                                       size_t x_words, int max_T, int T, const uint8_t* const* __restrict__ table,
                                       nc_gpu_mx_item* __restrict__ items, int* __restrict__ n_out, uint8_t* __restrict__ cov) {
    __shared__ const uint8_t* sp[kMaxT * kMoeTopK];
    __shared__ int32_t sid[kMaxT * kMoeTopK];
    __shared__ float sw[kMaxT * kMoeTopK];
    const size_t xw_all = (size_t) max_T * kLatent;
    // words, x_words and xw_all are multiples of 4 (in_bytes = max_T x 3152 B): copy in uint4
    for (size_t i = threadIdx.x; i < words / 4; i += blockDim.x)
        if (4 * i < x_words || 4 * i >= xw_all) ((uint4*) d_in)[i] = ((const uint4*) mir)[i];   // skip the unused x rows
    if (threadIdx.x < kCovPad) cov[threadIdx.x] = 0;
    __syncthreads();
    const int32_t* ids = (const int32_t*) (d_in + xw_all);
    const float* w = (const float*) (d_in + xw_all + (size_t) max_T * kMoeTopK);
    const int np = T * kMoeTopK;
    if ((int) threadIdx.x < np) {
        const int32_t eid = ids[threadIdx.x];
        sid[threadIdx.x] = eid;
        sw[threadIdx.x] = w[threadIdx.x];
        sp[threadIdx.x] = (eid >= 0) ? table[eid] : nullptr;
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    int n = 0;
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < kMoeTopK; ++k) {
            const uint8_t* p = sp[t * kMoeTopK + k];
            if (!p) continue;
            int i = 0;
            while (i < n && items[i].expert != p) ++i;
            if (i == n) {
                items[n].expert = p;
                items[n].mask = 0;
                for (int u = 0; u < 4; ++u) {
                    items[n].weight[u] = 0.0f;
                    items[n].slot[u] = 0;
                }
                ++n;
            }
            items[i].mask |= 1u << t;
            items[i].weight[t] = sw[t * kMoeTopK + k];
            items[i].slot[t] = (uint8_t) k;
        }
    *n_out = n;
    (void) sid;
}
__global__ void copy_words_kernel(uint32_t* __restrict__ dst, const uint32_t* __restrict__ src, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        dst[i] = src[i];
}

typedef CUresult (*PfnWait)(CUstream, CUdeviceptr, cuuint32_t, unsigned int);
PfnWait wait_fn() {
    static PfnWait fn = [] {
        void* p = nullptr;
        cudaDriverEntryPointQueryResult q;
#if CUDART_VERSION >= 12000
        if (cudaGetDriverEntryPoint("cuStreamWaitValue32", &p, cudaEnableDefault, &q) != cudaSuccess ||
            q != cudaDriverEntryPointSuccess)
            return (PfnWait) nullptr;
#else
        if (cudaGetDriverEntryPoint("cuStreamWaitValue32", &p, cudaEnableDefault) != cudaSuccess)
            return (PfnWait) nullptr;
        (void) q;
#endif
        return (PfnWait) p;
    }();
    return fn;
}
int g_memop_ok[16] = {0};   // per device: 0 unknown, 1 works, -1 failed

}  // namespace

struct nc_helper_lane {
    nc_helper_lane_cfg cfg{};
    int mode = NC_XFER_COPY;
    cudaStream_t sh = nullptr;
    cudaEvent_t e_in = nullptr, e_out = nullptr, t0 = nullptr, t1 = nullptr;
    uint8_t* d_in = nullptr;    // helper: inputs block
    uint8_t* d_out = nullptr;   // helper: outputs block
    uint8_t* h_out = nullptr;   // pinned mapped: outputs block
    uint8_t* l_out = nullptr;   // lead: outputs block
    nc_gpu_mx_item* d_items = nullptr;
    int* d_n = nullptr;
    void* d_scr = nullptr;
    int T_last = 0;
    bool timed = false;
};

extern "C" {

uint32_t* nc_flag_alloc(void) {
    void* p = nullptr;
    if (cudaHostAlloc(&p, 64, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) return nullptr;
    std::memset(p, 0, 64);
    return (uint32_t*) p;
}
void nc_flag_free(uint32_t* f) {
    if (f) cudaFreeHost(f);
}
cudaError_t nc_gpu_signal(uint32_t* flag, uint32_t value, cudaStream_t s) {
    signal_kernel<<<1, 1, 0, s>>>(flag, value);
    return cudaGetLastError();
}
cudaError_t nc_gpu_wait_geq(const uint32_t* flag, uint32_t value, cudaStream_t s, int* method) {
    int dev = 0;
    cudaGetDevice(&dev);
    PfnWait fn = wait_fn();
    if (fn && dev < 16 && g_memop_ok[dev] >= 0) {
        const CUresult r = fn((CUstream) s, (CUdeviceptr) (uintptr_t) flag, value, 0x0 /* CU_STREAM_WAIT_VALUE_GEQ */);
        if (r == CUDA_SUCCESS) {
            g_memop_ok[dev] = 1;
            if (method) *method = 1;
            return cudaSuccess;
        }
        g_memop_ok[dev] = -1;
    }
    wait_kernel<<<1, 1, 0, s>>>(flag, value);
    if (method) *method = 2;
    return cudaGetLastError();
}

nc_moe_mirror* nc_mirror_create(int max_T) {
    if (max_T < 1 || max_T > kMaxT) return nullptr;
    auto* m = new (std::nothrow) nc_moe_mirror{};
    if (!m) return nullptr;
    void* p = nullptr;
    if (cudaHostAlloc(&p, in_bytes(max_T), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        delete m;
        return nullptr;
    }
    std::memset(p, 0, in_bytes(max_T));
    m->x = (float*) p;
    m->ids = (int32_t*) (m->x + (size_t) max_T * kLatent);
    m->w = (float*) (m->ids + (size_t) max_T * kMoeTopK);
    m->flag = nc_flag_alloc();
    if (!m->flag) {
        cudaFreeHost(p);
        delete m;
        return nullptr;
    }
    m->max_T = max_T;
    return m;
}
void nc_mirror_destroy(nc_moe_mirror* m) {
    if (!m) return;
    cudaFreeHost(m->x);
    nc_flag_free(m->flag);
    delete m;
}
cudaError_t nc_mirror_publish(nc_moe_mirror* m, const float* d_x, const int32_t* d_ids, const float* d_w, int T, uint32_t seq,
                              cudaStream_t lead) {
    if (T < 1 || T > m->max_T) return cudaErrorInvalidValue;
    publish_kernel<<<1, 256, 0, lead>>>(m->x, m->ids, m->w, d_x, d_ids, d_w, T, m->flag, seq);
    return cudaGetLastError();
}

nc_helper_lane* nc_helper_lane_create(const nc_helper_lane_cfg* c) {
    if (!c) return nullptr;
    auto* L = new (std::nothrow) nc_helper_lane{};
    if (!L) return nullptr;
    L->cfg = *c;
    if (L->cfg.max_T <= 0) L->cfg.max_T = kMaxT;
    if (L->cfg.max_T > kMaxT) L->cfg.max_T = kMaxT;
    int p01 = 0, p10 = 0;
    cudaDeviceCanAccessPeer(&p01, c->dev_lead, c->dev_helper);
    cudaDeviceCanAccessPeer(&p10, c->dev_helper, c->dev_lead);
    L->mode = c->mode == NC_XFER_AUTO ? (p01 && p10 ? NC_XFER_P2P : NC_XFER_COPY) : c->mode;
    if (L->mode == NC_XFER_P2P && !(p01 && p10)) L->mode = NC_XFER_COPY;
    const int mt = L->cfg.max_T;
    bool ok = true;
    {
        DevGuard g(c->dev_lead);
        ok = ok && (cudaEventCreateWithFlags(&L->e_in, cudaEventDisableTiming) == cudaSuccess);
        ok = ok && (cudaMalloc(&L->l_out, out_bytes(mt)) == cudaSuccess);
        if (ok && L->mode == NC_XFER_P2P) {
            cudaError_t pe = cudaDeviceEnablePeerAccess(c->dev_helper, 0);
            if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) ok = false;
        }
    }
    if (ok) {
        DevGuard g(c->dev_helper);
        ok = ok && (cudaStreamCreateWithFlags(&L->sh, cudaStreamNonBlocking) == cudaSuccess);
        ok = ok && (cudaEventCreateWithFlags(&L->e_out, cudaEventDisableTiming) == cudaSuccess);
        ok = ok && (cudaEventCreate(&L->t0) == cudaSuccess);
        ok = ok && (cudaEventCreate(&L->t1) == cudaSuccess);
        ok = ok && (cudaMalloc(&L->d_in, in_bytes(mt)) == cudaSuccess);
        ok = ok && (cudaMalloc(&L->d_out, out_bytes(mt)) == cudaSuccess);
        ok = ok && (cudaMalloc(&L->d_items, sizeof(nc_gpu_mx_item) * mt * kMoeTopK) == cudaSuccess);
        ok = ok && (cudaMalloc(&L->d_n, sizeof(int)) == cudaSuccess);
        ok = ok && (cudaMalloc(&L->d_scr, nc_mx_gpu_scratch_bytes(mt * kMoeTopK)) == cudaSuccess);
        if (ok && L->mode == NC_XFER_P2P) {
            cudaError_t pe = cudaDeviceEnablePeerAccess(c->dev_lead, 0);
            if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) ok = false;
        }
    }
    if (ok) {
        ok = (cudaHostAlloc(&L->h_out, out_bytes(mt), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
    }
    if (!ok) {
        nc_helper_lane_destroy(L);
        return nullptr;
    }
    return L;
}

void nc_helper_lane_destroy(nc_helper_lane* L) {
    if (!L) return;
    {
        DevGuard g(L->cfg.dev_helper);
        if (L->sh) cudaStreamSynchronize(L->sh);
        if (L->d_in) cudaFree(L->d_in);
        if (L->d_out) cudaFree(L->d_out);
        if (L->d_items) cudaFree(L->d_items);
        if (L->d_n) cudaFree(L->d_n);
        if (L->d_scr) cudaFree(L->d_scr);
        if (L->e_out) cudaEventDestroy(L->e_out);
        if (L->t0) cudaEventDestroy(L->t0);
        if (L->t1) cudaEventDestroy(L->t1);
        if (L->sh) cudaStreamDestroy(L->sh);
    }
    {
        DevGuard g(L->cfg.dev_lead);
        if (L->l_out) cudaFree(L->l_out);
        if (L->e_in) cudaEventDestroy(L->e_in);
    }
    if (L->h_out) cudaFreeHost(L->h_out);
    delete L;
}

int nc_helper_lane_mode(const nc_helper_lane* L) { return L->mode; }

cudaError_t nc_helper_lane_send(nc_helper_lane* L, const nc_moe_mirror* m, int T, const uint8_t* const* d_table_helper,
                                cudaStream_t lead) {
    if (!L || !m || T < 1 || T > L->cfg.max_T || T > m->max_T || m->max_T > L->cfg.max_T) {
        return cudaErrorInvalidValue;
    }
    cudaError_t e;
    {
        DevGuard g(L->cfg.dev_lead);
        if ((e = cudaEventRecord(L->e_in, lead))) return e;
    }
    DevGuard g(L->cfg.dev_helper);
    cudaStreamWaitEvent(L->sh, L->e_in, 0);
    cudaEventRecord(L->t0, L->sh);
    const size_t ib = in_bytes(m->max_T);
    const float* x = (const float*) L->d_in;
    const int32_t* ids = (const int32_t*) (x + (size_t) m->max_T * kLatent);
    const float* w = (const float*) (ids + (size_t) m->max_T * kMoeTopK);
    uint8_t* out = L->mode == NC_XFER_MAPPED ? L->h_out : L->d_out;
    if (L->mode == NC_XFER_MAPPED) {
        // round 7: one prologue kernel (inputs from mapped memory, cov zeroed, item list built) instead of three
        helper_prologue_kernel<<<1, 256, 0, L->sh>>>((uint32_t*) L->d_in, (const uint32_t*) m->x, ib / 4, (size_t) T * kLatent,
                                                     m->max_T, T, d_table_helper, L->d_items, L->d_n, out);
    } else {
        cudaMemcpyAsync(L->d_in, m->x, ib, cudaMemcpyHostToDevice, L->sh);
        nc_mx_build_items_zero(ids, w, T, kMoeTopK, d_table_helper, L->d_items, L->d_n, out, (int) kCovPad, L->sh);
    }
    nc_mx_experts_gpu_slots(L->d_items, T * kMoeTopK, L->d_n, T, x, (float*) (out + kCovPad), out, L->d_scr, L->cfg.variant,
                            L->sh);
    if (L->mode == NC_XFER_COPY) cudaMemcpyAsync(L->h_out, L->d_out, out_bytes(T), cudaMemcpyDeviceToHost, L->sh);
    else if (L->mode == NC_XFER_P2P) cudaMemcpyPeerAsync(L->l_out, L->cfg.dev_lead, L->d_out, L->cfg.dev_helper, out_bytes(T), L->sh);
    cudaEventRecord(L->t1, L->sh);
    e = cudaEventRecord(L->e_out, L->sh);
    L->T_last = T;
    L->timed = true;
    return e ? e : cudaGetLastError();
}

cudaError_t nc_helper_lane_recv(nc_helper_lane* L, cudaStream_t lead, const float** y, const uint8_t** cov) {
    DevGuard g(L->cfg.dev_lead);
    cudaError_t e = cudaStreamWaitEvent(lead, L->e_out, 0);
    if (e) return e;
    const uint8_t* base = L->l_out;
    if (L->mode == NC_XFER_COPY) {
        if ((e = cudaMemcpyAsync(L->l_out, L->h_out, out_bytes(L->T_last), cudaMemcpyHostToDevice, lead))) return e;
    } else if (L->mode == NC_XFER_MAPPED) {
        base = L->h_out;
    }
    *cov = base;
    *y = (const float*) (base + kCovPad);
    return cudaSuccess;
}

float nc_helper_lane_last_ms(nc_helper_lane* L) {
    if (!L->timed || cudaEventQuery(L->t1) != cudaSuccess) return -1.0f;
    float ms = -1.0f;
    cudaEventElapsedTime(&ms, L->t0, L->t1);
    return ms;
}

}  // extern "C"
