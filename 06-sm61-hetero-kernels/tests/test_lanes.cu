// tests/test_lanes.cu - round 3 lane runtime on the real machine (needs 2 GPUs for the
// helper parts).  test_lanes [--lead 0] [--helper 1] [--iters 200]
//  1 topology (cudaDeviceCanAccessPeer)          2 GPU->CPU->GPU flag ping (cuStreamWaitValue32 or spin kernel)
//  3 per-layer transport round trip lead -> host -> helper -> host -> lead (no experts: pure latency), per mode, T=1/4
//  4 full overlapped MoE layer: lead experts + helper experts + CPU lane concurrently, bit-exact vs the all-CPU
//    reference, overlapped vs serialized wall time, per-lane times
#include <cuda_runtime.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include "../include/lanes/nc_cpu_lane.hpp"
#include "../include/lanes/nc_gpu_lanes.cuh"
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

struct Ev {
    cudaEvent_t a, b;
    Ev() { cudaEventCreate(&a); cudaEventCreate(&b); }
    float ms() { cudaEventSynchronize(b); float m; cudaEventElapsedTime(&m, a, b); return m; }
};

static void flag_ping(int lead, int iters) {
    CK(cudaSetDevice(lead));
    uint32_t* A = nc_flag_alloc();
    uint32_t* B = nc_flag_alloc();
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    std::atomic<bool> stop{false};
    std::thread echo([&] {
        uint32_t last = 0;
        while (!stop.load(std::memory_order_relaxed)) {
            const uint32_t a = *(volatile uint32_t*) A;
            if (a != last) {
                last = a;
                *(volatile uint32_t*) B = a;
            }
        }
    });
    int method = 0;
    Ev ev;
    cudaEventRecord(ev.a, s);
    for (int i = 1; i <= iters; ++i) {
        CK(nc_gpu_signal(A, (uint32_t) i, s));
        CK(nc_gpu_wait_geq(B, (uint32_t) i, s, &method));
    }
    cudaEventRecord(ev.b, s);
    const float ms = ev.ms();
    stop = true;
    echo.join();
    std::printf("flag ping GPU->CPU->GPU: %.1f us per round trip (wait method: %s)\n", ms * 1e3 / iters,
                method == 1 ? "cuStreamWaitValue32" : "spin kernel");
    cudaStreamDestroy(s);
    nc_flag_free(A);
    nc_flag_free(B);
}

struct Placement {
    int NE = 30;
    std::vector<uint8_t> gguf;
    std::vector<const uint8_t*> w1, w2;          // CPU-resident (set C)
    const uint8_t** d_table_lead = nullptr;     // lead device: set A
    const uint8_t** d_table_helper = nullptr;   // helper device: set B
    uint8_t* d_lead = nullptr;
    uint8_t* d_helper = nullptr;
    const uint8_t* W1(int e) const { return gguf.data() + (size_t) e * kExpertBytes; }
    void build(int lead, int helper, bool have_helper) {
        gguf.resize((size_t) NE * kExpertBytes);
        Rng r(21);
        for (int e = 0; e < NE; ++e) fill_mx_expert(r, gguf.data() + (size_t) e * kExpertBytes);
        w1.assign(NE, nullptr);
        w2.assign(NE, nullptr);
        std::vector<const uint8_t*> tl(NE, nullptr), th(NE, nullptr);
        std::vector<uint8_t> sp(kExpertBytes);
        CK(cudaSetDevice(lead));
        CK(cudaMalloc(&d_lead, (size_t) NE * kExpertBytes));
        if (have_helper) {
            CK(cudaSetDevice(helper));
            CK(cudaMalloc(&d_helper, (size_t) NE * kExpertBytes));
        }
        for (int e = 0; e < NE; ++e) {
            const int owner = have_helper ? e % 3 : (e % 3 == 1 ? 0 : e % 3);   // 0 lead, 1 helper, 2 CPU
            if (owner == 2) {
                w1[e] = W1(e);
                w2[e] = W1(e) + kW1Bytes;
                continue;
            }
            nc_mx_repack_expert(W1(e), W1(e) + kW1Bytes, sp.data());
            uint8_t* dst = (owner == 0 ? d_lead : d_helper) + (size_t) e * kExpertBytes;
            CK(cudaSetDevice(owner == 0 ? lead : helper));
            CK(cudaMemcpy(dst, sp.data(), kExpertBytes, cudaMemcpyHostToDevice));
            (owner == 0 ? tl : th)[e] = dst;
        }
        CK(cudaSetDevice(lead));
        CK(cudaMalloc(&d_table_lead, NE * sizeof(void*)));
        CK(cudaMemcpy(d_table_lead, tl.data(), NE * sizeof(void*), cudaMemcpyHostToDevice));
        if (have_helper) {
            CK(cudaSetDevice(helper));
            CK(cudaMalloc(&d_table_helper, NE * sizeof(void*)));
            CK(cudaMemcpy(d_table_helper, th.data(), NE * sizeof(void*), cudaMemcpyHostToDevice));
        }
        CK(cudaSetDevice(lead));
        CK(cudaDeviceSynchronize());
        if (have_helper) { CK(cudaSetDevice(helper)); CK(cudaDeviceSynchronize()); CK(cudaSetDevice(lead)); }
    }
};

static void routing(Rng& r, int T, int NE, std::vector<int32_t>& ids, std::vector<float>& w) {
    ids.assign(T * kMoeTopK, 0);
    w.assign(T * kMoeTopK, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < kMoeTopK;) {
            const int e = t > 0 && k < 4 ? ids[k * 2] : (int) (r.u32() % NE);   // overlap with token 0
            bool dup = false;
            for (int j = 0; j < k; ++j) dup |= ids[t * kMoeTopK + j] == e;
            if (!dup) ids[t * kMoeTopK + k++] = e;
        }
        float s = 0;
        for (int k = 0; k < kMoeTopK; ++k) s += (w[t * kMoeTopK + k] = 0.05f + r.uniform());
        for (int k = 0; k < kMoeTopK; ++k) w[t * kMoeTopK + k] *= 3.16f / s;
    }
}

// one MoE layer, all lanes; overlap = the CPU gate opens with the publish (else after the helper returned)
struct LayerRig {
    int lead, helper, T;
    bool have_helper;
    Placement* P;
    nc_moe_mirror* mir;
    nc_helper_lane* HL = nullptr;
    nc_cpu_lane* CL;
    cudaStream_t s;
    float *d_x, *d_w, *d_nw, *d_out, *d_Y0;
    int32_t* d_ids;
    uint8_t* d_cov0;
    nc_gpu_mx_item* d_items;
    int* d_n;
    int* d_err;
    void* d_scr;
    float* cpuY[2];
    uint8_t* cpuC[2];
    uint32_t *cpu_gate, *cpu_done;
    uint32_t seq = 0;

    void enqueue(bool overlap) {
        ++seq;
        const int b = seq & 1;
        nc_lane_window w{T, P ? mir->x : nullptr, mir->ids, P->w1.data(), P->w2.data(), P->NE, cpuY[b], cpuC[b], cpu_gate, seq,
                         cpu_done, seq};
        nc_cpu_lane_submit(CL, &w);
        CK(nc_mirror_publish(mir, d_x, d_ids, d_w, T, seq, s));
        if (overlap) CK(nc_gpu_signal(cpu_gate, seq, s));
        if (have_helper) CK(nc_helper_lane_send(HL, mir, T, P->d_table_helper, s));
        CK(cudaMemsetAsync(d_cov0, 0, kMoeTopK * kMaxT, s));
        CK(nc_mx_build_items(d_ids, d_w, T, kMoeTopK, P->d_table_lead, d_items, d_n, s));
        CK(nc_mx_experts_gpu_slots(d_items, T * kMoeTopK, d_n, T, d_x, d_Y0, d_cov0, d_scr, -1, s));
        nc_moe_lanes L{};
        L.y[0] = d_Y0;
        L.cov[0] = d_cov0;
        L.n = 1;
        if (have_helper) {
            CK(nc_helper_lane_recv(HL, s, &L.y[1], &L.cov[1]));
            L.n = 2;
        }
        if (!overlap) CK(nc_gpu_signal(cpu_gate, seq, s));
        CK(nc_gpu_wait_geq(cpu_done, seq, s, nullptr));
        L.y[L.n] = cpuY[b];
        L.cov[L.n] = cpuC[b];
        L.n++;
        CK(nc_moe_combine_norm_gpu(L, d_w, d_nw, 1e-5f, T, d_out, nullptr, d_err, s));
    }
};

static void full_layer(int lead, int helper, bool have_helper, int mode, int T, int iters, Placement& P) {
    CK(cudaSetDevice(lead));
    Rng r(1000 + T);
    std::vector<int32_t> ids;
    std::vector<float> w, x(T * kLatent), nw(kLatent);
    routing(r, T, P.NE, ids, w);
    for (auto& v : x) v = r.normal();
    for (auto& v : nw) v = 1 + 0.1f * r.normal();
    LayerRig R{};
    R.lead = lead; R.helper = helper; R.T = T; R.have_helper = have_helper; R.P = &P;
    R.mir = nc_mirror_create(kMaxT);
    nc_cpu_lane_cfg cc{};
    cc.n_workers = 9;
    cc.cpus = "0-15";
    R.CL = nc_cpu_lane_create(&cc);
    if (have_helper) {
        nc_helper_lane_cfg hc{lead, helper, mode, kMaxT, -1};
        R.HL = nc_helper_lane_create(&hc);
        mode = nc_helper_lane_mode(R.HL);
    }
    CK(cudaSetDevice(lead));
    CK(cudaStreamCreateWithFlags(&R.s, cudaStreamNonBlocking));
    CK(cudaMalloc(&R.d_x, x.size() * 4)); CK(cudaMalloc(&R.d_w, w.size() * 4)); CK(cudaMalloc(&R.d_nw, kLatent * 4));
    CK(cudaMalloc(&R.d_out, T * kLatent * 4)); CK(cudaMalloc(&R.d_Y0, (size_t) kMaxT * kMoeTopK * kLatent * 4));
    CK(cudaMalloc(&R.d_ids, ids.size() * 4)); CK(cudaMalloc(&R.d_cov0, kMaxT * kMoeTopK));
    CK(cudaMalloc(&R.d_items, sizeof(nc_gpu_mx_item) * kMaxT * kMoeTopK)); CK(cudaMalloc(&R.d_n, 4)); CK(cudaMalloc(&R.d_err, 4));
    CK(cudaMalloc(&R.d_scr, nc_mx_gpu_scratch_bytes(kMaxT * kMoeTopK)));
    CK(cudaMemcpy(R.d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(R.d_w, w.data(), w.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(R.d_nw, nw.data(), kLatent * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(R.d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(R.d_err, 0, 4));
    for (int b = 0; b < 2; ++b) {
        CK(cudaHostAlloc(&R.cpuY[b], (size_t) kMaxT * kMoeTopK * kLatent * 4, cudaHostAllocMapped | cudaHostAllocPortable));
        CK(cudaHostAlloc(&R.cpuC[b], 64, cudaHostAllocMapped | cudaHostAllocPortable));
    }
    CK(cudaDeviceSynchronize());   // setup copies land before the non-blocking stream starts
    R.cpu_gate = nc_flag_alloc();
    R.cpu_done = nc_flag_alloc();
    // reference: every expert on the CPU
    std::vector<float> Yr((size_t) T * kMoeTopK * kLatent, 0.0f), ref(T * kLatent);
    std::vector<uint8_t> Cr(T * kMoeTopK, 0);
    {
        std::vector<nc_mx_item> it;
        for (int t = 0; t < T; ++t)
            for (int k = 0; k < kMoeTopK; ++k) {
                const int e = ids[t * kMoeTopK + k];
                nc_mx_item* f = nullptr;
                for (auto& m : it) if (m.w1 == P.W1(e)) f = &m;
                if (!f) {
                    nc_mx_item m{};
                    m.w1 = P.W1(e); m.w2 = P.W1(e) + kW1Bytes; m.x = x.data(); m.yslots = Yr.data(); m.cov = Cr.data();
                    it.push_back(m);
                    f = &it.back();
                }
                f->mask |= 1u << t;
                f->slot[t] = (uint8_t) k;
            }
        nc_mx_ref_items(it.data(), (int) it.size(), T);
        nc_moe_lanes L{};
        L.n = 1; L.y[0] = Yr.data(); L.cov[0] = Cr.data();
        nc_moe_combine_norm_ref(L, w.data(), nw.data(), 1e-5f, T, ref.data(), nullptr);
    }
    const char* mn = !have_helper ? "no helper" : mode == NC_XFER_COPY ? "COPY" : mode == NC_XFER_MAPPED ? "MAPPED" : "P2P";
    for (int overlap = 1; overlap >= 0; --overlap) {
        R.enqueue(overlap);   // warm-up + check
        CK(cudaStreamSynchronize(R.s));
        std::vector<float> got(T * kLatent);
        CK(cudaMemcpy(got.data(), R.d_out, got.size() * 4, cudaMemcpyDeviceToHost));
        int err = 0;
        CK(cudaMemcpy(&err, R.d_err, 4, cudaMemcpyDeviceToHost));
        const bool exact = std::memcmp(got.data(), ref.data(), got.size() * 4) == 0;
        Ev ev;
        cudaEventRecord(ev.a, R.s);
        double cpu_us = 0, hel_ms = 0;
        int hel_n = 0;
        for (int i = 0; i < iters; ++i) {
            R.enqueue(overlap);
            nc_cpu_lane_stats st;
            nc_cpu_lane_stats_last(R.CL, &st);   // the previous window's (complete: submit waited for it)
            cpu_us += st.us_prep + st.us_phase1 + st.us_phase2 + st.us_combine;
            if (R.HL) {
                const float h = nc_helper_lane_last_ms(R.HL);
                if (h >= 0) { hel_ms += h; ++hel_n; }
            }
        }
        cudaEventRecord(ev.b, R.s);
        const float ms = ev.ms() / iters;
        std::printf("layer T=%d %-9s %-10s: %s (audit errs %d) | %.1f us/layer | CPU lane compute %.1f us | helper %.1f us\n", T,
                    mn, overlap ? "overlapped" : "serialized", exact ? "BIT-EXACT vs all-CPU ref" : "MISMATCH", err, ms * 1e3,
                    cpu_us / iters, hel_n ? hel_ms * 1e3 / hel_n : -1.0);
        if (!exact || err) ++g_fail;
    }
    // lead experts alone, for reference
    {
        Ev ev;
        cudaEventRecord(ev.a, R.s);
        for (int i = 0; i < iters; ++i) {
            CK(nc_mx_build_items(R.d_ids, R.d_w, T, kMoeTopK, P.d_table_lead, R.d_items, R.d_n, R.s));
            CK(nc_mx_experts_gpu_slots(R.d_items, T * kMoeTopK, R.d_n, T, R.d_x, R.d_Y0, R.d_cov0, R.d_scr, -1, R.s));
        }
        cudaEventRecord(ev.b, R.s);
        std::printf("layer T=%d lead experts alone: %.1f us\n", T, ev.ms() * 1e3 / iters);
    }
    CK(cudaStreamSynchronize(R.s));
    nc_cpu_lane_destroy(R.CL);
    if (R.HL) nc_helper_lane_destroy(R.HL);
    nc_mirror_destroy(R.mir);
    for (void* p : {(void*) R.d_x, (void*) R.d_w, (void*) R.d_nw, (void*) R.d_out, (void*) R.d_Y0, (void*) R.d_ids, (void*) R.d_cov0,
                    (void*) R.d_items, (void*) R.d_n, (void*) R.d_err, R.d_scr})
        cudaFree(p);
    for (int b = 0; b < 2; ++b) { cudaFreeHost(R.cpuY[b]); cudaFreeHost(R.cpuC[b]); }
    nc_flag_free(R.cpu_gate);
    nc_flag_free(R.cpu_done);
    cudaStreamDestroy(R.s);
}

// transport only: the helper owns nothing; lead publish -> helper -> lead recv -> a dependent combine-sized read
static void transport(int lead, int helper, int mode, int T, int iters) {
    nc_helper_lane_cfg hc{lead, helper, mode, kMaxT, -1};
    nc_helper_lane* HL = nc_helper_lane_create(&hc);
    const int m = nc_helper_lane_mode(HL);
    nc_moe_mirror* mir = nc_mirror_create(kMaxT);
    CK(cudaSetDevice(helper));
    const uint8_t** d_th;
    CK(cudaMalloc(&d_th, 512 * sizeof(void*)));
    CK(cudaMemset(d_th, 0, 512 * sizeof(void*)));
    CK(cudaSetDevice(lead));
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    float *d_x, *d_w;
    int32_t* d_ids;
    CK(cudaMalloc(&d_x, kMaxT * kLatent * 4)); CK(cudaMalloc(&d_w, kMaxT * kMoeTopK * 4)); CK(cudaMalloc(&d_ids, kMaxT * kMoeTopK * 4));
    CK(cudaMemset(d_x, 0, kMaxT * kLatent * 4)); CK(cudaMemset(d_w, 0, kMaxT * kMoeTopK * 4)); CK(cudaMemset(d_ids, 0, kMaxT * kMoeTopK * 4));
    CK(cudaDeviceSynchronize());
    float* d_sink;
    CK(cudaMalloc(&d_sink, (size_t) kMaxT * kMoeTopK * kLatent * 4));
    Ev ev;
    for (int w = 0; w < 2; ++w) {
        if (w == 1) cudaEventRecord(ev.a, s);
        for (int i = 0; i < (w ? iters : 5); ++i) {
            CK(nc_mirror_publish(mir, d_x, d_ids, d_w, T, (uint32_t) i + 1, s));
            CK(nc_helper_lane_send(HL, mir, T, d_th, s));
            const float* y;
            const uint8_t* c;
            CK(nc_helper_lane_recv(HL, s, &y, &c));
            CK(cudaMemcpyAsync(d_sink, y, (size_t) T * kMoeTopK * kLatent * 4, cudaMemcpyDefault, s));   // consume the payload
        }
    }
    cudaEventRecord(ev.b, s);
    const float ms = ev.ms() / iters;
    std::printf("transport T=%d %-6s: lead->host->helper->host->lead %.1f us per layer (payload in %zu B, out %zu B)\n", T,
                m == NC_XFER_COPY ? "COPY" : m == NC_XFER_MAPPED ? "MAPPED" : "P2P", ms * 1e3,
                (size_t) T * (kLatent + 2 * kMoeTopK) * 4, (size_t) 64 + (size_t) T * kMoeTopK * kLatent * 4);
    cudaStreamSynchronize(s);
    nc_helper_lane_destroy(HL);
    nc_mirror_destroy(mir);
    cudaFree(d_x); cudaFree(d_w); cudaFree(d_ids); cudaFree(d_sink);
    cudaSetDevice(helper);
    cudaFree(d_th);
    cudaSetDevice(lead);
    cudaStreamDestroy(s);
}

int main(int argc, char** argv) {
    int lead = 0, helper = 1, iters = 200;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--lead") && i + 1 < argc) lead = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--helper") && i + 1 < argc) helper = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--iters") && i + 1 < argc) iters = std::atoi(argv[++i]);
    }
    int ndev = 0;
    CK(cudaGetDeviceCount(&ndev));
    const bool have_helper = ndev > helper && helper != lead;
    for (int d = 0; d < ndev; ++d) {
        cudaDeviceProp p;
        cudaGetDeviceProperties(&p, d);
        std::printf("device %d: %s sm_%d%d%s\n", d, p.name, p.major, p.minor, d == lead ? " (lead)" : d == helper ? " (helper)" : "");
    }
    if (have_helper) {
        int a = 0, b = 0;
        cudaDeviceCanAccessPeer(&a, lead, helper);
        cudaDeviceCanAccessPeer(&b, helper, lead);
        std::printf("P2P lead->helper %d, helper->lead %d\n", a, b);
    }
    flag_ping(lead, 2000);
    if (have_helper)
        for (int mode : {NC_XFER_COPY, NC_XFER_MAPPED, NC_XFER_P2P})
            for (int T : {1, 2, 4}) transport(lead, helper, mode, T, iters);
    Placement P;
    P.build(lead, helper, have_helper);
    for (int mode : have_helper ? std::vector<int>{NC_XFER_COPY, NC_XFER_MAPPED, NC_XFER_P2P} : std::vector<int>{NC_XFER_COPY})
        for (int T : {1, 2, 4}) full_layer(lead, helper, have_helper, mode, T, iters / 2, P);
    std::printf(g_fail ? "LANE TESTS: %d FAILURES\n" : "LANE TESTS: ALL PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
