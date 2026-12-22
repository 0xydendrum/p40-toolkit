// lanes/nc_gpu_lanes.cuh - round 3: the transport around the MoE lanes.
//
// Per MoE layer (lead = 3060, helper = P40, plus the CPU lane, all overlapped; no host thread blocks):
//   lead stream : router -> latent x -> nc_mirror_publish (ONE kernel: x/ids/w -> mapped pinned host block, then the
//                 sequence flag) -> nc_helper_lane_send (helper waits on an event, pulls the block) -> the lead's own
//                 experts (nc_mx_experts_gpu_slots) + shared expert -> nc_helper_lane_recv -> nc_gpu_wait_geq(CPU done
//                 flag, seq) -> nc_moe_combine_norm_gpu(lanes {own Y, helper Y, CPU Y (mapped)}) -> up_proj
//   CPU lane    : nc_cpu_lane_submit(window{x/ids = mirror block, gate = mirror flag >= seq, Y/cov = mapped pinned,
//                 done = cpu flag}) issued any time before; it starts the moment the flag lands
//   helper      : its own stream: wait event -> inputs -> nc_mx_build_items(helper table) -> nc_mx_experts_gpu_slots ->
//                 outputs back (by mode) -> event
// Modes: COPY   helper DMAs the block in (H2D) and Y/cov out (D2H); recv DMAs them into lead memory
//        MAPPED helper kernels read the block / write Y/cov in mapped pinned memory; the combine reads them over PCIe
//        P2P    as COPY in, Y/cov out by cudaMemcpyPeerAsync into lead memory (only if cudaDeviceCanAccessPeer)
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "../nc_kernels.cuh"

extern "C" {

// ---------------------------------------------------------------- flags (pinned + mapped, portable)
uint32_t* nc_flag_alloc(void);   // zeroed; host pointer == device pointer (UVA)
void nc_flag_free(uint32_t* f);
// after the prior work of s: *flag = value (system-scope fence first)
cudaError_t nc_gpu_signal(uint32_t* flag, uint32_t value, cudaStream_t s);
// later work of s waits until (int32_t)(*flag - value) >= 0. Uses cuStreamWaitValue32 when the driver supports it on
// host memory, else a 1-thread spin kernel (with a ~2 s timeout so the device never hangs). *method: 1 memop, 2 spin
cudaError_t nc_gpu_wait_geq(const uint32_t* flag, uint32_t value, cudaStream_t s, int* method);

// ---------------------------------------------------------------- input mirror: x [T][768] | ids [T][10] | w [T][10]
struct nc_moe_mirror {
    float* x;          // mapped pinned host (CPU-readable; device pointer == host pointer)
    int32_t* ids;
    float* w;
    uint32_t* flag;    // sequence number of the last published window
    int max_T;
};
nc_moe_mirror* nc_mirror_create(int max_T);
void nc_mirror_destroy(nc_moe_mirror* m);
// one kernel on the lead stream: copy the window's inputs, fence, *flag = seq
cudaError_t nc_mirror_publish(nc_moe_mirror* m, const float* d_x, const int32_t* d_ids, const float* d_w, int T, uint32_t seq,
                              cudaStream_t lead);

// ---------------------------------------------------------------- helper (P40) lane
enum { NC_XFER_AUTO = -1, NC_XFER_COPY = 0, NC_XFER_MAPPED = 1, NC_XFER_P2P = 2 };
struct nc_helper_lane_cfg {
    int dev_lead, dev_helper;
    int mode;       // NC_XFER_*
    int max_T;
    int variant;    // expert kernel variant on the helper (-1 auto)
};
struct nc_helper_lane;
nc_helper_lane* nc_helper_lane_create(const nc_helper_lane_cfg* cfg);
void nc_helper_lane_destroy(nc_helper_lane* L);
int nc_helper_lane_mode(const nc_helper_lane* L);
// enqueue after nc_mirror_publish on `lead`: the helper computes the experts of d_table_helper ([n_expert] helper-device
// split pointers or null) for the window and ships Y [T][10][768] + cov [T][10] back
cudaError_t nc_helper_lane_send(nc_helper_lane* L, const nc_moe_mirror* m, int T, const uint8_t* const* d_table_helper,
                                cudaStream_t lead);
// on `lead`: wait for the helper; *y / *cov = lead-readable pointers for nc_moe_lanes (valid until the next send)
cudaError_t nc_helper_lane_recv(nc_helper_lane* L, cudaStream_t lead, const float** y, const uint8_t** cov);
// helper-side elapsed time of the last completed window (event pair on the helper stream), ms; -1 if unavailable
float nc_helper_lane_last_ms(nc_helper_lane* L);

}  // extern "C"
