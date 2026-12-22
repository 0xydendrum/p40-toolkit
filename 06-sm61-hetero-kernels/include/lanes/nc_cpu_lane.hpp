// lanes/nc_cpu_lane.hpp - round 3: the persistent CPU expert lane.
//
// A pool of N workers (created once, pinned per config) runs one MoE window at a time from the router's output:
//   gate (optional: spin until (int32_t)(*gate - gate_value) >= 0, a sequence number the GPU writes into mapped memory) -> build the CPU items
//   from ids [T][10] and the layer's CPU-resident expert table (one item per distinct expert, token mask, router slot)
//   -> quantize x -> phase 1 (w1 chunks) -> phase 2 (w2 rows) -> combine into the slot buffers Y [T][10][768] + cov
//   [T][10] (slot mode, nc_cpu_kernels.hpp) -> done flag (optional, release store into pinned memory, GPU-pollable).
// Tasks of a phase are claimed dynamically (shared atomic index, item-major order so concurrent workers stream
// neighbouring chunks of the same expert); workers spin between phases, spin then park (futex) between windows.
// submit() returns at once; wait() spins then parks. One window in flight per lane.
#pragma once
#include <cstddef>
#include <cstdint>

#include "../nc_cpu_kernels.hpp"

extern "C" {

struct nc_lane_window {
    int T;
    const float* x;                 // [T][768] latent input (pinned host; read only after the gate opens)
    const int32_t* ids;             // [T][10] router picks (pinned host; after the gate)
    const uint8_t* const* w1;       // [n_expert] this layer's CPU-resident experts (GGUF w1 bytes) or null
    const uint8_t* const* w2;       // [n_expert]
    int n_expert;
    float* Y;                       // [T][10][768] slot outputs (pinned host)
    uint8_t* cov;                   // [T][10] coverage (zeroed by the lane)
    const volatile uint32_t* gate;  // optional, sequence semantics (>=), e.g. nc_moe_mirror.flag
    uint32_t gate_value;
    volatile uint32_t* done;        // optional: *done = done_value when the window is complete
    uint32_t done_value;
};

struct nc_cpu_lane_cfg {
    int n_workers;      // default 9 (HY4 P6E4)
    const char* cpus;   // cpu list, e.g. "0-15" (default) or "0,2,4,6,8,10,12-15"; null/"" = no affinity
    int pin_each;       // 0: every worker may run on the whole list (taskset-like, HY4's best); 1: worker i -> cpu i
    int spin_us;        // spin before parking between windows (default 2000)
    int prefetch;       // nc_cpu_mx_ctx.prefetch
    int max_items;      // scratch size (default 40 = 4 tokens x 10)
};

struct nc_cpu_lane_stats {
    double us_gate, us_prep, us_phase1, us_phase2, us_combine, us_total;   // from the worker's view of the window
    int n_items;
};

struct nc_cpu_lane;
nc_cpu_lane* nc_cpu_lane_create(const nc_cpu_lane_cfg* cfg);   // cfg may be null (defaults)
void nc_cpu_lane_destroy(nc_cpu_lane* lane);
uint64_t nc_cpu_lane_submit(nc_cpu_lane* lane, const nc_lane_window* w);   // waits for the previous window first
int nc_cpu_lane_done(nc_cpu_lane* lane, uint64_t ticket);
void nc_cpu_lane_wait(nc_cpu_lane* lane, uint64_t ticket);
void nc_cpu_lane_stats_last(nc_cpu_lane* lane, nc_cpu_lane_stats* s);
int nc_cpu_lane_workers(nc_cpu_lane* lane);

}  // extern "C"
