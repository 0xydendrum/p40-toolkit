# Pascal (`sm_61`) Serving Guide

Field-tested software and OS knobs for getting the most out of a **Tesla P40 24 GB** — solo or paired with an Ampere+ lead GPU.

## 1. Keep the KV Cache in `f16`, Not `q8_0`
- On GP102/P40, `q8_0` KV quantization drops long-context decode significantly compared to `f16` (field reports measure `56.5 -> 41–46 tok/s` at 8K on a P40, i.e., **+23–38%** for `f16`).
- Use `-ctk f16 -ctv f16` whenever VRAM allows.

## 2. Hybrid CPU Tuning: `OMP_WAIT_POLICY=active` + P-Cores Only
- Set `OMP_WAIT_POLICY=active` for MoE models with CPU-resident experts (**+3.5–4.8%** measured decode gain on hybrid Intel CPUs).
- Pin CPU expert threads to **P-cores only** (`taskset -c 0-11` on an i5-14600KF). Including E-cores lowers aggregate DDR4 STREAM bandwidth (`43.0 GB/s` on P-cores vs `37.1 GB/s` across all 20 threads).

## 3. The Golden Rule of Heterogeneous P40 Helpers
**Put routed experts (and optionally a vocab head shard) on the P40 helper — NEVER dense trunk weights.**

In our NemoChonk heterogeneous sweeps (RTX 3060 12 GB lead + Tesla P40 24 GB helper + CPU AVX2 lane):
- Splitting dense GDP head projections onto the P40 consumed ~49 expert slots per head, pushing routed experts down onto the ~40 GB/s CPU lane.
- Result: **78.76 tok/s** (experts + 0.40 head shard on P40) dropped to **74.90 → 73.72 tok/s** when trunk heads moved onto the P40.

## 4. `llama.cpp` Pascal Flags Worth A/B Testing
- **`-fa 1` (Flash Attention):** +3–4% decode on Pascal; leave on.
- **`GGML_CUDA_GRAPHS_PASCAL=1`:** Opt-in CUDA graphs on Pascal in recent [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (`ggml-cuda.cu`). Minimal effect on dense models, up to **+40%** reported on launch-bound MoE models.
- **`--spec-type ngram-mod`:** Zero-overhead n-gram speculative decoding in `llama.cpp` for code editing / verbatim echoing workloads (**+18–41%** typical, much higher on near-verbatim edits).
- **Recent DP4A MMQ builds:** Ensure your `llama.cpp` build includes Pascal DP4A MMQ tiles (`ggml-org/llama.cpp` PR #31352+) rather than older forks.

## 5. `iommu=pt` (Host-Path PCIe Copy Speed)
- On systems without direct P2P (typical for Tesla + GeForce pairs), every cross-GPU transfer bounces through host RAM.
- Booting with kernel parameter `iommu=pt` can lift host-path copy speeds from ~8.7–9.9 GB/s to ~11.6–11.7 GB/s (measured on a Gen3 x16 P40 slot; a Gen3 x4 chipset slot is capped at ~3.3 GB/s). Tradeoff: host devices lose IOMMU DMA isolation.

## 6. Software & Driver Support Horizon
- **CUDA:** Pascal (`sm_61`) needs a **CUDA ≤12.x toolkit** (12.8/12.9 recommended when mixing with newer leads). **CUDA 13 removes `sm_50–sm_72` / `sm_61` and V100.**
- **NVIDIA Linux driver:** **R580 branch** is the last driver branch with Pascal support (**R590+ drops Pascal**). Use the **proprietary kernel modules** (the `-open` modules do not support Pascal).
- Always set `export CUDA_DEVICE_ORDER=PCI_BUS_ID` so multi-GPU indices remain deterministic.
