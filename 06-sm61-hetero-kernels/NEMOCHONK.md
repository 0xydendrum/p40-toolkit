# Case Study: NemoChonk Three-Lane Heterogeneous Architecture

How the standalone `sm_61` MXFP4, canonical-arithmetic, and mapped-transport primitives in this directory compose into a **3-lane heterogeneous MoE inference system** combining an **RTX 3060 12 GB (lead)**, a **Tesla P40 24 GB (helper)**, and an **AVX2 CPU lane**.

![NemoChonk three-lane architecture and milestone results](../diagrams/06-nemochonk-architecture.svg)

Interactive version: [`diagrams/06-nemochonk-architecture.html`](../diagrams/06-nemochonk-architecture.html)

## Architecture Split (60 GB Model across 36 GB VRAM + 61 GiB Host RAM)

| Tier | Device | What Lives Here | Why |
|---|---|---|---|
| **Tier 0 (Lead)** | RTX 3060 12 GB (`sm_86`, Gen4 x16) | All 32 unsplit GDP mixers, 8 sparse DSA/MQA attention layers, top-10 routing, shared FFN, 3-lane combine, pinned 16K draft head, `0.60` target head shard, `923` trunk + `38` MTP experts | Fast memory & compute handle latency-sensitive sequential trunk work without PCIe hops. |
| **Tier 1 (Helper)** | Tesla P40 24 GB (`sm_61`, Gen3 x4 chipset) | `6,994` trunk + `254` MTP routed experts, `0.40` target head shard (BF16 row shard) | Big 24 GB VRAM pool absorbs ~2/3 of active routed picks via DP4A MXFP4 kernels. |
| **Tier 2 (CPU)** | i5-14600KF / 61 GiB host RAM (upgraded from 32 GiB probe baseline) | `6,419` trunk + `220` MTP cold experts, locked token-embedding table | Persistent AVX2 + FMA worker pool gated directly on GPU-written sequence flags (`~40.5 GB/s`). |

## Five Engineering Decisions That Mattered Most

1. **Mapped transport + fused 16-byte prologue beat `COPY`:**
   - With zero P2P between the RTX 3060 and Tesla P40, `COPY` mode spent `62.8 µs/layer` on DMA round trips at `T=1`.
   - Switching to `MAPPED` pinned memory with `cuStreamWaitValue32` GEQ waits (and a 2 s spin-kernel fallback), a fused single-launch helper prologue reading 16-byte `uint4` chunks, and direct coverage stores (`cov[slot] = 1` instead of `+=` read-modify-write) cut layer overhead to **`43.9 µs/layer`** (prologue `60 → ~10 µs`, coverage `42 → ~8 µs`).
2. **Bit-identical canonical arithmetic (`CPU ≡ sm_61 ≡ sm_86`):**
   - Every kernel uses single IEEE-rounded ops (`nc_common.hpp`), `tree8` block sums, `-ffp-contract=off`, and `--fmad=false`.
   - Experts write **unweighted** outputs to per-lane slot buffers `Y[T][10][768]` + `cov[T][10]`. The lead reduces slots strictly in **router order `k = 0..9`** and audits exact single ownership (catching injected duplicates or gaps via `*d_err`).
   - Result: **1-lane ≡ 3-lane bit-for-bit**, and every token alone is **batch-invariant** across `T = 2..4` verification windows.
3. **Helper head shard won; helper trunk TP lost:**
   - Adding a `0.40` vocab-parallel head shard on the P40 with `nc_topk_rows` exchange boosted decode (`78.76` vs `77.77 tok/s` for `.60` vs `.70` lead share).
   - Offloading dense GDP heads onto the P40 displaced ~49 expert slots per head onto the ~40 GB/s CPU lane and regressed decode (`78.76 → 74.90 → 73.72 tok/s`).
4. **Locking every host-side page eliminated tail stalls:**
   - Early qualification runs passed raw speed gates (`71.2 → 76.8 tok/s`) but failed fault-freedom due to system swap (`17,936` major faults) and unlocked embedding/JIT pages (`3,992 → 3,025` faults).
   - Locking the embedding and expert buffers (`VmLck ~24.3 GB`) achieved **`0/0` prefill/decode major faults** and `0` swap at **`77.0 tok/s`** (`76.98–77.05 tok/s`, 4K/16K/32K, 136,136 generated tokens; sampled MTP2 reached `77.7–79.6 tok/s`, best held-out 4K dev sweep `79.9 tok/s`).
5. **Throughput limits & honest caveats:**
   - Design ceiling is around `~85–90 tok/s` (RTX 3060 ~90% busy, BF16 GDP near bandwidth limit); hardware bandwidth ceiling for this split is `~165 tok/s` (`9.7 GB/window ÷ 686 GB/s`, `~2.3 tok/window`).
   - Caveat: validated on one dual-GPU workstation (RTX 3060 + Tesla P40, Linux). Exact end-to-end tok/s depends on your PCIe link width, lead GPU bandwidth, CPU RAM bandwidth, and model routing locality.
