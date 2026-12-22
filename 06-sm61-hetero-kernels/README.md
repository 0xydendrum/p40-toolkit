# 06 — Standalone `sm_61` / `sm_86` Heterogeneous MoE Kernels

Standalone, MIT-licensed CUDA + AVX2 kernel library extracted from our three-lane heterogeneous MoE work. Designed so a **Pascal card (`sm_61`, Tesla P40)** can act as a bit-exact routed-expert and vocab-shard helper for an **Ampere+ lead GPU (`sm_86`)** alongside a **persistent pinned CPU AVX2 expert lane**.

- **`sm_61` fused MXFP4 pipeline:** [`diagrams/06-sm61-mxfp4-pipeline.svg`](../diagrams/06-sm61-mxfp4-pipeline.svg) ([interactive HTML](../diagrams/06-sm61-mxfp4-pipeline.html))
- **NemoChonk 3-lane case study:** [`NEMOCHONK.md`](NEMOCHONK.md) & [`diagrams/06-nemochonk-architecture.svg`](../diagrams/06-nemochonk-architecture.svg) ([interactive HTML](../diagrams/06-nemochonk-architecture.html))

## Layout

| Path | Contents |
|---|---|
| `include/nc_common.hpp` | Expert/GDP/DSA constants, split expert memory layout, single-rounding IEEE arithmetic (`fmul`, `fadd`, `fdiv`, `ffma`, `frint`, `tree8`, `sqrelu_clamp16`), deterministic `exp`/`log`/`sigmoid`/`silu`/`softplus`. |
| `include/nc_cpu_kernels.hpp` | C ABI for CPU MXFP4 kernels, canonical scalar & f64 references, `nc_mx_repack_expert`, slot-mode combine & audit, FP8 repack, GDP/DSA/MTP references. |
| `include/nc_kernels.cuh` | C ABI for CUDA kernels (`nc_mx_experts_gpu*`, `nc_gemv_*`, `nc_topk_rows`, `nc_router_gpu`, `nc_gdp_*`, `nc_moe_combine_norm_gpu`, `nc_dsa_*`, `nc_mtp_*`). |
| `include/lanes/nc_gpu_lanes.cuh` | Cross-GPU transport (`COPY`, `MAPPED`, `P2P`, `AUTO`), mapped sequence flags, `cuStreamWaitValue32` GEQ waits with 2 s spin fallback, fused helper prologue. |
| `include/lanes/nc_cpu_lane.hpp` | Persistent futex/spin CPU worker pool gated directly on GPU-written sequence numbers. |
| `src/nc_mx.cu` | Fused `w1 → act → w2` MXFP4 expert kernel (`__byte_perm` E2M1 LUT, DP4A `s8×s8` & `u8×s8`, register-only `sm_60` P100 fallback). |
| `src/nc_cpu_mx.cpp` | AVX2+FMA MXFP4 kernel, scalar canonical reference, f64 reference, lossless GGUF↔split repack. |
| `src/nc_gemv.cu`, `src/nc_resid.cu`, `src/nc_gdp.cu`, `src/nc_dsa.cu` | Per-arch/format/T GEMV tile table, deterministic 3-lane combine + ownership audit, GDP decode, sparse/dense MQA. |
| `src/lanes/` | Implementations of the GPU helper lane and persistent Linux CPU worker pool. |
| `tests/` | Synthetic bit-exact CPU tests, batch-invariance tests, multi-GPU lane transport tests, and GEMV tile sweep. |

## Build & Test (Run on a CUDA 12.x Host)

> **Build note:** CPU targets require `g++` with AVX2/FMA (`-mavx2 -mfma -ffp-contract=off`). GPU targets need a **CUDA ≤12.x toolkit** (`nvcc` with `--fmad=false`) for Pascal (`sm_61`) support — CUDA 13 removes `sm_61`. All tests use synthetic data and require no private weights.

```bash
# CPU-only unit & batch-invariance tests (no GPU needed)
make -C 06-sm61-hetero-kernels test-cpu

# Build & run GPU lane transport, batch-invariance, and GEMV tile sweep
make -C 06-sm61-hetero-kernels CUDA_ARCHS="61 86" test-gpu

# Include sm_60 (Tesla P100) register-only fallback
make -C 06-sm61-hetero-kernels CUDA_ARCHS="60 61 86" all
```

## Provenance & Credits
- Original standalone MIT-licensed kernel code, except for the two credited MIT algorithmic patterns below; **no non-MIT or attribution-licensed engine files are included.**
- `mx_lut` in `src/nc_mx.cu` credits **ggml**'s MIT-licensed `get_int_from_table_16` `__byte_perm` pattern.
- `src/nc_cpu_mx.cpp` credits **Project Maya**'s MIT-licensed `ds4_mx_kern.inc` AVX2 nibble-dot structure.
- See [`../THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md).
