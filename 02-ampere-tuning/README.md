# 02 — Ampere Lead GPU Tuning

When pairing a Tesla P40 (`sm_61`) helper with a GeForce Ampere lead GPU (such as an RTX 3060 12 GB, `sm_86`), the lead GPU is often held in **P-state P2** under CUDA workloads — capping memory clocks below nominal P0 (for example, `7301 MHz` instead of `7501 MHz` on an RTX 3060).

![Ampere P2 memory-offset sweep flowchart](../diagrams/02-ampere-tuning.svg)

Interactive version: [`diagrams/02-ampere-tuning.html`](../diagrams/02-ampere-tuning.html)

## Tool

- [`ampere-mem-sweep.sh`](ampere-mem-sweep.sh): Steps through NVML memory VF offsets (`nvmlDeviceSetMemClkVfOffset`), runs both `llama-bench` and `llama-perplexity` at every step, stops immediately on any NVML error, PPL drift (`|ΔPPL| > --ppl-tol`), or throughput drop, and **unconditionally reverts** offsets, memory locks, and power limit on `EXIT`, `INT`, or `TERM`.

```bash
# Preview without root or GPU access
bash 02-ampere-tuning/ampere-mem-sweep.sh --dry-run

# Run a real sweep (pass --cuda-lib-dir if libcudart lives outside /usr/lib)
sudo bash 02-ampere-tuning/ampere-mem-sweep.sh \
  --expect-gpu "3060" \
  --bench-bin /path/to/llama-bench \
  --ppl-bin /path/to/llama-perplexity \
  --model /path/to/model.gguf \
  --ppl-file /path/to/fixed_corpus.txt \
  --cuda-lib-dir /usr/local/cuda-12.9/lib64 \
  --offsets "250 500 750 1000 1250 1500"
```

> **Note on `sudo` and `LD_LIBRARY_PATH`:** `sudo` strips `LD_LIBRARY_PATH` by default. Always pass `--cuda-lib-dir` if your CUDA runtime libraries are not on the system linker path.

## Key Measured Findings (RTX 3060 12 GB + Tesla P40 24 GB)

| Finding | Result | Practical Implication |
|---|---|---|
| NVML memory VF offset on RTX 3060 | `+1500` driver units → `8051 MHz` effective → **54.4 → 59.8 tok/s (+9.9%)**, PPL identical | NVML offset units are **2×** the real memory clock delta on Ampere; always check readback and run a PPL corruption gate. |
| `nvidia-smi -cc 1` (CUDA clock override) | Rejected as unsupported on consumer RTX 3060 | Use NVML memory offsets instead of `-cc 1` on consumer Ampere cards. |
| `-lmc 7501,7501` alone | Neutral vs P2 offset sweep | Locking P0 without an offset yields little compared to a verified VF offset. |
| Tesla P40 clocks | Locked P0 (`1531 / 3615 MHz`), offset window `0..0` | The P40 has **zero** clock-offset headroom; decode gains must come from software (kernels, KV type, placement, speculative decoding). |
| `gpu-unlock` (FP32-acc tensor unlock) | **0–2%** expected on quantized GGUF decode | Only speeds up `HMMA.*.F32` (FP16/BF16/TF32 training & large-batch FP ops). Quantized GGUF `mul_mat_q` uses full-rate int8 `IMMA`. |
| P100 (`sm_60`) forks on P40 (`sm_61`) | **Do not transfer** | GP100 has full-rate FP16; GP102/P40 runs FP16 at **1/64 rate** and relies on fast `__dp4a`. Several P100 flash-attention patches fail to launch on `sm_61`. |
