# 05 — MoE Placement & Pascal Serving Tuning

When an MoE model is larger than combined VRAM, decode speed depends on **which experts live on which memory tier** and avoiding the trap of putting latency-sensitive dense trunk layers on a slower chipset-attached P40.

![Tiered MoE expert placement diagram](../diagrams/05-moe-placement-tuning.svg)

Interactive version: [`diagrams/05-moe-placement-tuning.html`](../diagrams/05-moe-placement-tuning.html)

## Contents

| File | Purpose |
|---|---|
| [`expert-tiers.py`](expert-tiers.py) | Ranks MoE experts from `llama-imatrix` routing counts, partitions them into `VRAM → RAM → NVMe` byte ranges, sweeps VRAM×RAM routing-share curves, and pins the RAM tier with `mlock` + `mincore` residency verification. |
| [`PASCAL_SERVING_GUIDE.md`](PASCAL_SERVING_GUIDE.md) | Concise serving checklist: `f16` KV cache, `OMP_WAIT_POLICY=active` + P-core pinning, `GGML_CUDA_GRAPHS_PASCAL=1`, `ngram-mod`, `iommu=pt`, the Golden Rule for P40 helpers, and CUDA 12.x / R580 driver lifecycle notes. |

## Quick Start

```bash
# Compute a VRAM/RAM/NVMe tier plan from llama-imatrix counts
python3 05-moe-placement-tuning/expert-tiers.py plan \
  --imatrix /path/to/model.imatrix \
  --model /path/to/model-00001-of-00002.gguf \
  --vram-gib 22 --ram-gib 20 \
  --gguf-py-path /path/to/llama.cpp/gguf-py \
  --out tiers.json

# Pin the RAM tier resident (requires memlock limit from 03-linux-memory-guard/limits/)
python3 05-moe-placement-tuning/expert-tiers.py pin tiers.json
```
