# 04 — Diagnostics & Bandwidth Probes

Before tuning clocks, KV cache formats, or MoE layer splits, measure every physical link and memory tier on your machine with read-only probes.

![Hardware bus and probe measurement map](../diagrams/04-diagnostics-probes.svg)

Interactive version: [`diagrams/04-diagnostics-probes.html`](../diagrams/04-diagnostics-probes.html)

## Contents

| Tool | What It Measures |
|---|---|
| [`nvml-audit.py`](nvml-audit.py) | Strictly read-only NVML inventory: supported P-states, clocks, VF offset ranges, power caps, PCIe link gen/width, ECC, throttle reasons, thermals (`--redact-uuid` safe for public issue posts). |
| [`pcie-bench.cu`](pcie-bench.cu) | Host↔GPU pinned & pageable bandwidth (GB/s) plus `cudaDeviceCanAccessPeer` / `cudaMemcpyPeer` throughput between GPU 0 and GPU 1. |
| [`ram-stream.c`](ram-stream.c) | OpenMP STREAM triad (`a = b + 3c`) measuring real DDR4/DDR5 bandwidth — run with P-cores only vs all cores on hybrid Intel CPUs! |
| [`io-probe.py`](io-probe.py) | Random 4 KiB reads (`QD 1/4/16`) and sequential 1 MiB reads with `POSIX_FADV_DONTNEED`, no root required. |
| [`gguf-mix.py`](gguf-mix.py) | GGUF tensor quantization breakdown & SSM/GDN count (flags F16/BF16-heavy models that suffer on P40's 1/64 FP16 path). |
| [`bench-openai-tps.py`](bench-openai-tps.py) | Streaming prefill/decode tok/s benchmark against any OpenAI-compatible server. |

## Build & Run

```bash
# Build native probes (CUDA 12.x required for pcie-bench)
make -C 04-diagnostics-probes

# 1. Safe NVML audit (UUIDs redacted for sharing)
python3 04-diagnostics-probes/nvml-audit.py --pretty --redact-uuid

# 2. Check P-core vs all-core RAM bandwidth (hybrid Intel example)
OMP_NUM_THREADS=6  taskset -c 0-11 ./04-diagnostics-probes/ram-stream
OMP_NUM_THREADS=20 ./04-diagnostics-probes/ram-stream

# 3. PCIe + P2P probe
./04-diagnostics-probes/pcie-bench --size-mib 256 --reps 20

# 4. Storage probe (use a file larger than RAM for cold reads)
python3 04-diagnostics-probes/io-probe.py /path/to/large_model.gguf --secs 10

# 5. GGUF quant mix
python3 04-diagnostics-probes/gguf-mix.py /path/to/model.gguf --gguf-py-path /path/to/llama.cpp/gguf-py

# 6. OpenAI-compatible tok/s smoke benchmark
python3 04-diagnostics-probes/bench-openai-tps.py --url http://127.0.0.1:8080 --label baseline
```

## Example Workstation Reference Measurements

On an **i5-14600KF + DDR4-3200 (32 GiB during probe baseline; upgraded to 61 GiB for the NemoChonk case study) + RTX 3060 12 GB (Gen4 x16) + Tesla P40 24 GB (Gen3 x4 chipset)**:
- **RAM triad:** `43.0 GB/s` (6 P-cores), `40.4 GB/s` (12 P-threads), `30.9 GB/s` (8 E-cores), `37.1 GB/s` (all 20 threads).
- **PCIe pinned H2D:** RTX 3060 `~21 GB/s`, Tesla P40 `~3.3 GB/s`.
- **P2P 3060 ↔ P40:** **Not supported** (`0` both ways); host-bounced copies are `~2.8 GB/s`.
