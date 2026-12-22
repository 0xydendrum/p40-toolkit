# p40-toolkit

**A categorized, field-tested helper toolkit for Tesla P40 (`sm_61` / Pascal) and Ampere (`sm_86`) local-LLM workstations — with standalone MIT-licensed kernels and editorial diagrams.**

![p40-toolkit six-layer architecture overview](diagrams/00-toolkit-overview.svg)

Interactive HTML version: [`diagrams/00-toolkit-overview.html`](diagrams/00-toolkit-overview.html) · Full diagram gallery: [`diagrams/README.md`](diagrams/README.md) · Palette: [`docs/PALETTE.md`](docs/PALETTE.md)

> [!CAUTION]
> **Power & Compatibility Checklist — Read Before Plugging In a Tesla P40**
> 1. **EPS-12V power ONLY:** A Tesla P40 uses a **CPU-style 8-pin EPS-12V** connector, **NOT** a standard PCIe 8-pin GPU cable. Pin assignments differ (PCIe 8-pin: 3× +12 V + sense pins; EPS-12V: 4× +12 V / 4× GND), so a mis-plugged cable can short +12 V to ground and destroy the card or PSU.
> 2. **Passive cooling:** Datacenter heatsink with zero onboard fans. Always add a ducted high-static-pressure fan shroud and cap power to `175–200 W` until thermals are verified with `p40-burn.sh`.
> 3. **BIOS:** Enable **Above 4G Decoding** (required for the 24 GB BAR) and disable **CSM** (required for modern UEFI multi-GPU booting). Note separately: Pascal does not support Resizable BAR in hardware.
> 4. **CUDA & Driver:** Pascal (`sm_61`) needs a **CUDA ≤12.x toolkit** (12.8/12.9 recommended with newer leads; CUDA 13 removes `sm_50–sm_72` / `sm_61`). **NVIDIA R580** is the last driver branch with Pascal support — use the **proprietary kernel modules** (the `-open` modules do not support Pascal).
> 5. **Device ordering:** Always export `CUDA_DEVICE_ORDER=PCI_BUS_ID` so multi-GPU indices match `nvidia-smi`.

---

## Six Categories

| Category | What's Inside | Diagrams |
|---|---|---|
| [`01-hardware-setup/`](01-hardware-setup/README.md) | UUID-targeted `systemd` P40 power cap (`install-p40-cap.sh` / `uninstall-p40-cap.sh`), thermal soak with watchdog (`p40-burn.sh`), `nct6687` PWM fan helpers, Windows Code 12 PCI rebalance (`HackFlags = 0x600`) | [SVG](diagrams/01-hardware-setup.svg) · [HTML](diagrams/01-hardware-setup.html) |
| [`02-ampere-tuning/`](02-ampere-tuning/README.md) | Safe NVML memory-clock VF offset sweeper (`ampere-mem-sweep.sh`) for GeForce P2 caps — `2×` units, PPL corruption gate, unconditional rollback trap (`+9.9%` decode measured on RTX 3060) | [SVG](diagrams/02-ampere-tuning.svg) · [HTML](diagrams/02-ampere-tuning.html) |
| [`03-linux-memory-guard/`](03-linux-memory-guard/README.md) | Four-layer Linux memory protection: `sysctl` VM watermarks, `limits.d` `memlock` installer, `guarded` cgroup wrapper, `memguard.py` watchdog, and rootless `POSIX_FADV_DONTNEED` page-cache eviction | [SVG](diagrams/03-linux-memory-guard.svg) · [HTML](diagrams/03-linux-memory-guard.html) |
| [`04-diagnostics-probes/`](04-diagnostics-probes/README.md) | Strictly read-only probes: `nvml-audit.py` (getter-only), `pcie-bench.cu` (pinned/pageable/P2P), `ram-stream.c` (OpenMP triad), `io-probe.py` (cold QD1–16), `gguf-mix.py`, `bench-openai-tps.py` | [SVG](diagrams/04-diagnostics-probes.svg) · [HTML](diagrams/04-diagnostics-probes.html) |
| [`05-moe-placement-tuning/`](05-moe-placement-tuning/README.md) | `expert-tiers.py` (`llama-imatrix` → `VRAM → RAM → NVMe` byte ranges + `mlock`/`mincore` pinning) and [`PASCAL_SERVING_GUIDE.md`](05-moe-placement-tuning/PASCAL_SERVING_GUIDE.md) (`f16` KV, `OMP_WAIT_POLICY=active`, P-cores, Golden Rule) | [SVG](diagrams/05-moe-placement-tuning.svg) · [HTML](diagrams/05-moe-placement-tuning.html) |
| [`06-sm61-hetero-kernels/`](06-sm61-hetero-kernels/README.md) | Standalone MIT-licensed CUDA (`sm_61`/`sm_86`, plus `sm_60` register-only fallback) & AVX2 MXFP4 DP4A kernels, `MAPPED` transport + `cuStreamWaitValue32`, canonical IEEE arithmetic, and synthetic tests | [MXFP4 SVG](diagrams/06-sm61-mxfp4-pipeline.svg) · [HTML](diagrams/06-sm61-mxfp4-pipeline.html) |

---

## Featured Case Study: NemoChonk Three-Lane Heterogeneous MoE

Read the full write-up: [`06-sm61-hetero-kernels/NEMOCHONK.md`](06-sm61-hetero-kernels/NEMOCHONK.md)

The standalone kernels in `06-sm61-hetero-kernels/` were extracted from our three-lane heterogeneous MoE stack combining an **RTX 3060 12 GB (lead)**, a **Tesla P40 24 GB (helper)**, and an **AVX2 CPU lane** — achieving **77.0 tok/s qualified** across 4K/16K/32K contexts (`0/0` prefill/decode major faults, `1-lane ≡ 3-lane` bit-exact outputs).

![NemoChonk three-lane architecture and qualification results](diagrams/06-nemochonk-architecture.svg)

Interactive HTML version: [`diagrams/06-nemochonk-architecture.html`](diagrams/06-nemochonk-architecture.html)

---

## Hardware Compatibility

| GPU | Arch | VRAM | Role | Notes |
|---|---|---|---|---|
| **Tesla P40** | `sm_61` | 24 GB GDDR5 | Primary / Helper | Reference card. Fast `__dp4a`, **1/64 FP16 rate**, locked P0 (`1531/3615 MHz`), EPS-12V power, passive. |
| **Tesla P4** | `sm_61` | 8 GB GDDR5 | Helper | 75 W low-profile; few expert slots — transport overhead dominates. Measure before keeping. |
| **GTX 1080 Ti / 1080 / 1070** | `sm_61` | 8–11 GB | Primary / Helper | Consumer cards; same DP4A path as P40 (WDDM display reserve applies on Windows). |
| **Tesla P100** | `sm_60` | 16 GB HBM2 | Functional fallback | No hardware DP4A (`nc_mx.cu` provides a register-only fallback). P100 FP16 forks do **not** transfer to P40. |
| **RTX 3060 / 3080 / 3090** | `sm_86` | 10–24 GB | Lead GPU | Paired with P40 helper (no P2P across mixed Tesla/GeForce). Supports NVML memory VF offset sweep. |

---

## Quick Start

```bash
# Preview P40 power cap unit (safe, no root required)
bash 01-hardware-setup/p40-power-cap/install-p40-cap.sh --watts 200 --dry-run

# Read-only GPU audit with UUID redacted for sharing
python3 04-diagnostics-probes/nvml-audit.py --pretty --redact-uuid

# Dry-run Ampere P2 memory-offset sweep
bash 02-ampere-tuning/ampere-mem-sweep.sh --dry-run

# Dry-run Linux watchdog & page-cache eviction
python3 03-linux-memory-guard/guard/memguard.py --once --dry-run
python3 03-linux-memory-guard/cache/evict-page-cache.py --root /path/to/models --dry-run

# Run CPU-only toolkit test suite (no GPU needed)
CUDA_VISIBLE_DEVICES="" pytest -v tests/test_toolkit.py
```

---

## License & Attribution

- Licensed under the [**MIT License**](LICENSE) (`Copyright (c) 2026 0xydendrum`).
- Third-party MIT algorithmic credits (`ggml` `get_int_from_table_16` and Project Maya `ds4_mx_kern.inc`) are documented in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
- Diagrams use the offline-safe **Mineral Wada** palette (inspired by Sanzo Wada Combination #229); see [`docs/PALETTE.md`](docs/PALETTE.md).
- Contributions welcome — see [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`SECURITY.md`](SECURITY.md).
