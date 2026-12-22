# 03 — Linux Memory, Memlock & Process Guard

Multi-tens-of-GB models loaded across a Tesla P40 + Ampere lead + CPU RAM easily trigger Linux page-cache thrashing, `GFP_ATOMIC` network stalls, or `mlock` failures unless memory pressure is managed in layers.

![Four-layer Linux memory protection stack](../diagrams/03-linux-memory-guard.svg)

Interactive version: [`diagrams/03-linux-memory-guard.html`](../diagrams/03-linux-memory-guard.html)

## Contents

| Layer | Path | Purpose |
|---|---|---|
| Kernel VM | [`sysctl/60-llm-memory.conf`](sysctl/60-llm-memory.conf) | Raises `vm.min_free_kbytes` (256 MiB atomic reserve), wakes `kswapd` earlier (`vm.watermark_scale_factor = 50`), and caps dirty page cache (256 MiB / 1 GiB). |
| User Limits | [`limits/install-memlock.sh`](limits/install-memlock.sh) + [`limits/90-llm-memlock.conf.template`](limits/90-llm-memlock.conf.template) | Grants configurable `memlock` quota (default 24 GiB vs Linux's 8 MiB default) for pinned MoE expert tiers and CUDA mapped buffers. |
| Per-Job Cgroup | [`guard/guarded`](guard/guarded) | Runs any command inside a transient `systemd-run --user --scope` with hard `MemoryMax`, `MemoryHigh` (90%), and `MemorySwapMax` caps. |
| Host Watchdog | [`guard/memguard.py`](guard/memguard.py) | Watches `MemAvailable`, optional display GPU VRAM (`--check-gpu`), and disk free-space floors; sends `SIGSTOP`/`SIGCONT`/`SIGTERM` only to matching LLM/download jobs. |
| Page Cache | [`cache/evict-page-cache.py`](cache/evict-page-cache.py) | Drops stale cached model pages via `POSIX_FADV_DONTNEED` without root before launching a new model. |

## Quick Start

```bash
# 1. Sysctl memory watermarks (root)
sudo install -m 644 03-linux-memory-guard/sysctl/60-llm-memory.conf /etc/sysctl.d/
sudo sysctl --system

# 2. Raise memlock limit for your user (re-login afterwards)
sudo bash 03-linux-memory-guard/limits/install-memlock.sh --user "$USER" --gib 24

# 3. Wrap a heavy job in a hard 24 GiB RAM cgroup
./03-linux-memory-guard/guard/guarded --mem 24 -- llama-server -m /path/to/model.gguf

# 4. Dry-run memguard once (safe, sends no signals)
python3 03-linux-memory-guard/guard/memguard.py --once --dry-run

# 5. Drop stale page cache for a model directory (no root)
python3 03-linux-memory-guard/cache/evict-page-cache.py --root /path/to/models --dry-run
```
