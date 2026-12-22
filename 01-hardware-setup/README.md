# 01 — Hardware Setup (Tesla P40 + Host Integration)

> **CRITICAL POWER WARNING:** A Tesla P40 uses a **CPU-style 8-pin EPS-12V** power connector — **NOT** a standard PCIe 8-pin GPU power cable. Pin assignments differ (PCIe 8-pin: 3× +12 V + sense pins; EPS-12V: 4× +12 V / 4× GND), so a mis-plugged cable can short +12 V to ground and destroy the card and/or PSU. Always use an EPS-12V cable or a properly pinned PCIe-to-EPS adapter.

![Workstation hardware setup diagram](../diagrams/01-hardware-setup.svg)

Interactive version: [`diagrams/01-hardware-setup.html`](../diagrams/01-hardware-setup.html)

## Contents

| Path | Purpose |
|---|---|
| [`p40-power-cap/install-p40-cap.sh`](p40-power-cap/install-p40-cap.sh) | Installs a boot-time `systemd` oneshot unit setting persistence mode, power cap (`125..250 W`), and rated application clocks (`1531/3615 MHz`) **by GPU UUID** so device index changes cannot touch another GPU. Uses `systemctl restart` so updated caps apply immediately. |
| [`p40-power-cap/uninstall-p40-cap.sh`](p40-power-cap/uninstall-p40-cap.sh) | Removes the unit and restores stock `250 W` and default application clocks (`-rac`). |
| [`p40-burn/p40-burn.sh`](p40-burn/p40-burn.sh) | Repeatable `llama-bench` prefill thermal soak with a hard °C watchdog, clean signal teardown, and cooldown CSV telemetry. |
| [`cooling/fans-max.sh`](cooling/fans-max.sh) / [`fans-auto.sh`](cooling/fans-auto.sh) | Loads `nct6687` (with optional Secure Boot `kmodsign`), sets motherboard PWM fan headers to 100% for passive P40 duct testing, and restores BIOS curves cleanly. |
| [`windows-pci-rebalance/apply-pci-rebalance.ps1`](windows-pci-rebalance/apply-pci-rebalance.ps1) / [`undo-pci-rebalance.ps1`](windows-pci-rebalance/undo-pci-rebalance.ps1) | Windows multi-GPU Code 12 (`HackFlags = 0x600`) PCI bridge-window rebalance helper with automatic `.reg` backup and Recovery Command Prompt instructions. |

## Quick Start

```bash
# Preview the generated systemd unit without touching hardware
bash 01-hardware-setup/p40-power-cap/install-p40-cap.sh --watts 200 --dry-run

# Apply persistently (auto-detects a single Tesla P40 by UUID)
sudo bash 01-hardware-setup/p40-power-cap/install-p40-cap.sh --watts 200

# Verify thermal stability with a ducted fan and the default 87 C watchdog
bash 01-hardware-setup/p40-burn/p40-burn.sh \
  --bench /path/to/llama-bench \
  --model /path/to/model.gguf \
  --duration 600 --limit 87

# Remove power cap unit and restore stock 250 W / default clocks
sudo bash 01-hardware-setup/p40-power-cap/uninstall-p40-cap.sh
```

## P40 Field Checklist

1. **Cooling:** Passive datacenter heatsink — zero onboard fans. Use a 3D-printed or taped shroud with a high-static-pressure blower or 120 mm fan duct. Uncooled or weakly ducted P40s hit ~87 °C in ~2 minutes at ~220 W; capping to **175–200 W** typically retains **96–98%** of dense decode throughput while staying thermally comfortable.
2. **BIOS:** Enable **Above 4G Decoding** (required for the 24 GB BAR). Disable **CSM** for modern UEFI multi-GPU booting. Note: Pascal has no Resizable BAR hardware support; ignore ReBAR expectations on the P40 itself (it only applies to an Ampere+ lead GPU).
3. **ECC:** Disable ECC (`sudo nvidia-smi -i <UUID> -e 0`, then reboot) unless you explicitly need it — ECC reserves part of the 24 GB VRAM and reduces effective memory bandwidth.
4. **Device Ordering:** Always set `export CUDA_DEVICE_ORDER=PCI_BUS_ID` so PCI slot order matches `nvidia-smi` across driver updates and tools.
5. **Clocks:** The P40 driver permits **0 MHz** of core/memory offset and only one memory clock (`3615 MHz`). Setting `-ac 3615,1531` locks the card to its rated maximum graphics boost — not an overclock.
6. **Driver & CUDA Lifecycle:**
   - **Pascal (`sm_61`) needs a CUDA ≤12.x toolkit** (12.8 or 12.9 recommended when mixing with newer leads). CUDA 13 removes `sm_50–sm_72` targets including `sm_61`.
   - **NVIDIA Linux driver R580 branch** is the last driver branch with Pascal support; R590+ drops Pascal. Use the **proprietary kernel modules** (the `-open` modules do not support Pascal).
7. **Windows Note:** Prefer **TCC mode** for a compute-only Tesla P40 when using CUDA mapped memory or multi-GPU waits. Under WDDM, `cuStreamWaitValue32` on host-mapped memory may fall back to a spin kernel.
