# Diagram Gallery — p40-toolkit

All diagrams use the offline-safe **Mineral Wada** palette (inspired by Sanzo Wada Combination #229 — Prussian Indigo `#1c2536`, Wada Vermilion `#aa331f`, Deep Mineral Teal `#1e5a6b` on Warm Chalk `#f4f2ec`). Every diagram ships both as a standalone `.svg` (renders inline on GitHub) and a self-contained `.html` file. Palette specs: [`../docs/PALETTE.md`](../docs/PALETTE.md).

---

## 00 · Toolkit Overview
[Interactive HTML](00-toolkit-overview.html) · [Standalone SVG](00-toolkit-overview.svg)

![p40-toolkit six-layer architecture overview](00-toolkit-overview.svg)

## 01 · Hardware Setup & Thermal Topology
[Interactive HTML](01-hardware-setup.html) · [Standalone SVG](01-hardware-setup.svg)

![Dual-GPU Tesla P40 and Ampere workstation hardware topology](01-hardware-setup.svg)

## 02 · Ampere P2 Memory-Offset Sweep
[Interactive HTML](02-ampere-tuning.html) · [Standalone SVG](02-ampere-tuning.svg)

![Ampere NVML memory-clock offset sweep flowchart](02-ampere-tuning.svg)

## 03 · Four-Layer Linux Memory Protection
[Interactive HTML](03-linux-memory-guard.html) · [Standalone SVG](03-linux-memory-guard.svg)

![Four-layer Linux memory protection stack](03-linux-memory-guard.svg)

## 04 · Diagnostics & Bandwidth Probe Map
[Interactive HTML](04-diagnostics-probes.html) · [Standalone SVG](04-diagnostics-probes.svg)

![Diagnostics probes mapped to hardware subsystems](04-diagnostics-probes.svg)

## 05 · MoE Expert Tiering & Golden Rule
[Interactive HTML](05-moe-placement-tuning.html) · [Standalone SVG](05-moe-placement-tuning.svg)

![MoE expert tiering and Golden Rule comparison](05-moe-placement-tuning.svg)

## 06a · NemoChonk Three-Lane Architecture & Results
[Interactive HTML](06-nemochonk-architecture.html) · [Standalone SVG](06-nemochonk-architecture.svg) · [Case Study](../06-sm61-hetero-kernels/NEMOCHONK.md)

![NemoChonk three-lane architecture and qualification results](06-nemochonk-architecture.svg)

## 06b · `sm_61` Fused MXFP4 DP4A & MAPPED Lane Pipeline
[Interactive HTML](06-sm61-mxfp4-pipeline.html) · [Standalone SVG](06-sm61-mxfp4-pipeline.svg)

![sm_61 fused MXFP4 kernel and cross-GPU mapped lane synchronization](06-sm61-mxfp4-pipeline.svg)
