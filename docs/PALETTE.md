# Diagram Palette — P40 Toolkit Mineral Wada

All 8 architecture and pipeline diagrams in [`diagrams/`](../diagrams/) share a single cohesive skin inspired by **Sanzo Wada's *Dictionary of Color Combinations* (Combination #229)**: Prussian Indigo ink, Wada Vermilion focal accents, and Deep Mineral Teal links on Warm Chalk paper.

| Role | Light Hex | Dark Hex (reserved / unused in current light-mode diagrams) | Contrast vs Light Paper (`#f4f2ec`) | Usage |
|---|---|---|---|---|
| `paper` | `#f4f2ec` | `#161b24` | — | Page background & opaque masks |
| `paper-2` | `#e8e4da` | `#202736` | — | Zone containers & secondary bands |
| `ink` | `#1c2536` | `#eceae2` | **13.72:1** | Primary text, borders, structural strokes |
| `ink-strong` | `#ffffff` | `#101622` | **5.02:1** (on 85% accent) | Text on solid accent fills |
| `muted` | `#465367` | `#a8b4c4` | **6.96:1** | Default arrows, secondary text |
| `soft` | `#556275` | `#8d9bad` | **5.53:1** | Eyebrows, sublabels, arrow annotations |
| `accent` | `#aa331f` | `#e5735c` | **5.86:1** (5.12:1 on tint) | **1–2 focal nodes or headline paths per diagram** |
| `accent-tint` | `rgba(170,51,31,0.09)` | `rgba(229,115,92,0.14)` | — | Focal node background fill |
| `link` | `#1e5a6b` | `#68b2c4` | **6.87:1** | Cross-GPU links, data transfers, clickable anchors |
| `rule` | `rgba(28,37,54,0.13)` | `rgba(236,234,226,0.12)` | — | Hairline dividers & chart gridlines |
| `rule-solid` | `#c4bfb2` | `rgba(168,180,196,0.25)` | — | Table/baseline rules |

## Design Rules
- **1–2 focal accents per diagram:** Vermilion marks only the primary bottleneck, decision gate, or headline result — never every box.
- **4px structural grid & orthogonal routing:** Zero diagonal arrows, zero overlapping trunks, zero drop shadows.
- **Zero network requests:** Offline-safe CSS font stacks (`Instrument Serif`, `Geist`, `Geist Mono` falling back to system serif/sans/mono).
- **Accessible & portable:** Every diagram ships both as a self-contained `.html` file and an inline-safe exported `.svg` validated as well-formed XML in CI.
