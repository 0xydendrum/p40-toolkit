#!/usr/bin/env python3
"""Rank MoE experts by routing frequency and partition them into VRAM / RAM / NVMe tiers.

Usage:
  python3 expert-tiers.py plan   --imatrix X.imatrix --model shard1.gguf --vram-gib 24 --ram-gib 20 --out tiers.json
  python3 expert-tiers.py pin    tiers.json
  python3 expert-tiers.py curves --imatrix X.imatrix --model shard1.gguf --vram 21.5,23 --ram 0,12,24

Requires numpy and either `pip install gguf` or `--gguf-py-path /path/to/llama.cpp/gguf-py`.
Pinning requires a sufficient memlock limit (see 03-linux-memory-guard/limits/install-memlock.sh).
"""
from __future__ import annotations

import argparse
import json
import mmap
import os
import re
import signal
import sys
import time
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

EXPS = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down|gate_up)_exps\.weight$")


def _load_gguf_reader(extra_path: Path | None = None):
    if extra_path is not None:
        sys.path.insert(0, str(extra_path))
    try:
        from gguf import GGUFReader  # type: ignore
    except ImportError as exc:
        raise SystemExit(
            "error: could not import 'gguf'. Install with `pip install gguf` or pass "
            "--gguf-py-path /path/to/llama.cpp/gguf-py"
        ) from exc
    return GGUFReader


def _require_numpy():
    if np is None:
        raise SystemExit("error: numpy is required for this command (`pip install numpy`)")
    return np


def shards(first: Path | str) -> list[Path]:
    """Expand a GGUF shard-1 filename into all shards, or return [first]."""
    p = Path(first)
    m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", p.name)
    if not m:
        return [p]
    count = int(m.group(2))
    return [p.with_name(p.name.replace(f"-{m.group(1)}-of-", f"-{i:05d}-of-")) for i in range(1, count + 1)]


def merge_ranges(ranges: list[tuple[str, int, int]] | list[list]) -> list[list]:
    """Coalesce adjacent byte ranges within the same file."""
    out: list[list] = []
    for f, off, n in sorted(ranges):
        if out and out[-1][0] == f and out[-1][1] + out[-1][2] == off:
            out[-1][2] += n
        else:
            out.append([f, int(off), int(n)])
    return out


def allocate_tiers(
    counts: list[list[float]],
    sizes: list[list[int]],
    vram_bytes: float,
    ram_bytes: float,
) -> tuple[dict[tuple[int, int], str], dict[str, dict]]:
    """Pure-Python greedy rank-order tier assignment (no numpy required).

    Args:
        counts: [n_layer][n_expert] normalized routing share per layer (sum ~= 1 per layer).
        sizes:  [n_layer][n_expert] byte size of each expert.
        vram_bytes: VRAM tier budget in bytes.
        ram_bytes:  RAM tier budget in bytes.
    """
    n_layer = len(counts)
    n_expert = len(counts[0]) if n_layer else 0
    flat = sorted(
        ((counts[il][e], il, e) for il in range(n_layer) for e in range(n_expert)),
        key=lambda x: (-x[0], x[1], x[2]),
    )
    budgets = {"vram": float(vram_bytes), "ram": float(ram_bytes), "nvme": float("inf")}
    seq = ("vram", "ram", "nvme")
    used = {"vram": 0, "ram": 0, "nvme": 0}
    mass = {"vram": 0.0, "ram": 0.0, "nvme": 0.0}
    tiers: dict[tuple[int, int], str] = {}
    k = 0
    for c, il, e in flat:
        b = int(sizes[il][e])
        while used[seq[k]] + b > budgets[seq[k]]:
            k += 1
        t = seq[k]
        tiers[(il, e)] = t
        used[t] += b
        mass[t] += float(c) / max(n_layer, 1)

    report = {
        t: {
            "experts": sum(1 for v in tiers.values() if v == t),
            "gib": round(used[t] / 2**30, 3),
            "routing_share": round(mass[t], 4),
        }
        for t in seq
    }
    return tiers, report


def load_counts(paths: list[str], reader_cls):
    np_mod = _require_numpy()
    total = None
    for p in paths:
        r = reader_cls(p)
        layers = {}
        for t in r.tensors:
            m = re.match(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight\.counts$", t.name)
            if m and m.group(2) == "down":
                layers[int(m.group(1))] = np_mod.asarray(t.data, dtype=np_mod.float64).reshape(-1)
        if not layers:
            raise SystemExit(f"error: {p} has no ffn_down_exps counts (not an MoE imatrix?)")
        c = np_mod.stack([layers[i] for i in sorted(layers)])
        row_sums = c.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        c = c / row_sums
        total = c if total is None else total + c
    return total / len(paths)


def expert_ranges(model: str, reader_cls) -> dict[tuple[int, int], list[tuple[str, int, int]]]:
    out: dict[tuple[int, int], list[tuple[str, int, int]]] = {}
    for f in shards(model):
        r = reader_cls(str(f))
        for t in r.tensors:
            m = EXPS.match(t.name)
            if not m:
                continue
            il = int(m.group(1))
            n_expert = int(t.shape[-1])
            per = int(t.n_bytes) // n_expert
            base = int(t.data_offset)
            for e in range(n_expert):
                out.setdefault((il, e), []).append((str(f), base + e * per, per))
    return out


def cmd_plan(a) -> None:
    np_mod = _require_numpy()
    reader_cls = _load_gguf_reader(a.gguf_py_path)
    counts = load_counts(a.imatrix, reader_cls)
    ranges = expert_ranges(a.model, reader_cls)
    n_layer, n_expert = counts.shape
    sizes = [[0] * n_expert for _ in range(n_layer)]
    missing = 0
    for il in range(n_layer):
        for e in range(n_expert):
            rs = ranges.get((il, e))
            if not rs:
                missing += 1
            else:
                sizes[il][e] = sum(n for _, _, n in rs)
    if missing:
        raise SystemExit(f"error: {missing} experts have no byte ranges in {a.model} (layer/expert mismatch?)")
    tiers, report = allocate_tiers(counts.tolist(), sizes, a.vram_gib * 2**30, a.ram_gib * 2**30)
    mean_mib = float(np_mod.asarray(sizes, dtype=np_mod.float64).mean()) / 2**20
    summary = {
        "model": str(a.model),
        "imatrix": a.imatrix,
        "n_layer": int(n_layer),
        "n_expert": int(n_expert),
        "expert_mib_mean": round(mean_mib, 3),
        "tiers": report,
    }
    print(json.dumps(summary, indent=2))
    if a.out:
        ram = [r for k, t in tiers.items() if t == "ram" for r in ranges[k]]
        payload = {
            "model": str(a.model),
            "imatrix": a.imatrix,
            "vram_gib": a.vram_gib,
            "ram_gib": a.ram_gib,
            "report": report,
            "ram_ranges": sorted(ram),
            "tier_of": {f"{il}.{e}": t for (il, e), t in tiers.items()},
        }
        Path(a.out).write_text(json.dumps(payload), encoding="utf-8")
        print(f"wrote {a.out}")


def cmd_pin(a) -> None:
    import ctypes

    np_mod = _require_numpy()
    plan = json.loads(Path(a.tiers).read_text(encoding="utf-8"))
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    libc.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    page = mmap.PAGESIZE
    maps = []
    locked = 0
    for f, off, n in merge_ranges(plan["ram_ranges"]):
        start = off - off % page
        length = n + (off - start)
        fd = os.open(f, os.O_RDONLY)
        try:
            mm = mmap.mmap(fd, length, mmap.MAP_SHARED, mmap.PROT_READ, offset=start)
        finally:
            os.close(fd)
        arr = np_mod.frombuffer(mm, dtype=np_mod.uint8)
        if libc.mlock(ctypes.c_void_p(arr.ctypes.data), ctypes.c_size_t(length)) != 0:
            err = ctypes.get_errno()
            raise SystemExit(
                f"error: mlock failed after {locked / 2**30:.2f} GiB ({os.strerror(err)}). "
                "Raise memlock limit (see 03-linux-memory-guard/limits/install-memlock.sh)."
            )
        int(arr[::page].sum())  # fault every page in immediately
        maps.append((mm, arr))
        locked += length

    seen: set[tuple[str, int]] = set()
    tot = 0
    res = 0
    for (_, arr), (f, off, _) in zip(maps, merge_ranges(plan["ram_ranges"])):
        npg = (len(arr) + page - 1) // page
        vec = (ctypes.c_ubyte * npg)()
        libc.mincore(ctypes.c_void_p(arr.ctypes.data), ctypes.c_size_t(len(arr)), vec)
        first = (off - off % page) // page
        for i, v in enumerate(vec):
            if (f, first + i) not in seen:
                seen.add((f, first + i))
                tot += 1
                res += v & 1
    share = res / max(tot, 1)
    print(
        f"pinned {locked / 2**30:.2f} GiB in {len(maps)} ranges, resident {res * page / 2**30:.2f} of "
        f"{tot * page / 2**30:.2f} GiB unique ({100 * share:.2f}%) (pid {os.getpid()}); SIGTERM to release",
        flush=True,
    )
    if share < 0.99:
        raise SystemExit("error: under 99% of RAM tier is resident after mlock + touch")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    while True:
        time.sleep(3600)


def cmd_curves(a) -> None:
    np_mod = _require_numpy()
    reader_cls = _load_gguf_reader(a.gguf_py_path)
    sizes: dict[int, int] = {}
    for f in shards(a.model):
        for t in reader_cls(str(f)).tensors:
            m = EXPS.match(t.name)
            if m:
                il, ne = int(m.group(1)), int(t.shape[-1])
                sizes[il] = sizes.get(il, 0) + int(t.n_bytes) // ne
    per = np_mod.array([sizes[i] for i in sorted(sizes)], dtype=np_mod.float64)
    sets = {}
    for path in a.imatrix:
        c = load_counts([path], reader_cls)
        n_layer, n_expert = c.shape
        order = np_mod.argsort(-c, axis=None)
        b = per[order // n_expert]
        share = c.reshape(-1)[order] / n_layer
        cum_b, cum_s = np_mod.cumsum(b), np_mod.cumsum(share)
        sets[path] = order
        for v in a.vram:
            for r in a.ram:
                iv = int(np_mod.searchsorted(cum_b, v * 2**30, side="right"))
                ir = int(np_mod.searchsorted(cum_b, (v + r) * 2**30, side="right"))
                sv = float(cum_s[iv - 1]) if iv else 0.0
                sr = float(cum_s[ir - 1]) if ir else 0.0
                print(
                    json.dumps(
                        {
                            "imatrix": Path(path).name,
                            "model": Path(a.model).name,
                            "vram_gib": v,
                            "ram_gib": r,
                            "vram_share": round(sv, 4),
                            "ram_share": round(sr - sv, 4),
                            "nvme_share": round(1.0 - sr, 4),
                            "nvme_gib": round(max(0.0, float(cum_b[-1]) / 2**30 - v - r), 2),
                        }
                    )
                )
    paths = list(sets)
    for i in range(len(paths)):
        for j in range(i + 1, len(paths)):
            for frac in (0.1, 0.3, 0.5):
                k = int(len(sets[paths[i]]) * frac)
                ov = len(set(sets[paths[i]][:k].tolist()) & set(sets[paths[j]][:k].tolist())) / max(k, 1)
                print(
                    json.dumps(
                        {
                            "overlap_top": frac,
                            "a": Path(paths[i]).name,
                            "b": Path(paths[j]).name,
                            "shared": round(ov, 3),
                        }
                    )
                )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Partition MoE experts into VRAM / RAM / NVMe tiers.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("plan", help="Compute tier plan from llama-imatrix counts")
    p.add_argument("--imatrix", action="append", required=True)
    p.add_argument("--model", required=True, help="First shard of the GGUF model")
    p.add_argument("--vram-gib", type=float, required=True)
    p.add_argument("--ram-gib", type=float, required=True)
    p.add_argument("--gguf-py-path", type=Path, default=None)
    p.add_argument("--out")

    p = sub.add_parser("pin", help="mlock RAM-tier byte ranges and hold them resident")
    p.add_argument("tiers")

    p = sub.add_parser("curves", help="Sweep VRAM x RAM routing-share curves")
    p.add_argument("--imatrix", action="append", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--vram", type=lambda x: [float(v) for v in x.split(",")], default=[21.5, 23.0])
    p.add_argument("--ram", type=lambda x: [float(v) for v in x.split(",")], default=[0, 12, 23, 55])
    p.add_argument("--gguf-py-path", type=Path, default=None)

    a = ap.parse_args(argv)
    {"plan": cmd_plan, "pin": cmd_pin, "curves": cmd_curves}[a.cmd](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
