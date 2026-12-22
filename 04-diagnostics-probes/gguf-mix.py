#!/usr/bin/env python3
"""Inspect GGUF quantization mix, architecture, and SSM/GDN tensor counts.

Helps decide whether a model relies heavily on int8 DP4A/IMMA kernels (good for
P40) versus F16/BF16 tensors (1/64 FP16 throughput on GP102/P40).

Requires either `pip install gguf` or `--gguf-py-path /path/to/llama.cpp/gguf-py`.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path


def _load_gguf_reader(extra_path: Path | None):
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


def inspect_gguf(path: Path, reader_cls) -> dict:
    r = reader_cls(str(path))
    arch = "unknown"
    if "general.architecture" in r.fields:
        f = r.fields["general.architecture"]
        arch = bytes(f.parts[f.data[0]]).decode("utf-8", errors="replace")
    by_type: collections.Counter[str] = collections.Counter()
    fp_names: dict[str, set[str]] = collections.defaultdict(set)
    ssm_count = 0
    for t in r.tensors:
        tname = t.tensor_type.name
        by_type[tname] += int(t.n_bytes)
        if tname in ("F16", "BF16", "F32"):
            fp_names[tname].add(t.name.split(".")[-2] if t.name.count(".") > 1 else t.name)
        if "ssm" in t.name or "gdn" in t.name:
            ssm_count += 1
    total = max(1, sum(by_type.values()))
    return {
        "file": path.name,
        "architecture": arch,
        "total_gib": round(sum(by_type.values()) / 2**30, 3),
        "ssm_or_gdn_tensors": ssm_count,
        "breakdown": [
            {
                "type": k,
                "pct": round(100.0 * v / total, 2),
                "bytes": v,
                "sample_roles": sorted(fp_names[k])[:8] if k in fp_names else [],
            }
            for k, v in by_type.most_common()
        ],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Report GGUF quantization mix by byte share.")
    ap.add_argument("files", nargs="+", type=Path, help="GGUF file(s) to inspect")
    ap.add_argument("--gguf-py-path", type=Path, default=None, help="Path to llama.cpp/gguf-py")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    args = ap.parse_args(argv)

    reader_cls = _load_gguf_reader(args.gguf_py_path)
    results = []
    for p in args.files:
        if not p.is_file():
            print(f"error: file not found: {p}", file=sys.stderr)
            return 2
        results.append(inspect_gguf(p, reader_cls))

    if args.json:
        print(json.dumps(results, indent=2))
    else:
        for res in results:
            print(
                f"== {res['file']}  arch={res['architecture']}  "
                f"{res['total_gib']:.2f} GiB  ssm/gdn_tensors={res['ssm_or_gdn_tensors']}"
            )
            for row in res["breakdown"]:
                extra = f"  {row['sample_roles']}" if row["sample_roles"] else ""
                print(f"   {row['type']:10s} {row['pct']:5.1f}%{extra}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
