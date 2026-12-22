#!/usr/bin/env python3
"""Evict large model files from the Linux DRAM page cache via POSIX_FADV_DONTNEED.

Requires no root privileges (advises the kernel on files you can open read-only).
Useful right before loading a large MoE/GGUF model so stale page cache from a
previous model does not crowd out pinned experts or trigger swap storms.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Iterable

DEFAULT_EXTS = (".gguf", ".safetensors", ".bin", ".pack", ".pt", ".npy")


def evict_page_cache(
    roots: Iterable[Path],
    *,
    exts: frozenset[str] = frozenset(DEFAULT_EXTS),
    min_bytes: int = 16 * 1024 * 1024,
    dry_run: bool = False,
) -> tuple[int, int, list[str]]:
    """Walk roots and advise POSIX_FADV_DONTNEED on matching files >= min_bytes."""
    count = 0
    total_bytes = 0
    advised: list[str] = []
    seen_inodes: set[tuple[int, int]] = set()
    has_fadvise = hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")

    for root in roots:
        if not root.exists():
            continue
        candidates = [root] if root.is_file() else (
            Path(dirpath) / fn
            for dirpath, _, filenames in os.walk(root)
            for fn in filenames
        )
        for p in candidates:
            if p.suffix.lower() not in exts:
                continue
            try:
                st = p.stat()
            except OSError:
                continue
            if st.st_size < min_bytes:
                continue
            key = (st.st_dev, st.st_ino)
            if key in seen_inodes:
                continue
            seen_inodes.add(key)
            if dry_run:
                count += 1
                total_bytes += st.st_size
                advised.append(str(p))
                continue
            if not has_fadvise:
                continue
            try:
                fd = os.open(str(p), os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    count += 1
                    total_bytes += st.st_size
                    advised.append(str(p))
                finally:
                    os.close(fd)
            except OSError:
                continue
    return count, total_bytes, advised


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evict large model files from Linux page cache (no root).")
    ap.add_argument("--root", action="append", type=Path, required=True, help="Directory or file to scan (repeatable)")
    ap.add_argument("--min-mib", type=float, default=16.0, help="Only advise files at least this size in MiB")
    ap.add_argument("--ext", action="append", default=[], help="Replacement file suffix (e.g. .gguf); repeatable")
    ap.add_argument("--dry-run", action="store_true", help="List matched files without calling posix_fadvise")
    ap.add_argument("--json", action="store_true", help="Emit JSON summary")
    args = ap.parse_args(argv)

    exts = frozenset((e if e.startswith(".") else f".{e}").lower() for e in (args.ext or DEFAULT_EXTS))
    min_bytes = max(0, int(args.min_mib * 1024 * 1024))
    count, total_bytes, files = evict_page_cache(args.root, exts=exts, min_bytes=min_bytes, dry_run=args.dry_run)

    if args.json:
        print(json.dumps({"dry_run": args.dry_run, "files": count, "gib": round(total_bytes / 2**30, 3), "paths": files}))
    else:
        verb = "Would advise" if args.dry_run else "Advised"
        print(f"{verb} POSIX_FADV_DONTNEED on {count} file(s) ({total_bytes / 2**30:.2f} GiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
