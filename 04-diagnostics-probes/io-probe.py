#!/usr/bin/env python3
"""Read-only storage probe: random 4 KiB reads at several queue depths plus
sequential 1 MiB reads on one large file. Emits one JSON line per test.

Drops the target file's cached pages via POSIX_FADV_DONTNEED before each test
(no root required on files you can read). Nothing is written.
For queue depths > 16, use `fio` or `io_uring` (Python threads saturate past ~16).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import time
from pathlib import Path


def _drop_cache(fd: int) -> None:
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


def _advise(fd: int, attr: str) -> None:
    if hasattr(os, "posix_fadvise") and hasattr(os, attr):
        try:
            os.posix_fadvise(fd, 0, 0, getattr(os, attr))
        except OSError:
            pass


def random_reads(path: Path, size: int, qd: int, secs: float, block: int = 4096) -> dict:
    fd = os.open(str(path), os.O_RDONLY)
    try:
        _advise(fd, "POSIX_FADV_RANDOM")
        _drop_cache(fd)
        counts = [0] * qd
        lats: list[list[float]] = [[] for _ in range(qd)]
        stop = time.monotonic() + secs
        n_blocks = size // block

        def worker(idx: int) -> None:
            rnd = random.Random(idx)
            while time.monotonic() < stop:
                off = rnd.randrange(n_blocks) * block
                t0 = time.perf_counter()
                try:
                    os.pread(fd, block, off)
                except OSError as exc:
                    print(f"error: pread failed at offset {off}: {exc}", file=sys.stderr)
                    break
                lats[idx].append(time.perf_counter() - t0)
                counts[idx] += 1

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(qd)]
        t_start = time.monotonic()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        elapsed = max(time.monotonic() - t_start, 1e-9)
    finally:
        os.close(fd)

    all_l = sorted(x for bucket in lats for x in bucket)
    n = sum(counts)
    p50 = round(all_l[len(all_l) // 2] * 1e6, 1) if all_l else None
    p99 = round(all_l[int(len(all_l) * 0.99)] * 1e6, 1) if all_l else None
    return {
        "test": f"rand{block // 1024}k_qd{qd}",
        "iops": round(n / elapsed),
        "mb_s": round(n * block / elapsed / 1e6, 1),
        "lat_us_p50": p50,
        "lat_us_p99": p99,
    }


def seq_reads(path: Path, size: int, secs: float, block: int = 1 << 20) -> dict:
    fd = os.open(str(path), os.O_RDONLY)
    try:
        _advise(fd, "POSIX_FADV_SEQUENTIAL")
        _drop_cache(fd)
        off = random.Random(9).randrange(max(1, size - block))
        n = 0
        stop = time.monotonic() + secs
        t0 = time.monotonic()
        while time.monotonic() < stop and off + block <= size:
            chunk = os.pread(fd, block, off)
            if not chunk:
                break
            n += len(chunk)
            off += len(chunk)
        elapsed = max(time.monotonic() - t0, 1e-9)
        _drop_cache(fd)
    finally:
        os.close(fd)
    return {"test": f"seq{block // (1 << 20)}m_qd1", "mb_s": round(n / elapsed / 1e6, 1)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Read-only NVMe/SSD probe (JSONL output).")
    ap.add_argument("file", type=Path, help="Large file to read from (ideally larger than RAM)")
    ap.add_argument("--secs", type=float, default=12.0, help="Seconds per test (default: 12)")
    ap.add_argument("--qds", type=lambda s: [int(x) for x in s.split(",")], default=[1, 4, 16], help="Queue depths")
    ap.add_argument("--block-bytes", type=int, default=4096, help="Random read block size (default: 4096)")
    args = ap.parse_args(argv)

    if args.block_bytes <= 0 or any(q <= 0 for q in args.qds) or args.secs <= 0:
        print("error: --block-bytes, --qds, and --secs must be positive", file=sys.stderr)
        return 2
    if not args.file.is_file():
        print(f"error: file not found: {args.file}", file=sys.stderr)
        return 2
    size = args.file.stat().st_size
    if size <= args.block_bytes:
        print(f"error: file must be larger than {args.block_bytes} bytes", file=sys.stderr)
        return 2

    print(json.dumps({"file": str(args.file), "gib": round(size / 2**30, 3)}), flush=True)
    for qd in args.qds:
        print(json.dumps(random_reads(args.file, size, qd, args.secs, args.block_bytes)), flush=True)
    if size >= (1 << 20):
        print(json.dumps(seq_reads(args.file, size, args.secs)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
