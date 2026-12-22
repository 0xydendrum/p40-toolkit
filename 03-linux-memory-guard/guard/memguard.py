#!/usr/bin/env python3
"""memguard: keep local LLM jobs from exhausting RAM, display VRAM, or disks.

Monitors every --interval seconds (or once with --once):
  - RAM:  SIGSTOP the largest guarded job (by RSS) when MemAvailable < --pause-gb;
          SIGCONT paused jobs when MemAvailable > --resume-gb;
          SIGTERM the largest guarded job when MemAvailable < --kill-gb.
  - GPU:  Optionally logs/notifies if a display GPU's used VRAM exceeds
          total - --gpu-reserve-gb (VRAM cannot be freed by SIGSTOP).
  - Disk: SIGSTOP guarded downloaders when free space on a watched mount drops
          below its floor; SIGCONT when free space rises 5 GiB above the floor.

The desktop, browsers, and this script are never touched.
"""
from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

DEFAULT_GUARDED = (
    r"(llama-server|llama-bench|vllm|sglang|strata\.py|python.*train|"
    r"hf download|huggingface-cli|snapshot_download|pytest)"
)
DEFAULT_DOWNLOADERS = r"(hf download|huggingface-cli|snapshot_download|rsync)"


@dataclass
class GuardState:
    paused_ram: set[int] = field(default_factory=set)
    paused_disk: set[int] = field(default_factory=set)
    termed: dict[int, float] = field(default_factory=dict)
    last_gpu_note: float = 0.0


@dataclass
class GuardConfig:
    pause_gb: float = 6.0
    resume_gb: float = 10.0
    kill_gb: float = 2.5
    gpu_reserve_gb: float = 1.0
    disks: dict[str, float] = field(default_factory=dict)
    guarded_re: re.Pattern[str] = field(default_factory=lambda: re.compile(DEFAULT_GUARDED))
    downloader_re: re.Pattern[str] = field(default_factory=lambda: re.compile(DEFAULT_DOWNLOADERS))
    interval: float = 5.0
    log_file: Path | None = None
    notify: bool = False
    dry_run: bool = False
    check_gpu: bool = False


def parse_meminfo(text: str) -> dict[str, float]:
    """Parse /proc/meminfo text into GiB floats."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        k, rest = line.split(":", 1)
        parts = rest.split()
        if not parts:
            continue
        try:
            out[k.strip()] = int(parts[0]) / 1048576.0
        except ValueError:
            continue
    return out


def read_meminfo() -> dict[str, float]:
    return parse_meminfo(Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace"))


def find_matching_procs(
    pattern: re.Pattern[str],
    uid: int | None = None,
    self_pid: int | None = None,
) -> list[tuple[float, int, str]]:
    """Return [(rss_gib, pid, cmd_prefix), ...] owned by uid matching pattern, largest first."""
    uid = os.getuid() if uid is None else uid
    self_pid = os.getpid() if self_pid is None else self_pid
    page_size = os.sysconf("SC_PAGE_SIZE")
    out: list[tuple[float, int, str]] = []
    proc_root = Path("/proc")
    if not proc_root.exists():
        return out
    for p in proc_root.iterdir():
        if not p.name.isdigit() or int(p.name) == self_pid:
            continue
        try:
            cmd = (p / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
            if not pattern.search(cmd) or "memguard" in cmd:
                continue
            status = (p / "status").read_text(errors="replace")
            if f"\nUid:\t{uid}\t" not in status and not status.startswith(f"Uid:\t{uid}\t"):
                continue
            rss_pages = int((p / "statm").read_text(errors="replace").split()[1])
            rss_gib = rss_pages * page_size / float(2**30)
            out.append((rss_gib, int(p.name), cmd[:160].strip()))
        except (OSError, ValueError, IndexError):
            continue
    return sorted(out, reverse=True)


def query_gpus() -> list[tuple[int, str, float, float]]:
    """Query nvidia-smi for (index, name, used_gib, total_gib)."""
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if res.returncode != 0:
        return []
    out: list[tuple[int, str, float, float]] = []
    for line in res.stdout.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) != 4:
            continue
        try:
            out.append((int(parts[0]), parts[1], float(parts[2]) / 1024.0, float(parts[3]) / 1024.0))
        except ValueError:
            continue
    return out


def disk_free_gib(mount: str) -> float | None:
    try:
        st = os.statvfs(mount)
        return st.f_bavail * st.f_frsize / float(2**30)
    except OSError:
        return None


def signal_pid(pid: int, sig: int, dry_run: bool = False) -> bool:
    if dry_run:
        return True
    try:
        os.kill(pid, sig)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def emit_log(cfg: GuardConfig, msg: str, notify: bool = False) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    if cfg.log_file is not None:
        try:
            cfg.log_file.parent.mkdir(parents=True, exist_ok=True)
            with cfg.log_file.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except OSError:
            pass
    if notify and cfg.notify and not cfg.dry_run:
        try:
            subprocess.run(["notify-send", "-u", "critical", "memguard", msg], capture_output=True, check=False)
        except OSError:
            pass


def evaluate_once(
    cfg: GuardConfig,
    state: GuardState,
    *,
    mem_fn: Callable[[], dict[str, float]] = read_meminfo,
    procs_fn: Callable[[re.Pattern[str]], list[tuple[float, int, str]]] = find_matching_procs,
    gpus_fn: Callable[[], list[tuple[int, str, float, float]]] = query_gpus,
    disk_fn: Callable[[str], float | None] = disk_free_gib,
    sig_fn: Callable[[int, int, bool], bool] = signal_pid,
    now: float | None = None,
) -> list[str]:
    """Run one monitoring pass and return human-readable action messages."""
    ts = time.time() if now is None else now
    actions: list[str] = []
    avail = mem_fn().get("MemAvailable", float("inf"))

    # Prune dead PIDs from tracking sets in non-dry runs when using live /proc.
    if not cfg.dry_run and procs_fn is find_matching_procs:
        state.paused_ram = {pid for pid in state.paused_ram if Path(f"/proc/{pid}").exists()}
        state.paused_disk = {pid for pid in state.paused_disk if Path(f"/proc/{pid}").exists()}
        state.termed = {pid: t for pid, t in state.termed.items() if Path(f"/proc/{pid}").exists()}

    if avail < cfg.kill_gb:
        for rss, pid, cmd in procs_fn(cfg.guarded_re):
            if pid in state.termed:
                if sig_fn(pid, signal.SIGKILL, cfg.dry_run):
                    state.paused_ram.discard(pid)
                    state.paused_disk.discard(pid)
                    state.termed.pop(pid, None)
                    msg = f"RAM {avail:.1f} GiB < kill {cfg.kill_gb:.1f}: SIGKILL pid {pid} ({rss:.1f} GiB) {cmd}"
                    actions.append(msg)
                    emit_log(cfg, msg, notify=True)
                break
            if sig_fn(pid, signal.SIGTERM, cfg.dry_run):
                # Stopped processes ignore SIGTERM until continued.
                if pid in state.paused_ram or pid in state.paused_disk:
                    sig_fn(pid, signal.SIGCONT, cfg.dry_run)
                state.paused_ram.discard(pid)
                state.paused_disk.discard(pid)
                state.termed[pid] = ts
                msg = f"RAM {avail:.1f} GiB < kill {cfg.kill_gb:.1f}: SIGTERM pid {pid} ({rss:.1f} GiB) {cmd}"
                actions.append(msg)
                emit_log(cfg, msg, notify=True)
                break
    elif avail < cfg.pause_gb:
        for rss, pid, cmd in procs_fn(cfg.guarded_re):
            if pid not in state.paused_ram and sig_fn(pid, signal.SIGSTOP, cfg.dry_run):
                state.paused_ram.add(pid)
                msg = f"RAM {avail:.1f} GiB < pause {cfg.pause_gb:.1f}: SIGSTOP pid {pid} ({rss:.1f} GiB) {cmd}"
                actions.append(msg)
                emit_log(cfg, msg, notify=True)
                break
    elif avail > cfg.resume_gb and state.paused_ram:
        for pid in sorted(list(state.paused_ram)):
            state.paused_ram.discard(pid)
            if pid in state.paused_disk:
                continue
            if sig_fn(pid, signal.SIGCONT, cfg.dry_run):
                msg = f"RAM {avail:.1f} GiB > resume {cfg.resume_gb:.1f}: SIGCONT pid {pid}"
                actions.append(msg)
                emit_log(cfg, msg, notify=True)

    if cfg.check_gpu:
        for idx, name, used, total in gpus_fn():
            if used > total - cfg.gpu_reserve_gb and ts - state.last_gpu_note >= 60.0:
                state.last_gpu_note = ts
                msg = f"GPU {idx} ({name}): {used:.1f}/{total:.1f} GiB used (reserve {cfg.gpu_reserve_gb:.1f} GiB)"
                actions.append(msg)
                emit_log(cfg, msg, notify=True)

    low_mounts: list[tuple[str, float, float]] = []
    all_recovered = bool(cfg.disks)
    for mount, floor in cfg.disks.items():
        free = disk_fn(mount)
        if free is None:
            continue
        if free < floor:
            low_mounts.append((mount, free, floor))
            all_recovered = False
        elif free <= floor + 5.0:
            all_recovered = False

    if low_mounts:
        mount, free, floor = low_mounts[0]
        for _, pid, cmd in procs_fn(cfg.downloader_re):
            if pid not in state.paused_disk and sig_fn(pid, signal.SIGSTOP, cfg.dry_run):
                state.paused_disk.add(pid)
                msg = f"disk {mount}: {free:.1f} GiB free < {floor:.1f}: SIGSTOP downloader pid {pid} {cmd}"
                actions.append(msg)
                emit_log(cfg, msg, notify=True)
    elif all_recovered and state.paused_disk:
        for pid in sorted(list(state.paused_disk)):
            state.paused_disk.discard(pid)
            if pid in state.paused_ram:
                continue
            if sig_fn(pid, signal.SIGCONT, cfg.dry_run):
                msg = f"disks recovered: SIGCONT downloader pid {pid}"
                actions.append(msg)
                emit_log(cfg, msg, notify=True)

    return actions


def parse_disk_spec(spec: str) -> tuple[str, float]:
    if ":" not in spec:
        raise argparse.ArgumentTypeError(f"expected MOUNT:FLOOR_GB (got {spec!r})")
    mount, floor_s = spec.rsplit(":", 1)
    try:
        floor = float(floor_s)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid GiB floor in {spec!r}") from exc
    if not mount or floor < 0:
        raise argparse.ArgumentTypeError(f"invalid mount/floor in {spec!r}")
    return mount, floor


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Monitor RAM, optional display VRAM, and disk floors for local LLM jobs.")
    ap.add_argument("--pause-gb", type=float, default=6.0, help="SIGSTOP largest guarded job below this free GiB")
    ap.add_argument("--resume-gb", type=float, default=10.0, help="SIGCONT paused jobs above this free GiB")
    ap.add_argument("--kill-gb", type=float, default=2.5, help="SIGTERM largest guarded job below this free GiB")
    ap.add_argument("--gpu-reserve-gb", type=float, default=1.0, help="Warn if GPU free VRAM drops below this GiB")
    ap.add_argument("--check-gpu", action="store_true", help="Enable nvidia-smi VRAM monitoring (off by default)")
    ap.add_argument("--watch-disk", action="append", type=parse_disk_spec, default=[], metavar="MOUNT:FLOOR_GB")
    ap.add_argument("--guarded-regex", default=DEFAULT_GUARDED, help="Regex matching guarded job command lines")
    ap.add_argument("--downloader-regex", default=DEFAULT_DOWNLOADERS, help="Regex matching downloader command lines")
    ap.add_argument("--interval", type=float, default=5.0, help="Polling interval in seconds")
    ap.add_argument("--log-file", type=Path, default=None, help="Optional log file path")
    ap.add_argument("--notify", action="store_true", help="Send desktop notifications via notify-send")
    ap.add_argument("--once", action="store_true", help="Run one check and exit")
    ap.add_argument("--dry-run", action="store_true", help="Log intended signals without sending them")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.kill_gb > args.pause_gb or args.pause_gb > args.resume_gb:
        print("error: require --kill-gb <= --pause-gb <= --resume-gb", file=sys.stderr)
        return 2
    cfg = GuardConfig(
        pause_gb=args.pause_gb,
        resume_gb=args.resume_gb,
        kill_gb=args.kill_gb,
        gpu_reserve_gb=args.gpu_reserve_gb,
        disks=dict(args.watch_disk),
        guarded_re=re.compile(args.guarded_regex),
        downloader_re=re.compile(args.downloader_regex),
        interval=max(0.5, args.interval),
        log_file=args.log_file,
        notify=args.notify,
        dry_run=args.dry_run,
        check_gpu=args.check_gpu,
    )
    state = GuardState()
    stop_flag = False

    def _handle_stop(_signum, _frame):
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGTERM, _handle_stop)
    emit_log(
        cfg,
        f"start: RAM kill<{cfg.kill_gb} pause<{cfg.pause_gb} resume>{cfg.resume_gb} GiB; "
        f"check_gpu={cfg.check_gpu}; disks={cfg.disks}; dry_run={cfg.dry_run}",
    )
    try:
        if args.once:
            evaluate_once(cfg, state)
            return 0
        while not stop_flag:
            evaluate_once(cfg, state)
            time.sleep(cfg.interval)
    except KeyboardInterrupt:
        emit_log(cfg, "stopped by KeyboardInterrupt")
    finally:
        for pid in sorted(state.paused_ram | state.paused_disk):
            if signal_pid(pid, signal.SIGCONT, cfg.dry_run):
                emit_log(cfg, f"exit cleanup: SIGCONT pid {pid}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
