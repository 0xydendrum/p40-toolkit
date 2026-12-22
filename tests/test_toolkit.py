"""Lightweight CPU-only verification suite for p40-toolkit.

Never touches GPUs, CUDA drivers, or large RAM allocations.
Run with: CUDA_VISIBLE_DEVICES="" pytest -v tests/test_toolkit.py
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

SHELL_SCRIPTS = [
    ROOT / "01-hardware-setup/p40-power-cap/install-p40-cap.sh",
    ROOT / "01-hardware-setup/p40-power-cap/uninstall-p40-cap.sh",
    ROOT / "01-hardware-setup/p40-burn/p40-burn.sh",
    ROOT / "01-hardware-setup/cooling/fans-max.sh",
    ROOT / "01-hardware-setup/cooling/fans-auto.sh",
    ROOT / "02-ampere-tuning/ampere-mem-sweep.sh",
    ROOT / "03-linux-memory-guard/limits/install-memlock.sh",
    ROOT / "03-linux-memory-guard/guard/guarded",
]

PYTHON_SCRIPTS = [
    ROOT / "03-linux-memory-guard/guard/memguard.py",
    ROOT / "03-linux-memory-guard/cache/evict-page-cache.py",
    ROOT / "04-diagnostics-probes/nvml-audit.py",
    ROOT / "04-diagnostics-probes/io-probe.py",
    ROOT / "04-diagnostics-probes/gguf-mix.py",
    ROOT / "04-diagnostics-probes/bench-openai-tps.py",
    ROOT / "05-moe-placement-tuning/expert-tiers.py",
]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _env() -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    return env


@pytest.mark.parametrize("script", SHELL_SCRIPTS, ids=lambda p: p.name)
def test_shell_syntax_and_help(script: Path) -> None:
    assert script.is_file()
    res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"bash -n failed for {script}: {res.stderr}"
    h = subprocess.run(["bash", str(script), "--help"], capture_output=True, text=True, env=_env(), check=False)
    assert h.returncode == 0, f"--help failed for {script}: {h.stderr}"
    assert "Usage:" in h.stdout


@pytest.mark.parametrize(
    "script,args",
    [
        (ROOT / "01-hardware-setup/p40-power-cap/install-p40-cap.sh", ["--watts", "200", "--dry-run"]),
        (ROOT / "01-hardware-setup/p40-power-cap/uninstall-p40-cap.sh", ["--dry-run"]),
        (ROOT / "01-hardware-setup/p40-burn/p40-burn.sh", ["--dry-run"]),
        (ROOT / "01-hardware-setup/cooling/fans-max.sh", ["--dry-run"]),
        (ROOT / "01-hardware-setup/cooling/fans-auto.sh", ["--dry-run"]),
        (ROOT / "02-ampere-tuning/ampere-mem-sweep.sh", ["--dry-run"]),
        (ROOT / "03-linux-memory-guard/limits/install-memlock.sh", ["--user", "testuser", "--gib", "16", "--dry-run"]),
    ],
    ids=lambda x: x.name if isinstance(x, Path) else "args",
)
def test_shell_dry_run(script: Path, args: list[str]) -> None:
    res = subprocess.run(["bash", str(script), *args], capture_output=True, text=True, env=_env(), check=False)
    assert res.returncode == 0, f"--dry-run failed for {script}: {res.stderr}"
    assert "[dry-run]" in res.stdout


def test_executable_bits() -> None:
    for p in SHELL_SCRIPTS + PYTHON_SCRIPTS:
        assert os.access(p, os.X_OK), f"missing executable bit on {p.relative_to(ROOT)}"


def test_memguard_logic_and_cli() -> None:
    mg = _load_module("memguard", ROOT / "03-linux-memory-guard/guard/memguard.py")
    mi = mg.parse_meminfo("MemTotal:       32768000 kB\nMemAvailable:    8388608 kB\n")
    assert abs(mi["MemAvailable"] - 8.0) < 1e-3

    sent: list[tuple[int, int]] = []
    cfg = mg.GuardConfig(
        pause_gb=6.0,
        resume_gb=10.0,
        kill_gb=2.5,
        disks={"/data": 15.0},
        dry_run=False,
        check_gpu=False,
    )
    state = mg.GuardState()
    fake_procs = lambda _pat: [(4.2, 4242, "llama-server -m test.gguf")]
    fake_sig = lambda pid, sig, _dry: (sent.append((pid, sig)) or True)

    # Low RAM -> SIGSTOP
    acts = mg.evaluate_once(
        cfg, state, mem_fn=lambda: {"MemAvailable": 5.0}, procs_fn=fake_procs, disk_fn=lambda _m: 30.0, sig_fn=fake_sig
    )
    assert len(acts) == 1 and sent[-1] == (4242, signal.SIGSTOP) and 4242 in state.paused_ram

    # Recovered RAM -> SIGCONT
    acts = mg.evaluate_once(
        cfg, state, mem_fn=lambda: {"MemAvailable": 12.0}, procs_fn=fake_procs, disk_fn=lambda _m: 30.0, sig_fn=fake_sig
    )
    assert len(acts) == 1 and sent[-1] == (4242, signal.SIGCONT) and not state.paused_ram

    # Critical RAM while stopped -> SIGTERM + SIGCONT, then SIGKILL on next pass
    sent.clear()
    acts = mg.evaluate_once(
        cfg, state, mem_fn=lambda: {"MemAvailable": 5.0}, procs_fn=fake_procs, disk_fn=lambda _m: 30.0, sig_fn=fake_sig
    )
    assert (4242, signal.SIGSTOP) in sent
    sent.clear()
    acts = mg.evaluate_once(
        cfg, state, mem_fn=lambda: {"MemAvailable": 1.5}, procs_fn=fake_procs, disk_fn=lambda _m: 30.0, sig_fn=fake_sig
    )
    assert sent == [(4242, signal.SIGTERM), (4242, signal.SIGCONT)]
    sent.clear()
    acts = mg.evaluate_once(
        cfg, state, mem_fn=lambda: {"MemAvailable": 1.5}, procs_fn=fake_procs, disk_fn=lambda _m: 30.0, sig_fn=fake_sig
    )
    assert sent == [(4242, signal.SIGKILL)]

    # Dual disks: one full + one healthy must NOT oscillate (no SIGCONT while any mount is low)
    cfg2 = mg.GuardConfig(
        pause_gb=6.0,
        resume_gb=10.0,
        kill_gb=2.5,
        disks={"/a": 15.0, "/b": 15.0},
        dry_run=False,
        check_gpu=False,
    )
    state2 = mg.GuardState()
    fake_dl = lambda _pat: [(0.1, 7777, "hf download model")]
    sent.clear()
    mg.evaluate_once(
        cfg2,
        state2,
        mem_fn=lambda: {"MemAvailable": 20.0},
        procs_fn=fake_dl,
        disk_fn=lambda m: 10.0 if m == "/a" else 50.0,
        sig_fn=fake_sig,
    )
    assert sent == [(7777, signal.SIGSTOP)] and 7777 in state2.paused_disk
    # Both recovered (+5 GiB hysteresis) -> SIGCONT
    sent.clear()
    mg.evaluate_once(
        cfg2,
        state2,
        mem_fn=lambda: {"MemAvailable": 20.0},
        procs_fn=fake_dl,
        disk_fn=lambda _m: 22.0,
        sig_fn=fake_sig,
    )
    assert sent == [(7777, signal.SIGCONT)] and not state2.paused_disk

    # RAM resume must NOT continue a PID that is still disk-paused
    state2.paused_ram.add(7777)
    state2.paused_disk.add(7777)
    sent.clear()
    mg.evaluate_once(
        cfg2,
        state2,
        mem_fn=lambda: {"MemAvailable": 20.0},
        procs_fn=fake_dl,
        disk_fn=lambda _m: 18.0,
        sig_fn=fake_sig,
    )
    assert sent == [] and 7777 in state2.paused_disk

    # CLI dry-run once
    cli = subprocess.run(
        [sys.executable, str(ROOT / "03-linux-memory-guard/guard/memguard.py"), "--once", "--dry-run"],
        capture_output=True,
        text=True,
        env=_env(),
        check=False,
    )
    assert cli.returncode == 0, cli.stderr


def test_evict_page_cache_dry_run(tmp_path: Path) -> None:
    model = tmp_path / "tiny.gguf"
    model.write_bytes(b"\x00" * 4096)
    res = subprocess.run(
        [
            sys.executable,
            str(ROOT / "03-linux-memory-guard/cache/evict-page-cache.py"),
            "--root",
            str(tmp_path),
            "--min-mib",
            "0",
            "--dry-run",
            "--json",
        ],
        capture_output=True,
        text=True,
        env=_env(),
        check=False,
    )
    assert res.returncode == 0, res.stderr
    payload = json.loads(res.stdout)
    assert payload["dry_run"] is True
    assert payload["files"] == 1
    assert payload["paths"] == [str(model)]


def test_nvml_audit_getter_only_and_redaction() -> None:
    mod = _load_module("nvml_audit", ROOT / "04-diagnostics-probes/nvml-audit.py")
    for ok_sym in ("nvmlInit_v2", "nvmlShutdown", "nvmlDeviceGetName", "nvmlSystemGetDriverVersion"):
        mod.check_getter_name(ok_sym)
    for bad_sym in (
        "nvmlDeviceSetMemClkVfOffset",
        "nvmlDeviceSetPowerManagementLimit",
        "nvmlDeviceResetApplicationsClocks",
        "nvmlDeviceSetApplicationsClocks",
    ):
        with pytest.raises(AssertionError):
            mod.check_getter_name(bad_sym)
    assert mod.redact_uuid("GPU-12345678-aaaa-bbbb-cccc-000000000000") == "GPU-REDACTED"
    assert mod.redact_uuid("Tesla P40") == "Tesla P40"


def test_bench_openai_sse_parser() -> None:
    mod = _load_module("bench_tps", ROOT / "04-diagnostics-probes/bench-openai-tps.py")
    ticks = iter([10.5, 12.5])
    lines = [
        'data: {"choices":[{"delta":{"content":"hello "}}]}',
        'data: {"choices":[{"delta":{"content":"world"}}]}',
        'data: {"choices":[],"usage":{"prompt_tokens":20,"completion_tokens":11}}',
        "data: [DONE]",
    ]
    res = mod.parse_sse_lines(lines, t0=10.0, now_fn=lambda: next(ticks))
    assert res["text"] == "hello world"
    assert res["prompt_tokens"] == 20
    assert res["completion_tokens"] == 11
    assert res["prefill_tps"] == 40.0
    assert res["decode_tps"] == 5.0


def test_expert_tiers_pure_python() -> None:
    mod = _load_module("expert_tiers", ROOT / "05-moe-placement-tuning/expert-tiers.py")
    assert len(mod.shards("/tmp/m-00001-of-00003.gguf")) == 3
    assert mod.merge_ranges([("a.gguf", 0, 100), ("a.gguf", 100, 50), ("a.gguf", 200, 10)]) == [
        ["a.gguf", 0, 150],
        ["a.gguf", 200, 10],
    ]
    counts = [[0.7, 0.2, 0.1], [0.5, 0.3, 0.2]]
    sizes = [[100, 100, 100], [100, 100, 100]]
    tiers, report = mod.allocate_tiers(counts, sizes, vram_bytes=200, ram_bytes=200)
    assert tiers[(0, 0)] == "vram"
    assert tiers[(1, 0)] == "vram"
    assert report["vram"]["experts"] == 2
    assert report["ram"]["experts"] == 2
    assert report["nvme"]["experts"] == 2


def test_diagrams_svg_and_html_pairs() -> None:
    diag_dir = ROOT / "diagrams"
    svgs = sorted(diag_dir.glob("*.svg"))
    assert len(svgs) == 8, f"expected 8 SVGs, got {[s.name for s in svgs]}"
    for svg in svgs:
        html = svg.with_suffix(".html")
        assert html.is_file(), f"missing matching HTML for {svg.name}"
        ET.parse(svg)


def test_markdown_local_links_resolve() -> None:
    link_re = re.compile(r"!?\[[^\]]*\]\(([^)#\s]+)(?:#[^)]*)?\)")
    broken: list[str] = []
    for md in sorted(ROOT.rglob("*.md")):
        text = md.read_text(encoding="utf-8")
        for m in link_re.finditer(text):
            target = m.group(1)
            if target.startswith(("http://", "https://", "mailto:", "data:")):
                continue
            resolved = (md.parent / target).resolve()
            if not resolved.exists():
                broken.append(f"{md.relative_to(ROOT)} -> {target}")
    assert not broken, "Broken markdown links:\n" + "\n".join(broken)


def test_privacy_and_scrubbing_gate() -> None:
    # Generic secret/path/PII regexes (never commit personal tokens into this file).
    patterns = [
        ("gpu_uuid", re.compile(r"GPU-[0-9a-f]{8}-[0-9a-f]{4}-", re.IGNORECASE)),
        ("email", re.compile(r"[\w.+-]+@[\w-]+\.\w+")),
        ("unix_home", re.compile(r"/home/")),
        ("macos_home", re.compile(r"/Users/")),
        ("windows_home", re.compile(r"C:\\Users\\", re.IGNORECASE)),
    ]
    # Optional untracked local denylist (one regex per non-comment line).
    denylist_file = ROOT / "tests/.private-denylist"
    if denylist_file.is_file():
        for idx, line in enumerate(denylist_file.read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            if line and not line.startswith("#"):
                patterns.append((f"private_denylist:{idx}", re.compile(line, re.IGNORECASE)))

    # Allowed public noreply / placeholder email domains.
    allowed_emails = {"users.noreply.github.com", "example.com"}
    skip_dirs = {".git", "__pycache__", ".pytest_cache"}
    hits: list[str] = []

    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        if any(part in skip_dirs for part in path.parts):
            continue
        if path == Path(__file__).resolve() or path == denylist_file:
            continue
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for label, rx in patterns:
            for match in rx.finditer(content):
                if label == "email":
                    domain = match.group(0).split("@", 1)[1].lower()
                    if domain in allowed_emails:
                        continue
                if label == "gpu_uuid" and match.group(0).startswith("GPU-00000000-0000-"):
                    continue
                if label == "gpu_uuid" and match.group(0).startswith("GPU-12345678-"):
                    continue
                hits.append(f"{path.relative_to(ROOT)} matched {label}: {match.group(0)!r}")
                break

    assert not hits, "Privacy/scrubbing hits found:\n" + "\n".join(hits)
