#!/usr/bin/env python3
"""Read-only NVML GPU capability, clock, P-state, VF-offset, power, PCIe, and
thermal audit. Emits JSON to stdout or --out.

Safety: `call()` asserts that only nvml*Get* (plus Init/Shutdown) symbols are
ever invoked — it strictly refuses any setter function.
"""
from __future__ import annotations

import argparse
import ctypes as C
import json
import re
import sys
from pathlib import Path

ERR = {
    0: "SUCCESS", 1: "UNINITIALIZED", 2: "INVALID_ARGUMENT", 3: "NOT_SUPPORTED",
    4: "NO_PERMISSION", 5: "ALREADY_INITIALIZED", 6: "NOT_FOUND", 7: "INSUFFICIENT_SIZE",
    8: "INSUFFICIENT_POWER", 9: "DRIVER_NOT_LOADED", 10: "TIMEOUT", 11: "IRQ_ISSUE",
    12: "LIBRARY_NOT_FOUND", 13: "FUNCTION_NOT_FOUND", 14: "CORRUPTED_INFOROM",
    15: "GPU_IS_LOST", 16: "RESET_REQUIRED", 17: "OPERATING_SYSTEM",
    18: "LIB_RM_VERSION_MISMATCH", 19: "IN_USE", 20: "MEMORY", 21: "NO_DATA",
    22: "VGPU_ECC_NOT_SUPPORTED", 23: "INSUFFICIENT_RESOURCES", 24: "FREQ_NOT_SUPPORTED",
    25: "ARGUMENT_VERSION_MISMATCH", 26: "DEPRECATED", 27: "NOT_READY",
    28: "GPU_NOT_FOUND", 29: "INVALID_STATE", 999: "UNKNOWN",
}
CLK = {"graphics": 0, "sm": 1, "mem": 2, "video": 3}
CLKID = {"current": 0, "app_target": 1, "app_default": 2, "customer_boost_max": 3}
REASONS = {
    0x1: "GpuIdle", 0x2: "ApplicationsClocksSetting", 0x4: "SwPowerCap",
    0x8: "HwSlowdown", 0x10: "SyncBoost", 0x20: "SwThermalSlowdown",
    0x40: "HwThermalSlowdown", 0x80: "HwPowerBrakeSlowdown", 0x100: "DisplayClockSetting",
}

_LIB = None


def check_getter_name(name: str) -> None:
    """Enforce read-only invariant: only getter/lifecycle NVML symbols are allowed."""
    if not (re.match(r"^nvml(Device|System)Get", name) or name in ("nvmlInit_v2", "nvmlShutdown")):
        raise AssertionError(f"refusing non-getter NVML symbol: {name}")
    if re.search(r"Set(?![a-z])", name):
        raise AssertionError(f"refusing setter NVML symbol: {name}")


def redact_uuid(value: object) -> object:
    if isinstance(value, str) and value.startswith("GPU-"):
        return "GPU-REDACTED"
    return value


def _load_nvml():
    global _LIB
    if _LIB is None:
        _LIB = C.CDLL("libnvidia-ml.so.1")
    return _LIB


def u(v: int) -> C.c_uint:
    return C.c_uint(v)


def call(name: str, *args) -> int:
    """Return NVML rc int, or 13 if symbol is missing. Refuses non-getters."""
    check_getter_name(name)
    lib = _load_nvml()
    try:
        fn = getattr(lib, name)
    except AttributeError:
        return 13
    return int(fn(*args))


def err(rc: int) -> dict[str, str]:
    return {"error": ERR.get(rc, f"RC_{rc}")}


def q(name: str, dev, types, pre=()):
    outs = [t() for t in types]
    rc = call(name, dev, *pre, *[C.byref(o) for o in outs])
    if rc:
        return err(rc)
    vals = [o.value for o in outs]
    return vals[0] if len(vals) == 1 else vals


def qstr(name: str, dev, n: int = 96):
    buf = C.create_string_buffer(n)
    rc = call(name, dev, buf, u(n))
    return err(rc) if rc else buf.value.decode(errors="replace")


def qversioned_str(name: str, dev, size: int = 4 + 2048):
    buf = C.create_string_buffer(size)
    C.cast(buf, C.POINTER(C.c_uint))[0] = size | (1 << 24)
    rc = call(name, dev, buf)
    return err(rc) if rc else buf[4:].split(b"\0")[0].decode(errors="replace")


def mask(v: int, table: dict[int, str]) -> list[str]:
    return [name for bit, name in table.items() if v & bit]


class ClockOffset(C.Structure):
    _fields_ = [
        ("version", C.c_uint),
        ("type", C.c_uint),
        ("pstate", C.c_uint),
        ("clockOffsetMHz", C.c_int),
        ("minClockOffsetMHz", C.c_int),
        ("maxClockOffsetMHz", C.c_int),
    ]


def clock_offset(dev, ctype: int, pstate: int):
    s = ClockOffset(version=C.sizeof(ClockOffset) | (1 << 24), type=ctype, pstate=pstate)
    rc = call("nvmlDeviceGetClockOffsets", dev, C.byref(s))
    if rc:
        return err(rc)
    return {"offset": s.clockOffsetMHz, "min": s.minClockOffsetMHz, "max": s.maxClockOffsetMHz}


def supported_clocks(dev):
    out = {}
    n = u(64)
    arr = (C.c_uint * 64)()
    rc = call("nvmlDeviceGetSupportedMemoryClocks", dev, C.byref(n), arr)
    if rc:
        return err(rc), {}
    mems = list(arr[:n.value])
    for m in mems:
        n = u(512)
        arr = (C.c_uint * 512)()
        rc = call("nvmlDeviceGetSupportedGraphicsClocks", dev, u(m), C.byref(n), arr)
        if rc:
            out[str(m)] = err(rc)
        else:
            g = list(arr[:n.value])
            out[str(m)] = {"count": len(g), "max": max(g) if g else None, "min": min(g) if g else None}
    return mems, out


def device(idx: int, *, do_redact_uuid: bool = False) -> dict:
    dev = C.c_void_p()
    rc = call("nvmlDeviceGetHandleByIndex_v2", C.c_uint(idx), C.byref(dev))
    if rc:
        return err(rc)
    d: dict = {}
    d["name"] = qstr("nvmlDeviceGetName", dev)
    uuid_val = qstr("nvmlDeviceGetUUID", dev)
    d["uuid"] = redact_uuid(uuid_val) if do_redact_uuid else uuid_val
    pci = C.create_string_buffer(80)
    rc = call("nvmlDeviceGetPciInfo_v3", dev, pci)
    d["pci_bus_id"] = err(rc) if rc else pci[36:68].split(b"\0")[0].decode(errors="replace")
    d["architecture"] = q("nvmlDeviceGetArchitecture", dev, [C.c_uint])
    d["cuda_compute_capability"] = q("nvmlDeviceGetCudaComputeCapability", dev, [C.c_int, C.c_int])
    d["performance_state"] = q("nvmlDeviceGetPerformanceState", dev, [C.c_uint])
    sp = (C.c_uint * 16)()
    rc = call("nvmlDeviceGetSupportedPerformanceStates", dev, sp, u(16))
    pstates = [] if rc else [int(p) for p in sp if p != 32]
    d["supported_pstates"] = err(rc) if rc else pstates

    clocks = {}
    for cn, ct in CLK.items():
        clocks[cn] = {
            "current_clockinfo": q("nvmlDeviceGetClockInfo", dev, [C.c_uint], pre=(u(ct),)),
            "max_clockinfo": q("nvmlDeviceGetMaxClockInfo", dev, [C.c_uint], pre=(u(ct),)),
            "app_target": q("nvmlDeviceGetApplicationsClock", dev, [C.c_uint], pre=(u(ct),)),
            "app_default": q("nvmlDeviceGetDefaultApplicationsClock", dev, [C.c_uint], pre=(u(ct),)),
            "by_clock_id": {i: q("nvmlDeviceGetClock", dev, [C.c_uint], pre=(u(ct), u(ci))) for i, ci in CLKID.items()},
        }
    d["clocks_mhz"] = clocks
    mems, per_mem = supported_clocks(dev)
    d["supported_memory_clocks_mhz"] = mems
    d["supported_graphics_clocks_summary"] = per_mem

    probe = sorted(set([0, 2, 8] + pstates))
    d["pstate_min_max_clock_mhz"] = {
        f"P{p}": {
            cn: q("nvmlDeviceGetMinMaxClockOfPState", dev, [C.c_uint, C.c_uint], pre=(u(CLK[cn]), u(p)))
            for cn in ("graphics", "mem")
        }
        for p in probe
    }
    d["vf_offsets_legacy"] = {
        "gpc_min_max": q("nvmlDeviceGetGpcClkMinMaxVfOffset", dev, [C.c_int, C.c_int]),
        "mem_min_max": q("nvmlDeviceGetMemClkMinMaxVfOffset", dev, [C.c_int, C.c_int]),
        "gpc_current": q("nvmlDeviceGetGpcClkVfOffset", dev, [C.c_int]),
        "mem_current": q("nvmlDeviceGetMemClkVfOffset", dev, [C.c_int]),
    }
    d["clock_offsets_v1"] = {
        f"P{p}/{cn}": clock_offset(dev, CLK[cn], p) for p in probe for cn in ("graphics", "mem")
    }
    d["power"] = {
        "limit_constraints_mw_min_max": q("nvmlDeviceGetPowerManagementLimitConstraints", dev, [C.c_uint, C.c_uint]),
        "default_limit_mw": q("nvmlDeviceGetPowerManagementDefaultLimit", dev, [C.c_uint]),
        "current_limit_mw": q("nvmlDeviceGetPowerManagementLimit", dev, [C.c_uint]),
        "enforced_limit_mw": q("nvmlDeviceGetEnforcedPowerLimit", dev, [C.c_uint]),
        "usage_mw": q("nvmlDeviceGetPowerUsage", dev, [C.c_uint]),
    }
    d["ecc_mode_current_pending"] = q("nvmlDeviceGetEccMode", dev, [C.c_uint, C.c_uint])
    d["compute_mode"] = q("nvmlDeviceGetComputeMode", dev, [C.c_uint])
    d["persistence_mode"] = q("nvmlDeviceGetPersistenceMode", dev, [C.c_uint])
    d["pcie"] = {
        "curr_gen": q("nvmlDeviceGetCurrPcieLinkGeneration", dev, [C.c_uint]),
        "curr_width": q("nvmlDeviceGetCurrPcieLinkWidth", dev, [C.c_uint]),
        "max_gen_link": q("nvmlDeviceGetMaxPcieLinkGeneration", dev, [C.c_uint]),
        "max_width_link": q("nvmlDeviceGetMaxPcieLinkWidth", dev, [C.c_uint]),
        "max_gen_gpu": q("nvmlDeviceGetGpuMaxPcieLinkGeneration", dev, [C.c_uint]),
        "replay_counter": q("nvmlDeviceGetPcieReplayCounter", dev, [C.c_uint]),
    }
    d["memory_bus_width_bits"] = q("nvmlDeviceGetMemoryBusWidth", dev, [C.c_uint])
    mi = (C.c_ulonglong * 3)()
    rc = call("nvmlDeviceGetMemoryInfo", dev, mi)
    d["memory_info_bytes_total_free_used"] = err(rc) if rc else [int(x) for x in mi]
    sup = q("nvmlDeviceGetSupportedClocksEventReasons", dev, [C.c_ulonglong])
    cur = q("nvmlDeviceGetCurrentClocksEventReasons", dev, [C.c_ulonglong])
    d["clock_event_reasons"] = {
        "supported": mask(sup, REASONS) if isinstance(sup, int) else None,
        "current": mask(cur, REASONS) if isinstance(cur, int) else None,
    }
    d["temperature_c"] = q("nvmlDeviceGetTemperature", dev, [C.c_uint], pre=(u(0),))
    d["temperature_thresholds_c"] = {
        tn: q("nvmlDeviceGetTemperatureThreshold", dev, [C.c_uint], pre=(u(tv),))
        for tn, tv in {"shutdown": 0, "slowdown": 1, "mem_max": 2, "gpu_max": 3}.items()
    }
    d["performance_modes_string"] = qversioned_str("nvmlDeviceGetPerformanceModes", dev)
    return d


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Read-only NVML audit (strictly getter-only).")
    ap.add_argument("--device", type=int, default=None, help="Audit only one GPU index")
    ap.add_argument("--redact-uuid", action="store_true", help="Replace GPU UUIDs with GPU-REDACTED")
    ap.add_argument("--pretty", action="store_true", help="Pretty-print JSON with indent=2")
    ap.add_argument("--out", type=Path, default=None, help="Write JSON output to file instead of stdout")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        rc = call("nvmlInit_v2")
    except OSError as exc:
        print(json.dumps({"error": f"failed to load libnvidia-ml.so.1: {exc}"}))
        return 1
    if rc:
        print(json.dumps({"error": ERR.get(rc, str(rc))}))
        return 1
    try:
        out: dict = {"read_only": True}
        buf = C.create_string_buffer(96)
        call("nvmlSystemGetDriverVersion", buf, u(96))
        out["driver_version"] = buf.value.decode(errors="replace")
        call("nvmlSystemGetNVMLVersion", buf, u(96))
        out["nvml_version"] = buf.value.decode(errors="replace")
        n = C.c_uint()
        call("nvmlDeviceGetCount_v2", C.byref(n))
        indices = [args.device] if args.device is not None else list(range(n.value))
        out["gpus"] = {str(i): device(i, do_redact_uuid=args.redact_uuid) for i in indices}
    finally:
        call("nvmlShutdown")

    text = json.dumps(out, indent=2 if args.pretty else None)
    if args.out is not None:
        args.out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
