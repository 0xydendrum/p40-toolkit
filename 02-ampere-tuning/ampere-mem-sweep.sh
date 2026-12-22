#!/usr/bin/env bash
# Safe NVML memory-clock offset sweeper for an Ampere/RTX lead GPU.
#
# GeForce cards are typically held in P2 under CUDA (e.g. RTX 3060: 7301 MHz
# vs 7501 MHz P0). NVML exposes a memory VF offset whose units are 2x the real
# clock delta on Ampere (+1500 -> +750 MHz effective or +500..+750 MHz depending
# on board/driver). Every step runs llama-bench AND llama-perplexity as a
# corruption gate and stops on the first error, PPL drift, or speed regression.
#
# Every hardware setting is unconditionally reverted on EXIT / INT / TERM.
set -euo pipefail

BUS=""
EXPECT_GPU="RTX"
BENCH_BIN=""
PPL_BIN=""
MODEL=""
PPL_FILE=""
CUDA_LIB_DIR=""
OFFSETS="250 500 750 1000 1250 1500"
PPL_TOL="0.02"
REPS=3
PROMPT_LEN=512
GEN_LEN=128
PPL_CHUNKS=8
TEST_PL=""
OUT_DIR=""
DRY_RUN=0
SETTINGS_TOUCHED=0
SAMPLER_PID=""
PL0=""

usage() {
  cat <<'EOF'
Usage: sudo bash ampere-mem-sweep.sh --bench-bin PATH --ppl-bin PATH --model PATH [OPTIONS]

Sweep NVML memory VF offsets on an Ampere/RTX lead GPU with an automatic
perplexity corruption gate and guaranteed rollback on exit or Ctrl+C.

Options:
  --bus PCI_BUS_ID        Target PCI bus ID (e.g. 00000000:01:00.0; auto-detects if omitted)
  --expect-gpu SUBSTR     Abort unless nvidia-smi name contains SUBSTR (default: RTX)
  --bench-bin PATH        Path to llama-bench binary (required unless --dry-run)
  --ppl-bin PATH          Path to llama-perplexity binary (required unless --dry-run)
  --model PATH            Path to GGUF model file (required unless --dry-run)
  --ppl-file PATH         Fixed text corpus for PPL corruption check
  --cuda-lib-dir PATH     Extra LD_LIBRARY_PATH dir (preserved across sudo)
  --offsets "N1 N2 ..."   Space-separated NVML offsets (default: "250 500 750 1000 1250 1500")
  --ppl-tol FLOAT         Max allowed |PPL - base_PPL| drift (default: 0.02)
  --reps N                llama-bench repetitions per step (default: 3)
  --prompt-len N          Prompt tokens for pp benchmark (default: 512)
  --gen-len N             Generated tokens for tg benchmark (default: 128)
  --ppl-chunks N          llama-perplexity --chunks value (default: 8)
  --test-pl W             Optional trailing step testing a power limit W (watts)
  --out-dir DIR           Output directory (default: ./runs/<timestamp>)
  --dry-run               Print plan without touching GPU clocks or requiring root
  -h, --help              Show this help and exit
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bus) [[ $# -ge 2 ]] || { echo "error: --bus requires a value" >&2; exit 2; }; BUS="$2"; shift 2 ;;
    --expect-gpu) [[ $# -ge 2 ]] || { echo "error: --expect-gpu requires a value" >&2; exit 2; }; EXPECT_GPU="$2"; shift 2 ;;
    --bench-bin) [[ $# -ge 2 ]] || { echo "error: --bench-bin requires a value" >&2; exit 2; }; BENCH_BIN="$2"; shift 2 ;;
    --ppl-bin) [[ $# -ge 2 ]] || { echo "error: --ppl-bin requires a value" >&2; exit 2; }; PPL_BIN="$2"; shift 2 ;;
    --model) [[ $# -ge 2 ]] || { echo "error: --model requires a value" >&2; exit 2; }; MODEL="$2"; shift 2 ;;
    --ppl-file) [[ $# -ge 2 ]] || { echo "error: --ppl-file requires a value" >&2; exit 2; }; PPL_FILE="$2"; shift 2 ;;
    --cuda-lib-dir) [[ $# -ge 2 ]] || { echo "error: --cuda-lib-dir requires a value" >&2; exit 2; }; CUDA_LIB_DIR="$2"; shift 2 ;;
    --offsets) [[ $# -ge 2 ]] || { echo "error: --offsets requires a value" >&2; exit 2; }; OFFSETS="$2"; shift 2 ;;
    --ppl-tol) [[ $# -ge 2 ]] || { echo "error: --ppl-tol requires a value" >&2; exit 2; }; PPL_TOL="$2"; shift 2 ;;
    --reps) [[ $# -ge 2 ]] || { echo "error: --reps requires a value" >&2; exit 2; }; REPS="$2"; shift 2 ;;
    --prompt-len) [[ $# -ge 2 ]] || { echo "error: --prompt-len requires a value" >&2; exit 2; }; PROMPT_LEN="$2"; shift 2 ;;
    --gen-len) [[ $# -ge 2 ]] || { echo "error: --gen-len requires a value" >&2; exit 2; }; GEN_LEN="$2"; shift 2 ;;
    --ppl-chunks) [[ $# -ge 2 ]] || { echo "error: --ppl-chunks requires a value" >&2; exit 2; }; PPL_CHUNKS="$2"; shift 2 ;;
    --test-pl) [[ $# -ge 2 ]] || { echo "error: --test-pl requires a value" >&2; exit 2; }; TEST_PL="$2"; shift 2 ;;
    --out-dir) [[ $# -ge 2 ]] || { echo "error: --out-dir requires a value" >&2; exit 2; }; OUT_DIR="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

for num in "$REPS" "$PROMPT_LEN" "$GEN_LEN" "$PPL_CHUNKS"; do
  [[ "$num" =~ ^[0-9]+$ ]] && (( num > 0 )) || {
    echo "error: numeric benchmark flags must be positive integers" >&2; exit 2;
  }
done
for off in $OFFSETS; do
  [[ "$off" =~ ^-?[0-9]+$ ]] || { echo "error: invalid offset '$off' (expected integer)" >&2; exit 2; }
done
if [[ -n "$TEST_PL" ]]; then
  [[ "$TEST_PL" =~ ^[0-9]+$ ]] && (( TEST_PL >= 100 )) || {
    echo "error: --test-pl must be an integer >= 100 W" >&2; exit 2;
  }
fi
if ! python3 -c "import sys; v=float(sys.argv[1]); sys.exit(0 if v>=0 else 1)" "$PPL_TOL" 2>/dev/null; then
  echo "error: --ppl-tol must be a non-negative float (got '$PPL_TOL')" >&2; exit 2
fi

OUT_DIR="${OUT_DIR:-./runs/$(date +%Y%m%d-%H%M%S)}"

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[dry-run] Target GPU filter: '${EXPECT_GPU}' (bus: ${BUS:-auto})"
  echo "[dry-run] Offsets: ${OFFSETS} | PPL tolerance: ${PPL_TOL} | Output: ${OUT_DIR}"
  echo "[dry-run] Would run baseline, verify PPL, sweep offsets with rollback trap, and write ${OUT_DIR}/results.csv."
  exit 0
fi

[[ $EUID -eq 0 ]] || { echo "error: run as root (sudo bash $0 ...)" >&2; exit 1; }
[[ -n "$BENCH_BIN" && -x "$BENCH_BIN" ]] || { echo "error: --bench-bin must be an executable file" >&2; exit 2; }
[[ -n "$PPL_BIN" && -x "$PPL_BIN" ]] || { echo "error: --ppl-bin must be an executable file" >&2; exit 2; }
[[ -n "$MODEL" && -f "$MODEL" ]] || { echo "error: --model must be an existing file" >&2; exit 2; }
[[ -n "$PPL_FILE" && -s "$PPL_FILE" ]] || { echo "error: --ppl-file must be a non-empty text file" >&2; exit 2; }
command -v nvidia-smi >/dev/null 2>&1 || { echo "error: nvidia-smi not found" >&2; exit 1; }

if [[ -z "$BUS" ]]; then
  mapfile -t matches < <(nvidia-smi --query-gpu=pci.bus_id,name --format=csv,noheader | awk -F',' -v pat="$EXPECT_GPU" 'index($2, pat) > 0 {gsub(/^[ \t]+|[ \t]+$/, "", $1); print $1}')
  if [[ ${#matches[@]} -eq 0 ]]; then
    echo "error: no GPU matching '${EXPECT_GPU}' found; pass --bus explicitly" >&2; exit 1
  fi
  BUS="${matches[0]}"
fi

GPU_NAME="$(nvidia-smi -i "$BUS" --query-gpu=name --format=csv,noheader)"
if [[ "$GPU_NAME" != *"$EXPECT_GPU"* ]]; then
  echo "error: GPU at ${BUS} is '${GPU_NAME}', which does not match '${EXPECT_GPU}'; aborting" >&2
  exit 1
fi
PL0="$(nvidia-smi -i "$BUS" --query-gpu=power.limit --format=csv,noheader,nounits | tr -d '[:space:]')"
GPU_IDX="$(nvidia-smi -i "$BUS" --query-gpu=index --format=csv,noheader | tr -d '[:space:]')"

RUN_USER="${SUDO_USER:-root}"
AS_USER=()
if [[ "$RUN_USER" != "root" ]]; then
  AS_USER=(sudo -u "$RUN_USER")
fi

# Preserve CUDA runtime libraries when running under sudo (which strips LD_LIBRARY_PATH).
ENV_ARGS=(CUDA_DEVICE_ORDER=PCI_BUS_ID "CUDA_VISIBLE_DEVICES=${GPU_IDX}")
if [[ -n "$CUDA_LIB_DIR" ]]; then
  ENV_ARGS+=("LD_LIBRARY_PATH=${CUDA_LIB_DIR}")
fi

memoff() {
  local off="$1"
  python3 - "$BUS" "$off" <<'PY'
import ctypes, sys
bus, off = sys.argv[1].encode(), int(sys.argv[2])
nvml = ctypes.CDLL("libnvidia-ml.so.1")
assert nvml.nvmlInit_v2() == 0, "nvmlInit_v2 failed"
try:
    dev = ctypes.c_void_p()
    assert nvml.nvmlDeviceGetHandleByPciBusId_v2(bus, ctypes.byref(dev)) == 0, "handle lookup failed"
    rc = nvml.nvmlDeviceSetMemClkVfOffset(dev, off)
    cur = ctypes.c_int()
    nvml.nvmlDeviceGetMemClkVfOffset(dev, ctypes.byref(cur))
    print(f"memoffset set={off} rc={rc} readback={cur.value}")
    sys.exit(rc)
finally:
    nvml.nvmlShutdown()
PY
}

cleanup() {
  if [[ -n "${SAMPLER_PID:-}" ]]; then
    kill "$SAMPLER_PID" 2>/dev/null || true
    wait "$SAMPLER_PID" 2>/dev/null || true
    SAMPLER_PID=""
  fi
  if [[ "$SETTINGS_TOUCHED" -eq 1 ]]; then
    echo "== reverting GPU settings on ${BUS}"
    memoff 0 || true
    nvidia-smi -i "$BUS" -rmc >/dev/null 2>&1 || true
    if [[ -n "$PL0" ]]; then
      nvidia-smi -i "$BUS" -pl "$PL0" >/dev/null 2>&1 || true
    fi
    nvidia-smi -i "$BUS" --query-gpu=power.limit,clocks.max.mem --format=csv || true
  fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM

mkdir -p "$OUT_DIR"
SETTINGS_TOUCHED=1
echo "step,pp,tg,mem_MHz_med,sm_MHz_med,power_W_max,ppl" > "${OUT_DIR}/results.csv"

measure() {
  local label="$1"
  nvidia-smi -i "$BUS" \
    --query-gpu=timestamp,pstate,clocks.sm,clocks.mem,power.draw,temperature.gpu,clocks_event_reasons.active \
    --format=csv,noheader,nounits -lms 500 > "${OUT_DIR}/${label}.clocks.csv" &
  SAMPLER_PID=$!

  "${AS_USER[@]}" env "${ENV_ARGS[@]}" \
    "$BENCH_BIN" -m "$MODEL" -ngl 99 -fa 1 -p "$PROMPT_LEN" -n "$GEN_LEN" -r "$REPS" -o jsonl \
    > "${OUT_DIR}/${label}.jsonl" 2> "${OUT_DIR}/${label}.log" || true

  if [[ -n "${SAMPLER_PID:-}" ]]; then
    kill "$SAMPLER_PID" 2>/dev/null || true
    wait "$SAMPLER_PID" 2>/dev/null || true
    SAMPLER_PID=""
  fi

  "${AS_USER[@]}" env "${ENV_ARGS[@]}" \
    "$PPL_BIN" -m "$MODEL" -f "$PPL_FILE" -c 512 --chunks "$PPL_CHUNKS" -ngl 99 \
    > "${OUT_DIR}/${label}.ppl.log" 2>&1 || true

  python3 - "$OUT_DIR" "$label" <<'PY' | tee -a "${OUT_DIR}/results.csv"
import json, pathlib, re, statistics as st, sys
out, label = pathlib.Path(sys.argv[1]), sys.argv[2]
pp = tg = 0.0
jsonl = out / f"{label}.jsonl"
if jsonl.exists():
    for line in jsonl.read_text(errors="replace").splitlines():
        if not line.startswith("{"):
            continue
        row = json.loads(line)
        if row.get("n_prompt"):
            pp = float(row.get("avg_ts", 0.0))
        if row.get("n_gen"):
            tg = float(row.get("avg_ts", 0.0))
mem_vals, sm_vals, pwr_vals = [], [], []
clocks = out / f"{label}.clocks.csv"
if clocks.exists():
    rows = [l.split(", ") for l in clocks.read_text(errors="replace").splitlines() if l.count(",") >= 6]
    busy = [r for r in rows if r[1].strip() in ("P0", "P2")] or rows
    for r in busy:
        try:
            sm_vals.append(float(r[2]))
            mem_vals.append(float(r[3]))
            pwr_vals.append(float(r[4]))
        except ValueError:
            pass
ppl_text = (out / f"{label}.ppl.log").read_text(errors="replace") if (out / f"{label}.ppl.log").exists() else ""
m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)", ppl_text)
ppl = m.group(1) if m else "FAIL"
mem_med = int(st.median(mem_vals)) if mem_vals else 0
sm_med = int(st.median(sm_vals)) if sm_vals else 0
pwr_max = max(pwr_vals) if pwr_vals else 0.0
print(f"{label},{pp:.1f},{tg:.2f},{mem_med},{sm_med},{pwr_max:.0f},{ppl}")
PY
}

last_col() {
  tail -n 1 "${OUT_DIR}/results.csv" | cut -d, -f"$1"
}

measure "base"
BASE_PPL="$(last_col 7)"
BASE_TG="$(last_col 3)"
if [[ "$BASE_PPL" == "FAIL" || "$BASE_TG" == "0.00" ]]; then
  echo "error: baseline failed (ppl=${BASE_PPL}, tg=${BASE_TG}); inspect ${OUT_DIR}/base.log" >&2
  exit 1
fi

PREV_TG="$BASE_TG"
BEST=0
for off in $OFFSETS; do
  if ! memoff "$off"; then
    echo "offset ${off} rejected by NVML; stopping sweep"
    break
  fi
  measure "memoff_${off}"
  ppl="$(last_col 7)"
  tg="$(last_col 3)"
  if [[ "$ppl" == "FAIL" ]]; then
    echo "offset ${off}: PPL parse failed; stopping sweep"
    break
  fi
  if ! python3 - "$BASE_PPL" "$ppl" "$tg" "$PREV_TG" "$PPL_TOL" <<'PY'
import sys
base_ppl, ppl, tg, prev_tg, tol = map(float, sys.argv[1:])
sys.exit(0 if abs(ppl - base_ppl) <= tol and tg >= prev_tg * 0.995 else 1)
PY
  then
    echo "offset ${off}: PPL=${ppl} (base ${BASE_PPL}, tol ${PPL_TOL}) or tg=${tg} < ${PREV_TG}*0.995; stopping"
    break
  fi
  BEST="$off"
  PREV_TG="$tg"
done

memoff 0
echo "best stable memory offset: ${BEST}" | tee "${OUT_DIR}/best.txt"

if [[ -n "$TEST_PL" ]]; then
  nvidia-smi -i "$BUS" -pl "$TEST_PL"
  measure "pl_${TEST_PL}"
fi

if [[ "$RUN_USER" != "root" ]]; then
  chown -R "$RUN_USER" "$OUT_DIR" 2>/dev/null || true
fi
echo "results written to ${OUT_DIR}/results.csv"
cat "${OUT_DIR}/results.csv"
