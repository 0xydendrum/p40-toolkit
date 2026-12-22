#!/usr/bin/env bash
# P40 thermal soak test: runs repeated llama-bench prefill passes on one GPU
# with a hard temperature watchdog and logs load + cooldown CSV telemetry.
set -euo pipefail

BENCH=""
MODEL=""
GPU_IDX=""
DUR=600
LIMIT=87
COOL=60
OUT=""
PROMPT_LEN=2048
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: bash p40-burn.sh --bench /path/to/llama-bench --model /path/to/model.gguf [OPTIONS]

Run a repeatable thermal soak test on a passive Tesla P40 with an automatic
temperature watchdog and cooldown logging.

Options:
  --bench PATH       Path to llama-bench binary (required unless --dry-run)
  --model PATH       Path to GGUF model file (required unless --dry-run)
  --gpu IDX          CUDA device index under PCI_BUS_ID ordering (auto-detects P40 if omitted)
  --duration SEC     Load duration in seconds (default: 600)
  --limit C          Watchdog cutoff temperature in Celsius (default: 87)
  --cool SEC         Post-load cooldown logging duration in seconds (default: 60)
  --prompt-len N     Prompt tokens for pp load (default: 2048)
  --out DIR          Output directory for temps.csv, bench.log, stop.txt
  --dry-run          Print plan and exit without touching the GPU
  -h, --help         Show this help and exit
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bench) [[ $# -ge 2 ]] || { echo "error: --bench requires a value" >&2; exit 2; }; BENCH="$2"; shift 2 ;;
    --model) [[ $# -ge 2 ]] || { echo "error: --model requires a value" >&2; exit 2; }; MODEL="$2"; shift 2 ;;
    --gpu) [[ $# -ge 2 ]] || { echo "error: --gpu requires a value" >&2; exit 2; }; GPU_IDX="$2"; shift 2 ;;
    --duration) [[ $# -ge 2 ]] || { echo "error: --duration requires a value" >&2; exit 2; }; DUR="$2"; shift 2 ;;
    --limit) [[ $# -ge 2 ]] || { echo "error: --limit requires a value" >&2; exit 2; }; LIMIT="$2"; shift 2 ;;
    --cool) [[ $# -ge 2 ]] || { echo "error: --cool requires a value" >&2; exit 2; }; COOL="$2"; shift 2 ;;
    --prompt-len) [[ $# -ge 2 ]] || { echo "error: --prompt-len requires a value" >&2; exit 2; }; PROMPT_LEN="$2"; shift 2 ;;
    --out) [[ $# -ge 2 ]] || { echo "error: --out requires a value" >&2; exit 2; }; OUT="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

for pair in "duration:$DUR" "limit:$LIMIT" "cool:$COOL" "prompt-len:$PROMPT_LEN"; do
  name="${pair%%:*}"; val="${pair#*:}"
  [[ "$val" =~ ^[0-9]+$ ]] && (( val > 0 )) || {
    echo "error: --${name} must be a positive integer (got '$val')" >&2; exit 2;
  }
done
(( LIMIT <= 90 )) || {
  echo "error: --limit must be <= 90 C for passive Tesla P40 thermal safety (got '$LIMIT')" >&2; exit 2;
}

OUT="${OUT:-./runs/$(date +%F_%H%M)}"

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[dry-run] Would run thermal soak: gpu=${GPU_IDX:-auto} duration=${DUR}s limit=${LIMIT}C cool=${COOL}s prompt_len=${PROMPT_LEN} out=${OUT}"
  echo "[dry-run] Would execute: ${BENCH:-<llama-bench>} -m ${MODEL:-<model.gguf>} -p ${PROMPT_LEN} -n 0 -r 1 -ngl 99 -o csv"
  exit 0
fi

[[ -n "$BENCH" && -x "$BENCH" ]] || { echo "error: --bench must be an executable file" >&2; exit 2; }
[[ -n "$MODEL" && -f "$MODEL" ]] || { echo "error: --model must be an existing file" >&2; exit 2; }
command -v nvidia-smi >/dev/null 2>&1 || { echo "error: nvidia-smi not found" >&2; exit 1; }

if [[ -z "$GPU_IDX" ]]; then
  mapfile -t idxs < <(nvidia-smi --query-gpu=index,name --format=csv,noheader | awk -F',' '/Tesla P40/ {gsub(/^[ \t]+|[ \t]+$/, "", $1); print $1}')
  if [[ ${#idxs[@]} -ne 1 ]]; then
    echo "error: expected 1 Tesla P40 (found ${#idxs[@]}); pass --gpu IDX" >&2; exit 1
  fi
  GPU_IDX="${idxs[0]}"
fi
[[ "$GPU_IDX" =~ ^[0-9]+$ ]] || { echo "error: --gpu must be a non-negative integer" >&2; exit 2; }

mkdir -p "$OUT"
T="$OUT/temps.csv"
B="$OUT/bench.log"
echo "t,gpu,temp,power,clock,throttle" > "$T"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU_IDX"

(
  while :; do
    "$BENCH" -m "$MODEL" -p "$PROMPT_LEN" -n 0 -r 1 -ngl 99 -o csv >> "$B" 2>&1 || sleep 1
  done
) &
LOOP=$!

stop_loop() {
  if [[ -n "${LOOP:-}" ]]; then
    kill "$LOOP" 2>/dev/null || true
    pkill -P "$LOOP" 2>/dev/null || true
    wait "$LOOP" 2>/dev/null || true
    LOOP=""
  fi
}
trap 'stop_loop; exit 130' INT TERM
trap 'stop_loop' EXIT

start="$(date +%s)"
reason="duration"
while :; do
  now=$(( $(date +%s) - start ))
  nvidia-smi --query-gpu=index,temperature.gpu,power.draw,clocks.sm,clocks_throttle_reasons.active --format=csv,noheader,nounits \
    | sed "s/^/${now},/; s/, /,/g" >> "$T"
  temp="$(awk -F, -v t="$now" -v g="$GPU_IDX" '$1==t && $2==g {print $3}' "$T" | tail -n 1)"
  if ! [[ "$temp" =~ ^[0-9]+$ ]]; then
    reason="watchdog: unreadable temp '${temp}' at ${now}s"
    break
  fi
  if (( temp >= LIMIT )); then
    reason="watchdog ${temp}C at ${now}s"
    break
  fi
  if (( now >= DUR )); then
    break
  fi
  sleep 5
done

stop_loop
echo "stopped: ${reason}" | tee "$OUT/stop.txt"

c0="$(date +%s)"
while (( $(date +%s) - c0 < COOL )); do
  elapsed=$(( $(date +%s) - c0 ))
  nvidia-smi --query-gpu=index,temperature.gpu,power.draw,clocks.sm,clocks_throttle_reasons.active --format=csv,noheader,nounits \
    | sed "s/^/cool+${elapsed},/; s/, /,/g" >> "$T"
  sleep 5
done
echo "log: ${OUT}"
