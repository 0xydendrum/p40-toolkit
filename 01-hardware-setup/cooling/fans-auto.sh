#!/usr/bin/env bash
# Restore all nct6687 PWM headers back to automatic BIOS curve control and
# unload the nct6687 kernel module.
set -euo pipefail

DRY_RUN=0
KEEP_MODULE=0

usage() {
  cat <<'EOF'
Usage: sudo bash fans-auto.sh [OPTIONS]

Options:
  --keep-module   Restore BIOS fan curve (pwm*_enable=2) without unloading nct6687
  --dry-run       Print actions without touching hwmon or kernel modules
  -h, --help      Show this help and exit
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --keep-module) KEEP_MODULE=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[dry-run] Would set nct6687 pwm*_enable=2$([[ $KEEP_MODULE -eq 0 ]] && echo ' and rmmod nct6687')."
  exit 0
fi

[[ $EUID -eq 0 ]] || { echo "error: run as root (sudo bash $0 ...)" >&2; exit 1; }

HWMON_DIR=""
for name_file in /sys/class/hwmon/hwmon*/name; do
  [[ -f "$name_file" ]] || continue
  if [[ "$(cat "$name_file")" == "nct6687" ]]; then
    HWMON_DIR="$(dirname "$name_file")"
    break
  fi
done

FAILED=0
if [[ -n "$HWMON_DIR" ]]; then
  for p in "$HWMON_DIR"/pwm[0-9]; do
    if [[ -e "${p}_enable" ]]; then
      if ! echo 2 > "${p}_enable" 2>/dev/null; then
        echo "warning: failed to write ${p}_enable" >&2
        FAILED=$((FAILED + 1))
      fi
    fi
  done
else
  echo "note: nct6687 hwmon device not currently loaded"
fi

if [[ "$KEEP_MODULE" -eq 0 && -d /sys/module/nct6687 ]]; then
  rmmod nct6687
  echo "Fans restored to BIOS curve and nct6687 unloaded."
elif [[ "$FAILED" -eq 0 ]]; then
  echo "Fans restored to BIOS curve."
fi
if [[ "$FAILED" -gt 0 ]]; then
  echo "error: ${FAILED} pwm*_enable write(s) failed" >&2
  exit 1
fi
