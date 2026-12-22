#!/usr/bin/env bash
# Remove the Tesla P40 boot-time power-cap systemd unit and restore stock 250 W
# power limit and default application clocks.
set -euo pipefail

UUID=""
SERVICE_NAME="p40-power-cap"
DEFAULT_WATTS=250
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: sudo bash uninstall-p40-cap.sh [OPTIONS]

Options:
  --uuid GPU-...          Target GPU UUID (auto-detects a single Tesla P40 if omitted)
  --service-name NAME     systemd unit basename (default: p40-power-cap)
  --watts W               Stock power limit to restore in watts (default: 250)
  --dry-run               Print actions without modifying the system
  -h, --help              Show this help and exit
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --uuid) [[ $# -ge 2 ]] || { echo "error: --uuid requires a value" >&2; exit 2; }; UUID="$2"; shift 2 ;;
    --service-name) [[ $# -ge 2 ]] || { echo "error: --service-name requires a value" >&2; exit 2; }; SERVICE_NAME="$2"; shift 2 ;;
    --watts) [[ $# -ge 2 ]] || { echo "error: --watts requires a value" >&2; exit 2; }; DEFAULT_WATTS="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[[ "$DEFAULT_WATTS" =~ ^[0-9]+$ ]] && (( DEFAULT_WATTS >= 125 && DEFAULT_WATTS <= 250 )) || {
  echo "error: --watts must be an integer between 125 and 250" >&2; exit 2;
}
[[ "$SERVICE_NAME" =~ ^[a-zA-Z0-9._-]+$ ]] || {
  echo "error: invalid --service-name '$SERVICE_NAME'" >&2; exit 2;
}

if [[ -z "$UUID" ]]; then
  if [[ "$DRY_RUN" -eq 1 ]]; then
    UUID="GPU-00000000-0000-0000-0000-000000000000"
  else
    command -v nvidia-smi >/dev/null 2>&1 || { echo "error: nvidia-smi not found" >&2; exit 1; }
    mapfile -t p40_uuids < <(nvidia-smi --query-gpu=name,uuid --format=csv,noheader | awk -F',' '/Tesla P40/ {gsub(/^[ \t]+|[ \t]+$/, "", $2); print $2}')
    if [[ ${#p40_uuids[@]} -ne 1 ]]; then
      echo "error: expected 1 Tesla P40 (found ${#p40_uuids[@]}); specify --uuid explicitly" >&2; exit 1
    fi
    UUID="${p40_uuids[0]}"
  fi
fi

[[ "$UUID" =~ ^GPU-[0-9a-fA-F-]+$ ]] || {
  echo "error: --uuid must match GPU-<hex-and-dashes> (got '$UUID')" >&2; exit 2;
}

UNIT_PATH="/etc/systemd/system/${SERVICE_NAME}.service"

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[dry-run] Would run: systemctl disable --now ${SERVICE_NAME}.service"
  echo "[dry-run] Would remove: ${UNIT_PATH}"
  echo "[dry-run] Would run: systemctl daemon-reload"
  echo "[dry-run] Would run: nvidia-smi -i ${UUID} -pl ${DEFAULT_WATTS}"
  echo "[dry-run] Would run: nvidia-smi -i ${UUID} -rac"
  exit 0
fi

[[ $EUID -eq 0 ]] || { echo "error: run as root (sudo bash $0 ...)" >&2; exit 1; }

if [[ -f "$UNIT_PATH" ]]; then
  systemctl disable --now "${SERVICE_NAME}.service" || true
  rm -f "$UNIT_PATH"
  systemctl daemon-reload
fi
nvidia-smi -i "$UUID" -pl "$DEFAULT_WATTS"
nvidia-smi -i "$UUID" -rac
echo "Removed ${SERVICE_NAME}.service and restored ${DEFAULT_WATTS} W / default clocks on ${UUID}."
