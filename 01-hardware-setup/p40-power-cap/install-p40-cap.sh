#!/usr/bin/env bash
# Install a systemd oneshot unit that enforces Tesla P40 persistence mode,
# a thermal/power cap, and rated application clocks on every boot (and now).
#
# Note: The P40 driver permits 0 MHz of clock offset and only one memory clock
# (3615 MHz). 1531 MHz is the card's rated maximum graphics clock, not an OC.
set -euo pipefail

UUID=""
WATTS=200
CORE=1531
MEM=3615
SERVICE_NAME="p40-power-cap"
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: sudo bash install-p40-cap.sh [OPTIONS]

Install a boot-time systemd unit to configure Tesla P40 persistence mode,
power cap, and application clocks by GPU UUID (so index changes cannot hit
another GPU).

Options:
  --uuid GPU-...          Target GPU UUID (auto-detects a single Tesla P40 if omitted)
  --watts W               Power cap in watts, 125..250 (default: 200)
  --core MHZ              Application graphics clock in MHz (default: 1531)
  --mem MHZ               Application memory clock in MHz (default: 3615)
  --service-name NAME     systemd unit basename (default: p40-power-cap)
  --dry-run               Print the generated unit and actions without modifying the system
  -h, --help              Show this help and exit
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --uuid) [[ $# -ge 2 ]] || { echo "error: --uuid requires a value" >&2; exit 2; }; UUID="$2"; shift 2 ;;
    --watts) [[ $# -ge 2 ]] || { echo "error: --watts requires a value" >&2; exit 2; }; WATTS="$2"; shift 2 ;;
    --core) [[ $# -ge 2 ]] || { echo "error: --core requires a value" >&2; exit 2; }; CORE="$2"; shift 2 ;;
    --mem) [[ $# -ge 2 ]] || { echo "error: --mem requires a value" >&2; exit 2; }; MEM="$2"; shift 2 ;;
    --service-name) [[ $# -ge 2 ]] || { echo "error: --service-name requires a value" >&2; exit 2; }; SERVICE_NAME="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[[ "$WATTS" =~ ^[0-9]+$ ]] && (( WATTS >= 125 && WATTS <= 250 )) || {
  echo "error: --watts must be an integer between 125 and 250 (got '$WATTS')" >&2; exit 2;
}
[[ "$CORE" =~ ^[0-9]+$ ]] && (( CORE > 0 )) || {
  echo "error: --core must be a positive integer (got '$CORE')" >&2; exit 2;
}
[[ "$MEM" =~ ^[0-9]+$ ]] && (( MEM > 0 )) || {
  echo "error: --mem must be a positive integer (got '$MEM')" >&2; exit 2;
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
    if [[ ${#p40_uuids[@]} -eq 0 ]]; then
      echo "error: no Tesla P40 found; specify --uuid explicitly" >&2; exit 1
    elif [[ ${#p40_uuids[@]} -gt 1 ]]; then
      echo "error: multiple Tesla P40 GPUs found (${p40_uuids[*]}); specify --uuid explicitly" >&2; exit 1
    fi
    UUID="${p40_uuids[0]}"
  fi
fi

[[ "$UUID" =~ ^GPU-[0-9a-fA-F-]+$ ]] || {
  echo "error: --uuid must match GPU-<hex-and-dashes> (got '$UUID')" >&2; exit 2;
}

UNIT_PATH="/etc/systemd/system/${SERVICE_NAME}.service"
NVIDIA_SMI="$(command -v nvidia-smi || echo /usr/bin/nvidia-smi)"

UNIT_CONTENT="[Unit]
Description=Tesla P40: power cap ${WATTS} W, application clocks ${CORE}/${MEM} MHz
After=nvidia-persistenced.service
Wants=nvidia-persistenced.service

[Service]
Type=oneshot
ExecStart=${NVIDIA_SMI} -i ${UUID} -pm 1
ExecStart=${NVIDIA_SMI} -i ${UUID} -pl ${WATTS}
ExecStart=${NVIDIA_SMI} -i ${UUID} -ac ${MEM},${CORE}
ExecStop=${NVIDIA_SMI} -i ${UUID} -rac
RemainAfterExit=yes

[Install]
WantedBy=multi-user.target"

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[dry-run] Would write ${UNIT_PATH}:"
  printf '%s\n' "$UNIT_CONTENT"
  echo "[dry-run] Would run: systemctl daemon-reload && systemctl enable ${SERVICE_NAME}.service && systemctl restart ${SERVICE_NAME}.service"
  exit 0
fi

[[ $EUID -eq 0 ]] || { echo "error: run as root (sudo bash $0 ...)" >&2; exit 1; }

printf '%s\n' "$UNIT_CONTENT" > "$UNIT_PATH"
systemctl daemon-reload
systemctl enable "${SERVICE_NAME}.service"
# Use restart (not start): an already-active oneshot unit ignores "start", so a changed W would not apply.
systemctl restart "${SERVICE_NAME}.service"
systemctl --no-pager --lines=0 status "${SERVICE_NAME}.service" | head -n 3 || true
"$NVIDIA_SMI" -i "$UUID" --query-gpu=name,power.limit,persistence_mode,clocks.applications.graphics,clocks.applications.memory --format=csv,noheader
