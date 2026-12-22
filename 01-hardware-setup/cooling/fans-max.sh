#!/usr/bin/env bash
# Load the nct6687 kernel module (optionally MOK-signing for Secure Boot) and
# switch all exposed PWM fan headers to 100% (255) for passive P40 duct runs.
set -euo pipefail

KO=""
MOK_PRIV="/var/lib/shim-signed/mok/MOK.priv"
MOK_DER="/var/lib/shim-signed/mok/MOK.der"
NO_SIGN=0
PWM_VAL=255
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: sudo bash fans-max.sh --ko /path/to/nct6687.ko [OPTIONS]

Options:
  --ko PATH          Path to built nct6687.ko kernel module (required unless --dry-run)
  --mok-priv PATH    MOK private key for kmodsign (default: /var/lib/shim-signed/mok/MOK.priv)
  --mok-der PATH     MOK certificate for kmodsign (default: /var/lib/shim-signed/mok/MOK.der)
  --no-sign          Skip kmodsign (systems with Secure Boot disabled)
  --pwm VAL          PWM duty 0..255 (default: 255 = 100%)
  --dry-run          Print actions without loading modules or writing hwmon
  -h, --help         Show this help and exit
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --ko) [[ $# -ge 2 ]] || { echo "error: --ko requires a value" >&2; exit 2; }; KO="$2"; shift 2 ;;
    --mok-priv) [[ $# -ge 2 ]] || { echo "error: --mok-priv requires a value" >&2; exit 2; }; MOK_PRIV="$2"; shift 2 ;;
    --mok-der) [[ $# -ge 2 ]] || { echo "error: --mok-der requires a value" >&2; exit 2; }; MOK_DER="$2"; shift 2 ;;
    --no-sign) NO_SIGN=1; shift ;;
    --pwm) [[ $# -ge 2 ]] || { echo "error: --pwm requires a value" >&2; exit 2; }; PWM_VAL="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[[ "$PWM_VAL" =~ ^[0-9]+$ ]] && (( PWM_VAL >= 100 && PWM_VAL <= 255 )) || {
  echo "error: --pwm must be 100..255 to avoid stalling cooling fans (got '$PWM_VAL')" >&2; exit 2;
}

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[dry-run] Would load ${KO:-<nct6687.ko>} (sign=$([[ $NO_SIGN -eq 1 ]] && echo no || echo yes)) and set all nct6687 pwm[0-9] to ${PWM_VAL}."
  exit 0
fi

[[ $EUID -eq 0 ]] || { echo "error: run as root (sudo bash $0 ...)" >&2; exit 1; }
[[ -n "$KO" && -f "$KO" ]] || { echo "error: --ko must point to an existing nct6687.ko" >&2; exit 2; }

MOD_TO_LOAD="$KO"
TMP_KO=""
cleanup() {
  if [[ -n "$TMP_KO" ]]; then
    rm -f "$TMP_KO"
  fi
}
trap cleanup EXIT

if [[ "$NO_SIGN" -eq 0 ]]; then
  command -v kmodsign >/dev/null 2>&1 || { echo "error: kmodsign not found (pass --no-sign if Secure Boot is off)" >&2; exit 1; }
  [[ -f "$MOK_PRIV" && -f "$MOK_DER" ]] || { echo "error: MOK key/cert not found; pass --mok-priv/--mok-der or --no-sign" >&2; exit 1; }
  TMP_KO="$(mktemp --suffix=.ko)"
  cp "$KO" "$TMP_KO"
  kmodsign sha512 "$MOK_PRIV" "$MOK_DER" "$TMP_KO"
  MOD_TO_LOAD="$TMP_KO"
fi

if [[ ! -d /sys/module/nct6687 ]]; then
  insmod "$MOD_TO_LOAD"
  sleep 1
fi

HWMON_DIR=""
for name_file in /sys/class/hwmon/hwmon*/name; do
  [[ -f "$name_file" ]] || continue
  if [[ "$(cat "$name_file")" == "nct6687" ]]; then
    HWMON_DIR="$(dirname "$name_file")"
    break
  fi
done
[[ -n "$HWMON_DIR" ]] || { echo "error: nct6687 hwmon directory not found" >&2; exit 1; }

echo "driver at ${HWMON_DIR}"
echo "BEFORE:"
for f in "$HWMON_DIR"/fan*_input; do
  [[ -e "$f" ]] && printf "  %s %s rpm\n" "$(basename "$f")" "$(cat "$f")"
done
for p in "$HWMON_DIR"/pwm[0-9]; do
  [[ -e "$p" ]] || continue
  if { echo 1 > "${p}_enable" && echo "$PWM_VAL" > "$p"; } 2>/dev/null; then
    echo "  $(basename "$p") -> ${PWM_VAL}"
  else
    echo "  $(basename "$p") write failed"
  fi
done
sleep 6
echo "AFTER:"
for f in "$HWMON_DIR"/fan*_input; do
  [[ -e "$f" ]] && printf "  %s %s rpm\n" "$(basename "$f")" "$(cat "$f")"
done
