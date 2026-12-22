#!/usr/bin/env bash
# Generate and install /etc/security/limits.d/90-llm-memlock.conf for a user.
set -euo pipefail

TARGET_USER="${SUDO_USER:-$(id -un)}"
GIB=24
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: sudo bash install-memlock.sh [OPTIONS]

Install a memlock limit allowing a user to pin MoE expert tiers and CUDA
mapped host memory without hitting the default 8 MiB limit.

Options:
  --user NAME     Target username (default: $SUDO_USER or current user)
  --gib N         Memlock limit in GiB (default: 24)
  --dry-run       Print the generated file without installing it
  -h, --help      Show this help and exit
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --user) [[ $# -ge 2 ]] || { echo "error: --user requires a value" >&2; exit 2; }; TARGET_USER="$2"; shift 2 ;;
    --gib) [[ $# -ge 2 ]] || { echo "error: --gib requires a value" >&2; exit 2; }; GIB="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[[ "$TARGET_USER" =~ ^[a-z_][a-z0-9._-]*$ ]] || { echo "error: invalid --user '$TARGET_USER'" >&2; exit 2; }
[[ "$GIB" =~ ^[0-9]+$ ]] && (( GIB > 0 && GIB <= 1024 )) || { echo "error: --gib must be 1..1024" >&2; exit 2; }

KIB=$(( GIB * 1024 * 1024 ))
DEST="/etc/security/limits.d/90-llm-memlock.conf"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TEMPLATE="${SCRIPT_DIR}/90-llm-memlock.conf.template"

CONTENT="$(sed -e "s/__USER__/${TARGET_USER}/g" -e "s/__MEMLOCK_KIB__/${KIB}/g" "$TEMPLATE")"

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[dry-run] Would install ${DEST}:"
  printf '%s\n' "$CONTENT"
  exit 0
fi

[[ $EUID -eq 0 ]] || { echo "error: run as root (sudo bash $0 ...)" >&2; exit 1; }
printf '%s\n' "$CONTENT" > "$DEST"
chmod 644 "$DEST"
echo "Installed ${DEST} (${TARGET_USER}: ${GIB} GiB / ${KIB} KiB). Re-login for the limit to apply."
