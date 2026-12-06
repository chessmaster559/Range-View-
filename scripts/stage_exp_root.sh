#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "Usage: bash scripts/stage_exp_root.sh <CLOUD_EXP_ROOT> <LOCAL_SSD_ROOT> <sync_in|sync_out>"
  exit 1
fi

CLOUD_ROOT="$(cd "$1" && pwd)"
LOCAL_ROOT="$2"
MODE="$3"

copy_tree() {
  local src="$1"
  local dst="$2"
  mkdir -p "$dst"
  if command -v rsync >/dev/null 2>&1; then
    rsync -ah --info=progress2 "$src"/ "$dst"/
  else
    cp -a "$src"/. "$dst"/
  fi
}

case "$MODE" in
  sync_in)
    echo "[sync_in] Staging 02_processed and baseline 04_runs from $CLOUD_ROOT -> $LOCAL_ROOT"
    mkdir -p "$LOCAL_ROOT/02_processed" "$LOCAL_ROOT/04_runs" "$LOCAL_ROOT/05_results"
    [[ -d "$CLOUD_ROOT/02_processed" ]] && copy_tree "$CLOUD_ROOT/02_processed" "$LOCAL_ROOT/02_processed"
    for d in "$CLOUD_ROOT"/04_runs/*; do
      [[ -d "$d" ]] || continue
      name="$(basename "$d")"
      copy_tree "$d" "$LOCAL_ROOT/04_runs/$name"
    done
    echo "Done. Set: export EXP_ROOT=\"$LOCAL_ROOT\""
    ;;
  sync_out)
    echo "[sync_out] Syncing salsa_guided outputs from $LOCAL_ROOT -> $CLOUD_ROOT"
    [[ -d "$LOCAL_ROOT/04_runs/salsa_guided" ]] && copy_tree "$LOCAL_ROOT/04_runs/salsa_guided" "$CLOUD_ROOT/04_runs/salsa_guided"
    [[ -d "$LOCAL_ROOT/05_results/salsa_guided" ]] && copy_tree "$LOCAL_ROOT/05_results/salsa_guided" "$CLOUD_ROOT/05_results/salsa_guided"
    echo "Done."
    ;;
  *)
    echo "Unknown mode: $MODE (expected sync_in or sync_out)"
    exit 1
    ;;
esac
