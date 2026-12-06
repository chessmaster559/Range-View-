#!/usr/bin/env bash
set -euo pipefail

CODE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$CODE_DIR/.." && pwd)"
EXP_ROOT="${1:-${EXP_ROOT:-}}"
DEVICE="${DEVICE:-cuda}"

if [[ -z "$EXP_ROOT" ]]; then
  if [[ -d "$REPO_DIR/../02_processed" ]]; then
    EXP_ROOT="$(cd "$REPO_DIR/.." && pwd)"
  elif [[ -d "$REPO_DIR/02_processed" ]]; then
    EXP_ROOT="$REPO_DIR"
  else
    echo "Usage: bash 03_code/run_next_steps.sh <EXP_ROOT>"
    exit 1
  fi
fi

export EXP_ROOT
cd "$REPO_DIR"
echo "EXP_ROOT = $EXP_ROOT"

python 03_code/d7_formal_confirm.py --root "$EXP_ROOT" --all --device "$DEVICE"
