#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_FILE="${1:-$REPO_DIR/requirements-lock.txt}"

{
  python -c 'import platform, torch; print(f"# python={platform.python_version()} torch={torch.__version__} cuda={torch.version.cuda} host={platform.node()}")'
  python -m pip freeze
} > "$OUT_FILE"

echo "Wrote locked dependencies to $OUT_FILE"
