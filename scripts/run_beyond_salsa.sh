#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: bash scripts/run_beyond_salsa.sh <EXP_ROOT> [preflight|diagnose|train|all]"
  exit 1
fi

EXP_ROOT="$(cd "$1" && pwd)"
STAGE="${2:-preflight}"
DEVICE="${DEVICE:-cuda}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

run_preflight() {
  python rv_experiment.py smoke --root . --device "$DEVICE"
  python tests_salsa_guided.py
  python rv_experiment.py check --root "$EXP_ROOT" --weather dense_fog
}

run_diagnose() {
  python rv_experiment.py diagnose \
    --root "$EXP_ROOT" --model SALSA-full --weather dense_fog \
    --split val --seeds 42 123 2024 --source legacy --device "$DEVICE"
  python rv_experiment.py intervene \
    --root "$EXP_ROOT" --model SALSA-full --weather dense_fog \
    --split val --seeds 42 123 2024 --tau 0.20 --blend-a 0.50 \
    --source legacy --device "$DEVICE"
}

run_train() {
  python rv_experiment.py fit \
    --root "$EXP_ROOT" --models SALSA-full SALSA-guided --weather dense_fog \
    --seeds 42 123 2024 --epochs 50 --batch 8 --lr 1e-4 --tau 0.20 --device "$DEVICE"
  python rv_experiment.py confirm \
    --root "$EXP_ROOT" --models SALSA-full SALSA-guided --baseline SALSA-full \
    --weather dense_fog --weathers dense_fog light_fog rain snow \
    --split test --seeds 42 123 2024 --repeats 10000 --source guided --device "$DEVICE"
  python rv_experiment.py bench \
    --root "$EXP_ROOT" --models SALSA-full SALSA-guided \
    --seed 42 --repeats 200 --source guided --device "$DEVICE"
}

case "$STAGE" in
  preflight) run_preflight ;;
  diagnose)  run_diagnose ;;
  train)     run_train ;;
  all)       run_preflight; run_diagnose; run_train ;;
  *)
    echo "Unknown stage: $STAGE (expected preflight|diagnose|train|all)"
    exit 1
    ;;
esac
