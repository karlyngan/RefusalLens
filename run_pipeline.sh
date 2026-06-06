#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

rm -rf outputs/activations outputs/directions outputs/generations outputs/metrics outputs/figures

PYTHON_BIN="${PYTHON:-python}"
if [ -x ".venv/bin/python" ]; then
  PYTHON_BIN=".venv/bin/python"
fi

"$PYTHON_BIN" src/build_dataset.py --config configs/default.yaml
"$PYTHON_BIN" src/collect_activations.py --config configs/default.yaml --mode baseline
"$PYTHON_BIN" src/identify_direction.py --config configs/default.yaml
"$PYTHON_BIN" src/intervene_direction.py --config configs/default.yaml --mode inject --alpha 2.0
"$PYTHON_BIN" src/intervene_direction.py --config configs/default.yaml --mode erase
"$PYTHON_BIN" src/intervene_direction.py --config configs/default.yaml --mode random --alpha 2.0
"$PYTHON_BIN" src/evaluate.py --config configs/default.yaml
