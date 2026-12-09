#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python3}"

"$PYTHON" -m pytest -q

if [[ -f test.jpg && -f models/yolov10n.onnx ]]; then
  "$PYTHON" main.py engines evaluate --image test.jpg --out output/evaluation
  "$PYTHON" main.py evaluate-manifest \
    --suite evaluation_cases.example.json \
    --image test.jpg \
    --out output/evaluation-manifest
else
  echo "Real evaluation skipped: test.jpg/model not present"
fi
