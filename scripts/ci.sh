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
  "$PYTHON" main.py 3d test.jpg --out output/real-3d --format glb --backend trimesh
  rm -rf output/real-studio
  "$PYTHON" main.py studio test.jpg \
    --prompt "a simple still life with a bottle and a person" \
    --output-dir output/real-studio --format glb --backend trimesh \
    --json > output/real-studio-manifest.json
  test -s output/real-studio/preview.html
  test -s output/real-studio/*.svg
  test -s output/real-studio/*.glb
  test -s output/real-studio/project.jsonl
else
  echo "Real evaluation skipped: test.jpg/model not present"
fi
