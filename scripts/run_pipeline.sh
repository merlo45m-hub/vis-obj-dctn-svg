#!/data/data/com.termux/files/usr/bin/bash
# Run the full pipeline on-device.
#
# Termux: torch (orchestrator) and llama.cpp each link their own OpenMP
# runtime; in one process this aborts with "libomp.a already initialized".
# The workaround is to allow the duplicate runtime.
set -euo pipefail

export KMP_DUPLICATE_LIB_OK="${KMP_DUPLICATE_LIB_OK:-TRUE}"

PY="${PYTHON:-python3}"
exec "$PY" main.py pipeline "$@"