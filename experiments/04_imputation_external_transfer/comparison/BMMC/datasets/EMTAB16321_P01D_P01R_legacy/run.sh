#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
CHASM_PYTHON="${CHASM_PYTHON:-$MOSAIC_ENVS_DIR/CHASM/bin/python}"
"$CHASM_PYTHON" prepare.py
"$CHASM_PYTHON" run_CHASM.py
"$CHASM_PYTHON" summarize.py
"$CHASM_PYTHON" validate.py
