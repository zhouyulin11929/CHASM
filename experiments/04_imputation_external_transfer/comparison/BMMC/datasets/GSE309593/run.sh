#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
CHASM_PYTHON="${CHASM_PYTHON:-$MOSAIC_ENVS_DIR/CHASM/bin/python}"
SCVAEIT_PYTHON="${SCVAEIT_PYTHON:-$MOSAIC_ENVS_DIR/scVAEIT/bin/python}"
"$CHASM_PYTHON" prepare.py
"$CHASM_PYTHON" run_CHASM.py
"$SCVAEIT_PYTHON" run_scVAEIT.py --dataset BMMC
"$CHASM_PYTHON" summarize.py
"$CHASM_PYTHON" validate.py
