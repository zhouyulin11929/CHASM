#!/usr/bin/env bash
set -euo pipefail
source "$MOSAIC_CONDA_SH"
conda activate CHASM
cd "$(dirname "$0")"
python impute_eval.py --dataset "${1:-BMMC}"
