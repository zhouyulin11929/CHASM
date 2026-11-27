#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
CHASM_PYTHON="${CHASM_PYTHON:-$MOSAIC_ENVS_DIR/CHASM/bin/python}"
SCVAEIT_GPU_LIST="${SCVAEIT_GPU_LIST:-0,1,2,3,4,5}"
mkdir -p "$HERE/logs"
cd "$HERE"

aml_count=$(find raw/E-MTAB-16321_AML -maxdepth 1 -type f -name 'P*_filtered_feature_bc_matrix.h5' | wc -l)
healthy_count=$(find raw/E-MTAB-16321_Healthy -maxdepth 1 -type f -name 'Healthy_*_raw_feature_bc_matrix.h5' | wc -l)
if [[ ! -f processed/manifest.json ]]; then
  "$CHASM_PYTHON" -u prepare.py 2>&1 | tee logs/prepare.log
else
  prepared_count=$("$CHASM_PYTHON" -c 'import json; print(len(json.load(open("processed/manifest.json"))))')
  if (( prepared_count < aml_count + healthy_count )); then
    "$CHASM_PYTHON" -u prepare.py 2>&1 | tee logs/prepare.log
  fi
fi
"$CHASM_PYTHON" -u run_CHASM.py --method CHASM 2>&1 | tee logs/CHASM.log
"$CHASM_PYTHON" -u run_baseline.py 2>&1 | tee logs/reference_mean.log
SCVAEIT_GPU_LIST="$SCVAEIT_GPU_LIST" bash run_scVAEIT_sharded.sh
"$CHASM_PYTHON" -u summarize.py 2>&1 | tee logs/summarize.log
