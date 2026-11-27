#!/usr/bin/env bash
set -euo pipefail
TASK="$(cd "$(dirname "$0")" && pwd)"
DATASET="HSPC"
HOLDOUT="donor_13176_cite"
EPOCHS="${EPOCHS:-300}"
CHASM_PYTHON="${CHASM_PYTHON:-$MOSAIC_ENVS_DIR/CHASM/bin/python}"
SCVAEIT_PYTHON="${SCVAEIT_PYTHON:-$MOSAIC_ENVS_DIR/scVAEIT/bin/python}"
if [[ -e "$TASK/CHASM/pred_relative.csv" || -e "$TASK/scVAEIT/pred_relative.csv" ]]; then
  echo "Comparison output exists under $TASK; move/archive it before rerunning." >&2
  exit 1
fi
CUDA_VISIBLE_DEVICES="${GPU_CHASM:-0}" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  "$CHASM_PYTHON" -u "$TASK/CHASM/run_CHASM.py" \
  --dataset "$DATASET" --holdout "$HOLDOUT" --epochs "$EPOCHS"
CUDA_VISIBLE_DEVICES="${GPU_SCVAEIT:-1}" OMP_NUM_THREADS=4 \
  "$SCVAEIT_PYTHON" -u "$TASK/scVAEIT/run_scVAEIT.py" \
  --dataset "$DATASET" --holdout "$HOLDOUT" --epochs "$EPOCHS"

"$CHASM_PYTHON" -u "$TASK/summary/summarize.py"
