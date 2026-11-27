#!/usr/bin/env bash
set -euo pipefail
TASK="$(cd "$(dirname "$0")" && pwd)"
EPOCHS="${EPOCHS:-300}"
SAMPLES_CHASM="${SAMPLES_CHASM:-5}"
SAMPLES_SCVAEIT="${SAMPLES_SCVAEIT:-50}"
CHASM_PYTHON="${CHASM_PYTHON:-$MOSAIC_ENVS_DIR/CHASM/bin/python}"
SCVAEIT_PYTHON="${SCVAEIT_PYTHON:-$MOSAIC_ENVS_DIR/scVAEIT/bin/python}"
H5MU_PYTHON="${H5MU_PYTHON:-$MOSAIC_ENVS_DIR/CHASM/bin/python}"
LOG_DIR="${LOG_DIR:-$TASK/../../../training_logs/external_transfer_$(date +%Y%m%d)}"
mkdir -p "$LOG_DIR"
QUERY_CACHE="$(mktemp -d /tmp/scvaeit_external_queries.XXXXXX)"
trap 'rm -rf "$QUERY_CACHE"' EXIT
mkdir -p "$LOG_DIR"
for method in CHASM scVAEIT; do
  for dataset in CBMC REAPseq; do
    if [[ -e "$TASK/$method/$dataset/pred_relative.csv" ]]; then
      echo "Output exists: $TASK/$method/$dataset/pred_relative.csv" >&2
      exit 1
    fi
  done
done

"$H5MU_PYTHON" -u "$TASK/scVAEIT/prepare_queries.py" \
  --output-dir "$QUERY_CACHE" > "$LOG_DIR/scVAEIT_prepare.log" 2>&1

(
  export CUDA_VISIBLE_DEVICES="${GPU_CHASM:-0}" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
  if [[ ! -f "$TASK/CHASM/CHASM.pt" ]]; then
    "$CHASM_PYTHON" -u "$TASK/CHASM/train_CHASM.py" --epochs "$EPOCHS"
  fi
  "$CHASM_PYTHON" -u "$TASK/CHASM/run_CHASM.py" --samples "$SAMPLES_CHASM"
) > "$LOG_DIR/CHASM.log" 2>&1 &
CHASM_PID=$!
CUDA_VISIBLE_DEVICES="${GPU_SCVAEIT:-1}" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  "$SCVAEIT_PYTHON" -u "$TASK/scVAEIT/run_scVAEIT.py" \
  --epochs "$EPOCHS" --samples "$SAMPLES_SCVAEIT" --prepared-dir "$QUERY_CACHE" \
  > "$LOG_DIR/scVAEIT.log" 2>&1 &
SCVAEIT_PID=$!

STATUS=0
wait "$CHASM_PID" || STATUS=$?
wait "$SCVAEIT_PID" || STATUS=$?
if (( STATUS != 0 )); then
  exit "$STATUS"
fi
"$CHASM_PYTHON" -u "$TASK/summary/summarize.py"
