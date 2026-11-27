#!/usr/bin/env bash
set -euo pipefail
TASK="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$TASK/../../../../" && pwd)"
EPOCHS="${EPOCHS:-300}"
SEED="${SEED:-1234}"
source "$MOSAIC_CONDA_SH"
conda activate CHASM_modality_masking
PYTHON="${PYTHON_BIN:-$(command -v python)}"
export PYTHONPATH="$ROOT/CHASM${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-/Data/models/hub}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
datasets=(BMMC HSPC PBMC PBMC2)
gpus=("${GPU_BMMC:-0}" "${GPU_HSPC:-1}" "${GPU_PBMC:-2}" "${GPU_PBMC2:-3}")
pids=()
for i in "${!datasets[@]}"; do
  dataset="${datasets[$i]}"
  gpu="${gpus[$i]}"
  (
    for method in no_masking masking; do
      CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMBA_NUM_THREADS=4 \
        "$PYTHON" -u "$TASK/run_model.py" --dataset "$dataset" --method "$method" \
        --epochs "$EPOCHS" --seed "$SEED" --device cuda:0 > /dev/null 2>&1
    done
  ) &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if [[ "$status" -ne 0 ]]; then
  echo "At least one training job failed" >&2
  exit "$status"
fi
"$PYTHON" "$TASK/summarize.py"
