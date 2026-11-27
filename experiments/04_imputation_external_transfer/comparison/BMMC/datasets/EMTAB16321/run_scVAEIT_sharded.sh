#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
SCVAEIT_PYTHON="${SCVAEIT_PYTHON:-$MOSAIC_ENVS_DIR/scVAEIT/bin/python}"
GPU_LIST="${SCVAEIT_GPU_LIST:-0,1,2,3,4,5}"
SAMPLES="${SCVAEIT_SAMPLES:-50}"
IFS=, read -r -a GPUS <<< "$GPU_LIST"
SHARDS="${#GPUS[@]}"
mkdir -p "$HERE/logs"
pids=()
status=0
for ((i=0; i<SHARDS; i++)); do
  gpu="${GPUS[$i]}"
  CUDA_VISIBLE_DEVICES="$gpu" "$SCVAEIT_PYTHON" -u "$HERE/run_scVAEIT.py" \
    --samples "$SAMPLES" --shard-index "$i" --shard-count "$SHARDS" \
    > "$HERE/logs/scVAEIT_gpu${gpu}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then status=1; fi
done
exit "$status"
