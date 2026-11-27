#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

source "$MOSAIC_CONDA_SH"

# --- ask.py 参数 ---
MODEL_NAME="GLM-5.2-NVFP4" # "NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4" # "DeepSeek-V4-Flash-0731"
ASK_ARGS=()

for data in BMMC HSPC PBMC; do
    echo "==== $data ===="
    conda activate CHASM
    python get_features.py "$data"
    conda activate vllm
    python ask.py "$MODEL_NAME" "${ASK_ARGS[@]}"
done
