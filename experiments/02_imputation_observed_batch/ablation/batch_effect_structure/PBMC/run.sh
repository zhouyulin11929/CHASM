#!/usr/bin/env bash
set -euo pipefail
source "$MOSAIC_CONDA_SH"
conda activate CHASM
cd "$(dirname "$0")"
mkdir -p graph-smoothed unconstrained no

# SapBERT 本地缓存（服务器无外网）
export HF_HUB_CACHE=/Data/models/hub
export TRANSFORMERS_OFFLINE=1

DATASET=PBMC

# 三种批次效应建模
METHODS=(
    'graph-smoothed'
    'unconstrained'
    'no'
)

# 3 张可用 GPU（0-2），分波次并行
GPUS=(0 1 2)
N_GPU=${#GPUS[@]}
pids=()
for ((i = 0; i < ${#METHODS[@]}; i++)); do
    method=${METHODS[$i]}
    mkdir -p "$method"
    gpu=${GPUS[$((i % N_GPU))]}
    python run_CHASM.py --dataset "$DATASET" --random_effect "$method" --cuda "$gpu" \
        > "${method}/training.log" 2>&1 &
    pids+=($!)
    # 攒满 N_GPU 个任务时等待一波
    if (( (i + 1) % N_GPU == 0 )); then
        for pid in "${pids[@]}"; do
            wait "$pid"
        done
        pids=()
        echo "[run.sh] 完成一波（${i} 个任务已完成）"
    fi
done
# 收尾最后一波（不足 4 个）
for pid in "${pids[@]}"; do
    wait "$pid"
done
echo "[run.sh] 所有训练完成"

# 训练完成后进行共享评估（输出到 results/）
bash ../run_impute_eval.sh PBMC
