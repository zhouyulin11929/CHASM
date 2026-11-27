#!/usr/bin/env bash
set -euo pipefail
source "$MOSAIC_CONDA_SH"
conda activate CHASM
cd "$(dirname "$0")"
mkdir -p graph-smoothed unconstrained no

# random_effect 与 GPU 对应：graph-smoothed:0  unconstrained:1  no:2
pids=()
for re in 'graph-smoothed' 'unconstrained' 'no'; do
    mkdir -p "$re"
    case "$re" in
        graph-smoothed) gpu=0 ;;
        unconstrained)  gpu=1 ;;
        no)             gpu=2 ;;
    esac
    python run_CHASM.py --random_effect "$re" --cuda "$gpu" \
        > "${re}/training.log" 2>&1 &
    pids+=($!)
done

# 等待所有任务完成
for pid in "${pids[@]}"; do
    wait "$pid"
done

# 训练完成后直接进行共享 eval（输出到 results/）
bash ../run_all.sh PBMC2
