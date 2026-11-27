#!/usr/bin/env bash
# 3_imputation_2_batch/<DATASET>/run 双批次(base)插补脚本并行运行。
# 敲除两个蛋白批次并插补，输出 pred_*.csv 到 ../res/。
# GPU 固定到空闲卡 0-3（4-7 被其他用户占用），R 方法纯 CPU。
# 用法: bash run_all.sh
set -uo pipefail
source "$MOSAIC_CONDA_SH"
cd "$(dirname "$0")"

# SapBERT 本地缓存（服务器无外网），run_CHASM.py 内已设置，这里再兜底
export HF_HUB_CACHE=/Data/models/hub
export TRANSFORMERS_OFFLINE=1

run_one() {
    local name="$1" env="$2" script="$3" gpu="$4"
    if [ ! -f "$script" ]; then
        echo "[skip] $script 不存在"
        return
    fi
    (
        conda activate "$env" 2>/dev/null
        if [ "$gpu" != "cpu" ]; then
            export CUDA_VISIBLE_DEVICES="$gpu"
        fi
        echo "[$(date '+%F %T')] == $name started (gpu=$gpu) =="
        case "$script" in
            *.py) python "$script" ;;
            *.R)  Rscript "$script" ;;
        esac
        local rc=$?
        echo "[$(date '+%F %T')] == $name finished rc=$rc =="
        exit $rc
    ) > "${name}/training.log" 2>&1
}

run_one CHASM       CHASM   run_CHASM.py        0
run_one ACE         ACE_new run_ACE.py      1
run_one MIDAS       MIDAS   run_MIDAS.py    2
run_one scVAEIT     scVAEIT run_scVAEIT.py  3
run_one Palette     Palette Palette.R       cpu
run_one StabMap     StabMap StabMap.R       cpu

wait
echo "[$(date '+%F %T')] all done"
