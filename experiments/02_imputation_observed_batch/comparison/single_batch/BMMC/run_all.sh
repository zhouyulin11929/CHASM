#!/usr/bin/env bash
# 2_imputation/BMMC base 插补脚本并行运行。输出 pred_*.csv 到 ../res/。
# 每个程序在各自的 conda 环境中运行，输出到独立日志。
# 用法: bash run_all.sh
set -uo pipefail
source "$MOSAIC_CONDA_SH"
cd "$(dirname "$0")"

# SapBERT 本地缓存（服务器无外网），run_CHASM.py 内已设置，这里再兜底
export HF_HUB_CACHE=/Data/models/hub
export TRANSFORMERS_OFFLINE=1

run_one() {
    local name="$1" env="$2" script="$3"
    if [ ! -f "$script" ]; then
        echo "[skip] $script 不存在"
        return
    fi
    (
        conda activate "$env" 2>/dev/null
        echo "[$(date '+%F %T')] == $name started =="
        case "$script" in
            *.ipynb) jupyter nbconvert --to notebook --execute --inplace "$script" ;;
            *) python "$script" ;;
        esac
        local rc=$?
        echo "[$(date '+%F %T')] == $name finished rc=$rc =="
        exit $rc
    ) > "${name}/training.log" 2>&1 &
}

run_one CHASM     CHASM   run_CHASM.py        &
run_one ACE       ACE     ACE.ipynb       &
run_one MIDAS     MIDAS   MIDAS.ipynb     &
run_one scVAEIT   scVAEIT scVAEIT.ipynb   &
run_one Palette   Palette Palette.ipynb   &
run_one StabMap   StabMap StabMap.ipynb   &

wait
echo "[$(date '+%F %T')] all done"
