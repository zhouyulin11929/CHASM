#!/usr/bin/env bash
# 2_imputation 共享插补评估入口。
# 用法: bash eval/run_impute_eval.sh <dataset>   (dataset: PBMC / HSPC / BMMC)
# 输出到 <dataset>/results/
set -euo pipefail
source "$MOSAIC_CONDA_SH"
conda activate CHASM
cd "$(dirname "$0")"

python impute_eval.py --dataset "${1:?用法: bash run_impute_eval.sh <dataset>}"
