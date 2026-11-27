#!/usr/bin/env bash
# 共享 eval 流水线入口。
# 用法: bash eval/run_all.sh <dataset>     (dataset: PBMC / HSPC / BMMC)
# 顺序: UMAP -> scores(→merged, 仅 BMMC) -> benchmark 图 -> recon 评估
set -euo pipefail
source "$MOSAIC_CONDA_SH"
conda activate CHASM
cd "$(dirname "$0")"

dataset="${1:?用法: bash eval/run_all.sh <dataset>}"

# 仅在高核数服务器上限制 OpenBLAS 线程数，避免 scores.py 触发段错误
export OPENBLAS_NUM_THREADS=32
export OMP_NUM_THREADS=32
export MKL_NUM_THREADS=32
export NUMEXPR_NUM_THREADS=32

python make_umap.py --dataset "$dataset"
python scores.py --dataset "$dataset"
python plot.py --dataset "$dataset"
python eval_recon.py --dataset "$dataset"
