#!/usr/bin/env bash
# 1_integration 共享 eval 流水线入口。
# 用法: bash eval/run_all.sh <dataset>     (dataset: PBMC / HSPC / BMMC)
# 顺序: UMAP -> scores -> benchmark 图
# 说明: 仅评估 res/ 下已产出整合结果的方法；重建质量评估（eval_recon）不适用于
#       ACE/GAMMI/MIDAS/mmAAVI/scMoMaT/scVAEIT/StabMap/Palette 等仅有整合潜在
#       这种产出（CHASM 也只保留整合 latent），故本仓库不含 recon 步骤。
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
