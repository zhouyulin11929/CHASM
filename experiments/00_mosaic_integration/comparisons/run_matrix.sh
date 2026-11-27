#!/usr/bin/env bash
# comparisons 全矩阵：4 数据集 × 5 rep × 8 方法，逐波串行；每波 8 方法并行。
# 用法: bash run_matrix.sh [dataset ...] [rep ...]
#   默认数据集顺序 PBMC PBMC2 BMMC HSPC，默认 rep 1..5；断点续跑（已完成的自动跳过）。
#   METHODS 环境变量限定方法子集（双流并行）：
#     METHODS="CHASM scMoMaT scVAEIT mmAAVI ACE StabMap Palette" \
#       nohup bash run_matrix.sh > matrix_nomidas.log 2>&1 &   # 流A：非MIDAS，含每波UMAP
#     METHODS="MIDAS" SKIP_UMAP=1 \
#       nohup bash run_matrix.sh > matrix_midas.log 2>&1 &     # 流B：仅MIDAS，UMAP归流A
# 建议后台运行：
#   cd comparisons && nohup bash run_matrix.sh > matrix.log 2>&1 &
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"

DATASETS=(); REPS=()
for a in "$@"; do
  case "$a" in
    1|2|3|4|5) REPS+=("$a");;
    *) DATASETS+=("$a");;
  esac
done
[ ${#DATASETS[@]} -eq 0 ] && DATASETS=(PBMC PBMC2 BMMC HSPC)
[ ${#REPS[@]} -eq 0 ] && REPS=(1 2 3 4 5)

[ -f "$HERE/RUN_MANIFEST.csv" ] || \
  echo "started,dataset,method,rep,seed,rc,has_output" > "$HERE/RUN_MANIFEST.csv"

for ds in "${DATASETS[@]}"; do
  for rep in "${REPS[@]}"; do
    echo "==== $(date '+%F %T') wave $ds rep$rep start ===="
    bash "$HERE/run_rep.sh" "$ds" "$rep" ${METHODS:-}
    echo "==== $(date '+%F %T') wave $ds rep$rep done ===="
  done
done
echo "==== $(date '+%F %T') matrix 完成；核验: python _tooling/check_matrix.py ===="
