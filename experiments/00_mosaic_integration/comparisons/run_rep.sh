#!/usr/bin/env bash
# comparisons 单波运行：一个数据集 × 一个 rep，8 方法并行，各自 conda 环境。
# 用法: bash run_rep.sh <dataset> <rep 1..5> [method ...]
#   省略 method 列表时跑全部 8 个方法；已有 exit_code=0 且产出文件存在的方法自动跳过。
# 每方法日志: <dataset>/<method>/rep<rep>/training.log；台账: RUN_MANIFEST.csv
# 波内全部结束后运行 make_umap.py（该 rep 的 UMAP，缺失方法自动跳过）。
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../../setup.sh"
source "${MOSAIC_CONDA_SH:-/opt/miniforge3/etc/profile.d/conda.sh}"

DS="${1:?用法: bash run_rep.sh <dataset> <rep> [method ...]}"
REP="${2:?rep 1..5}"
shift 2 || true
METHODS="${*:-CHASM scMoMaT MIDAS scVAEIT mmAAVI ACE StabMap Palette}"

# 种子 = README.md（由基础种子 123 派生，勿改）
case "$REP" in
  1) SEED=224899942;; 2) SEED=1149664691;; 3) SEED=374463918;;
  4) SEED=1749090055;; 5) SEED=1144839923;;
  *) echo "rep 必须是 1..5" >&2; exit 2;;
esac

# 方法元信息: conda环境 | 脚本 | 物理GPU(- 表示不用) | 产出文件
meta() {
  case "$1" in
    CHASM)   echo "CHASM|run_CHASM.py|0|z.csv";;
    scMoMaT) echo "scMoMaT|scMoMaT.py|1|scMoMaT.csv";;
    MIDAS)   echo "MIDAS|MIDAS.ipynb|2|MIDAS.csv";;
    scVAEIT) echo "scVAEIT|scVAEIT_.py|3|scVAEIT.csv";;
    mmAAVI)  echo "mmAAVI|mmAAVI_.py|4|mmAAVI.h5mu";;
    ACE)     echo "ACE|ACE_.py|-|stage2_integ.h5ad";;   # ACE 环境 torch(py3.8) 不支持 Blackwell GPU，CPU 运行
    Palette) echo "Palette|Palette.R|6|integ.csv";;
    StabMap) echo "StabMap|StabMap.r|-|StabMap.csv";;
    *) return 1;;
  esac
}

[ -f "$HERE/RUN_MANIFEST.csv" ] || \
  echo "started,dataset,method,rep,seed,rc,has_output" > "$HERE/RUN_MANIFEST.csv"

declare -a PIDS=() NAMES=()
for m in $METHODS; do
  meta_line="$(meta "$m")" || { echo "未知方法 $m" >&2; exit 2; }
  IFS='|' read -r ENV SCRIPT GPU OUTFILE <<< "$meta_line"
  DIR="$HERE/$DS/$m/rep$REP"
  mkdir -p "$DIR"
  if [ -f "$DIR/exit_code" ] && [ "$(cat "$DIR/exit_code")" = "0" ] && [ -f "$DIR/$OUTFILE" ]; then
    echo "[$DS][rep$REP] $m 已完成，跳过"
    continue
  fi
  (
    cd "$HERE/$DS"
    export REP_SEED="$SEED" REP_DIR="$DIR" PYTHONHASHSEED="$SEED"
    if [ "$GPU" = "-" ]; then export CUDA_VISIBLE_DEVICES=""; else export CUDA_VISIBLE_DEVICES="$GPU"; fi
    # ACE 走 CPU：限制线程数（固定线程数保证跨 rep 可复现），不与 R 方法抢核
    if [ "$m" = "ACE" ]; then export OMP_NUM_THREADS=32 MKL_NUM_THREADS=32 OPENBLAS_NUM_THREADS=32; fi
    conda activate "$ENV" || { echo "conda activate $ENV 失败"; rc=97; echo $rc > "$DIR/exit_code"; echo "$(date -Is),$DS,$m,$REP,$SEED,$rc,no" >> "$HERE/RUN_MANIFEST.csv"; exit $rc; }
    echo "[$(date '+%F %T')] == $m $DS rep$REP seed=$SEED gpu=${GPU/-/none} started =="
    case "$SCRIPT" in
      *.ipynb) jupyter nbconvert --to notebook --execute --inplace "$m/$SCRIPT" ;;
      *.R|*.r) Rscript "$m/$SCRIPT" ;;
      *) python "$m/$SCRIPT" ;;
    esac
    rc=$?
    [ -f "$DIR/$OUTFILE" ] && has=yes || has=no
    echo "[$(date '+%F %T')] == $m $DS rep$REP finished rc=$rc output=$has =="
    echo $rc > "$DIR/exit_code"
    echo "$(date -Is),$DS,$m,$REP,$SEED,$rc,$has" >> "$HERE/RUN_MANIFEST.csv"
    exit $rc
  ) > "$DIR/training.log" 2>&1 &
  PIDS+=($!); NAMES+=("$m")
  echo "[$DS][rep$REP] launched $m (env=$ENV gpu=$GPU)"
done

FAILED=0
for i in "${!PIDS[@]}"; do
  wait "${PIDS[$i]}" || FAILED=1
done

# 波后 UMAP（make_umap 自动跳过产出缺失/失败的方法）；SKIP_UMAP=1 时跳过（MIDAS 流用）
if [ "${SKIP_UMAP:-0}" = "1" ]; then
  echo "[$DS][rep$REP] SKIP_UMAP=1，跳过 UMAP"
else
  mkdir -p "$HERE/$DS/summary/rep$REP"
  conda activate CHASM
  python "$HERE/make_umap.py" --dataset "$DS" --rep "$REP" \
    > "$HERE/$DS/summary/rep$REP/make_umap.log" 2>&1 \
    || echo "[$DS][rep$REP] make_umap 失败，见 summary/rep$REP/make_umap.log"
fi

echo "[$DS][rep$REP] 波结束 failed_any=$FAILED"
exit $FAILED
