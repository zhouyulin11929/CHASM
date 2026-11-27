#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="$MOSAIC_ENVS_DIR/CHASM/bin/python"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
mkdir -p PBMC/graph-smoothed PBMC/unconstrained
printf 'variant\tphysical_gpu\texit_code\n' > PBMC/run_status.tsv
CUDA_VISIBLE_DEVICES=1 "$PYTHON" train.py --variant graph-smoothed > PBMC/graph-smoothed/training.log 2>&1 &
pid_graph=$!
CUDA_VISIBLE_DEVICES=4 "$PYTHON" train.py --variant unconstrained > PBMC/unconstrained/training.log 2>&1 &
pid_free=$!
printf 'graph-smoothed\t%s\nunconstrained\t%s\n' "$pid_graph" "$pid_free" > PBMC/pids.tsv
set +e
wait "$pid_graph"; code_graph=$?
wait "$pid_free"; code_free=$?
set -e
printf 'graph-smoothed\t1\t%s\nunconstrained\t4\t%s\n' "$code_graph" "$code_free" >> PBMC/run_status.tsv
if [ "$code_graph" -ne 0 ] || [ "$code_free" -ne 0 ]; then exit 1; fi
"$PYTHON" plot.py > PBMC/plot.log 2>&1
echo 'PBMC batch-effect parameter comparison complete.'
