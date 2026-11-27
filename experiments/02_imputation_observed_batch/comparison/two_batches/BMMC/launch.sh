#!/usr/bin/env bash
source "$MOSAIC_CONDA_SH"
CD=$(dirname "$0"); cd "$CD" || exit 1
export HF_HUB_CACHE=/Data/models/hub
export TRANSFORMERS_OFFLINE=1
launch() {
    local name="$1" env="$2" script="$3" gpu="$4"
    if [ ! -f "$script" ]; then echo "[skip] $script"; return; fi
    if [ "$gpu" = "cpu" ]; then
        setsid nohup bash -c "source "$MOSAIC_CONDA_SH" && conda activate $env && Rscript $script" > "$name/training.log" 2>&1 < /dev/null &
    else
        setsid nohup bash -c "source "$MOSAIC_CONDA_SH" && conda activate $env && CUDA_VISIBLE_DEVICES=$gpu python $script" > "$name/training.log" 2>&1 < /dev/null &
    fi
    echo "[$(date +%T)] launched $name (gpu=$gpu)"
}
launch CHASM     CHASM   run_CHASM.py        0
launch ACE       ACE_new run_ACE.py      1
launch MIDAS     MIDAS   run_MIDAS.py    2
launch scVAEIT   scVAEIT run_scVAEIT.py  3
launch Palette   Palette Palette.R       cpu
launch StabMap   StabMap StabMap.R       cpu
echo "launch script done"
