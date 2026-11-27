#!/usr/bin/env bash
# Source this file from Bash before running experiment scripts.
export MOSAIC_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
export PYTHONPATH="$MOSAIC_ROOT/CHASM${PYTHONPATH:+:$PYTHONPATH}"
export MOSAIC_ENVS_DIR="${MOSAIC_ENVS_DIR:-$HOME/.conda/envs}"
if [[ -z "${MOSAIC_CONDA_SH:-}" ]] && command -v conda >/dev/null 2>&1; then
    export MOSAIC_CONDA_SH="$(conda info --base)/etc/profile.d/conda.sh"
fi
