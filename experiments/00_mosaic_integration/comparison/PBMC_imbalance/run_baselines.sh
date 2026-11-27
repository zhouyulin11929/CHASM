#!/usr/bin/env bash
# Run baseline methods on the newly subset PBMC data. Invoke on gpu server.
set -uo pipefail
cd "$(dirname "$0")"
envroot="$MOSAIC_ENVS_DIR"

run_one() {
    local name="$1" gpu="$2" command="$3"
    mkdir -p "$name"
    (
        echo "[$(date '+%F %T')] started $name on $gpu"
        export CUDA_VISIBLE_DEVICES="$gpu"
        export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
        bash -c "$command"
        rc=$?
        echo "$rc" > "$name/exit_code"
        echo "[$(date '+%F %T')] finished $name rc=$rc"
        exit "$rc"
    ) > "$name/training.log" 2>&1
}

# One GPU job per visible device. Follow-up methods reuse the freed GPU.
(run_one scMoMaT 3 "$envroot/scMoMaT/bin/python scMoMaT/scMoMaT.py";
 run_one GAMMI 3 "$envroot/GAMMI/bin/python GAMMI/GAMMI.py") &
(run_one mmAAVI 4 "$envroot/mmAAVI/bin/python mmAAVI/mmAAVI_.py";
 run_one MIDAS 4 "$envroot/MIDAS/bin/python MIDAS/MIDAS.py") &
# ACE_new has the same ACE package and a PyTorch build compatible with the
# server's Blackwell GPU (the older ACE environment cannot run on this GPU).
run_one ACE 5 "$envroot/ACE_new/bin/python ACE/ACE_.py" &
run_one scVAEIT 6 "$envroot/scVAEIT/bin/python scVAEIT/scVAEIT_.py" &
run_one StabMap '' "$envroot/StabMap/bin/Rscript StabMap/StabMap.r" &
run_one Palette '' "$envroot/Palette/bin/Rscript Palette/Palette.R" &
wait
echo "[$(date '+%F %T')] baseline launcher finished"
