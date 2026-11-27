# PBMC composition-imbalance control

All baseline entry scripts are bundled under this directory, including GAMMI.
This control does not import or copy scripts from sibling PBMC/BMMC/HSPC/PBMC2
experiment directories. Existing baseline-specific settings are retained.

From the repository root, source experiments/setup.sh, then use the existing
CHASM environment to run:

    python experiments/00_mosaic_integration/comparison/PBMC_imbalance/make_data.py
    python experiments/00_mosaic_integration/comparison/PBMC_imbalance/prepare_baselines.py

prepare_baselines.py validates the eight local baseline sources and, only when
missing, exports MIDAS/MIDAS.py from the local notebook. Missing sources are
reported as an error rather than copied from another experiment.

run_baselines.sh uses the existing method environments from MOSAIC_ENVS_DIR.
The method scripts read the local data/ inputs; make_umap.py reads local outputs
and uses experiments/common/ utilities. CHASM controls use run_CHASM.py.
