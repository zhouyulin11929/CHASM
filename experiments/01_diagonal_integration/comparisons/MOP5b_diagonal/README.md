# MOP5b diagonal inputs

Prepare the five-batch source dataset under data/MOP5b/ using the repository's
experiments/data_preparation/MOP5b/ recipes first. Then, from the repository root:

    source experiments/setup.sh
    conda run -n CHASM python experiments/01_diagonal_integration/comparisons/MOP5b_diagonal/prepare_data.py
    conda run -n mmAAVI python experiments/01_diagonal_integration/comparisons/MOP5b_diagonal/prepare_legacy.py

Use existing compatible CHASM and mmAAVI environments. The first recipe writes
data_hvg.h5mu and data_hvg_norm.h5mu beside this README.
The second independently filters the same source inputs and writes
legacy_data_hvg.h5mu and legacy_data_hvg_norm.h5mu using the older writer
needed by the GLUE and mmAAVI environments. Run the second recipe in that
environment rather than rewriting its outputs with a newer MuData version.

Both recipes remove paired batch 1 and preserve the feature graph.
Expected cells: RNA batches 2/4 = 40,166/14,249; ATAC batches 3/5 = 8,718/3,512;
66,645 distinct cells in total, with no paired barcodes.

CHASM, scMoMaT, SCOT, Palette preparation and evaluation use local data_hvg.h5mu.
GLUE uses local legacy_data_hvg.h5mu; mmAAVI uses local legacy_data_hvg_norm.h5mu.
Generated data are ignored by Git. They can be rebuilt from data/MOP5b/ without
any older single-run experiment directory. Existing working-experiment data and
results are retained; this change does not copy large data files into the repo.
