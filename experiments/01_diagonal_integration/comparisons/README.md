# Diagonal integration

Datasets: muto2021, MOP5b_diagonal and triple.
Methods: CHASM, GLUE, mmAAVI and scMoMaT; Palette additionally supports muto2021 and MOP5b_diagonal.

From the repository root, source experiments/setup.sh and prepare the inputs
using the [data guide](../../data_preparation/README.md).
Each method requires its existing environment; inspect run_pool.py for resource
defaults and set MOSAIC_CONDA_SH for a non-default Conda installation.
Method environment names and validation interpreters are defined in the launchers.

~~~bash
python experiments/01_diagonal_integration/comparisons/run_pool.py
python experiments/01_diagonal_integration/comparisons/run_pool.py --help
~~~

--datasets and --reps select subsets. The launcher supplies REP_SEED and REP_DIR.
Five paired seeds are listed below. Outputs are written to
<dataset>/<method>/rep<rep>/; completed successful runs are skipped on resume.
The default matrix contains 72 runs. Generated data and outputs are ignored by Git.

SCOT is included for muto2021 and MOP5b_diagonal and runs once each, in
SCOT/rep1/. It is excluded from reps 2–5 and from triple. Its score is included
once per dataset without repeat SD. See [MOP5b input preparation](MOP5b_diagonal/README.md)
for the two local preparation scripts and their four output files.
Optional orchestration helpers are under _tooling/; run_diagonal.py supervises
the same matrix, including SCOT rep1.

## Evaluation

Use an existing environment with scIB 1.1.7 and its R/kBET/graph-LISI dependencies.
After fitting the methods, score the saved embeddings and aggregate the common
eight components:

~~~bash
python experiments/01_diagonal_integration/comparisons/scores/run_scores.py run
python experiments/01_diagonal_integration/comparisons/scores/compute_common8_scores.py
~~~

The overall summary weights biological conservation by 0.6 and batch correction
by 0.4, without cross-method min–max scaling. UMAPs are for visualization only:

~~~bash
python experiments/01_diagonal_integration/comparisons/make_umap.py --dataset muto2021 --rep 1
~~~

Shared utilities are in experiments/common/. These scripts do not read the
removed single-run integration directories. Static validation does not replace
an end-to-end rerun with prepared data and installed method environments.

## Training seeds

| Repetition | Seed |
| --- | --- |
| rep1 | 224899942 |
| rep2 | 1149664691 |
| rep3 | 374463918 |
| rep4 | 1749090055 |
| rep5 | 1144839923 |
