# Reproducing the CHASM experiments

From the repository root:

~~~bash
source experiments/setup.sh
# Override existing environment locations if needed:
# export MOSAIC_CONDA_SH=/path/to/conda/etc/profile.d/conda.sh
# export MOSAIC_ENVS_DIR=/path/to/conda/envs
~~~

Setup exports MOSAIC_ROOT and adds the local CHASM package to PYTHONPATH.
Each baseline needs its existing Python/R environment and, where required,
an upstream checkout under envs/. Exact dependency versions are not pinned
for every baseline. Inspect launchers for GPU and CPU concurrency settings.

1. Follow the [data preparation guide](data_preparation/README.md).
2. Use the scenario's launcher from the repository root.
3. Evaluate the generated outputs and then render plots using that scenario's scripts.

| Directory | Task and entry guide |
| --- | --- |
| 00_mosaic_integration/comparisons | [Four-dataset mosaic integration](00_mosaic_integration/comparisons/README.md); eight methods, five repeats |
| 01_diagonal_integration/comparisons | [Three-dataset diagonal integration](01_diagonal_integration/comparisons/README.md); five repeats, with SCOT only in rep1 |
| 00_mosaic_integration/comparison/PBMC_imbalance | [Composition-imbalance control](00_mosaic_integration/comparison/PBMC_imbalance/README.md); local baseline scripts |
| 00_mosaic_integration/ablation | Batch-effect, cell-heterogeneity, graph and masking controls |
| 02_imputation_observed_batch | Protein imputation with one or two batches' proteins withheld |
| 03_imputation_unseen_batch | Protein prediction in batches excluded from training |
| 04_imputation_external_transfer | Frozen-reference prediction in independent cohorts |
| common | Shared evaluation and optional feature-graph utilities |

## Integration launchers

~~~bash
# One PBMC repetition:
python experiments/00_mosaic_integration/comparisons/run_pool.py --datasets PBMC --reps 1
# All diagonal datasets; SCOT is scheduled once for muto2021 and MOP5b_diagonal:
python experiments/01_diagonal_integration/comparisons/run_pool.py
~~~

The launchers provide REP_SEED and REP_DIR to method scripts. Outputs use
<dataset>/<method>/rep<rep>/. Successful completed runs are skipped on resume.
Mosaic has 160 configured runs; diagonal has 70 repeated runs plus two SCOT rep1 runs.
GAMMI is excluded from the repeated comparisons and remains in the independent
imbalance control. Non-diagonal MOP5b is not an integration benchmark; its raw
five-batch data supply the MOP5b_diagonal preparation recipe.

Both repeated suites use repository data/, local scripts, experiments/common/,
CHASM/ and the documented baseline environments. The only remaining integration
comparison/ directory is the imbalance control. Other prediction scenarios keep
their own comparison/ directories.

## Evaluation and prediction

Integration scores use original latent representations; UMAP is visualization.
The scores/ directories contain scIB scoring, common-eight aggregation and plots.
See each suite's guide for scoring commands and prerequisites.

Prediction scenarios use their own comparison/ and ablation/ launchers.
External CHASM prediction uses a frozen reference trained with joint feature-panel
and whole-modality masking. Some launchers execute notebooks in place; use a
separate checkout if you want to retain pristine notebook sources.

Inputs, trained models and generated results are built separately. There is no
single command that builds every manuscript figure.
