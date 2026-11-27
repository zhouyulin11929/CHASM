# CHASM

CHASM models cell heterogeneity and structured batch effects for mosaic
single-cell multi-omics integration and protein-profile prediction.

- [CHASM/](CHASM/): Python model package.
- [Experiment guide](experiments/README.md): setup, data preparation, training and evaluation.
- [Mosaic integration](experiments/00_mosaic_integration/comparisons/README.md): four datasets, eight methods, five training repetitions.
- [Diagonal integration](experiments/01_diagonal_integration/comparisons/README.md): three datasets; SCOT runs once per supported dataset in rep1.
- [PBMC composition imbalance](experiments/00_mosaic_integration/comparison/PBMC_imbalance/README.md): a separate, self-contained control.

Install the model in an existing compatible environment with:

~~~bash
python -m pip install -e ./CHASM
~~~

Prepare the data and existing method-specific environments before running experiments.
Data, checkpoints and generated results are not included in this source repository.
