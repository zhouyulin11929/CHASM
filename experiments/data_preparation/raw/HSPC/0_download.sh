#!/usr/bin/env bash
# Acquire the subset of GSE305370 used by the day-7 benchmark.
set -euo pipefail
cd -- "$(dirname -- "$0")"
geo=https://ftp.ncbi.nlm.nih.gov/geo/series/GSE305nnn/GSE305370/suppl
mkdir -p GSE305370
(
    cd GSE305370
    wget -c "$geo/GSE305370_RAW.tar"
    for file in GSE305370_citeseq_protein_counts.h5ad GSE305370_citeseq_alldonors_alldays.h5ad; do
        wget -c "$geo/$file"
    done
    for donor in 13176 32606 31800; do
        wget -c "$geo/GSE305370_multiome_donor_${donor}_day_7_processed.h5mu"
    done
)
python3 1_prepare_inputs.py
bash ../download_annotations.sh 29
