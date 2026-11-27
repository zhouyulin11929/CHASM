#!/usr/bin/env bash
# Processed GEO inputs listed in the original data/raw/BMMC/dl.
set -euo pipefail
cd -- "$(dirname -- "$0")"
geo=https://ftp.ncbi.nlm.nih.gov/geo/series/GSE194nnn/GSE194122/suppl
for modality in cite multiome; do
    stem="GSE194122_openproblems_neurips2021_${modality}_BMMC_processed.h5ad"
    if [[ ! -s "$stem" ]]; then
        wget -c "$geo/$stem.gz"
        gzip -dc "$stem.gz" > "$stem.tmp"
        mv "$stem.tmp" "$stem"
    fi
done
bash ../download_annotations.sh 32
