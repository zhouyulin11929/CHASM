#!/usr/bin/env bash
# Fetch only the files consumed by comparison/PBMC/prepare_external.py.
set -euo pipefail
root="$(cd -- "$(dirname -- "$0")/../.." && pwd -P)"
mkdir -p "$root/data/raw/CBMC" "$root/data/raw/REAPseq"
geo=https://ftp.ncbi.nlm.nih.gov/geo/series/GSE100nnn
(
    cd "$root/data/raw/CBMC"
    for modality in RNA ADT; do
        wget -c "$geo/GSE100866/suppl/GSE100866_CBMC_8K_13AB_10X-${modality}_umi.csv.gz"
    done
)
(
    cd "$root/data/raw/REAPseq"
    wget -c "$geo/GSE100501/suppl/GSE100501_RAW.tar"
)
