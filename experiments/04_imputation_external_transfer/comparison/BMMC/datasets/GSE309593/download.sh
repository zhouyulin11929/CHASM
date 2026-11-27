#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
mkdir -p raw
cd raw
geo=https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM9269nnn/GSM9269865/suppl
wget -c "$geo/GSM9269865_RNA.h5"
wget -c "$geo/GSM9269865_ADT.csv.gz"
