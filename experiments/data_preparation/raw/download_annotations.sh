#!/usr/bin/env bash
set -euo pipefail
release="$1"
gtf="gencode.v$release.chr_patch_hapl_scaff.annotation.gtf.gz"
wget -c "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_$release/$gtf"
wget -c https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/Mammalia/Homo_sapiens.gene_info.gz
gzip -dc Homo_sapiens.gene_info.gz > Homo_sapiens.gene_info.tmp
mv Homo_sapiens.gene_info.tmp Homo_sapiens.gene_info
wget -c https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt
