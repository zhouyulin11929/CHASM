#!/usr/bin/env python3
"""Align paired AML CITE-seq MEX matrices to the trained BMMC model panel."""
import gzip
import json
import re
from pathlib import Path

import anndata as ad
import mudata as md
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread


HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "experiments").is_dir() and (p / "data").is_dir())
RAW = HERE / "raw"
OUT = HERE / "processed" / "all"
SAMPLES = ("PDAML1_EOC2", "PDAML2", "PDAML3", "PDAML4", "PDAML5_EOC2",
           "PDAML6", "PDAML7", "PDAML8", "PDAML9", "PDAML10")


def norm(value):
    value = re.sub(r"^(protein:|rna:|HU[._]|HUMAN[._]|ADT[._])", "", str(value), flags=re.I)
    value = re.sub(r"_TotalSeq$", "", value, flags=re.I)
    return re.sub(r"[^A-Za-z0-9]", "", value).upper()


def load_features(reference):
    genes = list(reference.mod["rna"].var_names.astype(str))
    proteins = list(reference.mod["protein"].var_names.astype(str))
    aliases = {}
    for name, values in zip(proteins, reference.mod["protein"].var["alias"].astype(str)):
        for alias in [name.removeprefix("protein:"), *values.split(",")]:
            aliases.setdefault(norm(alias), []).append(name)
    return genes, proteins, aliases


def read_sample(sample):
    prefix = RAW / f"GSE271406_{sample}"
    with gzip.open(prefix.with_name(prefix.name + "_features.tsv.gz"), "rt", encoding="utf-8") as stream:
        features = [line.rstrip("\r\n").split("\t") for line in stream]
    with gzip.open(prefix.with_name(prefix.name + "_barcodes.tsv.gz"), "rt", encoding="utf-8") as stream:
        barcodes = [line.rstrip("\r\n") for line in stream]
    with gzip.open(prefix.with_name(prefix.name + "_matrix.mtx.gz"), "rb") as stream:
        matrix = mmread(stream).tocsr()
    if matrix.shape != (len(features), len(barcodes)):
        raise ValueError(f"{sample}: matrix dimensions do not match feature/barcode files")
    rna_idx, rna_names, protein_idx, protein_names = [], [], [], []
    for i, feature in enumerate(features):
        name = feature[1]
        feature_type = feature[2] if len(feature) > 2 else "Gene Expression"
        if feature_type == "Gene Expression":
            rna_idx.append(i)
            rna_names.append(name)
        elif feature_type == "Antibody Capture":
            protein_idx.append(i)
            protein_names.append(name)
    return (sample, pd.Index(barcodes), matrix[rna_idx], rna_names,
            matrix[protein_idx], protein_names)


def main():
    reference = md.read_h5mu(ROOT / "data" / "BMMC" / "data_hvg.h5mu")
    genes, proteins, aliases = load_features(reference)
    gene_index = {}
    for i, name in enumerate(genes):
        gene_index.setdefault(norm(name), []).append(i)
    sample_data = [read_sample(sample) for sample in SAMPLES]
    shared_rna = [(gene_index[norm(ref)], j) for j, ref in enumerate(genes)
                  if len(gene_index.get(norm(ref), [])) == 1]
    # The external MEX has the same gene panel and ordering across all samples.
    external_genes = sample_data[0][3]
    lookup = {}
    for i, name in enumerate(external_genes):
        lookup.setdefault(norm(name), []).append(i)
    rna_pairs = [(i, lookup[norm(ref)][0]) for i, ref in enumerate(genes)
                 if len(lookup.get(norm(ref), [])) == 1 and len(gene_index.get(norm(ref), [])) == 1]
    if not rna_pairs:
        raise ValueError("No unambiguous RNA features mapped to the BMMC model")
    ref_rna_idx, ext_rna_idx = zip(*rna_pairs)
    rna_features = [genes[i] for i in ref_rna_idx]

    external_proteins = sample_data[0][5]
    protein_matches = []
    for i, name in enumerate(external_proteins):
        targets = aliases.get(norm(name), [])
        if len(set(targets)) == 1:
            protein_matches.append((i, targets[0], name))
    target_counts = {}
    for _, target, _ in protein_matches:
        target_counts[target] = target_counts.get(target, 0) + 1
    protein_matches = [(i, target, name) for i, target, name in protein_matches if target_counts[target] == 1]
    if not protein_matches:
        raise ValueError("No unambiguous ADT features mapped to the BMMC model")

    all_rna, all_protein, obs_rows, all_cells = [], [], [], []
    for sample, barcodes, rna_matrix, sample_rna_names, protein_matrix, sample_protein_names in sample_data:
        if sample_rna_names != external_genes or sample_protein_names != external_proteins:
            raise ValueError(f"{sample}: feature order differs from other samples")
        cells = [f"{sample}:{barcode}" for barcode in barcodes]
        rna_x = rna_matrix[list(ext_rna_idx), :].T.tocsr().astype(np.float32)
        protein_x = protein_matrix[[i for i, _, _ in protein_matches], :].T.tocsr().astype(np.float32)
        all_rna.append(rna_x)
        all_protein.append(protein_x)
        all_cells.extend(cells)
        obs_rows.extend([{"sample": sample, "cell_id": cell} for cell in cells])
        print(f"{sample}: {len(cells):,} cells", flush=True)

    rna_counts = sparse.vstack(all_rna, format="csr")
    protein_counts = sparse.vstack(all_protein, format="csr")
    obs = pd.DataFrame(obs_rows, index=pd.Index(all_cells, name="cell_id"))
    protein_features = [target for _, target, _ in protein_matches]
    query = md.MuData({
        "rna": ad.AnnData(rna_counts, obs=obs, var=pd.DataFrame(index=pd.Index(rna_features))),
        "protein": ad.AnnData(protein_counts, obs=obs, var=pd.DataFrame(index=pd.Index(protein_features))),
    })
    query.update()
    OUT.mkdir(parents=True, exist_ok=True)
    query.write_h5mu(OUT / "query.h5mu", compression="gzip")
    np.savez_compressed(OUT / "query_rna.npz", cells=np.asarray(all_cells, dtype=str),
                        reference_features=np.asarray(rna_features, dtype=str),
                        counts=rna_counts.toarray().astype(np.float32))
    np.savez_compressed(OUT / "query_protein.npz", cells=np.asarray(all_cells, dtype=str),
                        reference_features=np.asarray(protein_features, dtype=str),
                        counts=protein_counts.toarray().astype(np.float32))
    info = {
        "samples": {sample: int((obs["sample"] == sample).sum()) for sample in SAMPLES},
        "cells": len(all_cells), "rna_features": len(rna_features),
        "external_adt_features": len(external_proteins),
        "mapped_adt_features": len(protein_features),
        "mapped_adt_names": protein_features,
        "unmapped_adt_names": [name for name in external_proteins
                               if name not in {external for _, _, external in protein_matches}],
    }
    (OUT / "query_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2), flush=True)


if __name__ == "__main__":
    main()
