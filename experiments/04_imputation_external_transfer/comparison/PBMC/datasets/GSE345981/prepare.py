#!/usr/bin/env python3
"""Prepare healthy-donor RNA inputs and a common 34-protein truth panel."""
import json
import re
from pathlib import Path

import anndata as ad
import h5py
import mudata as md
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[6]
HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
OUT = HERE / "processed"
VALIDATION = OUT / "validation.json"


def norm(value):
    value = re.sub(r"^(protein:|rna:|adt:)", "", str(value), flags=re.I)
    return re.sub(r"[^A-Za-z0-9]", "", value).upper()


def read_matrix(path):
    with h5py.File(path, "r") as handle:
        matrix = handle["matrix"]
        shape = tuple(int(x) for x in matrix["shape"][:])
        features = [x.decode() if isinstance(x, bytes) else str(x)
                    for x in matrix["features"]["name"][:]]
        feature_types = [x.decode() if isinstance(x, bytes) else str(x)
                         for x in matrix["features"]["feature_type"][:]]
        barcodes = [x.decode() if isinstance(x, bytes) else str(x)
                    for x in matrix["barcodes"][:]]
        counts = sparse.csc_matrix(
            (matrix["data"][:], matrix["indices"][:], matrix["indptr"][:]), shape=shape
        ).T.tocsr()
    if counts.shape != (len(barcodes), len(features)):
        raise ValueError(f"Matrix dimensions do not match features/barcodes: {path.name}")
    if len(set(barcodes)) != len(barcodes):
        raise ValueError(f"Duplicate cell barcodes: {path.name}")
    return counts, pd.Index(barcodes), pd.Index(features), np.asarray(feature_types)


def main():
    import muon as mu

    reference = mu.read_h5mu(ROOT / "data" / "PBMC" / "data_hvg.h5mu")
    ref_rna = list(reference.mod["rna"].var_names.astype(str))
    rna_lookup = {}
    for index, feature in enumerate(ref_rna):
        rna_lookup.setdefault(norm(feature), []).append((index, feature))

    validation = json.loads(VALIDATION.read_text())
    healthy_files = sorted(RAW.glob("GSE345981_Healthy_*_filtered_feature_bc_matrix.h5"))
    if len(healthy_files) != 4:
        raise ValueError(f"Expected four healthy donor matrices; found {len(healthy_files)}")
    validation_by_file = {row["file"]: row for row in validation["donors"]}
    first_record = validation_by_file[healthy_files[0].name]
    target_labels = list(first_record["protein_matches_to_reference"])
    if len(target_labels) != 34:
        raise ValueError(f"Expected the fixed 34-target panel, found {len(target_labels)}")

    feature_map = {}
    for label in target_labels:
        candidates = first_record["protein_matches_to_reference"][label]
        exact = [name for name in candidates if norm(name) == norm(label)]
        # Prefer an exact reference feature name. If an antigen has duplicate
        # reference channels (CD44, CD275), average those channels at prediction.
        chosen = exact if len(exact) == 1 else candidates
        feature_map[label] = ["protein:" + str(name) for name in chosen]

    reports = []
    for path in healthy_files:
        counts, barcodes, features, kinds = read_matrix(path)
        record = validation_by_file[path.name]
        if list(record["protein_matches_to_reference"]) != target_labels:
            raise ValueError(f"Healthy donor target panel differs: {path.name}")
        gene_idx = np.flatnonzero(kinds == "Gene Expression")
        adt_idx = np.flatnonzero(kinds == "Antibody Capture")
        external_rna = features[gene_idx]
        external_adt = features[adt_idx]

        external_rna_lookup = {}
        for i, name in enumerate(external_rna):
            external_rna_lookup.setdefault(norm(name), []).append(i)
        rna_pairs = []
        for ref_index, ref_feature in enumerate(ref_rna):
            matches = external_rna_lookup.get(norm(ref_feature), [])
            if len(matches) == 1 and len(rna_lookup[norm(ref_feature)]) == 1:
                rna_pairs.append((ref_index, matches[0]))
        if len(rna_pairs) != 4697:
            raise ValueError(f"Expected 4,697 unambiguous shared RNA features, found {len(rna_pairs)} in {path.name}")
        ref_positions, ext_positions = zip(*rna_pairs)
        rna_counts = counts[:, gene_idx[np.asarray(ext_positions)]].tocsr()
        rna_features = [ref_rna[i] for i in ref_positions]

        adt_lookup = {}
        for i, name in enumerate(external_adt):
            adt_lookup.setdefault(norm(name), []).append(i)
        truth_positions = []
        for label in target_labels:
            matches = adt_lookup.get(norm(label), [])
            if len(matches) != 1:
                raise ValueError(f"Expected one measured ADT named {label}, got {len(matches)} in {path.name}")
            truth_positions.append(matches[0])
        adt_counts = counts[:, adt_idx[np.asarray(truth_positions)]].tocsr()

        sample = path.stem.replace("GSE345981_", "").replace("_filtered_feature_bc_matrix", "")
        cells = pd.Index([f"{sample}:{barcode}" for barcode in barcodes])
        obs = pd.DataFrame({"sample": sample, "original_barcode": barcodes}, index=cells)
        rna = ad.AnnData(rna_counts, obs=obs.copy(), var=pd.DataFrame(index=pd.Index(rna_features)))
        protein = ad.AnnData(adt_counts, obs=obs.copy(), var=pd.DataFrame(index=pd.Index(target_labels)))
        query = md.MuData({"rna": rna, "protein": protein})
        query_path = OUT / sample
        query_path.mkdir(parents=True, exist_ok=True)
        query.write_h5mu(query_path / "query.h5mu", compression="gzip")
        np.savez_compressed(
            query_path / "query_rna.npz", cells=np.asarray(cells, dtype=str),
            reference_features=np.asarray(rna_features, dtype=str),
            counts=rna_counts.toarray().astype(np.float32),
        )
        np.savez_compressed(
            query_path / "query_adt.npz", cells=np.asarray(cells, dtype=str),
            features=np.asarray(target_labels, dtype=str),
            counts=adt_counts.toarray().astype(np.float32),
        )
        reports.append({
            "sample": sample, "cells": len(cells), "rna_features": len(rna_features),
            "protein_targets": len(target_labels), "query": str(query_path / "query.h5mu"),
        })
        print(f"{sample}: {len(cells)} cells, {len(rna_features)} RNA, {len(target_labels)} ADT", flush=True)

    preparation = {
        "dataset": "GSE345981", "reference": "PBMC", "cohort": "healthy donors",
        "sample_count": len(reports), "total_cells": sum(row["cells"] for row in reports),
        "protein_target_count": len(target_labels), "protein_target_labels": target_labels,
        "target_to_reference_features": feature_map,
        "ambiguous_reference_channels_averaged": {
            label: refs for label, refs in feature_map.items() if len(refs) > 1
        },
        "feature_policy": "4,697 unambiguous normalized RNA symbol matches; common 34 ADT targets across all four healthy donors",
        "qc_policy": "retain GEO filtered barcodes; no additional cell filtering",
        "samples": reports,
    }
    (OUT / "preparation.json").write_text(json.dumps(preparation, indent=2, ensure_ascii=False))
    print(json.dumps({"sample_count": len(reports), "total_cells": preparation["total_cells"],
                      "protein_targets": len(target_labels)}, indent=2))


if __name__ == "__main__":
    main()
