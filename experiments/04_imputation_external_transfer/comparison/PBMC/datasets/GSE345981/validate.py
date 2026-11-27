"""Validate GSE345981 10x matrices and compare features with PBMC reference."""
import hashlib
import json
import re
from pathlib import Path

import h5py
import numpy as np
import muon as mu

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
OUT = HERE / "processed" / "validation.json"
REFERENCE = HERE.parents[5] / "data" / "PBMC" / "data_hvg.h5mu"


def decode(values):
    return [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in values]


def norm(value):
    value = str(value).strip().lower()
    value = re.sub(r"^(protein:|rna:|adt:)", "", value)
    return re.sub(r"[^a-z0-9]+", "", value)


def inspect(path, rna_names, protein_name_to_models):
    with h5py.File(path, "r") as f:
        matrix = f["matrix"]
        barcodes = decode(matrix["barcodes"][:])
        feature_names = decode(matrix["features"]["name"][:])
        feature_types = decode(matrix["features"]["feature_type"][:])
        shape = [int(x) for x in matrix["shape"][:]]
        data = matrix["data"]
        sample = data[:min(len(data), 1_000_000)]
    type_counts = {}
    for kind in feature_types:
        type_counts[kind] = type_counts.get(kind, 0) + 1
    adt = [name for name, kind in zip(feature_names, feature_types) if "Antibody Capture" in kind]
    rna = [name for name, kind in zip(feature_names, feature_types) if "Gene Expression" in kind]
    matched = {name: sorted(protein_name_to_models[norm(name)]) for name in adt if norm(name) in protein_name_to_models}
    barcode_hash = hashlib.sha256("\n".join(barcodes).encode()).hexdigest()
    return {
        "file": path.name,
        "bytes": path.stat().st_size,
        "cells": len(barcodes),
        "features": len(feature_names),
        "matrix_shape_features_cells": shape,
        "nnz": int(len(data)),
        "feature_types": type_counts,
        "unique_barcodes": len(set(barcodes)) == len(barcodes),
        "barcode_sha256": barcode_hash,
        "sample_values_integer_like": bool(np.equal(sample, np.floor(sample)).all()),
        "sample_value_min": float(sample.min()) if len(sample) else None,
        "sample_value_max": float(sample.max()) if len(sample) else None,
        "dimension_matches": shape == [len(feature_names), len(barcodes)],
        "paired_gex_adt_in_same_matrix": "Gene Expression" in type_counts and "Antibody Capture" in type_counts,
        "antibody_features": len(adt),
        "rna_features": len(rna),
        "rna_shared_with_reference_count": len({norm(x) for x in rna} & rna_names),
        "protein_shared_with_reference_feature_count": len({m for models in matched.values() for m in models}),
        "protein_matches_to_reference": matched,
        "unmatched_antibody_features": sorted(name for name in adt if norm(name) not in protein_name_to_models),
    }


files = sorted(RAW.glob("*_filtered_feature_bc_matrix.h5"), key=lambda p: p.name)
if not files:
    raise SystemExit(f"No 10x H5 matrices found under {RAW}")
reference = mu.read_h5mu(str(REFERENCE))
ref_rna = {norm(x) for x in reference.mod["rna"].var_names}
ref_protein = reference.mod["protein"].var
protein_name_to_models = {}
for feature_name, row in ref_protein.iterrows():
    aliases = [feature_name]
    if "alias" in row and row["alias"] is not None:
        aliases.extend(re.split(r"[,;|/]", str(row["alias"])))
    model_name = re.sub(r"^protein:", "", str(feature_name), flags=re.I)
    for alias in aliases:
        key = norm(alias)
        if key and key != "*":
            protein_name_to_models.setdefault(key, set()).add(model_name)
records = [inspect(path, ref_rna, protein_name_to_models) for path in files]
healthy = [r for r in records if "Healthy_" in r["file"]]
ms = [r for r in records if "_MS_" in r["file"]]
report = {
    "accession": "GSE345981",
    "source": "NCBI GEO GSE345981 per-donor 10x filtered_feature_bc_matrix.h5 supplementary files",
    "matrix_count": len(records),
    "healthy_donor_matrix_count": len(healthy),
    "ms_donor_matrix_count": len(ms),
    "total_cells": sum(r["cells"] for r in records),
    "total_bytes": sum(r["bytes"] for r in records),
    "all_matrices_have_paired_gex_adt": all(r["paired_gex_adt_in_same_matrix"] for r in records),
    "all_dimensions_match": all(r["dimension_matches"] for r in records),
    "all_barcodes_unique_within_donor": all(r["unique_barcodes"] for r in records),
    "all_sampled_values_integer_like": all(r["sample_values_integer_like"] for r in records),
    "reference_panel": "data/PBMC/data_hvg.h5mu (RNA and protein modalities)",
    "donors": records,
}
OUT.parent.mkdir(exist_ok=True)
OUT.write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
