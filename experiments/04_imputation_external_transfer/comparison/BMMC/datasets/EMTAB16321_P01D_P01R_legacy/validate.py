#!/usr/bin/env python3
"""Validate selected paired E-MTAB-16321 BMMC query and model outputs."""
import json
from pathlib import Path

import h5py
import mudata as md
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
EXP = ROOT / "experiments/04_imputation_external_transfer"
RAW = HERE / "raw"
PROC = HERE / "processed"
SAMPLES = ("P01D", "P01R")
report = {"accession": "E-MTAB-16321", "selected_samples": []}
for sample in SAMPLES:
    raw = RAW / f"{sample}_filtered_feature_bc_matrix.h5"
    with h5py.File(raw) as handle:
        group = handle["matrix"]
        raw_cells = len(group["barcodes"])
        raw_features = len(group["features/name"])
    query_dir = PROC / sample
    query = md.read_h5mu(query_dir / "query.h5mu")
    item = {
        "sample": sample,
        "raw_cells": raw_cells,
        "raw_features": raw_features,
        "query": {
            modality: {
                "cells": data.n_obs,
                "features": data.n_vars,
                "unique_cells": data.obs_names.is_unique,
                "unique_features": data.var_names.is_unique,
            }
            for modality, data in query.mod.items()
        },
        "paired_cells": query.mod["rna"].obs_names.equals(query.mod["protein"].obs_names),
        "methods": {},
    }
    for method in ("CHASM", "scVAEIT"):
        paths = [EXP / "comparison/BMMC" / method / f"EMTAB16321_{sample}" / name for name in ("true_relative.csv", "pred_relative.csv")]
        result = {"exists": all(path.exists() for path in paths)}
        if result["exists"]:
            truth = pd.read_csv(paths[0], index_col=0)
            prediction = pd.read_csv(paths[1], index_col=0)
            result.update(
                same_shape=truth.shape == prediction.shape
                and truth.index.equals(prediction.index)
                and truth.columns.equals(prediction.columns),
                cells=len(truth),
                proteins=truth.shape[1],
                finite=bool(truth.notna().all().all() and prediction.notna().all().all()),
            )
        item["methods"][method] = result
    report["selected_samples"].append(item)
report["summary"] = {}
for name in ("summary.csv", "summary.png", "summary.txt"):
    path = PROC / name
    report["summary"][name] = {"exists": path.exists(), "bytes": path.stat().st_size if path.exists() else None}
(PROC / "validation.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
