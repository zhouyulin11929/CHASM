#!/usr/bin/env python3
"""Summarize E-MTAB-16321 predictions stored in cohort-separated method roots."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[6]
HERE = Path(__file__).resolve().parent
BMMC = ROOT / "experiments/04_imputation_external_transfer/comparison/BMMC"
METHODS = ("CHASM", "scVAEIT", "reference_mean")


def row_pearson(truth, prediction):
    x = truth - truth.mean(axis=1, keepdims=True)
    y = prediction - prediction.mean(axis=1, keepdims=True)
    denom = np.sqrt((x * x).sum(axis=1) * (y * y).sum(axis=1))
    values = np.full(len(truth), np.nan)
    good = denom > 0
    values[good] = (x[good] * y[good]).sum(axis=1) / denom[good]
    return values


def main():
    manifest = json.loads((HERE / "processed/manifest.json").read_text())
    rows, missing = [], []
    for item in manifest:
        cohort, sample = item["cohort"], item["sample"]
        for method in METHODS:
            folder = BMMC / method / cohort / sample
            truth_path, pred_path = folder / "true_relative.csv", folder / "pred_relative.csv"
            if not truth_path.is_file() or not pred_path.is_file():
                missing.append(f"{cohort}/{sample}/{method}")
                continue
            truth = pd.read_csv(truth_path, index_col=0)
            prediction = pd.read_csv(pred_path, index_col=0)
            if not truth.index.equals(prediction.index) or not truth.columns.equals(prediction.columns):
                raise ValueError(f"Cell/feature mismatch: {cohort}/{sample}/{method}")
            values = row_pearson(truth.to_numpy(), prediction.to_numpy())
            valid = values[np.isfinite(values)]
            rows.append({"cohort": cohort, "sample": sample, "method": method,
                         "cells": len(truth), "proteins": truth.shape[1],
                         "valid_cells": len(valid),
                         "cell_pearson_mean": float(valid.mean()) if len(valid) else np.nan,
                         "cell_pearson_median": float(np.median(valid)) if len(valid) else np.nan})
    if missing:
        raise SystemExit("Missing results: " + ", ".join(missing))
    result = pd.DataFrame(rows)
    result.to_csv(HERE / "processed/summary.csv", index=False)
    print(result.to_string(index=False), flush=True)
    print(f"Wrote {len(result)} sample-method rows for {result.cohort.nunique()} cohorts")


if __name__ == "__main__":
    main()
