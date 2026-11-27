#!/usr/bin/env python3
"""Score a PBMC-reference mean baseline on the shared 34-target panel."""
import json
from pathlib import Path

import mudata as md
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[6]
HERE = Path(__file__).resolve().parent
PROC = HERE / "processed"


def correlations(x, y, axis):
    a = x - x.mean(axis=axis, keepdims=True)
    b = y - y.mean(axis=axis, keepdims=True)
    numerator = np.sum(a * b, axis=axis)
    denominator = np.sqrt(np.sum(a * a, axis=axis) * np.sum(b * b, axis=axis))
    valid = (denominator > 1e-12) & (np.ptp(x, axis=axis) > 1e-12) & (np.ptp(y, axis=axis) > 1e-12)
    return numerator[valid] / denominator[valid]


def main():
    prep = json.loads((PROC / "preparation.json").read_text())
    targets = prep["protein_target_labels"]
    mapping = prep["target_to_reference_features"]
    ref = md.read_h5mu(ROOT / "data" / "PBMC" / "data_hvg.h5mu").mod["protein"]
    ref_names = ref.var_names.astype(str).tolist()
    channel_names = [list(mapping[label]) for label in targets]
    needed = list(dict.fromkeys(name for group in channel_names for name in group))
    absent = sorted(set(needed) - set(ref_names))
    if absent:
        raise ValueError(f"Missing reference protein features: {absent}")
    values = ref[:, needed].X
    values = values.toarray() if sparse.issparse(values) else np.asarray(values)
    totals = values.sum(axis=1, keepdims=True)
    observed = totals[:, 0] > 0
    relative = values[observed] / np.maximum(totals[observed], 1.0)
    col = {name: i for i, name in enumerate(needed)}
    # Average duplicated reference channels per target, then renormalize on the
    # exact target panel, matching the model-output postprocessing.
    target_mean = np.array([
        relative[:, [col[name] for name in group]].mean(axis=1).mean()
        for group in channel_names
    ])
    target_mean /= target_mean.sum()

    rows = []
    for sample_dir in sorted(PROC.glob("Healthy_*")):
        target = md.read_h5mu(sample_dir / "query.h5mu").mod["protein"]
        raw = target.X
        truth = raw.toarray() if sparse.issparse(raw) else np.asarray(raw)
        truth = truth.astype(np.float64)
        truth /= np.maximum(truth.sum(axis=1, keepdims=True), 1.0)
        keep = truth.sum(axis=1) > 0
        y = truth[keep]
        pred = np.broadcast_to(target_mean, y.shape)
        cell = correlations(y, pred, 1)
        protein = correlations(y, pred, 0)
        rows.append({
            "sample": sample_dir.name, "method": "reference_mean",
            "n_cells": int(len(y)), "n_proteins": int(y.shape[1]),
            "mean_cell_pearson": float(np.mean(cell)) if len(cell) else float("nan"),
            "median_cell_pearson": float(np.median(cell)) if len(cell) else float("nan"),
            "mean_feature_pearson": float(np.mean(protein)) if len(protein) else float("nan"),
            "relative_rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
            "relative_mae": float(np.mean(np.abs(y - pred))),
        })
        out = sample_dir / "reference_mean"
        out.mkdir(exist_ok=True)
        pd.DataFrame(truth, index=target.obs_names, columns=target.var_names).to_csv(out / "true_relative.csv")
        pd.DataFrame(np.broadcast_to(target_mean, truth.shape), index=target.obs_names,
                     columns=target.var_names).to_csv(out / "pred_relative.csv")
        (out / "metrics.json").write_text(json.dumps(rows[-1], indent=2) + "\n")
    pd.DataFrame(rows).to_csv(PROC / "reference_mean_metrics.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
