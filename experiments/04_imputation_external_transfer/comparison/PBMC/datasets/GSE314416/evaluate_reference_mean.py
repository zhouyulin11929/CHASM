#!/usr/bin/env python3
"""Evaluate the PBMC training-reference abundance baseline on the matched panel."""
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
    if x.shape[0] == 0:
        return np.asarray([], dtype=np.float64)
    a = x - x.mean(axis=axis, keepdims=True)
    b = y - y.mean(axis=axis, keepdims=True)
    numerator = np.sum(a * b, axis=axis)
    denominator = np.sqrt(np.sum(a * a, axis=axis) * np.sum(b * b, axis=axis))
    valid = (denominator > 1e-12) & (np.ptp(x, axis=axis) > 1e-12) & (np.ptp(y, axis=axis) > 1e-12)
    return numerator[valid] / denominator[valid]


def main():
    prep = json.loads((PROC / "preparation.json").read_text())
    channels = prep["protein_channels"]
    feature_names = [f"protein:{name}" for name in channels]
    ref = md.read_h5mu(ROOT / "data" / "PBMC" / "data_hvg.h5mu").mod["protein"]
    positions = ref.var_names.astype(str).get_indexer(feature_names)
    if (positions < 0).any():
        raise ValueError("Some scored channels are absent from the PBMC training reference")
    values = ref[:, positions].X
    values = values.toarray() if sparse.issparse(values) else np.asarray(values)
    full_total = ref.X.sum(axis=1)
    full_total = np.asarray(full_total).reshape(-1)
    observed = full_total > 0
    relative = values[observed] / full_total[observed, None]
    target_mean = relative.mean(axis=0)
    target_mean /= target_mean.sum()

    metrics_path = PROC / "reference_mean_metrics.csv"
    rows = pd.read_csv(metrics_path).to_dict("records") if metrics_path.exists() else []
    rows = [row for row in rows if int(row["n_cells"]) > 0]
    done = {row["sample"] for row in rows}
    excluded = []
    for sample_dir in sorted((PROC / "donors").glob("*/")):
        if sample_dir.name in done:
            continue
        target = md.read_h5mu(sample_dir / "query.h5mu").mod["protein"]
        raw = target.X
        truth = raw.toarray() if sparse.issparse(raw) else np.asarray(raw)
        truth = truth.astype(np.float64)
        truth /= np.maximum(truth.sum(axis=1, keepdims=True), 1.0)
        keep = truth.sum(axis=1) > 0
        if not keep.any():
            excluded.append({"sample": sample_dir.name, "timepoint": str(target.obs["timepoint"].iloc[0]),
                             "n_cells": int(len(truth)), "reason": "all selected reliable ADT truth counts are zero"})
            continue
        y = truth[keep]
        pred = np.broadcast_to(target_mean, y.shape)
        cell = correlations(y, pred, 1)
        protein = correlations(y, pred, 0)
        metrics = {
            "sample": sample_dir.name, "timepoint": str(target.obs["timepoint"].iloc[0]),
            "method": "reference_mean", "n_cells": int(len(y)), "n_proteins": int(y.shape[1]),
            "mean_cell_pearson": float(np.mean(cell)) if len(cell) else float("nan"),
            "median_cell_pearson": float(np.median(cell)) if len(cell) else float("nan"),
            "mean_feature_pearson": float(np.mean(protein)) if len(protein) else float("nan"),
            "relative_rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
            "relative_mae": float(np.mean(np.abs(y - pred))),
        }
        out = sample_dir / "reference_mean"
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / "pred_relative.npz", cells=target.obs_names.astype(str).to_numpy(),
                            channels=np.asarray(channels, dtype=str),
                            prediction=np.broadcast_to(target_mean, (len(truth), len(channels))).astype(np.float32))
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        rows.append(metrics)
        pd.DataFrame(rows).to_csv(metrics_path, index=False)
        if len(rows) % 20 == 0:
            print(f"scored reference_mean {len(rows)}/{len(prep['samples'])} donors; {sample_dir.name} valid_cells={len(y)}", flush=True)
    (PROC / "evaluation_exclusions.json").write_text(json.dumps(excluded, indent=2) + "\n")
    pd.DataFrame(rows).to_csv(metrics_path, index=False)
    print(pd.DataFrame(rows).groupby("timepoint")["n_cells"].sum().to_string())


if __name__ == "__main__":
    main()
