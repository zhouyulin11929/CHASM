#!/usr/bin/env python
"""Score saved external protein truth/prediction matrices."""
from pathlib import Path

import mudata as md
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import pearsonr

TASK = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[5]
OLD = ROOT / "misc/old/10_rna_panel_zero_shot/PBMC_external_transfer"
OLD_RUN = "full_300epochs_20260921"


def correlations(x, y):
    return np.asarray([
        pearsonr(a, b).statistic if np.ptp(a) > 0 and np.ptp(b) > 0 else np.nan
        for a, b in zip(x, y)
    ])


def score(dataset, method, truth, prediction):
    x = truth.to_numpy(dtype=float)
    y = prediction.to_numpy(dtype=float)
    cell = correlations(x, y)
    feature = correlations(x.T, y.T)
    return {
        "dataset": dataset, "method": method, "n_cells": len(x),
        "n_features": x.shape[1], "mean_cell_pearson": float(np.nanmean(cell)),
        "median_cell_pearson": float(np.nanmedian(cell)),
        "mean_feature_pearson": float(np.nanmean(feature)) if np.isfinite(feature).any() else np.nan,
        "valid_cell_correlations": int(np.isfinite(cell).sum()),
        "valid_feature_correlations": int(np.isfinite(feature).sum()),
        "relative_rmse": float(np.sqrt(np.mean((x - y) ** 2))),
        "relative_mae": float(np.mean(np.abs(x - y))),
    }, cell


def main():
    rows = []
    reference = md.read_h5mu(ROOT / "data/PBMC/data_hvg.h5mu").mod["protein"]
    for name in ("CBMC", "REAPseq"):
        method_dir = TASK / "CHASM" / name
        truth = pd.read_csv(method_dir / "true_relative.csv", index_col=0)
        chasm = pd.read_csv(method_dir / "pred_relative.csv", index_col=0)
        scvaeit_dir = TASK / "scVAEIT" / name
        sc_truth = pd.read_csv(scvaeit_dir / "true_relative.csv", index_col=0)
        sc_pred = pd.read_csv(scvaeit_dir / "pred_relative.csv", index_col=0)
        if not truth.index.equals(chasm.index) or not truth.columns.equals(chasm.columns):
            raise ValueError(f"CHASM matrices are misaligned for {name}")
        if not truth.index.equals(sc_truth.index) or not truth.columns.equals(sc_truth.columns):
            raise ValueError(f"scVAEIT target panel/cells differ from CHASM for {name}")
        np.testing.assert_allclose(truth.to_numpy(), sc_truth.to_numpy(), rtol=1e-6, atol=1e-8)
        if not truth.index.equals(sc_pred.index) or not truth.columns.equals(sc_pred.columns):
            raise ValueError(f"scVAEIT matrices are misaligned for {name}")
        all_truth = truth
        valid = truth.sum(axis=1) > 0
        truth = truth.loc[valid]
        rows.extend([
            score(name, "CHASM", truth, chasm.loc[truth.index, truth.columns])[0],
            score(name, "scVAEIT", truth, sc_pred.loc[truth.index, truth.columns])[0],
        ])

        # Historical RNA→ADT auxiliary results are kept as a contextual baseline.
        old_dir = OLD / "runs/mmvae" / OLD_RUN / name
        if old_dir.is_dir():
            old_truth = pd.read_csv(old_dir / "true_relative.csv", index_col=0)
            if not old_truth.index.equals(all_truth.index):
                raise ValueError(f"Historical baseline query cells differ for {name}")
            if not old_truth.columns.equals(all_truth.columns):
                raise ValueError(f"Historical baseline protein panel differs for {name}")
            np.testing.assert_allclose(all_truth.to_numpy(), old_truth.to_numpy(), rtol=1e-6, atol=1e-8)
            old_metrics = pd.read_csv(old_dir / "evaluation_summary.csv")
            old_row = old_metrics.loc[old_metrics.method == "mmvae_external"]
            if len(old_row) != 1:
                raise ValueError(f"Missing historical auxiliary baseline for {name}")
            record = old_row.iloc[0].to_dict()
            record.update(dataset=name, method="rna_adt_auxiliary")
            rows.append(record)

        # Reference mean is computed on the shared panel, then broadcast per query cell.
        values = reference[:, truth.columns].X
        values = values.toarray() if sparse.issparse(values) else np.asarray(values)
        observed = values.sum(axis=1) > 0
        relative = values[observed] / np.maximum(values[observed].sum(axis=1, keepdims=True), 1.0)
        mean = relative.mean(axis=0)
        baseline = pd.DataFrame(np.broadcast_to(mean, truth.shape), index=truth.index,
                                columns=truth.columns)
        baseline_row, baseline_cell = score(name, "reference_mean", truth, baseline)
        rows.append(baseline_row)
        pd.DataFrame({"cell": truth.index, "pearson": baseline_cell}).to_csv(
            TASK / "summary" / f"{name}_reference_mean_cell_pearson.csv", index=False)

    # Add the relocated, donor-macro GSE evaluations to the shared PBMC report.
    for accession in ("GSE345981", "GSE314416"):
        processed = TASK / "datasets" / accession / "processed"
        if not all((processed / name).is_file() for name in ("summary.csv", "comparison_per_sample.csv")):
            continue
        macro = pd.read_csv(processed / "summary.csv")
        per_sample = pd.read_csv(processed / "comparison_per_sample.csv")
        groups = [(None, macro)] if accession == "GSE345981" else [
            (timepoint, frame) for timepoint, frame in macro.groupby("timepoint", sort=True)
        ]
        for timepoint, frame in groups:
            counts = per_sample if timepoint is None else per_sample[per_sample.timepoint == timepoint]
            for _, item in frame.iterrows():
                matching = counts[counts.method == item.method]
                rows.append({
                    "dataset": accession if timepoint is None else f"{accession} {timepoint}",
                    "method": item.method,
                    "n_cells": int(matching.n_cells.sum()),
                    "n_features": int(item.get("n_proteins", 34 if accession == "GSE345981" else 97)),
                    "mean_cell_pearson": float(item.mean_cell_pearson),
                    "median_cell_pearson": float(item.get("median_cell_pearson", np.nan)),
                    "mean_feature_pearson": float(item.mean_feature_pearson),
                    "relative_rmse": float(item.relative_rmse),
                    "relative_mae": float(item.relative_mae),
                })

    output = TASK / "summary" / "comparison_summary.csv"
    pd.DataFrame(rows).to_csv(output, index=False)
    lines = ['# PBMC external transfer comparison', '',
             'CHASM uses the PBMC reference trained with feature and whole-modality masking for RNA-only prediction.', '',
             '| Dataset | Method | Cells | Proteins | Cell Pearson | Protein Pearson | RMSE | MAE |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        feature_r = chr(8212) if pd.isna(row["mean_feature_pearson"]) else f"{row['mean_feature_pearson']:.4f}"
        lines.append(f"| {row['dataset']} | {row['method']} | {row.get('n_cells', '')} | {row.get('n_features', '')} | {row['mean_cell_pearson']:.4f} | {feature_r} | {row['relative_rmse']:.5f} | {row['relative_mae']:.5f} |")
    (TASK / 'summary/comparison_report.md').write_text('\n'.join(lines)+'\n')
    print(output)


if __name__ == "__main__":
    main()
