#!/usr/bin/env python3
"""Summarize donor-macro GSE314416 evaluation results by timepoint."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROC = HERE / "processed"
METHODS = ("CHASM", "scVAEIT", "reference_mean")
METRICS = ("mean_cell_pearson", "mean_feature_pearson", "relative_rmse", "relative_mae")


def main():
    frames = []
    for method in METHODS:
        path = PROC / f"{method}_metrics.csv"
        if not path.exists():
            raise FileNotFoundError(f"Evaluation is incomplete; missing {path.name}")
        frame = pd.read_csv(path)
        if set(frame["method"]) != {method}:
            raise ValueError(f"Unexpected methods in {path.name}")
        frames.append(frame)
    per_sample = pd.concat(frames, ignore_index=True)
    expected_samples = set(pd.read_csv(PROC / "reference_mean_metrics.csv")["sample"])
    for method, frame in per_sample.groupby("method"):
        if set(frame["sample"]) != expected_samples:
            raise ValueError(f"{method} sample set differs from reference_mean cohort")
    per_sample.to_csv(PROC / "comparison_per_sample.csv", index=False)
    summary = per_sample.groupby(["timepoint", "method"], sort=False)[list(METRICS)].mean().reset_index()
    summary.to_csv(PROC / "summary.csv", index=False)

    prep = json.loads((PROC / "preparation.json").read_text())
    exclusions_path = PROC / "evaluation_exclusions.json"
    exclusions = json.loads(exclusions_path.read_text()) if exclusions_path.exists() else []
    valid_counts = per_sample[per_sample["method"] == "reference_mean"].groupby("timepoint")["n_cells"].agg(["count", "sum"])
    lines = [
        "# PBMC → GSE314416 external imputation evaluation", "",
        f"Evaluated the conservative {prep['protein_target_count']}-channel one-to-one PBMC panel with frozen reference models.",
        "The baseline and follow-up observations are reported separately. The cohort contains paired baseline/follow-up observations for 17 participants; other baseline donor libraries have no ADT counts in the GEO H5 files and were excluded.",
        "Predictions use five stochastic samples. ADT truth and each prediction are normalized within the 97-channel panel before scoring; cells with zero observed panel total are excluded.",
        "The `reference_mean` baseline broadcasts each channel's mean relative abundance in the PBMC training reference. Protein Pearson is undefined for this constant baseline.", "",
        "## Cohort coverage", "",
        "| Timepoint | Donor samples | Scored cells |", "|---|---:|---:|",
    ]
    for timepoint, row in valid_counts.iterrows():
        lines.append(f"| {timepoint} | {int(row['count'])} | {int(row['sum']):,} |")
    lines.extend(["", "## Donor-macro metrics", "",
                  "Each donor contributes equally within its timepoint.", "",
                  "| Timepoint | Method | Cell Pearson ↑ | Protein Pearson ↑ | Relative RMSE ↓ | Relative MAE ↓ |",
                  "|---|---|---:|---:|---:|---:|"])
    for _, row in summary.iterrows():
        vals = ["—" if pd.isna(row[m]) else f"{row[m]:.6f}" for m in METRICS]
        lines.append(f"| {row['timepoint']} | {row['method']} | " + " | ".join(vals) + " |")
    lines.extend(["", "## Availability and exclusions", "",
                  f"GEO lists 54 GEX/ADT pairs, but only 26 ADT matrices contain nonzero counts. {len(exclusions)} donor/timepoint query objects with zero truth in the reliable panel were excluded from scoring.",
                  "Ambiguous protein mappings were not scored. The exact accepted mapping is in `validation.json`; donor-level predictions and metrics are stored below `processed/donors/`.", "",
                  "## Metric definitions", "",
                  "- Cell Pearson: Pearson correlation across the 97 measured protein channels within each cell, averaged over cells per donor.",
                  "- Protein Pearson: Pearson correlation across cells per channel, averaged over variable channels per donor.",
                  "- Relative RMSE/MAE: error between within-cell relative abundance vectors.",
                  "- This is a frozen-model external transfer evaluation, not donor-held-out retraining.", ""])
    (PROC / "report.md").write_text("\n".join(lines))
    print(summary.to_string(index=False))
    print(f"\nSamples: {len(expected_samples)} paired observations; exclusions: {len(exclusions)}")


if __name__ == "__main__":
    main()
