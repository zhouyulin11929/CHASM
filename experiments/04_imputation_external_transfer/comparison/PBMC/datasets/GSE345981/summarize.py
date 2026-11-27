#!/usr/bin/env python3
"""Combine per-donor metrics from the three frozen PBMC reference models."""
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PROC = HERE / "processed"
METHODS = ("CHASM", "scVAEIT", "reference_mean")
METRICS = ("mean_cell_pearson", "mean_feature_pearson", "relative_rmse", "relative_mae")

frames = [pd.read_csv(PROC / f"{method}_metrics.csv") for method in METHODS]
per_sample = pd.concat(frames, ignore_index=True)
per_sample.to_csv(PROC / "comparison_per_sample.csv", index=False)
macro = per_sample.groupby("method", sort=False)[list(METRICS)].mean()
macro.to_csv(PROC / "summary.csv")
prep = json.loads((PROC / "preparation.json").read_text())

lines = [
    "# PBMC → GSE345981 external prediction evaluation", "",
    f"Evaluated {prep['sample_count']} healthy donors ({prep['total_cells']:,} cells) using the same measured 34-protein panel.",
    "The 12 MS donors are reserved for a separate disease-domain evaluation because their per-sample protein overlap is not uniformly 34.", "",
    "Model predictions come from frozen PBMC reference checkpoints; no external labels were used for training or tuning. Model methods use five prediction samples. The reference_mean baseline broadcasts each target's mean relative abundance in the PBMC training reference to every query cell. For target markers mapping to duplicate PBMC model channels (CD44 and CD275), the channels are averaged; CD8 uses the exact CD8 feature.", "",
    "| Method | Cell Pearson ↑ | Protein Pearson ↑ | Relative RMSE ↓ | Relative MAE ↓ |",
    "|---|---:|---:|---:|---:|",
]
for method, row in macro.iterrows():
    lines.append("| " + method + " | " + " | ".join(
        "—" if pd.isna(row[m]) else f"{row[m]:.6f}" for m in METRICS
    ) + " |")
lines.extend([
    "", "## Per-donor results", "",
    "| Donor | Method | Cells | Proteins | Cell Pearson | Protein Pearson | Relative RMSE | Relative MAE |",
    "|---|---|---:|---:|---:|---:|---:|---:|",
])
for _, row in per_sample.iterrows():
    feature_r = "—" if pd.isna(row["mean_feature_pearson"]) else f"{row['mean_feature_pearson']:.6f}"
    lines.append(
        f"| {row['sample']} | {row['method']} | {int(row['n_cells'])} | {int(row['n_proteins'])} | "
        f"{row['mean_cell_pearson']:.6f} | {feature_r} | "
        f"{row['relative_rmse']:.6f} | {row['relative_mae']:.6f} |"
    )
lines.extend([
    "", "## Evaluation details", "",
    "- RNA query features: 4,697 unique, unambiguous matches to the PBMC reference RNA panel (the structural audit found 4,699 normalized overlaps, including two ambiguous symbols omitted here).",
    "- Target truth: raw ADT counts for the common 34 external protein labels, normalized to relative abundance within each cell.",
    "- Predictions: model output channels for the 34 target labels, normalized to relative abundance across the target panel.",
    "- Cells with zero total truth across the 34 targets are excluded from metrics. Donor macro means weight each donor equally.",
    "- The 34 labels map to 37 reference protein channels because CD44 and CD275 each map to duplicated reference channels; those predictions are averaged before scoring.",
    "- This is a four-donor healthy cohort evaluation, not a donor-held-out retraining experiment. The reference_mean baseline is computed from the PBMC training reference on the same 34-target panel, then broadcast to every query cell. Because it is constant across cells, protein Pearson is undefined for this baseline.",
    "",
])
(PROC / "report.md").write_text("\n".join(lines))
print(macro.to_string())
