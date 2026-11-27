#!/usr/bin/env python3
"""Combine retained integration metrics across datasets and methods."""
from pathlib import Path

import pandas as pd

TASK = Path(__file__).resolve().parent
DATASETS = ("BMMC", "HSPC", "PBMC", "PBMC2")
METHODS = ("no_masking", "masking")

rows = []
for dataset in DATASETS:
    for method in METHODS:
        path = TASK / dataset / method / "integration_scores.csv"
        scores = pd.read_csv(path).iloc[0].to_dict()
        rows.append({"dataset": dataset, "method": method, **scores})

summary = pd.DataFrame(rows)
summary_dir = TASK / "summary"
summary_dir.mkdir(exist_ok=True)
summary.to_csv(summary_dir / "integration_scores.csv", index=False)
headers = list(summary.columns)
lines = ["# Mosaic integration masking metrics", "",
         "| " + " | ".join(headers) + " |",
         "|" + "|".join("---" for _ in headers) + "|"]
for row in summary.itertuples(index=False, name=None):
    values = [f"{value:.4f}" if isinstance(value, float) else str(value) for value in row]
    lines.append("| " + " | ".join(values) + " |")
(summary_dir / "report.md").write_text("\n".join(lines) + "\n")
print(summary_dir / "report.md")
