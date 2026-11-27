#!/usr/bin/env python3
"""Plot GSE314416 PBMC protein abundance in the established PBMC summary style."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import mudata as md
import numpy as np
import pandas as pd
from scipy import sparse

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[6]
PROC = HERE / "processed"
OUT_ROOT = ROOT / "experiments/04_imputation_external_transfer/comparison/PBMC/summary/GSE314416"
METHODS = ["CHASM", "scVAEIT", "reference_mean"]
COLORS = {"Reference": "#58A65C", "External truth": "#777777", "CHASM": "#2878B5",
          "scVAEIT": "#E07A2D", "reference_mean": "#A64D79"}
THRESHOLD = 0.001


def savefig(fig, path):
    fig.savefig(f"{path}.png", dpi=200, bbox_inches="tight")
    fig.savefig(f"{path}.svg", bbox_inches="tight")
    plt.close(fig)


def load_timepoint(timepoint, channels):
    truth_parts = []
    prediction_parts = {method: [] for method in METHODS}
    n_cells = 0
    for sample_dir in sorted((PROC / "donors").glob(f"{timepoint}_*/")):
        with np.load(sample_dir / "query_adt.npz", allow_pickle=True) as f:
            raw = f["counts"].astype(np.float64)
            cells = f["cells"].astype(str)
        totals = raw.sum(axis=1)
        keep = totals > 0
        if not keep.any():
            continue
        truth_parts.append(raw[keep] / totals[keep, None])
        n_cells += int(keep.sum())
        for method in METHODS:
            with np.load(sample_dir / method / "pred_relative.npz", allow_pickle=True) as f:
                p_cells = f["cells"].astype(str)
                p_channels = f["channels"].astype(str).tolist()
                values = f["prediction"].astype(np.float64)
            if p_channels != channels or not np.array_equal(p_cells, cells):
                raise ValueError(f"Prediction/truth order mismatch in {sample_dir.name}: {method}")
            prediction_parts[method].append(values[keep])
    if not truth_parts:
        raise ValueError(f"No prepared samples for timepoint {timepoint}")
    arrays = {"External truth": np.vstack(truth_parts)}
    arrays.update({method: np.vstack(parts) for method, parts in prediction_parts.items()})
    return arrays, n_cells


def main():
    prep = json.loads((PROC / "preparation.json").read_text())
    channels = prep["protein_channels"]
    reference = md.read_h5mu(ROOT / "data/PBMC/data_hvg.h5mu").mod["protein"]
    ref_names = reference.var_names.astype(str)
    indices = ref_names.get_indexer([f"protein:{channel}" for channel in channels])
    if (indices < 0).any():
        raise ValueError("Scored PBMC protein channels are missing from the reference")
    ref_x = reference[:, indices].X
    ref_x = ref_x.toarray() if sparse.issparse(ref_x) else np.asarray(ref_x)
    totals = np.asarray(ref_x.sum(axis=1)).reshape(-1)
    valid = totals > 0
    ref_relative = ref_x[valid] / totals[valid, None]
    arrays_ref = ref_relative / np.maximum(ref_relative.sum(axis=1, keepdims=True), 1e-12)

    for timepoint in ("baseline", "followup"):
        arrays, n_cells = load_timepoint(timepoint, channels)
        arrays["Reference"] = arrays_ref
        out = OUT_ROOT / timepoint
        out.mkdir(parents=True, exist_ok=True)
        means = pd.DataFrame({"protein": [f"protein:{c}" for c in channels],
                              **{name: value.mean(axis=0) for name, value in arrays.items()}})
        means["pooled_mean_equal_dataset_weight"] = (means["Reference"] + means["External truth"]) / 2
        means = means.sort_values("pooled_mean_equal_dataset_weight", ascending=False).reset_index(drop=True)
        means.to_csv(out / "mean_relative_abundance_with_predictions.csv", index=False)

        stats = []
        for dataset, value in arrays.items():
            for i, channel in enumerate(channels):
                x = value[:, i]
                q1, med, q3 = np.quantile(x, [0.25, 0.5, 0.75])
                iqr = q3 - q1
                inside = x[(x >= q1 - 1.5 * iqr) & (x <= q3 + 1.5 * iqr)]
                stats.append({"dataset": dataset, "protein": f"protein:{channel}", "n_cells": len(x),
                              "mean": x.mean(), "q25": q1, "median": med, "q75": q3,
                              "whisker_low": inside.min(), "whisker_high": inside.max(),
                              "zero_fraction": np.mean(x == 0)})
        stats = pd.DataFrame(stats)
        stats.to_csv(out / "protein_relative_abundance_boxplot_stats.csv", index=False)

        plot_labels = ["Reference", "External truth", "CHASM", "scVAEIT"]
        display_labels = {"CHASM": "CHASM"}
        fig, axes = plt.subplots(len(plot_labels), 1, figsize=(24, 15), sharex=True, sharey=True)
        for ax, label in zip(axes, plot_labels):
            values = means[label].to_numpy() * 100
            ax.bar(np.arange(len(channels)), values, color=COLORS[label], width=0.8)
            max_i = int(values.argmax())
            ax.annotate(f"{means.protein.iloc[max_i].removeprefix('protein:')}: {values[max_i]:.2f}%",
                        xy=(max_i, values[max_i]), xytext=(6, 8), textcoords="offset points", fontsize=8)
            shown = display_labels.get(label, label)
            ax.set_title(shown if label != "Reference" else f"PBMC reference (n={len(ref_relative):,})", loc="left")
            ax.set_ylabel("Mean relative abundance (%)")
            ax.grid(axis="y", alpha=0.2); ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_yscale("symlog", linthresh=THRESHOLD, linscale=0.6)
            ax.set_ylim(bottom=0)
        axes[-1].set_xticks(np.arange(len(channels)), means.protein.str.replace("protein:", "", regex=False),
                            rotation=75, ha="right", fontsize=7)
        axes[-1].set_xlabel("97 unambiguously matched protein channels")
        fig.suptitle(f"PBMC / GSE314416 {timepoint} | mean relative abundance | n={n_cells:,} cells", fontsize=15)
        fig.tight_layout(rect=(0, 0, 1, 0.98))
        savefig(fig, out / "mean_relative_abundance_with_predictions_log_scale")

        # Add a conventional linear y-axis view alongside the zero-preserving log view.
        fig, axes = plt.subplots(len(plot_labels), 1, figsize=(24, 15), sharex=True, sharey=True)
        for ax, label in zip(axes, plot_labels):
            values = means[label].to_numpy() * 100
            ax.bar(np.arange(len(channels)), values, color=COLORS[label], width=0.8)
            max_i = int(values.argmax())
            ax.annotate(f"{means.protein.iloc[max_i].removeprefix('protein:')}: {values[max_i]:.2f}%",
                        xy=(max_i, values[max_i]), xytext=(6, 8), textcoords="offset points", fontsize=8)
            shown = display_labels.get(label, label)
            ax.set_title(shown if label != "Reference" else f"PBMC reference (n={len(ref_relative):,})", loc="left")
            ax.set_ylabel("Mean relative abundance (%)")
            ax.grid(axis="y", alpha=0.2); ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
        ymax = means[plot_labels].to_numpy().max() * 100 * 1.12
        for ax in axes:
            ax.set_ylim(0, ymax)
        axes[-1].set_xticks(np.arange(len(channels)), means.protein.str.replace("protein:", "", regex=False),
                            rotation=75, ha="right", fontsize=7)
        axes[-1].set_xlabel("97 unambiguously matched protein channels")
        fig.suptitle(f"PBMC / GSE314416 {timepoint} | mean relative abundance (linear scale) | n={n_cells:,} cells", fontsize=15)
        fig.tight_layout(rect=(0, 0, 1, 0.98))
        savefig(fig, out / "mean_relative_abundance_with_predictions_linear_scale")

        features = means.protein.tolist()
        chunks = np.array_split(np.arange(len(features)), int(np.ceil(len(features) / 20)))
        fig, axes = plt.subplots(len(chunks), 1, figsize=(23, 4.8 * len(chunks) + 1), squeeze=False)
        labels = ["Reference", "External truth", "CHASM", "scVAEIT"]
        for ax, indices_chunk in zip(axes.ravel(), chunks):
            x = np.arange(len(indices_chunk))
            offsets = np.linspace(-0.38, 0.38, len(labels))
            for offset, label in zip(offsets, labels):
                selected = []
                for i in indices_chunk:
                    row = stats[(stats.dataset == label) & (stats.protein == features[i])].iloc[0]
                    selected.append(dict(q1=row.q25 * 100, med=row["median"] * 100, q3=row.q75 * 100,
                                         whislo=row.whisker_low * 100, whishi=row.whisker_high * 100, fliers=[]))
                ax.bxp(selected, positions=x + offset, widths=0.62 / len(labels), showfliers=False,
                       manage_ticks=False, patch_artist=True,
                       boxprops=dict(facecolor=COLORS[label], edgecolor=COLORS[label], alpha=0.75, linewidth=0.7),
                       medianprops=dict(color="#222222", linewidth=0.9),
                       whiskerprops=dict(color=COLORS[label], linewidth=0.7),
                       capprops=dict(color=COLORS[label], linewidth=0.7))
            ax.set_xticks(x, [features[i].removeprefix("protein:") for i in indices_chunk], rotation=65, ha="right", fontsize=8)
            ax.set_ylabel("Relative abundance (%)"); ax.set_ylim(bottom=0)
            ax.grid(axis="y", alpha=0.2); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)
        fig.suptitle(f"PBMC / GSE314416 {timepoint} | per-channel relative abundance", fontsize=15, y=0.995)
        fig.legend(handles=[Patch(facecolor=COLORS[label], alpha=0.75, label=display_labels.get(label, label)) for label in labels],
                   loc="upper center", bbox_to_anchor=(0.5, 0.972), ncol=4, frameon=False, fontsize=9)
        fig.text(0.5, 0.948, "Boxes: 25–75%; median; 1.5 IQR whiskers. Outlier points hidden; zero-truth cells excluded.",
                 ha="center", fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=1.8)
        savefig(fig, out / "protein_relative_abundance_boxplots_with_predictions")
        (out / "abundance_metadata.json").write_text(json.dumps({
            "external_dataset": "GSE314416", "timepoint": timepoint,
            "n_external_cells": n_cells, "n_proteins": len(channels),
            "methods": METHODS, "feature_order": "descending equal-weight average of PBMC reference and external truth means",
            "statistics_units": "fractions in CSV; percent in plots",
        }, indent=2) + "\n")
        print(f"{timepoint}: plotted {len(channels)} proteins over {n_cells:,} cells")


if __name__ == "__main__":
    main()
