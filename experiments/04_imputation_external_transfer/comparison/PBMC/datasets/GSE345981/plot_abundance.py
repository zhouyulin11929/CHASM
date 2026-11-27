#!/usr/bin/env python3
"""Plot GSE345981 PBMC protein abundance using the PBMC summary figure style."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import mudata as md
import numpy as np
import pandas as pd
from scipy import sparse

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "data").is_dir() and (p / "experiments").is_dir())
TASK = HERE
PROC = TASK / "processed"
OUT = ROOT / "experiments/04_imputation_external_transfer/comparison/PBMC/summary/GSE345981"
OUT.mkdir(parents=True, exist_ok=True)
METHODS = ["CHASM", "scVAEIT", "reference_mean"]
COLORS = {
    "Reference": "#58A65C", "External truth": "#777777", "CHASM": "#2878B5",
    "scVAEIT": "#E07A2D", "reference_mean": "#A64D79",
}
THRESHOLD = 0.001


def normalize(x):
    total = x.sum(axis=1)
    good = total > 0
    return x[good] / total[good, None], good


def savefig(fig, path):
    for ext in ("png", "svg"):
        fig.savefig(f"{path}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def bars(table, cols, log):
    n = len(table)
    width = max(12, min(24, n * 0.40))
    fig, axes = plt.subplots(len(cols), 1, figsize=(width, len(cols) * 3.3 + 1), sharex=True, sharey=True)
    if len(cols) == 1:
        axes = [axes]
    labels = {
        "Reference": f"PBMC reference (n={REF_N:,})", "External truth": f"GSE345981 truth (n={EXT_N:,})",
        "CHASM": f"CHASM (n={EXT_N:,})",
        "scVAEIT": f"scVAEIT (n={EXT_N:,})", "reference_mean": f"reference mean (n={EXT_N:,})",
    }
    for ax, col in zip(axes, cols):
        values = table[col].to_numpy() * 100
        ax.bar(np.arange(n), values, color=COLORS[col], width=0.8)
        j = int(values.argmax())
        ax.annotate(f"{table.protein.iloc[j].removeprefix('protein:')}: {values[j]:.2f}%",
                    xy=(j, values[j]), xytext=(6, 10), textcoords="offset points", fontsize=9)
        ax.set_title(labels[col], loc="left", fontsize=12)
        ax.set_ylabel("Mean relative abundance (%)")
        ax.grid(axis="y", alpha=0.2); ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        if log:
            ax.set_yscale("symlog", linthresh=THRESHOLD, linscale=0.6); ax.set_ylim(bottom=0)
    if not log:
        axes[0].set_ylim(0, table[cols].to_numpy().max() * 100 * 1.25)
    axes[-1].set_xticks(np.arange(n), table.protein.str.replace("protein:", "", regex=False), rotation=60, ha="right", fontsize=9)
    axes[-1].set_xlabel("Shared proteins | order fixed by equal-weight reference / truth means")
    fig.suptitle(f"PBMC / GSE345981 | mean relative abundance | {n} shared proteins", fontsize=15, y=0.995)
    if log:
        fig.text(0.5, 0.965, "Zero-preserving log axis: linear below 0.001%, logarithmic above.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    suffix = "_with_predictions" if len(cols) > 2 else ""
    savefig(fig, OUT / f"mean_relative_abundance{suffix}{'_log_scale' if log else ''}")


def boxes(stats, features, cols, log):
    chunks = np.array_split(np.arange(len(features)), int(np.ceil(len(features) / 20)))
    fig, axes = plt.subplots(len(chunks), 1, figsize=(max(13, min(24, len(chunks[0]) * 0.9)), 4.8 * len(chunks) + 1.2), squeeze=False)
    labels = {
        "Reference": "PBMC reference", "External truth": "GSE345981 truth", "CHASM": "CHASM",
        "CHASM": "CHASM", "scVAEIT": "scVAEIT", "reference_mean": "reference mean",
    }
    for ax, indices in zip(axes.ravel(), chunks):
        x = np.arange(len(indices))
        offsets = np.linspace(-0.36, 0.36, len(cols))
        for offset, col in zip(offsets, cols):
            selected = []
            for i in indices:
                row = stats[(stats.dataset == col) & (stats.protein == features[i])].iloc[0]
                selected.append(dict(q1=row.q25 * 100, med=row["median"] * 100, q3=row.q75 * 100,
                                     whislo=row.whisker_low * 100, whishi=row.whisker_high * 100, fliers=[]))
            color = COLORS[col]
            ax.bxp(selected, positions=x + offset, widths=0.65 / len(cols), showfliers=False, manage_ticks=False,
                   patch_artist=True, boxprops=dict(facecolor=color, edgecolor=color, alpha=0.75, linewidth=0.7),
                   medianprops=dict(color="#222222", linewidth=0.9), whiskerprops=dict(color=color, linewidth=0.7),
                   capprops=dict(color=color, linewidth=0.7))
        ax.set_xticks(x, [features[i].removeprefix("protein:") for i in indices], rotation=60, ha="right", fontsize=9)
        ax.set_xlim(-0.7, len(indices) - 0.3); ax.set_ylim(bottom=0); ax.set_ylabel("Relative abundance (%)")
        ax.grid(axis="y", alpha=0.2); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)
        if log:
            ax.set_yscale("symlog", linthresh=THRESHOLD, linscale=0.6)
    fig.suptitle(f"PBMC / GSE345981 | per-protein relative abundance", fontsize=15, y=0.997)
    fig.legend(handles=[Patch(facecolor=COLORS[c], alpha=0.75, label=labels[c]) for c in cols],
               loc="upper center", bbox_to_anchor=(0.5, 0.958), ncol=min(3, len(cols)), frameon=False, fontsize=9)
    note = "Boxes: 25–75%; median line; whiskers: 1.5 IQR. Outlier points hidden; all cells included."
    if log:
        note += " Zero-preserving log axis."
    fig.text(0.5, 0.875, note, ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.85), h_pad=2)
    suffix = "_with_predictions" if len(cols) > 2 else ""
    savefig(fig, OUT / f"protein_relative_abundance_boxplots{suffix}{'_log_scale' if log else ''}")


def main():
    global REF_N, EXT_N
    prep = json.loads((PROC / "preparation.json").read_text())
    targets = prep["protein_target_labels"]
    mapping = prep["target_to_reference_features"]
    reference = md.read_h5mu(ROOT / "data/PBMC/data_hvg.h5mu").mod["protein"]
    all_ref_features = list(dict.fromkeys(name for target in targets for name in mapping[target]))
    ref_x = reference[:, all_ref_features].X
    ref_x = np.asarray(ref_x.toarray() if sparse.issparse(ref_x) else ref_x, dtype=float)
    ref_norm, ref_valid = normalize(ref_x)
    ref_col = {name: i for i, name in enumerate(all_ref_features)}
    ref_by_target = np.column_stack([
        ref_norm[:, [ref_col[name] for name in mapping[target]]].mean(axis=1)
        for target in targets
    ])
    ref_by_target /= ref_by_target.sum(axis=1, keepdims=True)

    truths, pred_parts = [], {method: [] for method in METHODS}
    for sample in sorted(PROC.glob("Healthy_*")):
        truth = pd.read_csv(sample / "CHASM" / "true_relative.csv", index_col=0)
        truths.append(truth)
        for method in METHODS:
            pred_parts[method].append(pd.read_csv(sample / method / "pred_relative.csv", index_col=0))
    truth = pd.concat(truths, axis=0)
    if list(truth.columns) != targets:
        raise ValueError("Truth target order does not match preparation.json")
    arrays = {"Reference": ref_by_target, "External truth": truth.to_numpy(dtype=float)}
    display = {
        "CHASM": "CHASM", 
        "scVAEIT": "scVAEIT", "reference_mean": "reference_mean",
    }
    for method, parts in pred_parts.items():
        pred = pd.concat(parts, axis=0)
        if not pred.index.equals(truth.index) or not pred.columns.equals(truth.columns):
            raise ValueError(f"Truth/prediction alignment mismatch: {method}")
        arrays[display[method]] = pred.to_numpy(dtype=float)
    for name, values in arrays.items():
        if not np.isfinite(values).all() or np.any(values < 0) or not np.allclose(values.sum(axis=1), 1, atol=1e-6):
            raise ValueError(f"Invalid relative abundance matrix: {name}")
    REF_N, EXT_N = len(ref_by_target), len(truth)

    means = pd.DataFrame({"protein": targets, **{name: value.mean(axis=0) for name, value in arrays.items()}})
    means["pooled_mean_equal_dataset_weight"] = (means.Reference + means["External truth"]) / 2
    means = means.sort_values("pooled_mean_equal_dataset_weight", ascending=False).reset_index(drop=True)
    means.to_csv(OUT / "mean_relative_abundance_with_predictions.csv", index=False)
    means[["protein", "Reference", "External truth", "pooled_mean_equal_dataset_weight"]].to_csv(OUT / "mean_relative_abundance_shared_panel.csv", index=False)
    stats_rows = []
    for label, values in arrays.items():
        for i, protein in enumerate(targets):
            v = values[:, i]
            q1, med, q3 = np.quantile(v, [0.25, 0.5, 0.75]); iqr = q3 - q1
            inside = v[(v >= q1 - 1.5 * iqr) & (v <= q3 + 1.5 * iqr)]
            stats_rows.append(dict(dataset=label, protein=protein, n_cells=len(v), mean=float(v.mean()), q25=q1,
                                   median=med, q75=q3, whisker_low=float(inside.min()), whisker_high=float(inside.max()),
                                   minimum=float(v.min()), maximum=float(v.max()), zero_fraction=float((v == 0).mean()),
                                   outlier_fraction=float(((v < inside.min()) | (v > inside.max())).mean())))
    stats = pd.DataFrame(stats_rows)
    stats.to_csv(OUT / "protein_relative_abundance_boxplot_stats.csv", index=False)
    plot_cols = ["Reference", "External truth", "CHASM", "scVAEIT"]
    for cols in [["Reference", "External truth"], plot_cols]:
        for log in [False, True]:
            bars(means, cols, log)
            boxes(stats, means.protein.tolist(), cols, log)
    metadata = dict(base_dataset="PBMC", external_dataset="GSE345981", cohort="4 healthy donors",
                    n_reference_cells_total=reference.n_obs, n_reference_cells_valid=REF_N,
                    excluded_zero_reference=int((~ref_valid).sum()), n_external_cells=EXT_N,
                    n_shared_proteins=len(targets), methods=display,
                    reference_input=str(ROOT / "data/PBMC/data_hvg.h5mu"),
                    external_truth_source=str(PROC / "Healthy_1/CHASM/true_relative.csv"),
                    prediction_sources={method: str(PROC / f"Healthy_1/{method}/pred_relative.csv") for method in METHODS},
                    normalization="Reference values normalized over the mapped reference channels, duplicate channels averaged per target, then renormalized over the 34 target labels. Query truth and predictions are cell-relative abundances.",
                    feature_order="Descending equal-weight average of PBMC reference and pooled four-donor truth means",
                    statistics_units="fractions in CSV; percent in plots",
                    boxplots="1.5 IQR whiskers; outlier points hidden, not excluded",
                    log_axis="symlog, linear below 0.001 percent; zeros retained")
    (OUT / "abundance_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"GSE345981: reference {REF_N}/{reference.n_obs}, external {EXT_N}, proteins {len(targets)}; generated 8 PNG and 8 SVG figures")


if __name__ == "__main__":
    main()
