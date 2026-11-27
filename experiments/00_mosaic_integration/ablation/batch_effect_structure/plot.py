# -*- coding: utf-8 -*-
"""读取 scores.csv，绘制要点/条形基准图（相对秩着色）（共享脚本）。

输入:  <dataset>/summary/scores.csv
       若有 scores_merged.csv（仅 BMMC），另绘制 scores_merged.*
输出:  <dataset>/summary/scores.pdf/eps/png
       <dataset>/summary/scores_merged.pdf/eps/png

用法: conda activate CHASM && python plot.py --dataset PBMC
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib.ticker import FormatStrFormatter

from datasets import scores_dir

dot_cols = ["Graph iLISI", "Graph connectivity", "kBET", "BRAS"]
bar_cols1 = ["Batch correction"]
dot_cols2 = ["NMI", "ARI", "Isolated label F1", "Graph cLISI"]
bar_cols2 = ["Biological conservation"]
bar_cols3 = ["Overall score"]

COLUMNS = dot_cols + bar_cols1 + dot_cols2 + bar_cols2 + bar_cols3


def column_rank_colors(values, cmap):
    ranks = values.rank(method="average", ascending=True)  # 1..n
    normed = (ranks - 1) / (len(values) - 1 + 1e-9)        # 0..1
    return cmap(normed.values), normed.values


def plot_scores(scores_df, out_stem, title=None):
    methods = list(scores_df["method"])
    n_rows = len(methods)
    n_cols = len(COLUMNS)

    fig, ax = plt.subplots(figsize=(14, 3))
    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(-0.5, n_rows - 0.5)
    ax.invert_yaxis()
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(COLUMNS, rotation=45, ha="right")
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(methods)
    if title:
        ax.set_title(title, fontsize=12)

    for r in range(n_rows):
        if r % 2 == 0:
            ax.add_patch(Rectangle(xy=(-0.5, r - 0.5), width=n_cols, height=1,
                                   facecolor="#f0f0f0", edgecolor="none", zorder=0))

    colors_list = ["#97A9D2", "#AFB0B4", "#E2967A"]
    cmap = LinearSegmentedColormap.from_list("BluePink", colors_list)

    dot_size_min, dot_size_max = 30, 350
    bar_h = 0.55

    col2colors = {col: column_rank_colors(scores_df[col], cmap)[0] for col in COLUMNS}

    for colname in dot_cols + dot_cols2:
        vals = scores_df[colname].values
        sizes = dot_size_min + (dot_size_max - dot_size_min) * vals
        colors = col2colors[colname]
        ax.scatter(np.full(n_rows, COLUMNS.index(colname)), np.arange(n_rows),
                   s=sizes, c=colors, edgecolors="white", linewidths=1.2, zorder=3)

    target_bar_cols = {"Batch correction", "Biological conservation", "Overall score"}
    for bar_group in [bar_cols1, bar_cols2, bar_cols3]:
        for colname in bar_group:
            j = COLUMNS.index(colname)
            vals = scores_df[colname].values
            colors = col2colors[colname]
            for i, v in enumerate(vals):
                left = j - 0.45
                width = 0.9 * v
                y = i - bar_h / 2
                ax.add_patch(Rectangle((left, y), width, bar_h,
                                       facecolor=colors[i],
                                       edgecolor="white", linewidth=1.0, zorder=2))
                if colname in target_bar_cols:
                    ax.text(left + width / 2.0, i, f"{v:.2f}",
                            ha="center", va="center", fontsize=9, zorder=4, color="black")

    separators_after = [len(dot_cols) - 1, len(dot_cols) + len(bar_cols1) - 1,
                        len(dot_cols) + len(bar_cols1) + len(dot_cols2) - 1,
                        len(dot_cols) + len(bar_cols1) + len(dot_cols2) + len(bar_cols2) - 1]
    for s in separators_after:
        if s < n_cols - 1:
            ax.vlines(s + 0.5, -0.5, n_rows - 0.5, linestyles="dashed",
                      linewidth=1, color="gray")

    ax.tick_params(axis='both', length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    for sv in [0.25, 0.6, 1.0]:
        ax.scatter(-1, -1, s=dot_size_min + (dot_size_max - dot_size_min) * sv,
                   c="none", edgecolors="gray", linewidths=1.0)
    ax.text(-1.45, -0.65, "(c)", fontsize=11)

    sm = plt.cm.ScalarMappable(norm=Normalize(vmin=1, vmax=n_rows), cmap=cmap)
    cbar = fig.colorbar(sm, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Relative rank")
    cbar.set_ticks(list(range(1, n_rows + 1)))
    cbar.ax.yaxis.set_major_formatter(FormatStrFormatter('%d'))
    cbar.ax.set_yticklabels(cbar.ax.get_yticklabels()[::-1])

    for ext in ("pdf", "eps", "png"):
        kw = {"dpi": 200, "bbox_inches": "tight"} if ext == "png" else {"bbox_inches": "tight"}
        out_path = f"{out_stem}.{ext}"
        plt.savefig(out_path, **kw)
        print(f"saved to {out_path}")
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="PBMC / HSPC / BMMC")
    args = ap.parse_args()

    scores_in = scores_dir(args.dataset)
    scores_in.mkdir(parents=True, exist_ok=True)

    raw = scores_in / "scores.csv"
    if raw.exists():
        plot_scores(pd.read_csv(raw), scores_in / "scores")

    merged = scores_in / "scores_merged.csv"
    if merged.exists():
        plot_scores(pd.read_csv(merged), scores_in / "scores_merged",
                    title="Evaluation (cell types merged via merge.csv)")


if __name__ == "__main__":
    main()
