# -*- coding: utf-8 -*-
"""为每个整合方法（method）的潜在表示计算 UMAP（共享脚本）。

输入:  <dataset>/<method>/ 中各方法的原始产出（经 latents.load_latent 统一为 latent DataFrame）
输出:  <dataset>/summary/umap.csv、umap_{method}.png
       若有 <dataset>/merge.csv（细->大类映射，仅 BMMC 有），另输出
       umap_merged.csv 以及按大类着色的 umap_merged_{method}.png。

umap.csv 列：UMAP1, UMAP2, batch, cell_type, method（method 供 scores.py / plot.py
按方法分组评估）。缺失结果文件的方法自动跳过。

用法:
    conda activate CHASM
    python make_umap.py --dataset PBMC    # PBMC / HSPC / BMMC
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import anndata as ad
import scanpy as sc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from datasets import dataset_dir, umap_dir, METHODS, method_available, merge_csv
from latents import load_metadata, load_latent, load_mdata


def compute_method_umap(dataset, method, meta, out_dir):
    zdf = load_latent(dataset, method)
    z = zdf.values.astype(float)

    obs = pd.DataFrame(index=zdf.index)
    if "batch" in meta:
        b = meta["batch"].reindex(zdf.index)
        b = b.where(b.notna(), "unknown")
        obs["batch"] = b.astype("category")
    else:
        obs["batch"] = "unknown"
    obs["cell_type"] = meta["cell_type"].reindex(zdf.index).fillna("unknown").astype("category")

    adata = ad.AnnData(z, obs=obs,
                       var=pd.DataFrame(index=[f"z{i}" for i in range(z.shape[1])]))
    sc.pp.neighbors(adata, n_neighbors=30, random_state=0)
    sc.tl.umap(adata, random_state=0)

    method_dir = dataset_dir(dataset) / method
    method_dir.mkdir(parents=True, exist_ok=True)
    out_path = method_dir / "umap.png"
    sc.pl.umap(adata, color=["batch", "cell_type"], show=False, wspace=0.3)
    plt.savefig(out_path, bbox_inches="tight", dpi=200)
    plt.close()
    print(f"[{method}] plot saved to {out_path}")

    return pd.DataFrame({
        "UMAP1": adata.obsm["X_umap"][:, 0],
        "UMAP2": adata.obsm["X_umap"][:, 1],
        "batch": obs["batch"].values,
        "cell_type": obs["cell_type"].values,
        "method": method,
    }, index=zdf.index)


def plot_merged_umap(dataset, df_all, out_dir):
    """按 merge.csv 的大类标签，为每个方法额外绘制一张 UMAP
    （umap_merged_{method}.png），并输出 umap_merged.csv。
    仅当 <dataset>/merge.csv 存在时调用（本仓库仅 BMMC 有）。"""
    merge_path = merge_csv(dataset)
    if merge_path is None:
        return
    map_df = pd.read_csv(merge_path)
    merge_map = dict(zip(map_df.iloc[:, 0].astype(str), map_df.iloc[:, 1].astype(str)))
    merged_col = "cell_type_merged"
    df = df_all.copy()
    df[merged_col] = df["cell_type"].astype(str).map(merge_map)\
                         .fillna(df["cell_type"].astype(str))

    out_csv = out_dir / "umap_merged.csv"
    df[["UMAP1", "UMAP2", "batch", "cell_type", merged_col, "method"]]\
        .to_csv(out_csv, index=False)
    print(f"saved to {out_csv}")

    for method in df["method"].unique():
        sub = df[df["method"] == method].reset_index(drop=True)
        obs = pd.DataFrame({
            "batch": sub["batch"].astype(str).astype("category"),
            merged_col: sub[merged_col].astype(str).astype("category"),
        }, index=sub.index)
        adata = ad.AnnData(sub[["UMAP1", "UMAP2"]].values, obs=obs)
        adata.obsm["X_umap"] = sub[["UMAP1", "UMAP2"]].values
        method_dir = dataset_dir(dataset) / method
        method_dir.mkdir(parents=True, exist_ok=True)
        out_path = method_dir / "umap_merged.png"
        sc.pl.umap(adata, color=["batch", merged_col], show=False, wspace=0.3)
        plt.savefig(out_path, bbox_inches="tight", dpi=200)
        plt.close()
        print(f"[{method}] merged plot saved to {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="PBMC / HSPC / BMMC")
    args = ap.parse_args()

    out_dir = umap_dir(args.dataset)
    out_dir.mkdir(parents=True, exist_ok=True)

    mdata = load_mdata(args.dataset)
    meta = load_metadata(mdata)
    print(f"[{args.dataset}] metadata: {len(meta)} cells, "
          f"batch={meta['batch'].nunique() if 'batch' in meta else 'NA'} "
          f"cell_type={meta['cell_type'].nunique() if 'cell_type' in meta else 'NA'}")

    df_list = []
    for method in METHODS:
        if not method_available(args.dataset, method):
            print(f"[{args.dataset}] 方法 {method} 结果文件缺失，跳过")
            continue
        df_method = compute_method_umap(args.dataset, method, meta, out_dir)
        df_list.append(df_method)
        print(f"[{method}] UMAP done: {len(df_method)} cells")

    if not df_list:
        raise SystemExit("没有任何方法的整合结果，无法生成 umap.csv")

    df_all = pd.concat(df_list, ignore_index=True)
    out = out_dir / "umap.csv"
    df_all.to_csv(out, index=False)
    print(f"saved to {out}")

    plot_merged_umap(args.dataset, df_all, out_dir)


if __name__ == "__main__":
    main()
