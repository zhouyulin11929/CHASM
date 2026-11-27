# -*- coding: utf-8 -*-
"""为每个 random_effect 设置的 CHASM latent 计算 UMAP（共享脚本）。

输入:  <dataset>/{random_effect}/z.csv + data_hvg.h5mu 元信息
输出:  <dataset>/summary/umap.csv、umap_{random_effect}.png

umap.csv 列：UMAP1, UMAP2, batch, cell_type, group（group = random_effect 设置名，
供 scores.py / plot.py 按方法分组评估）。

用法:
    conda activate CHASM
    python make_umap.py --dataset PBMC
"""
import argparse
import os
import sys
from pathlib import Path

# 允许从任意 cwd 运行（共享脚本依赖同目录 datasets.py）
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import anndata as ad
import scanpy as sc
import mudata as md
import matplotlib.pyplot as plt

from datasets import (data_path, dataset_dir, res_dir, umap_dir, GROUPS)


def load_metadata(data_path):
    """从 h5mu 读取 batch / cell_type 元信息，索引为 obs_names。

    batch/cell_type 优先取顶层 obs；缺失时按 CHASM 惯例从各模态 obs
    combine_first 合并（mosaic 数据不同模态覆盖不同细胞）。
    """
    mdata = md.read_h5mu(data_path)
    meta = pd.DataFrame(index=mdata.obs_names)

    for col in ("batch", "cell_type"):
        if col in mdata.obs.columns:
            meta[col] = mdata.obs[col].astype(str)
        else:
            found = None
            for m in mdata.mod.keys():
                if col in mdata.mod[m].obs.columns:
                    s = mdata.mod[m].obs[col].astype(str).reindex(mdata.obs_names)
                    found = s if found is None else found.combine_first(s)
            if found is not None:
                meta[col] = found
    return meta


def batch_from_index(idx):
    """z.csv 索引形如 'batch3:TTACCGCGTGAGAGTC-1'，取冒号前缀作为兜底 batch。"""
    return pd.Series(
        idx.str.split(":", n=1).str[0], index=idx, name="batch"
    )


def compute_group_umap(dataset, group, meta, res_root, out_dir):
    z_path = res_root / group / "z.csv"
    if not z_path.exists():
        raise FileNotFoundError(f"缺少 latent 文件: {z_path}，请先运行该 random_effect 的训练")
    z = pd.read_csv(z_path, index_col=0).astype(float)

    obs = pd.DataFrame(index=z.index)
    if "batch" in meta:
        b = meta["batch"].reindex(z.index)
        b = b.where(b.notna(), batch_from_index(z.index))
        obs["batch"] = b.astype("category")
    else:
        obs["batch"] = batch_from_index(z.index).astype("category")
    obs["cell_type"] = meta["cell_type"].reindex(z.index).astype("category")

    adata = ad.AnnData(z.values, obs=obs,
                       var=pd.DataFrame(index=[f"z{i}" for i in range(z.shape[1])]))
    sc.pp.neighbors(adata, n_neighbors=30, random_state=0)
    sc.tl.umap(adata, random_state=0)

    effect_dir = dataset_dir(dataset) / group
    effect_dir.mkdir(parents=True, exist_ok=True)
    out_path = effect_dir / "umap.png"
    sc.pl.umap(adata, color=["batch", "cell_type"], show=False, wspace=0.3)
    plt.savefig(out_path, bbox_inches="tight", dpi=200)
    plt.close()
    print(f"[{group}] plot saved to {out_path}")

    return adata, pd.DataFrame(
        adata.obsm["X_umap"], columns=["UMAP1", "UMAP2"], index=z.index
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="PBMC / HSPC / BMMC")
    args = ap.parse_args()

    res_root = res_dir(args.dataset)
    out_dir = umap_dir(args.dataset)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = load_metadata(data_path(args.dataset))
    print(f"[{args.dataset}] Loaded metadata: {len(meta)} cells, "
          f"batch={meta['batch'].nunique() if 'batch' in meta else 'NA'} "
          f"cell_type={meta['cell_type'].nunique() if 'cell_type' in meta else 'NA'}")

    df_list = []
    for g in GROUPS:
        adata, umap = compute_group_umap(args.dataset, g, meta, res_root, out_dir)
        df_list.append(pd.DataFrame({
            "UMAP1": umap["UMAP1"].values,
            "UMAP2": umap["UMAP2"].values,
            "batch": adata.obs["batch"].values,
            "cell_type": adata.obs["cell_type"].values,
            "group": g,
        }))
        print(f"[{g}] UMAP done: {len(umap)} cells")

    df_all = pd.concat(df_list, ignore_index=True)
    out = out_dir / "umap.csv"
    df_all.to_csv(out, index=False)
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
