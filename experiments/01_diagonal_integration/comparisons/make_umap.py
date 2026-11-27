# -*- coding: utf-8 -*-
"""为 comparisons 某数据集某 rep 的各方法 latent 计算 UMAP（可视化步骤）。

输入:  <dataset>/<method>/rep{k>/ 中各方法产出（latents.load_latent 统一读取）
输出:  <dataset>/summary/rep{k}/umap.csv（全部方法合并，method 列区分）
       <dataset>/<method>/rep{k}/umap.png（batch / cell_type 双面板）

输出约定：
- ``--rep`` 参数；neighbors/UMAP 的 random_state 用 README.md 该 rep 的种子，
  使第 k 次重复中所有方法的 UMAP 随机性配对；
- 不实现 merged 口径（本轮无 merge.csv，也不产出任何 *_merged 文件）；
- 不计算 scib 得分（scores.py 本轮不建立）。

用法：
    conda activate CHASM
    python make_umap.py --dataset PBMC --rep 1
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments" / "common"))

import pandas as pd
import anndata as ad
import scanpy as sc
import matplotlib
matplotlib.use("Agg")

from integration_helpers import load_metadata, plot_umap

from datasets import (methods, dataset_dir, umap_dir, METHODS, METHOD_RUNS,
                      method_available, seed_for)
from latents import load_mdata, load_latent


def compute_method_umap_seeded(dataset, method, rep, meta, seed):
    """带种子版 integration_helpers.compute_method_umap（其余逻辑一致）。"""
    latent = load_latent(dataset, method, rep)
    z = latent.values.astype(float)
    obs = pd.DataFrame(index=latent.index)
    if "batch" in meta:
        batch = meta["batch"].reindex(latent.index).where(lambda x: x.notna(), "unknown")
        obs["batch"] = batch.astype("category")
    else:
        obs["batch"] = "unknown"
    obs["cell_type"] = meta["cell_type"].reindex(latent.index).fillna("unknown").astype("category")
    adata = ad.AnnData(z, obs=obs,
                       var=pd.DataFrame(index=[f"z{i}" for i in range(z.shape[1])]))
    sc.pp.neighbors(adata, n_neighbors=30, random_state=seed)
    sc.tl.umap(adata, random_state=seed)
    out_path = dataset_dir(dataset) / method / f"rep{rep}" / "umap.png"
    plot_umap(adata, ["batch", "cell_type"], out_path, wspace=0.3)
    print(f"[{method}] plot saved to {out_path}")
    return pd.DataFrame({"UMAP1": adata.obsm["X_umap"][:, 0],
                         "UMAP2": adata.obsm["X_umap"][:, 1],
                         "batch": obs["batch"].values,
                         "cell_type": obs["cell_type"].values,
                         "method": method}, index=latent.index)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--rep", required=True, type=int)
    args = ap.parse_args()

    seed = seed_for(args.rep)
    out_dir = umap_dir(args.dataset, args.rep)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[{args.dataset}][rep{args.rep}] seed={seed}")

    mdata = load_mdata(args.dataset)
    meta = load_metadata(mdata)

    df_list = []
    for method in methods(args.dataset, args.rep):
        if not method_available(args.dataset, method, args.rep):
            print(f"[{args.dataset}][rep{args.rep}] 方法 {method} 结果缺失，跳过")
            continue
        try:
            df_list.append(compute_method_umap_seeded(args.dataset, method, args.rep, meta, seed))
            print(f"[{method}] UMAP done: {len(df_list[-1])} cells")
        except Exception as e:
            print(f"[{method}] UMAP FAILED: {type(e).__name__}: {e}")

    if not df_list:
        raise SystemExit("没有任何方法的整合结果，无法生成 umap.csv")

    df_all = pd.concat(df_list, ignore_index=True)
    out = out_dir / "umap.csv"
    df_all.to_csv(out, index_label="cell_id")
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
