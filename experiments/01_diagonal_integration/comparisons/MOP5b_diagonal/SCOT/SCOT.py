
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parents[1])

# SCOT contributes exactly one run, stored as rep1.
REP_DIR = Path(os.environ.get("REP_DIR", str(Path(__file__).resolve().parent / "rep1")))
if REP_DIR.name != "rep1":
    raise ValueError("SCOT only supports rep1")
REP_DIR.mkdir(parents=True, exist_ok=True)
SEED = int(os.environ.get("REP_SEED", "224899942"))
import random
random.seed(SEED)

from scipy import sparse
import scanpy as sc
import numpy as np
if not hasattr(np, "NaN"):
    np.NaN = np.nan
np.random.seed(SEED)
if not hasattr(np, "infty"):
    np.infty = np.inf
from scotv1 import SCOT   # 推荐用 v2
import torch
device = torch.device("cpu")
import os

import mudata as md
mdata = md.read_h5mu(Path(__file__).resolve().parents[3] / "comparisons/MOP5b_diagonal/data_hvg.h5mu")

def select_hvgs(
        adata,
        max_genes=2000,
        batch_key="batch",
        min_cells=3,
        small_batch_min_cells=50,
        spans=(0.3, 0.6, 0.9),
        fallback_flavor="cell_ranger",
):
    import numpy as np
    from scipy import sparse
    import scanpy as sc

    ad = adata.copy()

    use_batch = batch_key in ad.obs.columns
    if use_batch:
        # scanpy 的 batched HVG 路径要求 batch 列为 category 类型
        ad.obs[batch_key] = ad.obs[batch_key].astype("category")
        counts = ad.obs[batch_key].value_counts()
        small_batches = counts[counts < small_batch_min_cells].index.tolist()
        if len(small_batches) > 0:
            ad = ad[~ad.obs[batch_key].isin(small_batches)].copy()
            if ad.n_obs == 0:
                raise ValueError("所有 batch 都小于 small_batch_min_cells，无法计算 HVG。")
        use_batch = batch_key in ad.obs.columns and ad.obs[batch_key].nunique() > 1

    hvg_done = False
    last_err = None
    for s in spans:
        try:
            hv = sc.pp.highly_variable_genes(
                ad,
                flavor="seurat_v3",
                batch_key=batch_key if use_batch else None,
                n_top_genes=min(max_genes, ad.n_vars),
                span=s,
                inplace=False,
            )
            ad.var["highly_variable"] = hv["highly_variable"].values
            hvg_done = True
            break
        except Exception as e:
            last_err = e
            continue

    if not hvg_done:
        hv = sc.pp.highly_variable_genes(
            ad,
            flavor=fallback_flavor,
            batch_key=batch_key if use_batch else None,
            n_top_genes=min(max_genes, ad.n_vars),
            inplace=False,
        )
        ad.var["highly_variable"] = hv["highly_variable"].values

    hvg_mask = ad.var["highly_variable"].values
    if hvg_mask.sum() == 0:
        raise RuntimeError("未选出任何 HVG。")
    adata_hvg = ad[:, hvg_mask].copy()

    adata_proc = adata_hvg.copy()
    if use_batch:
        X_new = adata_proc.X.copy()
        if sparse.issparse(X_new):
            X_new = X_new.tocsr(copy=True)
        for b in adata_proc.obs[batch_key].unique():
            idx = np.where(adata_proc.obs[batch_key].values == b)[0]
            sub = adata_proc[idx, :].copy()
            sc.pp.normalize_total(sub, target_sum=1e4)
            sc.pp.log1p(sub)
            sc.pp.scale(sub, max_value=10)
            X_new[idx, :] = sub.X
        adata_proc.X = X_new
    else:
        sc.pp.normalize_total(adata_proc, target_sum=1e4)
        sc.pp.log1p(adata_proc)
        sc.pp.scale(adata_proc, max_value=10)

    return adata_hvg, adata_proc

rna  = mdata.mod['rna'].copy()
atac = mdata.mod['atac'].copy()

adata_rna, proc_m = select_hvgs(rna)
adata_atac, proc_m = select_hvgs(atac)
domain1 = adata_rna.X.toarray()
print(domain1.shape)
domain2 = adata_atac.X.toarray()
print(domain2.shape)
scot = SCOT(domain1, domain2)

k = 50
e = 1e-3
normalize = True
aligned_domain1, aligned_domain2 = scot.align(k=20, e=1e-3)

aligned_all = np.vstack([aligned_domain1, aligned_domain2])

np.save(REP_DIR / "SCOT.npy", aligned_all)
print("saved", REP_DIR / "SCOT.npy", aligned_all.shape)
