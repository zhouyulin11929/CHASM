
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
mdata = md.read_h5mu(str(__import__("pathlib").Path(__import__("os").environ["MOSAIC_ROOT"]).joinpath('data/muto2021/data_hvg.h5mu')))
def select_hvgs(
        adata,
        max_genes=2000,
        batch_key="batch",
        min_cells=3,
        small_batch_min_cells=50,
        spans=(0.3, 0.6, 0.9),
        fallback_flavor="cell_ranger",  # 可改为 "cell_ranger"
):
    """
    说明
    ----
    - 在原始 AnnData 上安全拷贝、过滤、并使用 seurat_v3 选择 HVG；若 loess 拟合不稳定则自动增大 span，
      仍失败则回退到 'seurat' 或 'cell_ranger'。
    - 仅在选出 HVG 后，对每个 batch 分别做 normalize_total → log1p → scale，并以索引方式写回，避免视图写入问题。
    - 自动剔除过小的 batch（细胞数 < small_batch_min_cells），或在无 batch 的情况下整体处理。

    返回
    ----
    adata_hvg  : 仅保留 HVG 的 AnnData（未进行批内标准化）
    adata_proc : 在 adata_hvg 基础上，对每个 batch 做 normalize/log1p/scale 后的数据
    """
    import numpy as np
    from scipy import sparse
    import scanpy as sc

    # ---- 0) 复制，避免原地修改 ----
    ad = adata.copy()

    # # ---- 1) 基因过滤 + 去零方差，减少 LOESS 奇异 ----
    # sc.pp.filter_genes(ad, min_cells=min_cells)

    # # 稀疏矩阵安全计算方差：Var[X] = E[X^2] - (E[X])^2
    # if sparse.issparse(ad.X):
    #     mean = np.array(ad.X.mean(axis=0)).ravel()
    #     mean_sq = np.array(ad.X.multiply(ad.X).mean(axis=0)).ravel()
    #     var = mean_sq - mean**2
    # else:
    #     var = np.array(ad.X.var(axis=0)).ravel()

    # # 去零方差基因
    # ad = ad[:, var > 0].copy()
    # if ad.n_vars < 2:
    #     raise ValueError("有效基因过少（<2）。请降低过滤强度或检查数据。")

    # ---- 2) 处理 batch：不存在则取消；过小 batch 先剔除 ----
    use_batch = batch_key in ad.obs.columns
    if use_batch:
        counts = ad.obs[batch_key].value_counts()
        small_batches = counts[counts < small_batch_min_cells].index.tolist()
        if len(small_batches) > 0:
            ad = ad[~ad.obs[batch_key].isin(small_batches)].copy()
            if ad.n_obs == 0:
                raise ValueError("所有 batch 都小于 small_batch_min_cells，无法计算 HVG。")
        # 再确认 batch 是否仍有多类
        use_batch = batch_key in ad.obs.columns and ad.obs[batch_key].nunique() > 1

    # ---- 3) 运行 seurat_v3，带 span 回退（防 near singularities）----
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
                inplace=False,  # 用返回 dict 更安全
            )
            ad.var["highly_variable"] = hv["highly_variable"].values
            hvg_done = True
            break
        except Exception as e:
            last_err = e
            continue

    # ---- 4) 若仍失败，回退到更稳的 flavor ----
    if not hvg_done:
        hv = sc.pp.highly_variable_genes(
            ad,
            flavor=fallback_flavor,  # "seurat" 或 "cell_ranger"
            batch_key=batch_key if use_batch else None,
            n_top_genes=min(max_genes, ad.n_vars),
            inplace=False,
        )
        ad.var["highly_variable"] = hv["highly_variable"].values

    # ---- 5) 截取 HVG 子集（adata_hvg）----
    hvg_mask = ad.var["highly_variable"].values
    if hvg_mask.sum() == 0:
        raise RuntimeError(
            "未选出任何 HVG。请尝试：提高 max_genes、降低过滤强度、或改用 fallback_flavor='cell_ranger'。"
        )
    adata_hvg = ad[:, hvg_mask].copy()

    # ---- 6) 在 HVG 上，对每个 batch 做 normalize/log1p/scale（与你原流程一致，但更稳）----
    adata_proc = adata_hvg.copy()

    if use_batch:
        # 预先拷贝 X，分批处理后整体回写，避免视图赋值问题
        X_new = adata_proc.X.copy()
        if sparse.issparse(X_new):
            X_new = X_new.tocsr(copy=True)

        for b in adata_proc.obs[batch_key].unique():
            idx = np.where(adata_proc.obs[batch_key].values == b)[0]
            sub = adata_proc[idx, :].copy()
            sc.pp.normalize_total(sub, target_sum=1e4)
            sc.pp.log1p(sub)
            sc.pp.scale(sub, max_value=10)

            # 写回
            if sparse.issparse(adata_proc.X):
                X_new[idx, :] = sub.X
            else:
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
adata_atac, proc_m= select_hvgs(atac)
domain1= adata_rna.X.toarray()
print(domain1.shape)
domain2= adata_atac.X.toarray()
print(domain2.shape)
scot = SCOT(domain1, domain2)


k= 50 # a hyperparameter of the model, determines the number of neighbors to be used in the kNN graph constructed for cells based on sequencing data correlations
e= 1e-3 # another hyperparameter of the model, determines the coefficient of the entropic regularization term
normalize=True #
aligned_domain1, aligned_domain2 = scot.align(k=20, e=1e-3)

# 竖着拼接，样本数 = n1 + n2
aligned_all = np.vstack([aligned_domain1, aligned_domain2])

# 保存为 npy
np.save(REP_DIR / "SCOT.npy", aligned_all)
