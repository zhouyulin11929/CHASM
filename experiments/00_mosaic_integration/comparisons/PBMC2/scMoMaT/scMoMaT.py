
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parents[1])

# ---- comparisons rep/seed protocol (auto-injected; see README.md) ----
import os as _rp_os
SEED = int(_rp_os.environ["REP_SEED"])
REP_DIR = _rp_os.environ["REP_DIR"]
_rp_os.makedirs(REP_DIR, exist_ok=True)
import random as _rp_random
import numpy as _rp_np
_rp_random.seed(SEED)
_rp_np.random.seed(SEED % 2**32)
try:
    import torch as _rp_torch
    _rp_torch.manual_seed(SEED)
    _rp_torch.cuda.manual_seed_all(SEED)
except Exception:
    pass
try:
    import tensorflow as _rp_tf
    _rp_tf.random.set_seed(SEED)
except Exception:
    pass
for _rp_pl_name in ("lightning.pytorch", "pytorch_lightning"):
    try:
        __import__(_rp_pl_name).seed_everything(SEED)
        break
    except Exception:
        continue
# ---- end comparisons seed/rep protocol ----

import os
#!/usr/bin/env python
# coding: utf-8

# In[1]:


from functools import reduce
from scipy import sparse
from anndata import AnnData
import mudata as md
import numpy as np

if not hasattr(np, "NaN"):
    np.NaN = np.nan

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
# 读取 h5mu 文件

mdata = md.read_h5mu(os.path.expanduser(str(__import__("pathlib").Path(__import__("os").environ["MOSAIC_ROOT"]) / "data/PBMC2/data_hvg.h5mu")))
device = torch.device("cuda:0")



# ---------- 0. 取出各模态 ----------
adata_rna = mdata.mod['rna']       # 8689 x 1464
adata_atac = mdata.mod['atac']     # 8366 x 8209
adata_prot = mdata.mod['protein']  # 17055 x 209

# 确保 X 是稀疏 CSR，节省内存
def to_csr(adata: AnnData):
    X = adata.X
    if not sparse.issparse(X):
        X = sparse.csr_matrix(X)
    else:
        X = X.tocsr()
    adata.X = X
    return adata

adata_rna = to_csr(adata_rna)
adata_atac = to_csr(adata_atac)
adata_prot = to_csr(adata_prot)

def index_intersection(index_list):
    """对多个 pandas.Index 做交集；保持第一个 Index 的顺序。"""
    index_list = [idx for idx in index_list if isinstance(idx, pd.Index) and len(idx) > 0]
    if not index_list:
        return pd.Index([])
    return reduce(lambda x, y: x.intersection(y), index_list)

# ---------- 1. 统一批次顺序 ----------
batches_rna = set(adata_rna.obs['batch'].astype(str).unique())
batches_atac = set(adata_atac.obs['batch'].astype(str).unique())
batches_prot = set(adata_prot.obs['batch'].astype(str).unique())

# 全局批次（有序）
global_batches = sorted(batches_atac|batches_rna|batches_prot)
nbatches = len(global_batches)

# 映射：batch_id -> 在列表中的位置索引
batch2idx = {b:i for i,b in enumerate(global_batches)}


# In[2]:


# ---------- 2. 为每个模态对齐特征集 ----------
# 2.1 RNA：用基因名/ID对齐（var.index）
rna_feats_per_batch = {}
for b in batches_rna:
    # 同一个 AnnData，通常各 batch 的 var 一样，但这里仍保持结构一致
    rna_feats_per_batch[b] = pd.Index(adata_rna.var_names)
# 使用全体 RNA 批次的交集（列表顺序可按批次排序，保证确定性）
rna_common_feats = index_intersection([rna_feats_per_batch[b] for b in sorted(batches_rna)])

# 2.2 ATAC：构造统一的 peak_id 并对齐
def make_peak_id(df_var: pd.DataFrame):
    return df_var['chrom'].astype(str) + ":" + df_var['chromStart'].astype(str) + "-" + df_var['chromEnd'].astype(str)

adata_atac.var = adata_atac.var.copy()
adata_atac.var['peak_id'] = make_peak_id(adata_atac.var)

atac_feats_per_batch = {}
for b in batches_atac:
    atac_feats_per_batch[b] = pd.Index(adata_atac.var['peak_id'].astype(str).values)

atac_common_feats = index_intersection([atac_feats_per_batch[b] for b in sorted(batches_atac)])

# 2.3 Protein：优先用 alias，对齐不到再退回 var_names
# prot_feat_key = 'alias' if 'alias' in adata_prot.var.columns else None
prot_feat_key = None
prot_index_all = pd.Index(adata_prot.var[prot_feat_key].astype(str).values) if prot_feat_key else pd.Index(adata_prot.var_names)

prot_feats_per_batch = {}
for b in batches_prot:
    prot_feats_per_batch[b] = prot_index_all

prot_common_feats = index_intersection([prot_feats_per_batch[b] for b in sorted(batches_prot)])


# In[39]:


# ---------- 3. 按批次切分各模态，并重排列以对齐特征 ----------
def slice_and_reorder(adata: AnnData, batch_id: str, common_feats: pd.Index, feat_key: str = None):
    """返回 (X_batch_reindexed 或 None)
       - feat_key: 若指定，在 adata.var[feat_key] 上做列重排；否则在 var_names 上对齐
    """
    if batch_id not in adata.obs['batch'].astype(str).unique():
        return None
    sel = (adata.obs['batch'].astype(str) == batch_id).values
    sub = adata[sel, :].copy()
    # 列重排为 common_feats 顺序
    if feat_key is None:
        # 基于 var_names
        reindexer = pd.Series(range(sub.n_vars), index=sub.var_names).reindex(common_feats)
    else:
        # 基于 var[feat_key]
        reindexer = pd.Series(range(sub.n_vars), index=sub.var[feat_key]).reindex(common_feats)
    take = reindexer.values
    # 可能存在 NaN（如果 common_feats 里某些特征在该 batch 缺失），按规范应使用“交集”避免此事
    assert not np.isnan(take).any(), "列重排时发现缺失特征，请检查 common_feats 是否为交集"
    take = take.astype(int)
    X = sub.X[:, take]
    X = X.tocsr() if sparse.issparse(X) else sparse.csr_matrix(X)
    cell_names = sub.obs_names
    return X, cell_names

# RNA：按 batch 切分并对齐到 rna_common_feats
rna_list = [slice_and_reorder(adata_rna, b, rna_common_feats, feat_key=None) for b in global_batches]

# ATAC：按 batch 切分并对齐到 atac_common_feats（基于 peak_id）
atac_list = [slice_and_reorder(adata_atac, b, atac_common_feats, feat_key='peak_id') for b in global_batches]

# Protein：按 batch 切分并对齐到 prot_common_feats（基于 alias 或 var_names）
# prot_feat_key = 'alias' if ('alias' in adata_prot.var.columns) else None
prot_feat_key = None
prot_list = [slice_and_reorder(adata_prot, b, prot_common_feats, feat_key=prot_feat_key) for b in global_batches]


# In[40]:


# ---------- 4. 构建 feats_name ----------
feats_name = {
    "atac": atac_common_feats.to_numpy(),   # np.array([...])
    "rna":    rna_common_feats.to_numpy(),  # np.array([...])
    "protein":prot_common_feats.to_numpy() # np.array([...])
}

# ---------- 5. 预处理（按官方说明，用 utils.preprocess）；可在每个矩阵上调用 ----------
# 注意：scMoMaT 的 utils.preprocess 一般做 log1p / libsize 等；若你已做过，请谨慎重复。
# 这里示例：对每个非 None 的矩阵调用 preprocess
import scmomat
from copy import deepcopy

def _to_dense(X):
    # 安全转 float32 的 dense（节省内存）；X 可能是 numpy 或稀疏
    if sparse.issparse(X):
        return X.astype(np.float32).toarray()
    if isinstance(X, np.ndarray):
        return X.astype(np.float32, copy=False)
    # 兜底（极少见）
    return np.asarray(X, dtype=np.float32)

def _preprocess_atac_tfidf_log1p(X_dense: np.ndarray):
    # 非严格 TF-IDF（简洁版）：行归一化 -> 计算 idf -> 乘 tfidf -> log1p
    # 行和为 0 的行先做保护，避免除零
    rowsum = X_dense.sum(axis=1, keepdims=True)
    rowsum[rowsum == 0] = 1.0
    tf = X_dense / rowsum
    # 二值出现次数
    df = (X_dense > 0).sum(axis=0, keepdims=False)
    df[df == 0] = 1.0
    idf = np.log(1.0 + X_dense.shape[0] / df)
    X_tfidf = tf * idf
    return np.log1p(X_tfidf).astype(np.float32, copy=False)

def preprocess_list(mats, modality: str):
    """
    mats: [X_batch or None]
    modality: 'rna' | 'protein' | 'atac'
    返回：每个批次的 dense float32 矩阵或 None
    """
    out = []
    out_cell = []
    for X in mats:
        if X is None:
            out.append(None)
            out_cell.append(None)
            continue
        Xd = _to_dense(X[0])
        cells = X[1]

        if modality in ("rna", "protein"):
            # 使用官方 preprocess（需要 dense）
            Xp = scmomat.utils.preprocess(Xd)  # quantile_norm + log
            # 部分实现会返回 float64，可转回 float32 节省内存
            Xp = np.asarray(Xp, dtype=np.float32)
        elif modality == "atac":
            # 选一种：A) 也走官方 preprocess；B) 用 TF-IDF + log1p（更常见于 ATAC）
            # A) 如需官方：Xp = scmomat.utils.preprocess(Xd).astype(np.float32)
            # B) 采用 TF-IDF（推荐给 ATAC）
            Xp = _preprocess_atac_tfidf_log1p(Xd)
        else:
            # 未知模态，兜底为 log1p(libsize norm)
            rowsum = Xd.sum(axis=1, keepdims=True); rowsum[rowsum == 0] = 1.0
            Xp = np.log1p(Xd / rowsum).astype(np.float32)

        out.append(Xp)
        out_cell.append(cells)
    return out, out_cell

rna_list_pp, rna_cell_list     = preprocess_list(rna_list, modality="rna")
atac_list_pp, atac_cell_list    = preprocess_list(atac_list, modality="atac")
protein_list_pp, protein_cell_list = preprocess_list(prot_list, modality="protein")


# In[41]:


# ---------- 6. 组装 counts 字典 ----------
counts = {
    "nbatches": nbatches,
    "feats_name": feats_name,
    "atac": atac_list_pp,
    "rna": rna_list_pp,        # 每个元素是 (n_cells_in_batch, n_genes) 的矩阵或 None
    "protein": protein_list_pp

}

# 断言：长度一致；feats_name 与模态键一致
assert counts["nbatches"] == len(global_batches)
for m in ["atac","rna","protein"]:
    assert len(counts[m]) == counts["nbatches"]
assert set(counts["feats_name"].keys()) == {"atac","rna","protein"}


# In[42]:


import torch, scmomat


K, T = 30, 4000

model = scmomat.scmomat_model(counts=counts, K=K, device=device, seed=SEED)
losses = model.train_func(T=T)

zs = model.extract_cell_factors()
# 如果 zs 是一个 list
if isinstance(zs, list):
    zs_all = np.concatenate(zs, axis=0)
else:
    zs_all = zs


# In[43]:


cell_list = [rna_cell_list, atac_cell_list, protein_cell_list]

cells = []
for i in range(len(global_batches)):
    for ll in cell_list:
        if ll[i] is not None:
            cells.append(ll[i])
            break
cell_names = np.concat(cells)


# In[44]:

import pandas as pd
df = pd.DataFrame(zs_all, index = cell_names)
df.to_csv(os.path.join(REP_DIR, "scMoMaT.csv"))

# np.savez_compressed("../res/scMoMaT.npz", data=zs_all, row_names=cell_names)

