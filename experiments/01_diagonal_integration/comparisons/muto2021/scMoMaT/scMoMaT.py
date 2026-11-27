
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parents[1])

# comparisons paired training seeds; mandatory launcher inputs
SEED = int(os.environ['REP_SEED'])
REP_DIR = os.environ['REP_DIR']
os.makedirs(REP_DIR, exist_ok=True)
import random
import numpy as np
random.seed(SEED)
np.random.seed(SEED)
try:
    import torch
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
except ImportError:
    pass
print('REP_SEED=', SEED, 'REP_DIR=', REP_DIR, flush=True)

# ========= 基础依赖 =========
from functools import reduce
from scipy import sparse
from anndata import AnnData
import mudata as md
import numpy as np
if not hasattr(np, "NaN"):
    np.NaN = np.nan
import pandas as pd
import torch
import scmomat
import os

# ========= 读取 MuData =========
# 你的新对象只有 2 个模态：rna / atac
mdata = md.read_h5mu(os.path.expanduser(str(__import__("pathlib").Path(__import__("os").environ["MOSAIC_ROOT"]) / "data/muto2021/data_hvg.h5mu")))

# 可改 GPU 编号；如无 GPU 自动走 CPU
device = torch.device("cuda:0")

# ========= 0. 取出各模态，并确保稀疏存储 =========
adata_rna  = mdata.mod['rna']      # 64724 x 1677
adata_atac = mdata.mod['atac']     # 22539 x 25734

def to_csr(adata: AnnData):
    X = adata.X
    if not sparse.issparse(X):
        X = sparse.csr_matrix(X)
    else:
        X = X.tocsr()
    adata.X = X
    return adata

adata_rna  = to_csr(adata_rna)
adata_atac = to_csr(adata_atac)

# ========= 小工具：Index 交集（保持首个顺序） =========
def index_intersection(index_list):
    index_list = [idx for idx in index_list if isinstance(idx, pd.Index) and len(idx) > 0]
    if not index_list:
        return pd.Index([])
    return reduce(lambda x, y: x.intersection(y), index_list)

# ========= 1. 统一批次顺序 =========
batches_rna  = set(adata_rna.obs['batch'].astype(str).unique())
batches_atac = set(adata_atac.obs['batch'].astype(str).unique())

global_batches = sorted(batches_rna | batches_atac)
nbatches = len(global_batches)
batch2idx = {b:i for i,b in enumerate(global_batches)}

# ========= 2. 为每个模态对齐特征集 =========
# 2.1 RNA：基于 var_names
rna_feats_per_batch = {b: pd.Index(adata_rna.var_names) for b in batches_rna}
rna_common_feats = index_intersection([rna_feats_per_batch[b] for b in sorted(batches_rna)])\
                   if len(batches_rna) > 0 else pd.Index([])

# 2.2 ATAC：构造统一 peak_id = chrom:start-end
def make_peak_id(df_var: pd.DataFrame):
    return df_var['chrom'].astype(str) + ":" + df_var['chromStart'].astype(str) + "-" + df_var['chromEnd'].astype(str)

adata_atac.var = adata_atac.var.copy()
adata_atac.var['peak_id'] = make_peak_id(adata_atac.var)
atac_feats_per_batch = {b: pd.Index(adata_atac.var['peak_id'].astype(str).values) for b in batches_atac}
atac_common_feats = index_intersection([atac_feats_per_batch[b] for b in sorted(batches_atac)])\
                    if len(batches_atac) > 0 else pd.Index([])

# ========= 3. 按批次切分并重排列（对齐特征顺序） =========
def slice_and_reorder(adata: AnnData, batch_id: str, common_feats: pd.Index, feat_key: str = None):
    if batch_id not in adata.obs['batch'].astype(str).unique():
        return None
    sel = (adata.obs['batch'].astype(str) == batch_id).values
    sub = adata[sel, :].copy()
    if feat_key is None:
        reindexer = pd.Series(range(sub.n_vars), index=sub.var_names).reindex(common_feats)
    else:
        reindexer = pd.Series(range(sub.n_vars), index=sub.var[feat_key]).reindex(common_feats)
    take = reindexer.values
    assert not np.isnan(take).any(), "列重排时发现缺失特征，请确认 common_feats 是交集。"
    take = take.astype(int)
    X = sub.X[:, take]
    return X.tocsr() if sparse.issparse(X) else sparse.csr_matrix(X)

rna_list  = [slice_and_reorder(adata_rna,  b, rna_common_feats,  feat_key=None)     for b in global_batches]
atac_list = [slice_and_reorder(adata_atac, b, atac_common_feats, feat_key='peak_id') for b in global_batches]

# ========= 4. 构建 feats_name =========
feats_name = {
    "rna":  rna_common_feats.to_numpy(),
    "atac": atac_common_feats.to_numpy()
}

# ========= 5. 预处理（RNA用官方；ATAC用TF-IDF+log1p，或改用官方） =========
def _to_dense(X):
    if sparse.issparse(X):
        return X.astype(np.float32).toarray()
    if isinstance(X, np.ndarray):
        return X.astype(np.float32, copy=False)
    return np.asarray(X, dtype=np.float32)

def _preprocess_atac_tfidf_log1p(X_dense: np.ndarray):
    rowsum = X_dense.sum(axis=1, keepdims=True)
    rowsum[rowsum == 0] = 1.0
    tf = X_dense / rowsum
    df = (X_dense > 0).sum(axis=0, keepdims=False)
    df[df == 0] = 1.0
    idf = np.log(1.0 + X_dense.shape[0] / df)
    X_tfidf = tf * idf
    return np.log1p(X_tfidf).astype(np.float32, copy=False)

def preprocess_list(mats, modality: str):
    out = []
    for X in mats:
        if X is None:
            out.append(None)
            continue
        Xd = _to_dense(X)
        if modality == "rna":
            Xp = scmomat.utils.preprocess(Xd)  # quantile_norm + log
            Xp = np.asarray(Xp, dtype=np.float32)
        elif modality == "atac":
            # 如需官方：Xp = scmomat.utils.preprocess(Xd).astype(np.float32)
            Xp = _preprocess_atac_tfidf_log1p(Xd)
        else:
            rowsum = Xd.sum(axis=1, keepdims=True); rowsum[rowsum == 0] = 1.0
            Xp = np.log1p(Xd / rowsum).astype(np.float32)
        out.append(Xp)
    return out

rna_list_pp  = preprocess_list(rna_list,  modality="rna")
atac_list_pp = preprocess_list(atac_list, modality="atac")

# ========= 6. 组装 counts =========
counts = {
    "nbatches": nbatches,
    "feats_name": feats_name,
    "rna":  rna_list_pp,   # 每元素：(n_cells_in_batch, n_genes) 或 None
    "atac": atac_list_pp
}

# 校验
assert counts["nbatches"] == len(global_batches)
for m in ["rna", "atac"]:
    assert len(counts[m]) == counts["nbatches"], f"{m} 列表长度与 nbatches 不一致"
assert set(counts["feats_name"].keys()) == {"rna", "atac"}

# ========= 7. 第一阶段训练 =========
K, T = 30, 4000
model = scmomat.scmomat_model(counts=counts, K=K, device=device, seed=SEED)
losses = model.train_func(T=T)

# ========= 8. 提取并保存 zs / zs_all =========
zs = model.extract_cell_factors()          # list[ (n_i, K) ] 或 ndarray (N, K)
if isinstance(zs, list):
    zs_all = np.concatenate(zs, axis=0)
else:
    zs_all = zs
# 建议统一为 float32，省内存
zs_all = np.asarray(zs_all, dtype=np.float32)

np.save(os.path.join(REP_DIR, 'scMoMaT.npy'), zs_all)     # 仅保存整合后的潜在表示
