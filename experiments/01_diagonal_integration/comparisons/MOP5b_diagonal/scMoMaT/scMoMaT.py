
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
DATA_PATH = str(str(__import__("pathlib").Path(__import__("os").environ["MOSAIC_ROOT"]) / "experiments/01_diagonal_integration/comparisons/MOP5b_diagonal/data_hvg.h5mu"))
OUT_PATH = os.path.join(REP_DIR, 'scMoMaT.npy')
mdata = md.read_h5mu(DATA_PATH)

device = torch.device("cuda:0")

# ========= 0. 取出各模态，并确保稀疏存储 =========
adatas = {m: mdata.mod[m] for m in mdata.mod.keys()}

def to_csr(adata: AnnData):
    X = adata.X
    if not sparse.issparse(X):
        X = sparse.csr_matrix(X)
    else:
        X = X.tocsr()
    adata.X = X
    return adata

for m in adatas:
    adatas[m] = to_csr(adatas[m])

# ========= 小工具：Index 交集（保持首个顺序） =========
def index_intersection(index_list):
    index_list = [idx for idx in index_list if isinstance(idx, pd.Index) and len(idx) > 0]
    if not index_list:
        return pd.Index([])
    return reduce(lambda x, y: x.intersection(y), index_list)

# ========= 1. 统一批次顺序 =========
# 每个模态自己的 batch 值；跨模态可能碰撞（MOP5b 两模态都有 batch=1），
# 所以用 "模态|批次" 作为全局批次名。
mod_batches = {}
for m, adata in adatas.items():
    mod_batches[m] = set(adata.obs["batch"].astype(str).unique())

global_batches = sorted([
    f"{m}|{b}" for m in adatas for b in mod_batches[m]
])
nbatches = len(global_batches)
batch2idx = {b: i for i, b in enumerate(global_batches)}
print("nbatches:", nbatches, global_batches)

# ========= 2. 为每个模态对齐特征集 =========
def make_peak_id(df_var: pd.DataFrame):
    return df_var["chrom"].astype(str) + ":" + df_var["chromStart"].astype(str) + "-" + df_var["chromEnd"].astype(str)

feat_ids = {}      # modality -> pd.Index 特征 id
feat_key = {}      # modality -> var 里的列名或 None
for m, adata in adatas.items():
    if m == "atac" and all(c in adata.var.columns for c in ["chrom", "chromStart", "chromEnd"]):
        adata.var = adata.var.copy()
        adata.var["peak_id"] = make_peak_id(adata.var)
        feat_key[m] = "peak_id"
        feat_col = adata.var["peak_id"].astype(str).values
    else:
        feat_key[m] = None
        feat_col = adata.var_names.astype(str).values
    feat_ids[m] = pd.Index(feat_col)

common_feats = {}
for m, adata in adatas.items():
    per_batch = {b: feat_ids[m] for b in mod_batches[m]}
    common = index_intersection([per_batch[b] for b in sorted(mod_batches[m])])\
             if len(mod_batches[m]) > 0 else pd.Index([])
    common_feats[m] = common
    print(f"{m}: n_common_feats={len(common)}")

# ========= 3. 按批次切分并重排列（对齐特征顺序） =========
def slice_and_reorder(adata: AnnData, batch_id: str, common_feats: pd.Index, feat_key_: str = None):
    sel = (adata.obs["batch"].astype(str) == batch_id).values
    sub = adata[sel, :].copy()
    if feat_key_ is None:
        reindexer = pd.Series(range(sub.n_vars), index=sub.var_names.astype(str)).reindex(common_feats)
    else:
        reindexer = pd.Series(range(sub.n_vars), index=sub.var[feat_key_].astype(str)).reindex(common_feats)
    take = reindexer.values
    assert not np.isnan(take).any(), "列重排时发现缺失特征，请确认 common_feats 是交集。"
    take = take.astype(int)
    X = sub.X[:, take]
    return X.tocsr() if sparse.issparse(X) else sparse.csr_matrix(X)

counts_lists = {}
for m, adata in adatas.items():
    per_batch = {
        b: None if f"{m}|{b}" not in batch2idx else
        slice_and_reorder(adata, b, common_feats[m], feat_key[m])
        for b in sorted(mod_batches[m])
    }
    counts_lists[m] = per_batch

matrices = {m: [] for m in adatas}
for bidx in range(nbatches):
    found = False
    for m in adatas:
        b = global_batches[bidx].split("|", 1)[1]
        if f"{m}|{b}" == global_batches[bidx]:
            matrices[m].append(counts_lists[m][b])
            found = True
        else:
            matrices[m].append(None)
    assert found, f"batch {global_batches[bidx]} 未找到对应模态"

# ========= 4. 构建 feats_name =========
feats_name = {m: common_feats[m].to_numpy() for m in adatas}

# ========= 5. 预处理 =========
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

def preprocess_one(X, modality: str):
    if X is None:
        return None
    Xd = _to_dense(X)
    if modality == "rna":
        Xp = scmomat.utils.preprocess(Xd)
        Xp = np.asarray(Xp, dtype=np.float32)
    elif modality == "atac":
        Xp = _preprocess_atac_tfidf_log1p(Xd)
    else:
        rowsum = Xd.sum(axis=1, keepdims=True)
        rowsum[rowsum == 0] = 1.0
        Xp = np.log1p(Xd / rowsum).astype(np.float32, copy=False)
    return Xp

for m in adatas:
    matrices[m] = [preprocess_one(X, m) for X in matrices[m]]

# ========= 6. 组装 counts =========
counts = {
    "nbatches": nbatches,
    "feats_name": feats_name,
}
for m in adatas:
    counts[m] = matrices[m]

assert counts["nbatches"] == nbatches
for m in adatas:
    assert len(counts[m]) == counts["nbatches"], f"{m} 列表长度与 nbatches 不一致"
assert set(counts["feats_name"].keys()) == set(adatas.keys())

# ========= 7. 第一阶段训练 =========
K, T = 30, 4000
model = scmomat.scmomat_model(counts=counts, K=K, device=device, seed=SEED)
losses = model.train_func(T=T)

# ========= 8. 提取并保存 zs / zs_all =========
zs = model.extract_cell_factors()
if isinstance(zs, list):
    zs_all = np.concatenate(zs, axis=0)
else:
    zs_all = zs
zs_all = np.asarray(zs_all, dtype=np.float32)

np.save(OUT_PATH, zs_all)
print("saved:", OUT_PATH, zs_all.shape)
