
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

import os
import numpy as np
import pandas as pd
import scanpy as sc
import mudata as md
import scipy.sparse as sp
import networkx as nx
import torch
import scglue
from scglue.models import configure_dataset, fit_SCGLUE
from itertools import chain
scglue.config.CPU_ONLY = False

# ----------------------------
# User I/O
# ----------------------------
H5MU_PATH = str(str(__import__("pathlib").Path(__import__("os").environ["MOSAIC_ROOT"]) / "experiments/01_diagonal_integration/comparisons/MOP5b_diagonal/legacy_data_hvg.h5mu"))
OUT_PATH = os.path.join(REP_DIR, 'glue.h5mu')

MODS = ["rna", "atac"]                     # 该数据集只有 rna / atac 两个模态
INPUT_KEY_RNA = "X_pca"
INPUT_KEY_ATAC = "lsi_pca"

DIST = {"rna": "NB", "atac": "NB"}         # 模型分布
USE_REP = {"rna": "X_pca", "atac": "lsi_pca"}

MAX_EPOCHS = 200
# SEED supplied by REP_SEED


def build_guidance_graph_from_varp_net(mdata) -> nx.Graph:
    if "net" not in mdata.varp:
        raise ValueError("mdata.varp 中未找到 'net'。")
    net_obj = mdata.varp["net"]
    if isinstance(net_obj, pd.DataFrame):
        required = {"source", "target"}
        if not required.issubset(set(net_obj.columns)):
            raise ValueError("varp['net'] 为 DataFrame，但缺少必要列：'source','target'。")
        df = net_obj.copy()
        if "weight" not in df.columns and "sign" in df.columns:
            df["weight"] = df["sign"].map({"+": 1.0, "-": -1.0}).fillna(0.0)
        if "weight" not in df.columns:
            df["weight"] = 1.0
        df = df[df["weight"] != 0]
        G = nx.Graph()
        G.add_weighted_edges_from(df[["source", "target", "weight"]].itertuples(index=False, name=None))
        return G
    if sp.issparse(net_obj):
        G = nx.from_scipy_sparse_array(net_obj)
        mapping = {i: name for i, name in enumerate(list(mdata.var_names))}
        G = nx.relabel_nodes(G, mapping)
        return G
    raise ValueError("不支持的 varp['net'] 类型。")


def ensure_rna_pca(rna, n_top_genes=2000, n_pcs=50, seed=SEED):
    if "X_pca" in rna.obsm:
        rna.obsm[INPUT_KEY_RNA] = rna.obsm["X_pca"]
        return
    X_is_counts = True
    if X_is_counts:
        sc.pp.normalize_total(rna, target_sum=1e4)
        sc.pp.log1p(rna)
    if "highly_variable" not in rna.var.columns:
        try:
            sc.pp.highly_variable_genes(rna, n_top_genes=n_top_genes, flavor="seurat_v3")
        except Exception:
            # GLUE 环境缺少 skmisc（seurat_v3 需要），退化为 cell_ranger
            sc.pp.highly_variable_genes(rna, n_top_genes=n_top_genes, flavor="cell_ranger")
    rna_tmp = rna[:, rna.var["highly_variable"].values].copy()
    sc.pp.scale(rna_tmp, max_value=10)
    sc.tl.pca(rna_tmp, n_comps=n_pcs, random_state=seed)
    rna.obsm["X_pca"] = np.zeros((rna.n_obs, n_pcs))
    rna.obsm["X_pca"][:, :] = 0.0
    rna.obsm["X_pca"][..., :] = rna_tmp.obsm["X_pca"]
    rna.obsm[INPUT_KEY_RNA] = rna.obsm["X_pca"]


def ensure_mod_lsi(adata, key="lsi_pca", n_components=50, seed=SEED):
    if key in adata.obsm:
        return
    X = adata.X.tocsr() if sp.issparse(adata.X) else sp.csr_matrix(adata.X)
    tf = X.multiply(1 / (np.asarray(X.sum(axis=1)).flatten() + 1e-9)[:, None])
    df = np.asarray((X > 0).sum(axis=0)).flatten()
    idf = np.log((1 + X.shape[0]) / (1 + df)) + 1.0
    tfidf = tf.multiply(idf)
    from sklearn.decomposition import TruncatedSVD
    svd = TruncatedSVD(n_components=n_components, random_state=seed)
    lsi = svd.fit_transform(tfidf)
    adata.obsm[key] = lsi


def mark_hvf_by_variance(adata, n_top=2000, use_layer="counts"):
    if "highly_variable" in adata.var:
        return
    X = adata.layers[use_layer] if (use_layer is not None and use_layer in adata.layers) else adata.X
    if sp.issparse(X):
        mean = np.asarray(X.mean(axis=0)).ravel()
        mean_sq = np.asarray(X.multiply(X).mean(axis=0)).ravel()
        var = mean_sq - mean**2
    else:
        mean = X.mean(axis=0)
        var = X.var(axis=0, ddof=0)
    k = min(n_top, X.shape[1])
    top_idx = np.argpartition(-var, kth=k - 1)[:k]
    hv = np.zeros(X.shape[1], dtype=bool)
    hv[top_idx] = True
    adata.var["highly_variable"] = hv


def main():
    np.random.seed(SEED)
    mdata = md.read(H5MU_PATH)
    mods = [m for m in MODS if m in mdata.mod]
    for m in mods:
        adata = mdata.mod[m]
        if "counts" not in adata.layers:
            adata.layers["counts"] = adata.X.copy()
        if "leiden" in adata.obs:
            adata.obs = adata.obs.drop(columns="leiden")

    rna = mdata.mod["rna"]
    ensure_rna_pca(rna, n_top_genes=2000, n_pcs=50, seed=SEED)

    for m in mods:
        if m == "rna":
            continue
        adata = mdata.mod[m]
        ensure_mod_lsi(adata, key=USE_REP[m])
        mark_hvf_by_variance(adata, n_top=2000, use_layer="counts")

    G = build_guidance_graph_from_varp_net(mdata)
    for u, v, data in G.edges(data=True):
        if "weight" in data:
            data.setdefault("sign", 1 if data["weight"] >= 0 else -1)
        elif "sign" in data:
            s = data["sign"]
            if isinstance(s, str):
                s = 1.0 if s in {"+", "pos", "positive"} else -1.0
            data["weight"] = float(s)
        else:
            data["weight"] = 1.0
            data["sign"] = 1
    G.remove_edges_from([(u, v) for u, v, d in G.edges(data=True) if float(d.get("weight", 0)) == 0.0])

    for m in mods:
        adata = mdata.mod[m]
        configure_dataset(
            adata, DIST[m],
            use_highly_variable=True,
            use_layer="counts" if m == "rna" else None,
            use_rep=USE_REP[m],
        )
    guidance_hvf = G.subgraph(chain(*[
        mdata.mod[m].var.query("highly_variable").index for m in mods
    ])).copy()

    adatas = {m: mdata.mod[m] for m in mods}
    model = fit_SCGLUE(
        adatas, guidance_hvf,
        init_kws={"random_seed": SEED}, fit_kws={"directory": os.path.join(REP_DIR, "glue")},
    )

    for m in mods:
        mdata.mod[m].obsm["X_glue"] = model.encode_data(m, mdata.mod[m])

    mdata.write(OUT_PATH)
    print(f"[OK] 保存整合结果：{OUT_PATH}")


if __name__ == "__main__":
    main()
