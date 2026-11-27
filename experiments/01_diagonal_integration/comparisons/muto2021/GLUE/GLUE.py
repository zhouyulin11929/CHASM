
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
H5MU_PATH = os.path.expanduser(str(__import__("pathlib").Path(__import__("os").environ["MOSAIC_ROOT"]) / "data/muto2021/data_hvg.h5mu"))       # ← 替换为你的 h5mu 路径
BATCH_KEY = "batch5"                 # 你的 mdata.obs 有该列
INPUT_KEY_ATAC = "lsi_pca"          # 复用已存在的 obsm（atac）
INPUT_KEY_MET  = "lsi_pca"          # 复用已存在的 obsm（met）
INPUT_KEY_RNA  = "X_pca"            # 训练前会在 obsm 写入该键（rna 的 PCA 结果）

# 模型分布（如需调整请按你的数据实际分布修改）
dist_rna  = "NB"         # RNA：负二项（计数）
dist_atac = "NB"  # ATAC：可及性近似二元
dist_met  = "Gaussian"   # 甲基化：连续（0-1/比例）

# 训练参数（可按资源/数据量调整）
MAX_EPOCHS = 200
# SEED supplied by REP_SEED
#DEVICES = torch.device("cuda:0")        # "cpu" 或 "0", "0,1" 等



# ----------------------------
# Helper: build guidance graph
# ----------------------------
def build_guidance_graph_from_varp_net(mdata) -> nx.Graph:
    """
    将 mdata.varp['net'] 转换为 scGLUE 所需的 guidance graph（networkx.Graph）
    支持两种常见形态：
      1) 边表（pandas.DataFrame），包含列 ['source','target']，可选 ['weight']
      2) 稀疏邻接矩阵（scipy.sparse），配合 mdata.var_names 的统一索引
    注意：节点名需与各模态 .var.index 对齐（rna/atac/met 的特征名）。
    """
    if "net" not in mdata.varp:
        raise ValueError("mdata.varp 中未找到 'net'。请确认 MuData.varp['net'] 是否存在。")

    net_obj = mdata.varp["net"]
    if isinstance(net_obj, pd.DataFrame):
        required = {"source", "target"}
        if not required.issubset(set(net_obj.columns)):
            raise ValueError("varp['net'] 为 DataFrame，但缺少必要列：'source','target'。")

        df = net_obj.copy()

        # 若有 sign 列，转成权重（+1 / -1）
        if "weight" not in df.columns and "sign" in df.columns:
            df["weight"] = df["sign"].map({"+": 1.0, "-": -1.0}).fillna(0.0)

        # 若既没有 weight 也没有 sign，给一个默认权重 1.0
        if "weight" not in df.columns:
            df["weight"] = 1.0

        # 删掉权重为 0 的边（scGLUE 不需要 0 权边）
        df = df[df["weight"] != 0]

        G = nx.Graph()
        G.add_weighted_edges_from(df[["source", "target", "weight"]].itertuples(index=False, name=None))
        return G

    if sp.issparse(net_obj):
        G = nx.from_scipy_sparse_array(net_obj)  # 会自动带 'weight'（矩阵值）
        mapping = {i: name for i, name in enumerate(list(mdata.var_names))}
        G = nx.relabel_nodes(G, mapping)
        return G

    raise ValueError("不支持的 varp['net'] 类型。")


# ----------------------------
# Helper: (re)compute RNA PCA if needed
# ----------------------------
def ensure_rna_pca(rna, n_top_genes=2000, n_pcs=50, seed=SEED):
    """
    若 rna 未准备 PCA，则执行标准流程：
      normalize_total -> log1p -> highly_variable_genes(保留已有标记) -> scale(optional) -> PCA
    最终将 PCA 写入 rna.obsm['X_pca']，并重命名到 INPUT_KEY_RNA
    """
    # 如果已经有 PCA，就直接使用
    if "X_pca" in rna.obsm:
        rna.obsm[INPUT_KEY_RNA] = rna.obsm["X_pca"]
        return

    # 若有 raw 计数建议使用 raw
    X_is_counts = True  # 这里默认 RNA 是计数矩阵；若已是 log1p 可改为 False
    if X_is_counts:
        sc.pp.normalize_total(rna, target_sum=1e4)
        sc.pp.log1p(rna)

    # 若已有 highly_variable 列就不重复筛选；否则做一遍
    if "highly_variable" not in rna.var.columns:
        sc.pp.highly_variable_genes(rna, n_top_genes=n_top_genes, flavor="seurat_v3")
    # 仅用高变基因做 PCA（这与 scGLUE 教程一致）
    rna_tmp = rna[:, rna.var["highly_variable"].values].copy()
    sc.pp.scale(rna_tmp, max_value=10)
    sc.tl.pca(rna_tmp, n_comps=n_pcs, random_state=seed)
    # 将 PCA 写回完整对象
    rna.obsm["X_pca"] = np.zeros((rna.n_obs, n_pcs))
    rna.obsm["X_pca"][:, :] = 0.0
    rna.obsm["X_pca"][..., :] = rna_tmp.obsm["X_pca"]
    rna.obsm[INPUT_KEY_RNA] = rna.obsm["X_pca"]


# ----------------------------
# (Optional) compute LSI for ATAC/MET if you don't have it
# ----------------------------
def ensure_mod_lsi(adata, key="lsi_pca", n_components=50, seed=SEED):
    """
    若 ATAC/MET 没有 obsm[key]，可以用一个简化版 TF-IDF + SVD 得到 LSI。
    如果你已经有 obsm['lsi_pca']（你有），这个函数不会改动。
    """
    if key in adata.obsm:
        return
    X = adata.X.tocsr() if sp.issparse(adata.X) else sp.csr_matrix(adata.X)
    # TF
    tf = X.multiply(1 / (np.asarray(X.sum(axis=1)).flatten() + 1e-9)[:, None])
    # IDF
    df = np.asarray((X > 0).sum(axis=0)).flatten()
    idf = np.log((1 + X.shape[0]) / (1 + df)) + 1.0
    tfidf = tf.multiply(idf)

    # SVD
    from sklearn.decomposition import TruncatedSVD
    svd = TruncatedSVD(n_components=n_components, random_state=seed)
    lsi = svd.fit_transform(tfidf)
    adata.obsm[key] = lsi
def mark_hvf_by_variance(adata, n_top=2000, use_layer="counts"):
    """
    通用高变标记：按特征方差由高到低取前 n_top，写入 adata.var['highly_variable']。
    - 优先用 counts 层；没有就用 X。
    - 稀疏矩阵下用 E[X^2]-E[X]^2 算方差，避免密集化。
    """
    if "highly_variable" in adata.var:   # 已有就不覆盖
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
    top_idx = np.argpartition(-var, kth=k-1)[:k]
    hv = np.zeros(X.shape[1], dtype=bool)
    hv[top_idx] = True
    adata.var["highly_variable"] = hv

# ----------------------------
# Main
# ----------------------------
def main():
    np.random.seed(SEED)

    # 1) 读取 MuData
    mdata = md.read(H5MU_PATH)
    rna  = mdata.mod["rna"].copy()
    atac = mdata.mod["atac"].copy()
    #met  = mdata.mod["met"].copy()

    def ensure_counts_layer(adata):
        if "counts" not in adata.layers:
            # 稀疏/稠密都可，注意要复制
            adata.layers["counts"] = adata.X.copy()

    # 读取后立刻给三模态补 counts 层
    ensure_counts_layer(rna)
    ensure_counts_layer(atac)
    #ensure_counts_layer(met)

    # 清理上游残留的 leiden 列：scglue 平衡权重估计会重新聚类并写 obs['leiden']，
    # 旧标签(categorical)会与内部聚类标签不一致，导致 KeyError: ... not in index
    for a in (rna, atac):
        if "leiden" in a.obs:
            a.obs = a.obs.drop(columns="leiden")
    # 2) 准备输入表示
    # RNA：确保有 PCA（或直接使用你已有的 obsm['lsi_pca'] 替代，但 RNA 常规建议 PCA）
    ensure_rna_pca(rna, n_top_genes=2000, n_pcs=50, seed=SEED)

    # ATAC / MET：若已存在 obsm['lsi_pca'] 就直接用；否则可用 ensure_mod_lsi 计算
    ensure_mod_lsi(atac, key=INPUT_KEY_ATAC)
    #ensure_mod_lsi(met,  key=INPUT_KEY_MET)
    mark_hvf_by_variance(atac, n_top=2000, use_layer="counts")
    #mark_hvf_by_variance(met, n_top=2000, use_layer="counts")
    # 3) 构建指导图（guidance graph）
    G = build_guidance_graph_from_varp_net(mdata)

    def ensure_weight_or_sign(G: nx.Graph) -> nx.Graph:
        for u, v, data in G.edges(data=True):
            if "weight" in data:
                # 同步一个 sign（可选）
                data.setdefault("sign", 1 if data["weight"] >= 0 else -1)
            elif "sign" in data:
                s = data["sign"]
                if isinstance(s, str):
                    s = 1.0 if s in {"+", "pos", "positive"} else -1.0
                data["weight"] = float(s)
            else:
                data["weight"] = 1.0  # 默认正相关
                data["sign"] = 1
        # 移除 0 权重边（没意义且可能触发后续问题）
        G.remove_edges_from([(u, v) for u, v, d in G.edges(data=True) if float(d.get("weight", 0)) == 0.0])
        return G

    G = ensure_weight_or_sign(G)
    # 4) 为每个模态配置数据集（指定分布、批次键、使用的表示等）
    #    注意 use_rep 参数用于告诉 scGLUE 使用哪个 obsm 作为输入表征。
    configure_dataset(
    rna, "NB", use_highly_variable=True,
    use_layer="counts", use_rep="X_pca"
    )
    configure_dataset(
    atac, "NB", use_highly_variable=True,
    use_rep="lsi_pca"
    )
    # configure_dataset(
    # met, "NB", use_highly_variable=True,
    # use_rep="lsi_pca"
    # )
    guidance_hvf = G.subgraph(chain(
        rna.var.query("highly_variable").index,
        atac.var.query("highly_variable").index
        #met.var.query("highly_variable").index
    )).copy()
    # 5) 训练 scGLUE
    model = fit_SCGLUE(
        {"rna": rna, "atac": atac}, guidance_hvf,
        init_kws={"random_seed": SEED}, fit_kws={"directory": os.path.join(REP_DIR, "glue")}
    )

    # 6) 导出潜在嵌入到各自 AnnData（统一命名 'X_glue'）
    #    大多数版本会在 fit 后自动写入 .obsm['X_glue']；
    #    若你的版本没有自动写入，可用 model.encode_data(adata) 获取再手动赋值。

    rna.obsm["X_glue"]  = model.encode_data("rna",rna)
    atac.obsm["X_glue"] = model.encode_data("atac",atac)
    #met.obsm["X_glue"]  = model.encode_data("met",met)

    # 7) 写回 MuData（两种选择）
    # 方案 A：分别放回各模态
    mdata.mod["rna"].obsm["X_glue"]  = rna.obsm["X_glue"]
    mdata.mod["atac"].obsm["X_glue"] = atac.obsm["X_glue"]
    #mdata.mod["met"].obsm["X_glue"]  = met.obsm["X_glue"]

    # 方案 B：构造一个合并视图（将各模态的 X_glue 按观测对齐合到 mdata.obsm['glue']）
    # 这里以“存在于各自模态的细胞”为准，不做跨模态拼接；你也可以只选一种模态的嵌入作为全局表示。
    # 下面示例选择 RNA 的 X_glue 作为“全局嵌入”（如果 RNA 覆盖细胞最多，这通常是合理的）：
    # mdata.obsm["glue"] = np.zeros((mdata.n_obs, rna.obsm["X_glue"].shape[1]))
    # # 将 mdata.obs_names 与 rna.obs_names 对齐后填充
    # rna_indexer = mdata.obs_names.get_indexer_for(rna.obs_names)
    # valid = rna_indexer >= 0
    # mdata.obsm["glue"][rna_indexer[valid], :] = rna.obsm["X_glue"][valid, :]

    # 8) 下游：邻接 / UMAP / 聚类（基于 mdata.obsm['glue']）
    # sc.pp.neighbors(mdata, use_rep="glue")
    # sc.tl.umap(mdata)
    # sc.tl.leiden(mdata, key_added="leiden_0.5", resolution=0.5)

    # 9) 保存
    OUT_PATH = os.path.join(REP_DIR, 'glue.h5mu')
    mdata.write(OUT_PATH)
    print(f"[OK] 保存整合结果：{OUT_PATH}")
    print(" - 统一潜在：mdata.obsm['glue']")
    print(" - 各模态潜在：mdata.mod['rna'/'atac'/'met'].obsm['X_glue']")
    print(" - UMAP：mdata.obsm['X_umap']，聚类：mdata.obs['leiden_0.5']")


if __name__ == "__main__":
    main()
