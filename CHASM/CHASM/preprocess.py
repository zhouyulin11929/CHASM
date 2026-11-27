# -*- coding: utf-8 -*-
"""数据层：特征选择、预处理、batch、Dataset/collate、is_count 检测。

  - HVG 用 seurat_v3 + span 循环（失败回退 fallback_flavor）；
  - 非 count 模态预处理仅做 log1p（不做 normalize_total）；count 模态做 normalize_total + log1p；
    两种模态随后均做 sc.pp.scale(max_value=10)；
  - likelihood 为二元自动判定（is_count -> ZINB，否则 ZILN）。
"""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

import anndata as ad
import scanpy as sc
import muon as mu
from scipy import sparse

from .config import process_config
from .graphs import get_net_selected_from_varp


# ===================== 输入解析 / is_count 检测 =====================
def parse_input(data):
    """
    解析输入为 MuData。

    返回：(mdata, modalities)
    """
    if isinstance(data, mu.MuData):
        mdata = data
        modalities = list(mdata.mod.keys())
    elif isinstance(data, ad.AnnData):
        mdata = mu.MuData({"rna": data})
        modalities = ["rna"]
    else:
        raise ValueError("Input must be AnnData or MuData")

    return mdata, modalities


def is_count_data(X):
    """判断表达矩阵是否为整数计数数据。"""
    if hasattr(X, "toarray"):
        X = X.toarray()
    return np.all(X >= 0) and np.allclose(X, np.round(X))


# ===================== HVG 相关 =====================
def select_hvgs(
        adata,
        max_genes=2000,
        batch_key='batch',
        min_cells=3,
        small_batch_min_cells=50,
        spans=(0.3, 0.6, 0.9),
        fallback_flavor="cell_ranger",
):
    """
    在 AnnData 上选择 HVG：
      - 过滤低表达基因；
      - seurat_v3 + span 循环（失败回退 fallback_flavor）；
      - 支持 batch-aware HVG（自动删除过小 batch，无 batch 时 fallback 到 global HVG）。
    返回：(adata_hvg, mask)
    """
    ad = adata.copy()

    # ===== 1. 过滤低表达基因 =====
    if min_cells is not None and min_cells > 0:
        sc.pp.filter_genes(ad, min_cells=min_cells)

    # ===== 2. 判断 batch =====
    use_batch = False

    if batch_key in ad.obs.columns:
        # 数字/任意类型 batch -> 字符串 -> 分类（scanpy HVG 的 batch_key 需要 categorical dtype）
        ad.obs[batch_key] = ad.obs[batch_key].astype(str).astype('category')

        counts = ad.obs[batch_key].value_counts()
        small_batches = counts[counts < small_batch_min_cells].index.tolist()

        if len(small_batches) > 0:
            ad = ad[~ad.obs[batch_key].isin(small_batches)].copy()

        if ad.n_obs == 0:
            raise ValueError("所有 batch 太小，无法计算 HVG")

        if ad.obs[batch_key].nunique() > 1:
            use_batch = True
    else:
        print(f"[Info] No '{batch_key}' in this modality → using global HVG")

    # ===== 3. HVG 选择 =====
    hvg_done = False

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
        except Exception:
            continue

    # ===== fallback =====
    if not hvg_done:
        hv = sc.pp.highly_variable_genes(
            ad,
            flavor=fallback_flavor,
            batch_key=batch_key if use_batch else None,
            n_top_genes=min(max_genes, ad.n_vars),
            inplace=False,
        )
        ad.var["highly_variable"] = hv["highly_variable"].values

    # ===== 4. 取 HVG =====
    mask = ad.var["highly_variable"].values

    if mask.sum() == 0:
        raise RuntimeError("没有选出任何 HVG")

    ad_hvg = ad[:, mask].copy()

    return ad_hvg, mask


def _get_net_involved_indices_from_varp(mdata, varp_key='net'):
    """
    从 mdata.varp['net']（稀疏或稠密邻接/相似度矩阵）中找出参与过边的特征（度>0）。
    返回：全局变量索引的一维 np.ndarray（升序且唯一）
    """
    if varp_key not in mdata.varp:
        return np.array([], dtype=int)

    A = mdata.varp[varp_key]
    if sparse.issparse(A):
        deg = np.asarray((A != 0).sum(axis=0)).ravel() + np.asarray((A != 0).sum(axis=1)).ravel()
    else:
        A = np.asarray(A)
        deg = (A != 0).sum(axis=0) + (A != 0).sum(axis=1)
    idx = np.where(deg > 0)[0]
    return np.unique(idx)


def _map_modality_vars_to_global_indices(mdata, mod_name):
    """将某模态的 var_names 映射到 mdata 顶层 var_names 的索引。"""
    global_indexer = mdata.var_names.get_indexer(mdata.mod[mod_name].var_names)
    if np.any(global_indexer < 0):
        global_indexer = global_indexer[global_indexer >= 0]
    return global_indexer


def select_hvgs_mudata(
        mdata: mu.MuData,
        modal_min=2000,
        batch_key='batch',
        ann_max_genes=2000,
        min_cells=3,
        small_batch_min_cells=50,
        spans=(0.3, 0.6, 0.9),
        fallback_flavor="cell_ranger",
        varp_key='net',
):
    """
    在 MuData 上做跨模态特征选择与预处理：

    1) 优先保留 mdata.varp['net'] 涉及的特征（按模态切分）
    2) 若不足 modal_min，则用各模态 HVG 补齐
    3) 构建两个对象：
       - m_sel: 仅筛选后的原始数据，用于相关性计算和重构损失
       - m_proc: 在 m_sel 基础上预处理后的数据，用作模型输入
       - preprocess_info: dict[mod] -> {"is_count": bool, "likelihood": str}

    预处理规则（忠实 base）：
      - count 模态：normalize_total(1e4) + log1p
      - 非 count 模态：仅 log1p
    """
    net_global_idx = _get_net_involved_indices_from_varp(mdata, varp_key=varp_key)

    sel_masks = {}
    hv_dict = {}

    # 1. 每个模态先做 HVG 排序
    for mod in mdata.mod.keys():
        ad = mdata.mod[mod]
        ad_hvg, _ = select_hvgs(
            ad,
            max_genes=ann_max_genes,
            batch_key=batch_key,
            min_cells=min_cells,
            small_batch_min_cells=small_batch_min_cells,
            spans=spans,
            fallback_flavor=fallback_flavor,
        )
        hv_dict[mod] = ad_hvg.var_names.tolist()

    # 2. 构建每个模态的筛选 mask
    for mod in mdata.mod.keys():
        ad = mdata.mod[mod]
        n_vars = ad.n_vars
        mask = np.zeros(n_vars, dtype=bool)

        mod2glob = _map_modality_vars_to_global_indices(mdata, mod)
        net_in_mod_glob = np.intersect1d(mod2glob, net_global_idx, assume_unique=False)

        if net_in_mod_glob.size > 0:
            inv_map = {g: i for i, g in enumerate(mod2glob)}
            local_idx = [inv_map[g] for g in net_in_mod_glob if g in inv_map]
            mask[np.array(local_idx, dtype=int)] = True

        if mask.sum() < modal_min:
            need = modal_min - mask.sum()
            hv_names = hv_dict[mod]
            already = set(ad.var_names[mask])
            to_add = [g for g in hv_names if g not in already]

            if len(to_add) == 0 and mask.sum() == 0:
                take = min(modal_min, n_vars)
                mask[:take] = True
            else:
                add_names = to_add[:need]
                if len(add_names) > 0:
                    add_pos = ad.var_names.get_indexer(add_names)
                    add_pos = add_pos[add_pos >= 0]
                    mask[add_pos] = True

        sel_masks[mod] = mask

    # 3. m_sel：筛选后的原始数据
    m_sel = mu.MuData(
        {mod: mdata.mod[mod][:, sel_masks[mod]].copy() for mod in mdata.mod.keys()}
    )

    # 4. 同步顶层 varp["net"] 子图
    if varp_key in mdata.varp:
        sel_glob = []
        for mod in mdata.mod.keys():
            mod2glob = _map_modality_vars_to_global_indices(mdata, mod)
            loc_idx = np.where(sel_masks[mod])[0]
            sel_glob.append(mod2glob[loc_idx])
        sel_glob = np.concatenate(sel_glob) if len(sel_glob) > 0 else np.array([], dtype=int)

        A = mdata.varp[varp_key]
        if sparse.issparse(A):
            A_sub = A.tocsr()[sel_glob, :][:, sel_glob].tocsr()
        else:
            A_sub = np.asarray(A)[np.ix_(sel_glob, sel_glob)]
        m_sel.varp[varp_key] = A_sub

    # 5. m_proc：在 m_sel 基础上做预处理，作为模型输入
    m_proc = m_sel.copy()
    preprocess_info = {}

    for mod in m_proc.mod.keys():
        ad = m_proc.mod[mod]
        is_count = is_count_data(ad.X)

        if is_count:
            likelihood = "ZINB"
        else:
            likelihood = "ZILN"

        preprocess_info[mod] = {
            "is_count": is_count,
            "likelihood": likelihood,
        }

        X_new = ad.X.copy()
        if hasattr(X_new, "tocsr"):
            X_new = X_new.tocsr(copy=True)

        if batch_key in ad.obs.columns:
            for b in ad.obs[batch_key].unique():
                idx = np.where(ad.obs[batch_key].values == b)[0]
                sub = ad[idx, :].copy()

                if is_count:
                    sc.pp.normalize_total(sub, target_sum=1e4)
                    sc.pp.log1p(sub)
                else:
                    if sparse.issparse(sub.X):
                        sub.X.data = np.log1p(sub.X.data)
                    else:
                        sub.X = np.log1p(sub.X)
                sc.pp.scale(sub, max_value=10)

                X_new[idx, :] = sub.X
            ad.X = X_new
        else:
            if is_count:
                sc.pp.normalize_total(ad, target_sum=1e4)
                sc.pp.log1p(ad)
            else:
                if sparse.issparse(ad.X):
                    ad.X.data = np.log1p(ad.X.data)
                else:
                    ad.X = np.log1p(ad.X)
            sc.pp.scale(ad, max_value=10)

    return m_sel, m_proc, sel_masks, preprocess_info


# ===================== 对齐 / batch =====================
def align_to_all(obs_names_mod, X_mod, all_names):
    """
    将某模态的表达矩阵对齐到全局 cell 顺序 all_names，
    返回对齐后的矩阵 + mask（该 cell 是否在该模态中存在）。
    """
    obs_to_idx = {k: i for i, k in enumerate(obs_names_mod)}
    idxs = [obs_to_idx.get(x, -1) for x in all_names]
    mask = torch.tensor([i >= 0 for i in idxs], dtype=torch.bool)
    valid = [i for i in idxs if i >= 0]
    Fd = X_mod.shape[1]
    X_aligned = torch.zeros((len(all_names), Fd), dtype=torch.float32)
    if len(valid) > 0:
        X_aligned[mask] = X_mod[valid]
    return X_aligned, mask


def get_batch_labels(m_proc, modalities, batch_key, all_obs):
    """
    获取对齐到 all_obs 的 batch 标签（字符串 pd.Series）。

    合并策略（与 CHASM 同源，保持一致）：
      将所有模态的 batch 列 join 到一起，用 combine_first 逐列填补——
      每个细胞只要在任一模态中出现，就能从该模态拿到 batch 标签。
      这对 mosaic 数据至关重要（不同模态覆盖不同批次的细胞）。
      全部模态都没有 batch 列时返回单 batch 'batch0'。

    注意：MuData 顶层 obs 若有 batch 列，它本身也是从各模态合并来的，
    但可能在部分版本中行为不一致；此处统一从各模态 obs 合并，更可靠。
    """
    batch_dfs = []
    for m in modalities:
        ad = m_proc.mod[m]
        if batch_key in ad.obs.columns:
            df = ad.obs[[batch_key]].astype(str).copy()
            df.columns = [f'batch_{m}']
            batch_dfs.append(df)

    if len(batch_dfs) > 0:
        print(f"[Info] Merging batch from {len(batch_dfs)} modality(ies)")
        batch_df = pd.DataFrame(index=all_obs)
        for df in batch_dfs:
            batch_df = batch_df.join(df, how='left')

        cols = batch_df.columns.to_list()
        batch = batch_df[cols[0]].copy()
        for c in cols[1:]:
            batch = batch.combine_first(batch_df[c])

        if batch.isnull().any():
            raise ValueError("存在样本在所有模态中都没有 batch 信息！")

        return batch

    print("[Warning] No batch found → using single batch")
    return pd.Series(["batch0"] * len(all_obs), index=all_obs)


def build_inputs(m_proc, m_sel, modalities, batch_key='batch'):
    """
    构建 X_dict / Y_dict / mask_dict / batch_idx，以及对齐后的各项元信息。

    返回 dict：
        X/Y/mask_dict, batch_idx_all, num_batches, batch(pd.Series),
        feat_dims, feat_total, hvgs_by_mod, feature_names, slices,
        modalities_labels
    """
    X_dict, Y_dict, mask_dict = {}, {}, {}

    all_obs = m_proc.obs_names.to_list()

    feat_dims = {}
    feature_names = []
    hvgs_by_mod = {}

    for m in modalities:
        proc = m_proc.mod[m]
        raw = m_sel.mod[m]

        var_names = raw.var_names.to_list()
        hvgs_by_mod[m] = var_names

        Xp = proc.X.toarray() if hasattr(proc.X, "toarray") else proc.X
        Xc = raw.X.toarray() if hasattr(raw.X, "toarray") else raw.X

        Xp = torch.tensor(Xp, dtype=torch.float32)
        Xc = torch.tensor(Xc, dtype=torch.float32)

        X_align, mask = align_to_all(proc.obs_names, Xp, all_obs)
        Y_align, _ = align_to_all(raw.obs_names, Xc, all_obs)

        X_dict[m] = X_align
        Y_dict[m] = Y_align
        mask_dict[m] = mask

        feat_dims[m] = X_align.shape[1]
        feature_names.extend(var_names)

    # ===== batch：原始标签（字符串）+ codes =====
    batch_labels = get_batch_labels(m_proc, modalities, batch_key, all_obs)
    batch_cat = batch_labels.astype('category')
    num_batches = len(batch_cat.cat.categories)
    batch_idx_all = torch.tensor(batch_cat.cat.codes.values, dtype=torch.long)
    # batch pd.Series（字符串标签，对齐到 all_obs，供建图 / 插补 / 评估使用）
    batch = batch_labels

    feat_total = sum(feat_dims.values())
    N = feat_total
    slices = {}
    modalities_labels = torch.zeros(N, dtype=torch.long)
    start = 0
    for i, m in enumerate(modalities):
        end = start + feat_dims[m]
        slices[m] = (start, end)
        modalities_labels[start:end] = i
        start = end
    assert start == N

    return dict(
        X_dict=X_dict, Y_dict=Y_dict, mask_dict=mask_dict,
        batch_idx_all=batch_idx_all, num_batches=num_batches, batch=batch,
        feat_dims=feat_dims, feat_total=feat_total,
        hvgs_by_mod=hvgs_by_mod, feature_names=feature_names, slices=slices,
        modalities_labels=modalities_labels,
    )


# ===================== Dataset / collate =====================
class MultiOmicsDataset(Dataset):
    def __init__(self, X_dict, Y_dict, mask_dict, batch_idx):
        self.modalities = list(X_dict.keys())
        self.X = {m: X_dict[m] for m in self.modalities}
        self.Y = {m: Y_dict[m] for m in self.modalities}
        self.M = {m: mask_dict[m] for m in self.modalities}
        self.batch_idx = batch_idx
        self.n = batch_idx.shape[0]

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        Xi = {m: self.X[m][i] for m in self.modalities}
        Yi = {m: self.Y[m][i] for m in self.modalities}
        Mi = {m: self.M[m][i] for m in self.modalities}

        return Xi, Yi, self.batch_idx[i], Mi, i


def collate_fn(batch):
    Xb, Yb, Mb = {}, {}, {}
    modalities = list(batch[0][0].keys())

    for m in modalities:
        Xb[m] = torch.stack([b[0][m] for b in batch], dim=0)
        Yb[m] = torch.stack([b[1][m] for b in batch], dim=0)
        Mb[m] = torch.stack([b[3][m] for b in batch], dim=0)

    batch_idx = torch.stack([b[2] for b in batch], dim=0)
    idx = torch.tensor([b[4] for b in batch], dtype=torch.long)

    return Xb, Yb, batch_idx, Mb, idx


def infer_diag_integration_from_masks(M_all, modalities):
    """
    如果对所有细胞 i，sum_m 1_{cell i 在模态 m 中存在} <= 1，
    则认为是“每个样本只有一种模态”（对角整合），否则为非对角。
    """
    masks = [M_all[m].to(torch.int32) for m in modalities]
    stacked = torch.stack(masks, dim=1)  # [n_cells, num_modalities]
    per_cell_mods = stacked.sum(dim=1)
    diag_flag = bool((per_cell_mods <= 1).all().item())
    return diag_flag


def compute_batch_mod_has_data(mask_dict, batch_idx_all, num_batches, modalities):
    """计算每个 (batch, modality) 是否有数据（马赛克用）。"""
    batch_mod_has_data = {}
    for m in modalities:
        present = torch.zeros(num_batches, dtype=torch.bool)
        mask_m = mask_dict[m]  # [n_cells]
        for g in range(num_batches):
            idx_g = (batch_idx_all == g)
            present[g] = bool((idx_g & mask_m).any())
        batch_mod_has_data[m] = present
    return batch_mod_has_data


# ===================== 预处理编排 / 容器 =====================
class PreprocessedData:
    """数据预处理结果容器，作为 CHASM 主构造函数的输入。

    字段
    ----
    config : 配置对象（process_config 结果）
    batch_key : str
    modalities : list[str]
    sel_masks : dict[mod] -> Bool 掩码
    preprocess_info : dict[mod] -> {"is_count": bool, "likelihood": str}
    diag_flag : bool
    batch_mod_has_data : dict[mod] -> tensor
    in_data : dict
        build_inputs 返回的完整字典（X/Y/mask_dict、feat_dims、hvgs_by_mod、
        feature_names、modalities_labels、num_batches 等）。
    kg_matrix : np.ndarray or None
        预抽取的 KG 子矩阵（对应筛选后的特征顺序），无 KG 时为 None。
    obs_names : pd.Index
    """

    def __init__(self, config, batch_key, modalities, sel_masks, preprocess_info,
                 diag_flag, batch_mod_has_data, in_data, kg_matrix,
                 obs_names):
        self.config = config
        self.batch_key = batch_key
        self.modalities = modalities
        self.sel_masks = sel_masks
        self.preprocess_info = preprocess_info
        self.diag_flag = diag_flag
        self.batch_mod_has_data = batch_mod_has_data
        self.in_data = in_data
        self.kg_matrix = kg_matrix
        self.obs_names = obs_names


def preprocess(mdata, config=None, batch_key='batch'):
    """
    对 MuData 做完整的特征选择与输入构建，返回 PreprocessedData 容器。

    处理流程：输入解析 -> 特征选择(HVG/KG) -> is_count 检测(likelihood) ->
    构建输入 -> 对角整合判定 -> batch-模态数据矩阵 -> 预抽取 KG 图矩阵。

    Parameters
    ----------
    mdata : MuData or AnnData
        原始多模态数据对象。AnnData 会被包成 {'rna': data}。
    config : dict, optional
        分层嵌套配置 dict，未给出的取默认值。
    batch_key : str, optional
        obs 中保存批次信息的列名，默认 'batch'。

    Returns
    -------
    PreprocessedData
    """
    cfg = process_config(config)
    c = cfg

    # 输入解析
    mdata, modalities = parse_input(mdata)

    mdata = mdata.copy()

    # 特征选择 + 预处理
    m_sel, m_proc, sel_masks, preprocess_info = select_hvgs_mudata(
        mdata,
        modal_min=c.preprocess.modal_min, batch_key=batch_key,
        ann_max_genes=c.preprocess.ann_max_genes,
        min_cells=c.preprocess.min_cells,
        small_batch_min_cells=c.preprocess.small_batch_min_cells,
        spans=c.preprocess.spans, fallback_flavor=c.preprocess.fallback_flavor,
        varp_key=c.preprocess.varp_key,
    )

    # 构建输入
    in_data = build_inputs(
        m_proc, m_sel, modalities,
        batch_key=batch_key,
    )
    mask_dict, batch_idx_all = in_data["mask_dict"], in_data["batch_idx_all"]

    # 对角整合 / batch-模态数据矩阵
    diag_flag = infer_diag_integration_from_masks(mask_dict, modalities)
    batch_mod_has_data = compute_batch_mod_has_data(
        mask_dict, batch_idx_all, in_data["num_batches"], modalities,
    )

    # 预抽取 KG 图矩阵（供建图使用，CHASM 不再需要原始 mdata）
    kg_matrix = get_net_selected_from_varp(
        mdata, modalities, in_data["hvgs_by_mod"], varp_key=c.preprocess.varp_key,
    )

    return PreprocessedData(
        config=cfg, batch_key=batch_key, modalities=modalities,
        sel_masks=sel_masks, preprocess_info=preprocess_info,
        diag_flag=diag_flag, batch_mod_has_data=batch_mod_has_data,
        in_data=in_data, kg_matrix=kg_matrix,
        obs_names=mdata.obs_names,
    )
