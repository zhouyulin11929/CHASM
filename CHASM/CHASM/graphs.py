# -*- coding: utf-8 -*-
"""图构建：Pearson 兜底、KG net 子图、LLM 图融合。

  - 有 LLM 图输入（外部已建好的 0-1 矩阵）时：与 KG（或 Pearson 兜底）按
    overwrite 语义融合（KG 为主，LLM 在 KG 为 0 处补边），GCN 用融合图、监督用 KG；
  - 无 LLM 图输入时：不融合，corr_llm = corr_kg（KG，或无 KG 时的 Pearson 兜底）；
  - 无 KG 时：用各模态表达量的 Pearson 相关构造块对角图，再 top-k 稀疏化作为兜底。
"""
import numpy as np
import pandas as pd
import torch
from scipy import sparse


def build_auto_kg(Y_dict, modalities):
    """用各模态表达量（均值中心化后）的 Pearson 相关构造块对角图（无 KG 时的兜底）。"""
    blocks = []
    for m in modalities:
        Y = Y_dict[m]
        Y = Y - Y.mean(0, keepdim=True)

        cov = Y.T @ Y / (Y.shape[0] - 1)
        std = Y.std(0) + 1e-6

        corr = cov / (std[:, None] * std[None, :])
        blocks.append(corr)

    return torch.block_diag(*blocks)


def topk_sparsify(mat: torch.Tensor, k: int, symmetric=True):
    """
    对每一行保留 top-k 最大值（按绝对值），其余置0。
    mat: [N, N]
    """
    N = mat.size(0)

    vals, idx = torch.topk(torch.abs(mat), k=k, dim=1)

    mask = torch.zeros_like(mat)
    mask.scatter_(1, idx, 1.0)

    mat_sparse = mat * mask

    if symmetric:
        mat_sparse = torch.maximum(mat_sparse, mat_sparse.T)

    return mat_sparse


def get_net_selected_from_varp(mdata, modalities, hvgs_by_mod, varp_key='net'):
    """
    从 mdata.varp[varp_key] 中抽取与 hvgs_by_mod 顺序一致的 N×N KG 子矩阵。
    无 KG 时返回 None；特征缺失仅告警（不报错），忠实于 base 行为。
    """
    if varp_key not in mdata.varp:
        print("[Warning] No net found")
        return None

    net_top = mdata.varp[varp_key]

    # ===== 构建映射 =====
    idx_map = {}

    if isinstance(mdata.var.index, pd.MultiIndex):
        for i, (mod, var) in enumerate(mdata.var.index):
            idx_map[(str(mod), str(var))] = i
    else:
        print("[Warning] var is not MultiIndex → building mapping manually")
        offset = 0
        for mod in modalities:
            var_names = mdata.mod[mod].var_names
            for i, v in enumerate(var_names):
                idx_map[(mod, str(v))] = offset + i
            offset += len(var_names)

    # ===== 提取索引 =====
    top_idx = []
    missing = []

    for m in modalities:
        for g in hvgs_by_mod[m]:
            key = (m, str(g))
            if key in idx_map:
                top_idx.append(idx_map[key])
            else:
                missing.append(key)

    if len(top_idx) == 0:
        raise RuntimeError("No overlap between HVG and net")

    if len(missing) > 0:
        print(f"[Warning] {len(missing)} features missing in net")

    top_idx = np.array(top_idx)

    sub = net_top[np.ix_(top_idx, top_idx)]
    if sparse.issparse(sub):
        sub = sub.toarray()

    net_sel = np.asarray(sub)
    net_sel = 0.5 * (net_sel + net_sel.T)

    return net_sel


def build_graphs(kg_matrix, Y_dict, modalities, feat_total, device,
                 llm_graph=None, topk_k=5):
    """
    构建 KG / LLM 融合图（或 Pearson 兜底图）。

    kg_matrix : np.ndarray or None
        预处理阶段已抽取的 KG 子矩阵（与特征顺序一致），无 KG 为 None。
    Y_dict : dict[mod] -> torch.Tensor
        各模态对齐后的表达矩阵，仅当 kg_matrix 为 None 时用于 Pearson 兜底。
    feat_total : int
        全局特征总数（各模态选中 HVG 数之和）。
    device : torch.device or str
    llm_graph : np.ndarray or torch.Tensor, optional
        外部构建的 LLM 语义图（假定为 [feat_total, feat_total] 的 0-1 矩阵，
        0-1 二值化 / 阈值化由外部完成，本函数不做阈值）。
        传入时与 corr_kg 按 overwrite 语义融合（KG 为主，LLM 在 KG 为 0 处补边）；
        为 None 时不融合，corr_llm = corr_kg。
    topk_k : int
        KG 缺失时 Pearson 兜底图的 top-k 稀疏化参数。

    返回：(corr_llm, corr_kg)
        - corr_llm：融合后用于 GCN 传播的图；
        - corr_kg：纯 KG（或无 KG 时的 Pearson 兜底），用作图结构监督目标。
    """
    if kg_matrix is not None:
        corr_kg = torch.tensor(kg_matrix, dtype=torch.float32).to(device)
    else:
        corr_kg = build_auto_kg(Y_dict, modalities).to(device)
        # ⭐ top-k 稀疏化（base 的关键步骤）
        corr_kg = topk_sparsify(corr_kg, k=topk_k)

    if llm_graph is None:
        corr_llm = corr_kg.clone()
    else:
        llm = torch.as_tensor(llm_graph, dtype=torch.float32, device=device)
        if llm.shape != (feat_total, feat_total):
            raise ValueError(
                f"llm_graph 形状应为 ({feat_total}, {feat_total})，实际为 {tuple(llm.shape)}。"
            )
        # 融合：KG 为主，LLM 仅在 KG 为 0 且 LLM 有边（>0）处补边（输入假定为 0-1）
        corr_llm = torch.where((corr_kg == 0) & (llm > 0), llm, corr_kg)

    return corr_llm, corr_kg
