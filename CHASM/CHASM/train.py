# -*- coding: utf-8 -*-
"""训练与推理。

  - 训练损失权重默认全为 1（可通过 config.loss 覆盖）；
  - batch 仿射偏移 warmup（前 warmup_fraction 轮线性 0→1）；
  - infer_reconstruction：返回各模态重构均值；
  - infer_predict_target_modality：遮蔽目标模态后前向，返回 recon/raw/mask/idx。
"""
import numpy as np
import torch
from torch.utils.data import DataLoader

from .preprocess import collate_fn
from .utils import default_device
from .masking import sample_panels, sample_modality_masks


def train_chasm(model, dataset, corr_llm, corr_kg, config,
                epochs=300, batch_size=256, learning_rate=5e-4,
                device=None, warmup_fraction=0.3):
    """
    训练主循环，返回 (train_losses, train_kls, model, optimizer)。

    config : 配置对象（CHASM.config.process_config 返回值）
        需包含损失权重 loss.w_rec / loss.w_kl / loss.w_adv / loss.w_graph /
        loss.w_klgcn / loss.w_klr。
    """
    device = device or default_device()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    model.to(device)

    corr_llm = corr_llm.to(device)
    corr_kg = corr_kg.to(device)

    train_losses, train_kls = [], []
    warm = int(warmup_fraction * epochs)

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        epoch_kl = 0.0

        if epoch < warm:
            scale = epoch / max(warm - 1, 1)
        else:
            scale = 1.0
        model.set_delta_scale(scale)

        for Xb, Yb, bidx, Mb, _ in loader:
            Xb = {m: Xb[m].to(device) for m in Xb}
            Yb = {m: Yb[m].to(device) for m in Yb}
            Mb = {m: Mb[m].to(device) for m in Mb}
            bidx = bidx.to(device)

            optimizer.zero_grad()

            # 训练恒为逐 batch 偏移（use_batch_shift=True），不受 config 影响
            panels = sample_panels(Yb, config.masking, model.masking_modalities) if config.masking.enabled else None
            input_masks = sample_modality_masks(Mb) if config.modality_masking.enabled else Mb
            out = model(Xb, Yb, bidx, corr_llm, corr_kg, input_masks,
                        use_batch_shift=True, feature_masks=panels,
                        target_masks=Mb if config.modality_masking.enabled else None)

            rec, kl, adv, graph_recon, kl_gcn, klr = model.compute_loss(bidx, out)

            loss = (config.loss.w_rec * rec + config.loss.w_kl * kl + config.loss.w_adv * adv
                    + config.loss.w_graph * graph_recon + config.loss.w_klgcn * kl_gcn
                    + config.loss.w_klr * klr)
            loss.backward()
            optimizer.step()
            if panels is not None and any(
                    input_masks[m].any() and (~panel).any() for m, panel in panels.items()):
                model.feature_mask_training_steps.add_(1)

            epoch_loss += float(loss.item())
            epoch_kl += float(kl.item())

        avg_loss = epoch_loss / max(1, len(loader))
        avg_kl = epoch_kl / max(1, len(loader))
        train_losses.append(avg_loss)
        train_kls.append(avg_kl)
        print(f"[Train] Epoch {epoch + 1}/{epochs} | loss: {avg_loss:.4f} | kl: {avg_kl:.4f}")

    return train_losses, train_kls, model, optimizer


def _get_modalities(dataset, model):
    """从 dataset 或 model 获取模态列表（兼容 Subset）。"""
    if hasattr(dataset, "dataset"):
        return dataset.dataset.modalities
    if hasattr(dataset, "modalities"):
        return dataset.modalities
    return model.modalities


def infer_reconstruction(model, dataset, corr_llm, corr_kg,
                         batch_size=256, device=None, use_batch_shift=None):
    """
    对 dataset 前向，返回各模态重构均值 {m: np.ndarray [N, feat_dim]}。
    """
    device = device or default_device()
    model.eval()
    model.to(device)
    corr_llm = corr_llm.to(device)
    corr_kg = corr_kg.to(device)

    modalities = _get_modalities(dataset, model)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    recon_dict = {m: [] for m in modalities}

    with torch.no_grad():
        for Xb, Yb, bidx, Mb, idx in loader:
            Xb = {m: Xb[m].to(device) for m in Xb}
            Yb = {m: Yb[m].to(device) for m in Yb}
            Mb = {m: Mb[m].to(device) for m in Mb}
            bidx = bidx.to(device)

            out = model(Xb, Yb, bidx, corr_llm, corr_kg, Mb, use_batch_shift=use_batch_shift)

            for m in recon_dict:
                recon_dict[m].append(out["mean_exp"][m].cpu())

    for m in recon_dict:
        recon_dict[m] = torch.cat(recon_dict[m], dim=0).numpy()

    return recon_dict


def infer_predict_target_modality(
        model, dataset, corr_llm, corr_kg, target_mod="protein",
        batch_size=256, device=None, use_batch_shift=None
):
    """
    测试阶段遮蔽 target_mod（将其 mask 置零），用其他存在的模态预测 target_mod。

    返回：(recon_dict, raw_dict, mask_dict_all, index_all)
        recon_dict    : dict[mod] -> np.ndarray [N, feat_dim] 重构均值
        raw_dict      : dict[mod] -> np.ndarray [N, feat_dim] 观测值
        mask_dict_all : dict[mod] -> np.ndarray [N] bool 实际使用的 mask（target_mod 全 False）
        index_all     : np.ndarray [N] 样本在全局中的位置
    """
    device = device or default_device()
    model.eval()
    model.to(device)
    corr_llm = corr_llm.to(device)
    corr_kg = corr_kg.to(device)

    modalities = _get_modalities(dataset, model)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    recon_dict = {m: [] for m in modalities}
    raw_dict = {m: [] for m in modalities}
    mask_dict_all = {m: [] for m in modalities}
    index_all = []

    with torch.no_grad():
        for Xb, Yb, bidx, Mb, idx in loader:
            Xb = {m: Xb[m].to(device) for m in Xb}
            Yb = {m: Yb[m].to(device) for m in Yb}
            Mb = {m: Mb[m].to(device) for m in Mb}
            bidx = bidx.to(device)

            # ===== 核心：测试时遮蔽 target_mod =====
            if target_mod in Mb:
                Mb[target_mod] = torch.zeros_like(Mb[target_mod]).bool()

            out = model(
                Xb, Yb, bidx, corr_llm, corr_kg, Mb, use_batch_shift=use_batch_shift
            )

            for m in recon_dict:
                recon_dict[m].append(out["mean_exp"][m].detach().cpu())
                raw_dict[m].append(Yb[m].detach().cpu())
                mask_dict_all[m].append(Mb[m].detach().cpu())

            index_all.append(idx.detach().cpu())

    for m in recon_dict:
        recon_dict[m] = torch.cat(recon_dict[m], dim=0).numpy()
        raw_dict[m] = torch.cat(raw_dict[m], dim=0).numpy()
        mask_dict_all[m] = torch.cat(mask_dict_all[m], dim=0).numpy()

    index_all = torch.cat(index_all, dim=0).numpy()

    return recon_dict, raw_dict, mask_dict_all, index_all


def infer_latent_and_recon(model, dataset, corr_llm, corr_kg, feat_dims, modalities,
                           latent_dim, batch_size=256, device=None,
                           use_batch_shift=None):
    """
    带 corr 矩阵的完整推理。返回 (Z_multi_np, z_mod_store, recon_all, y_obs_all)。
    """
    device = device or default_device()
    model.eval()
    model.to(device)
    corr_llm = corr_llm.to(device)
    corr_kg = corr_kg.to(device)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    n_cells = len(dataset)

    Z_buf = np.zeros((n_cells, latent_dim), dtype=np.float32)
    z_mod_store = {m: np.zeros((n_cells, latent_dim), dtype=np.float32) for m in modalities}
    recon_all = {m: np.zeros((n_cells, feat_dims[m]), dtype=np.float32) for m in modalities}
    y_obs_all = {m: np.zeros((n_cells, feat_dims[m]), dtype=np.float32) for m in modalities}

    with torch.no_grad():
        for Xb, Yb, bidx, Mb, idx in loader:
            Xb = {m: Xb[m].to(device) for m in Xb}
            Yb = {m: Yb[m].to(device) for m in Yb}
            Mb = {m: Mb[m].to(device) for m in Mb}
            bidx = bidx.to(device)

            out = model(Xb, Yb, bidx, corr_llm, corr_kg, Mb, use_batch_shift=use_batch_shift)
            idx_np = idx.numpy()

            # 全局融合 latent
            z_batch = out["z"].detach().cpu().numpy().astype("float32")
            Z_buf[idx_np, :] = z_batch

            # 各模态 latent（严格按 Mb 掩码回填）
            for m in modalities:
                mask_m = Mb[m].detach().cpu().numpy().astype(bool)
                if mask_m.sum() == 0:
                    continue
                z_m_batch = out["z_samp"][m].detach().cpu().numpy().astype("float32")
                z_mod_store[m][idx_np[mask_m], :] = z_m_batch[mask_m]

            # mean_exp / y
            for m in modalities:
                mask_m = Mb[m].detach().cpu().numpy().astype(bool)
                if mask_m.sum() == 0:
                    continue
                mean_batch = out["mean_exp"][m].detach().cpu().numpy().astype("float32")
                y_batch = Yb[m].detach().cpu().numpy().astype("float32")
                recon_all[m][idx_np[mask_m], :] = mean_batch[mask_m]
                y_obs_all[m][idx_np[mask_m], :] = y_batch[mask_m]

    Z_multi_np = np.asarray(Z_buf)
    return Z_multi_np, z_mod_store, recon_all, y_obs_all


def impute_modality_knn(model, dataset, corr_llm, corr_kg, modality, mask_all,
                        k=20, batch_size=256, device=None,
                        query_indices=None, ref_indices=None, use_batch_shift=None):
    """
    训练后对缺失模态做 KNN 填补（需先建图，即模型已 train 过）。

    用嵌入空间（全局 latent Z_multi）KNN 估计缺失细胞的 library size：
      - 参考集：观测到 `modality` 的细胞（mask_all == True），可进一步用
        ref_indices 限定到特定批次。
      - 查询集：query_indices 指定的、缺失该模态的细胞。
      - 对每个查询细胞，在参考集中找 k 个最近邻，按距离 softmax 加权，
        加权平均邻居的观测 library，作为该细胞 library 的估计。
      - 填补值 = 相对丰度(fw) * library_est（count 模态）。
        非 count 模态直接用解码的 mean_exp（对缺失细胞本身非零）。

    Parameters
    ----------
    model : MultiOmicsVAE
    dataset : MultiOmicsDataset
    corr_llm / corr_kg : 图矩阵（torch.Tensor）
    modality : str
        要填补的模态。
    mask_all : np.ndarray[bool] 或 torch.Tensor
        长度为 n_cells 的布尔数组，标记哪些细胞观测到 `modality`。
    k : int
        近邻数，默认 20。
    batch_size : int
    device : torch.device or str, optional
    query_indices : np.ndarray[int], optional
        待填补的细胞位置（应为 mask_all 中为 False 的细胞）。
        为 None 时取所有缺失该模态的细胞。
    ref_indices : np.ndarray[bool] or None, optional
        允许作为参考的细胞掩码（长度 n_cells）；为 None 时用所有观测到该模态的细胞。

    Returns
    -------
    (imputed, query_pos, lib_est) :
        imputed  : np.ndarray [n_query, feat_dim] 填补表达量
        query_pos: np.ndarray [n_query] 查询细胞在全局中的位置
        lib_est  : np.ndarray [n_query] 每个查询细胞估计的 library size
    """
    from sklearn.neighbors import NearestNeighbors

    device = device or default_device()
    model.eval()
    model.to(device)
    corr_llm = corr_llm.to(device)
    corr_kg = corr_kg.to(device)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    n_cells = len(dataset)
    latent_dim = model.latent_dim

    mask_all = np.asarray(mask_all)
    if len(mask_all) != n_cells:
        raise ValueError("mask_all 长度必须等于 n_cells。")

    feat_dim = model.feat_dims[modality]

    Z_all = np.zeros((n_cells, latent_dim), dtype=np.float32)
    mean_exp_all = np.zeros((n_cells, feat_dim), dtype=np.float32)
    FW_all = np.zeros((n_cells, feat_dim), dtype=np.float32)

    # base: count 模态用 softmax_lib（fw * lib），非 count 模态用 ziln（mean_exp = logits）
    is_count = model.preprocess_info[modality]["is_count"]
    use_softmax_lib = is_count

    with torch.no_grad():
        for Xb, Yb, bidx, Mb, idx in loader:
            Xb = {m: Xb[m].to(device) for m in Xb}
            Yb = {m: Yb[m].to(device) for m in Yb}
            Mb = {m: Mb[m].to(device) for m in Mb}
            bidx = bidx.to(device)

            out = model(Xb, Yb, bidx, corr_llm, corr_kg, Mb, use_batch_shift=use_batch_shift)
            idx_np = idx.numpy()

            Z_all[idx_np, :] = out["z"].detach().cpu().numpy().astype("float32")

            me = out["mean_exp"][modality]
            if me is not None:
                mean_exp_all[idx_np, :] = me.detach().cpu().numpy().astype("float32")

            fw_m = out["fw"].get(modality)
            if fw_m is not None:
                FW_all[idx_np, :] = fw_m.detach().cpu().numpy().astype("float32")

    # 观测 library（dataset.Y[modality] 缺失细胞为 0）
    Y_m = dataset.Y[modality]
    lib_all = Y_m.sum(dim=1).numpy().astype("float32")

    ref_cand = mask_all.copy()
    if ref_indices is not None:
        ref_cand = ref_cand & np.asarray(ref_indices)
    ref_pos = np.where(ref_cand)[0]
    if len(ref_pos) == 0:
        raise RuntimeError(
            f"参考集为空：没有在允许范围内找到观测到模态 '{modality}' 的细胞。"
            "请检查 reference_batch / mask_all。"
        )

    if query_indices is None:
        query_pos = np.where(~mask_all)[0]
    else:
        query_pos = np.asarray(query_indices, dtype=int)

    if len(query_pos) == 0:
        return np.zeros((0, feat_dim), dtype=np.float32), query_pos, np.zeros(0, dtype=np.float32)

    # KNN 估计 library
    kk = min(k, len(ref_pos))
    Z_ref = Z_all[ref_pos]
    Z_query = Z_all[query_pos]
    nn_model = NearestNeighbors(n_neighbors=kk, metric='euclidean').fit(Z_ref)
    dists, inds = nn_model.kneighbors(Z_query)
    w = np.exp(-dists)
    w = w / (w.sum(axis=1, keepdims=True) + 1e-8)
    lib_est = np.sum(w * lib_all[ref_pos][inds], axis=1)

    if use_softmax_lib:
        imputed = FW_all[query_pos] * lib_est[:, None]
    else:
        imputed = mean_exp_all[query_pos]

    return imputed, query_pos, lib_est
