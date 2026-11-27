# -*- coding: utf-8 -*-
"""顶层可调用类：接收预处理数据 -> 建图 -> 训练 -> 推理 -> 插补 -> 保存。

支持多组学马赛克整合、特征层批次效应、缺失模态预测和随机特征遮蔽。
"""
import numpy as np
import pandas as pd
import torch

from .utils import set_seed, default_device
from .config import default_config
from .preprocess import preprocess, PreprocessedData, MultiOmicsDataset
from .graphs import build_graphs
from .model import MultiOmicsVAE
from .train import (
    train_chasm, infer_latent_and_recon, infer_reconstruction,
    infer_predict_target_modality, impute_modality_knn,
)


class CHASM:
    """
    Multi-omics mosaic integration and imputation with cell-level heterogeneity
    and feature-level batch effects. External LLM graphs are optional.

    Example
    -------
    >>> import muon as mu                                            # doctest: +SKIP
    >>> from CHASM import CHASM                                  # doctest: +SKIP
    >>> mdata = mu.read_mudata("data_hvg.h5mu")                      # doctest: +SKIP
    >>> model = CHASM(mdata)                                         # doctest: +SKIP
    >>> hist = model.train(num_epoch=300, batch_size=256)            # doctest: +SKIP
    >>> recon, raw, masks, idx = model.predict_target_modality("protein")  # doctest: +SKIP
    >>> model.save_model("checkpoint.pt")                            # doctest: +SKIP
    """

    def __init__(self, data, config=None, batch_key='batch',
                 device=None, seed=1234, llm_graph=None):
        '''
        初始化并实例化模型。

        Parameters
        ----------
        data : PreprocessedData or MuData/AnnData
            已预处理的数据容器（CHASM.preprocess.PreprocessedData），
            或原始多模态数据对象（MuData/AnnData）。传原始对象时内部自动调用
            preprocess() 完成特征选择与输入构建。
        config : dict, optional
            要修改的配置项（分层嵌套 dict，内联传入），未给出的取默认值。
            可用项见 CHASM.default_config()。仅当 data 为原始 MuData 时生效；
            传入 PreprocessedData 时以容器内 config 为准。
        batch_key : str, optional
            obs 中保存批次信息的列名，默认 'batch'。
        device : torch.device or str, optional
            计算设备；默认有 GPU 用 cuda:0，否则 cpu。
        seed : int, optional
            随机种子，默认 1234。
        llm_graph : np.ndarray or torch.Tensor, optional
            外部构建的 LLM 语义图，假定为 [feat_total, feat_total] 的 0-1 矩阵
            （0-1 二值化 / 阈值化由外部完成）。传入时与 KG（或 Pearson 兜底）按
            overwrite 语义融合后作为 GCN 传播图；为 None 时不做 LLM 融合，
            GCN 传播图 = KG（或 Pearson 兜底）本身。需在 data 为 PreprocessedData
            （或同样做 preprocess）后构建，维度须与选中特征总数一致。
        '''
        if isinstance(data, PreprocessedData):
            prep = data
        else:
            prep = preprocess(
                data, config=config, batch_key=batch_key,
            )

        self.config = prep.config
        self.llm_graph = llm_graph
        self.device = torch.device(device) if device is not None else default_device()
        self.batch_key = prep.batch_key
        self.modalities = prep.modalities
        set_seed(seed)
        print("Device:", self.device)
        print("Total cells:", len(prep.obs_names))
        print("Modalities:", self.modalities)

        self.preprocess_info = prep.preprocess_info
        self.diag_flag = prep.diag_flag
        self.batch_mod_has_data = prep.batch_mod_has_data
        self.kg_matrix = prep.kg_matrix
        self.obs_names = prep.obs_names

        self.in_data = prep.in_data
        X_dict, Y_dict = self.in_data["X_dict"], self.in_data["Y_dict"]
        mask_dict, batch_idx_all = self.in_data["mask_dict"], self.in_data["batch_idx_all"]

        # ---- 模型 ----
        self.model = MultiOmicsVAE(
            feat_dims=self.in_data["feat_dims"],
            num_batches=self.in_data["num_batches"],
            modalities=self.modalities,
            config=self.config,
            preprocess_info=self.preprocess_info,
            diag_integration=self.diag_flag,
            batch_mod_has_data=self.batch_mod_has_data,
        ).to(self.device)

        self.dataset = MultiOmicsDataset(
            X_dict, Y_dict, mask_dict, batch_idx_all,
        )

        self.corrs = None       # (corr_llm, corr_kg)，train/推理时构建
        self.optimizer = None

    # ===================== 配置 =====================
    @staticmethod
    def default_config():
        """返回默认配置 dict（分层嵌套）；见 CHASM.config.default_config。"""
        return default_config()

    # ===================== 建图 =====================
    def _build_graphs(self):
        """构建 KG / LLM 融合图（或 Pearson 兜底图）。首次 train/推理时自动调用。"""
        c = self.config
        in_data = self.in_data
        corr_llm, corr_kg = build_graphs(
            self.kg_matrix, in_data["Y_dict"], self.modalities,
            in_data["feat_total"],
            device=self.device, llm_graph=self.llm_graph,
            topk_k=c.graphs.topk_k,
        )
        self.corrs = (corr_llm, corr_kg)
        return self.corrs

    # ===================== 训练 =====================
    def train(self, num_epoch=300, batch_size=256, learning_rate=5e-4,
              warmup_fraction=None, train_indices=None):
        '''
        训练模型。

        Parameters
        ----------
        num_epoch : int, optional
            训练轮数，默认 300。
        batch_size : int, optional
            批大小，默认 256。
        learning_rate : float, optional
            Adam 学习率，默认 5e-4。
        warmup_fraction : float, optional
            batch 偏移 warmup 轮数占比；None 时取 config.training.warmup_fraction。
        train_indices : array-like, optional
            训练样本索引（在全局细胞顺序中的位置）；None 时用全部样本训练。
            用于 batch-holdout 评估：训练时只用 train_indices，测试时遮蔽目标模态预测。

        Returns
        -------
        hist : dict
            {'train_losses': [...], 'train_kls': [...]}
        '''
        if self.corrs is None:
            self._build_graphs()
        if warmup_fraction is None:
            warmup_fraction = self.config.training.warmup_fraction

        if train_indices is not None:
            train_dataset = torch.utils.data.Subset(self.dataset, np.asarray(train_indices))
        else:
            train_dataset = self.dataset

        losses, kls, self.model, self.optimizer = train_chasm(
            self.model, train_dataset, self.corrs[0], self.corrs[1],
            config=self.config, epochs=num_epoch, batch_size=batch_size,
            learning_rate=learning_rate, device=self.device,
            warmup_fraction=warmup_fraction,
        )
        return {'train_losses': losses, 'train_kls': kls}

    # ===================== 推理 =====================
    def _infer(self, batch_size, use_batch_shift=None):
        if self.corrs is None:
            raise RuntimeError("图尚未构建，请先调用 train()。")
        Z_multi, z_mod_store, recon_all, y_obs_all = infer_latent_and_recon(
            self.model, self.dataset, self.corrs[0], self.corrs[1],
            self.in_data["feat_dims"], self.modalities,
            latent_dim=self.config.network.latent_dim, batch_size=batch_size,
            device=self.device, use_batch_shift=use_batch_shift,
        )
        return dict(Z_multi=Z_multi, z_mod_store=z_mod_store,
                    recon_all=recon_all, y_obs_all=y_obs_all)

    def get_latent_z(self, batch_size=256, use_batch_shift=None):
        '''
        获取全局融合 latent 及各模态 latent。

        Parameters
        ----------
        use_batch_shift : bool, optional
            推理时是否逐 batch 偏移；None=取 config（默认 False）。
            False 时平均该模态存在的 batch（nodelta）。训练不受影响。

        Returns
        -------
        z : np.array
            [N_cells, latent_dim] 全局融合 latent。
        z_mod_store : dict
            各模态 [N_cells, latent_dim] latent（缺失位置为 0）。
        '''
        out = self._infer(batch_size, use_batch_shift=use_batch_shift)
        return out["Z_multi"], out["z_mod_store"]

    def get_recon(self, batch_size=256, use_batch_shift=None):
        '''
        获取各模态重构均值与观测值。

        Returns
        -------
        recon_all : dict
            各模态重构均值 [N_cells, feat_dim]（缺失位置为 0）。
        y_obs_all : dict
            各模态观测值 [N_cells, feat_dim]（缺失位置为 0）。
        '''
        out = self._infer(batch_size, use_batch_shift=use_batch_shift)
        return out["recon_all"], out["y_obs_all"]

    def reconstruct(self, batch_size=256, use_batch_shift=None):
        """对全量数据前向，返回各模态重构均值 {m: np.ndarray [N, feat_dim]}。"""
        if self.corrs is None:
            raise RuntimeError("图尚未构建，请先调用 train()。")
        return infer_reconstruction(
            self.model, self.dataset, self.corrs[0], self.corrs[1],
            batch_size=batch_size, device=self.device, use_batch_shift=use_batch_shift,
        )

    def get_gcn_embed(self, normalized=False):
        '''
        提取 GCN 特征嵌入 [feat_total, latent_dim]（行序 = in_data["feature_names"]）。

        该嵌入只依赖图与网络参数，与 batch 数据无关（等价于 sigma4 中
        `gcn_embed_np = out["reduced_embed"]`），无需对全量数据前向。

        Parameters
        ----------
        normalized : bool, optional
            False=原始 GCN 输出（reduced_embed，对应 sigma4 的 gcn_embed_np）；
            True=L2 归一化版本（reduced_embed0）。

        Returns
        -------
        np.ndarray [feat_total, latent_dim] float32
        '''
        if self.corrs is None:
            raise RuntimeError("图尚未构建，请先调用 train()。")
        self.model.eval()
        corr_llm = self.corrs[0].to(self.device)
        with torch.no_grad():
            emb = self.model.GCN(self.model.node_feat(), corr_llm)
            if normalized:
                emb = torch.nn.functional.normalize(emb, p=2, dim=1)
            return emb.detach().cpu().numpy().astype("float32")

    def get_batch_feature_bias(self):
        '''
        提取 graph-smoothed 模式下的 batch 特异性特征仿射（scale a 与 bias b）。

        仅当 config.network.random_effect == 'graph-smoothed' 时有意义，否则报错。
        delta 由 batch_delta_net_a/b 根据【归一化】图嵌入 + batch one-hot 生成
        （与训练前向 model.py 完全一致），只依赖图与网络参数，不依赖 batch 数据，
        无需对全量数据前向。

        Returns
        -------
        dict[str, dict[mod, pd.DataFrame]]
            keys: 'delta_a' / 'delta_b'（网络原始偏移 [G, Dm]）、
                  'a' / 'b'（合成后的逐 batch scale / bias [G, Dm]）。
            DataFrame 行索引 = batch 名，列 = 该模态 feature_names。
        '''
        if self.config.network.random_effect != 'graph-smoothed':
            raise RuntimeError(
                "get_batch_feature_bias 仅支持 random_effect='graph-smoothed'，"
                f"当前为 {self.config.network.random_effect!r}。"
            )
        if self.corrs is None:
            raise RuntimeError("图尚未构建，请先调用 train()。")

        model = self.model
        model.eval()
        device = self.device
        in_data = self.in_data
        G = in_data["num_batches"]
        F_total = in_data["feat_total"]
        batch_names = in_data["batch"].astype('category').cat.categories.tolist()

        with torch.no_grad():
            A = self.corrs[0].to(device)
            emb = model.GCN(model.node_feat(), A)
            emb0 = torch.nn.functional.normalize(emb, p=2, dim=1)   # [F, R]
            E_g = emb0.unsqueeze(0).expand(G, -1, -1)               # [G, F, R]
            b1h = torch.nn.functional.one_hot(
                torch.arange(G, device=device), num_classes=G).float()  # [G, G]
            Bh_g = b1h.unsqueeze(1).expand(G, F_total, G)           # [G, F, G]
            H_g = torch.cat([E_g, Bh_g], dim=2)                     # [G, F, R+G]
            delta_b = torch.tanh(model.batch_delta_net_b(H_g).squeeze(-1)) * model.delta_scale_b  # [G, F]
            delta_a = model.batch_delta_net_a(H_g).squeeze(-1) * model.delta_scale_a              # [G, F]

        out = {q: {} for q in ('delta_a', 'delta_b', 'a', 'b')}
        for m in self.modalities:
            s, e = in_data["slices"][m]
            da = delta_a[:, s:e]                # [G, Dm]
            db = delta_b[:, s:e]                # [G, Dm]
            sa = torch.clamp(model.delta_scale_alpha[m], 0.0, 1.0)
            sb = torch.clamp(model.delta_scale_beta[m], 0.0, 1.0)
            a = model.alpha[m] + model.alpha1[m] * (sa * da)   # [G, Dm]
            b = model.beta[m] + model.alpha2[m] * (sb * db)    # [G, Dm]
            feats = in_data["hvgs_by_mod"][m]
            for q, arr in (('delta_a', da), ('delta_b', db), ('a', a), ('b', b)):
                out[q][m] = pd.DataFrame(
                    arr.detach().cpu().numpy(), index=batch_names, columns=feats,
                )
        return out

    # ===================== 缺失模态插补（目标模态遮蔽） =====================
    def predict_target_modality(self, target_mod, indices=None, batch_size=256,
                                use_batch_shift=None):
        '''
        遮蔽 target_mod，用其他存在的模态预测 target_mod（base 风格插补）。

        Parameters
        ----------
        target_mod : str
            要预测的目标模态（须在 self.modalities 中）。
        indices : array-like, optional
            待预测样本在全局细胞顺序中的位置；None 时对全部样本预测。
            用于 batch-holdout 评估：只对 test 细胞遮蔽 target_mod 并预测。
        batch_size : int, optional
            推理批次大小，默认 256。

        Returns
        -------
        recon_dict : dict[mod] -> np.ndarray [N, feat_dim]
            各模态重构均值（target_mod 为预测值，其余为正常重构）。
        raw_dict : dict[mod] -> np.ndarray [N, feat_dim]
            各模态观测值。
        mask_dict_all : dict[mod] -> np.ndarray [N] bool
            实际使用的 mask（target_mod 全 False）。
        index_all : np.ndarray [N]
            样本在全局中的位置。
        '''
        if self.corrs is None:
            raise RuntimeError("图尚未构建，请先调用 train()。")
        if target_mod not in self.modalities:
            raise ValueError(f"模态 '{target_mod}' 不在 {self.modalities} 中。")

        if indices is not None:
            dataset = torch.utils.data.Subset(self.dataset, np.asarray(indices))
        else:
            dataset = self.dataset

        return infer_predict_target_modality(
            self.model, dataset, self.corrs[0], self.corrs[1],
            target_mod=target_mod, batch_size=batch_size, device=self.device,
            use_batch_shift=use_batch_shift,
        )

    # ===================== 缺失模态填补（KNN library 估计） =====================
    def impute_modality(self, modality, batch=None, cells=None, k=20,
                        batch_size=256, reference_batch=None, use_batch_shift=None):
        '''
        训练完成后，对缺失的模态做 KNN 填补（需先 train() 以构建图）。

        在嵌入空间（全局 latent Z_multi）用 KNN 估计缺失细胞的 library size：
        参考集为观测到该模态的细胞，查询集为指定的缺失细胞；按距离 softmax 加权
        邻居的观测 library，再乘上相对丰度(fw)得到绝对表达量。
        对非 count 模态（ZILN），直接用解码的 mean_exp。

        Parameters
        ----------
        modality : str
            要填补的模态（须在 self.modalities 中）。
        batch : str or list[str], optional
            指定批次名（按 obs 中 batch_key 列的值）；仅对其缺失该模态的细胞填补。
        cells : list[str], optional
            指定细胞（obs 名）；仅对其缺失该模态的细胞填补。
            batch 与 cells 可同时给出（取并集），也可只用其一。
        k : int
            KNN 近邻数，默认 20。
        batch_size : int
            推理批次大小，默认 256。
        reference_batch : str or list[str], optional
            限定 KNN 参考细胞所在的批次。指定时，只在给定批次中寻找近邻；
            不指定（None）则使用全部观测到该模态的细胞作为参考。

        Returns
        -------
        imputed : pandas.DataFrame
            [n_imputed × n_feature]，索引为 obs 名，列为该模态特征名。
            仅含选定范围内缺失该模态的细胞。
        '''
        if self.corrs is None:
            raise RuntimeError("图尚未构建，请先调用 train()。")
        if modality not in self.modalities:
            raise ValueError(f"模态 '{modality}' 不在 {self.modalities} 中。")

        in_data = self.in_data
        mask = in_data["mask_dict"][modality].numpy()
        batch_series = in_data["batch"]
        feature_names = in_data["hvgs_by_mod"][modality]
        all_names = self.obs_names

        # 1) 确定候选细胞（batch / cells 指定范围）
        candidate = np.zeros(len(all_names), dtype=bool)
        if batch is not None:
            batch_labels = {batch} if isinstance(batch, str) else set(batch)
            candidate |= batch_series.isin(batch_labels).to_numpy()
        if cells is not None:
            cell_set = set(cells)
            candidate |= np.array([name in cell_set for name in all_names])
        if not candidate.any():
            raise ValueError("未命中任何细胞：请检查 batch 或 cells 参数。")

        # 2) 查询 = 候选 且 缺失该模态；参考 = 观测到该模态（可限定批次）
        missing = candidate & ~mask
        if not missing.any():
            raise RuntimeError("指定范围内没有缺失该模态的细胞。")
        query_pos = np.where(missing)[0]

        ref_indices = None
        if reference_batch is not None:
            ref_labels = {reference_batch} if isinstance(reference_batch, str) else set(reference_batch)
            ref_indices = batch_series.isin(ref_labels).to_numpy()

        imputed, query_pos, _ = impute_modality_knn(
            self.model, self.dataset, self.corrs[0], self.corrs[1],
            modality, mask, k=k, batch_size=batch_size,
            device=self.device,
            query_indices=query_pos, ref_indices=ref_indices,
            use_batch_shift=use_batch_shift,
        )

        df = pd.DataFrame(imputed, index=all_names[query_pos], columns=feature_names)
        return df

    # ===================== 新数据 zero-shot 推理 =====================
    def predict_new(self, query, target_modality="protein", output="relative",
                    batch_size=256, n_samples=1, seed=1234, partial_features="error"):
        """冻结参考模型预测新数据，输出 count 模态相对丰度。

        query 为原始 AnnData（RNA）或 MuData。目标模态即使传入也完全忽略。
        partial_features='mask' 允许遮蔽训练模型接受部分参考特征。
        遮蔽模型在推理 minibatch 内重算可见 count 统计；原模型按 query 生物批次标准化。
        使用平均参考 batch 偏移，不进行训练或重建图。
        当前需使用训练后的对象；旧 checkpoint 不包含完整参考推理状态。
        """
        from .query import predict_new
        return predict_new(self, query, target_modality, output, batch_size,
                           n_samples, seed, partial_features)

    # ===================== 保存 / 加载 =====================
    def save_model(self, path_to_model):
        """保存模型权重与配置到 path_to_model（.pt 文件）。"""
        payload = {
            "model_state_dict": self.model.state_dict(),
            "config": self.config.to_dict(),
            "preprocess_info": self.preprocess_info,
            "batch_key": self.batch_key,
        }
        torch.save(payload, path_to_model)
        print(f"Saved checkpoint: {path_to_model}", flush=True)

    def load_model(self, path_to_model):
        """从 path_to_model 加载模型权重。"""
        payload = torch.load(path_to_model, map_location=self.device)
        self.model.load_state_dict(payload["model_state_dict"])
        print(f"Loaded checkpoint: {path_to_model}", flush=True)
