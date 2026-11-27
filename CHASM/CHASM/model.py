# -*- coding: utf-8 -*-
"""主模型 MultiOmicsVAE（基于图的嵌入，Sigma 门控 + 可选 batch 偏移类型）。

  - reduced_dim 强制等于 latent_dim；
  - cell_heterogeneity=False 时跳过 z_random / Sigma 偏移及对应 KL；
  - likelihood 为二元自动判定（preprocess_info[mod]["is_count"] -> ZINB，否则 ZILN）；
  - 模态判别器维度 = 组学模态数；
  - batch 偏移按 config.network.random_effect 三选一：
      'graph-smoothed' : 网络生成偏移（batch_delta_net_a/b + 全局 alpha/beta + warmup 退火）；
      'unconstrained'  : 直接逐 batch 可学习参数（alpha/beta: [num_batches, feat_dim]，无退火）；
      'no'             : 无随机效应（全局固定 alpha/beta [1, feat_dim]，无逐 batch 偏移）。
  - use_batch_shift（推理时可选，默认 True）：True=逐 batch 偏移；False=平均该模态
    存在的 batch（结合 batch_mod_has_data）得到 nodelta 重构。训练恒为 True。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import (
    Encoder, Encoder2, NeuralNetwork, NodeFeat, FeatureGCN,
    ModalDiscriminator, BatchDiscriminator, GRL,
    ZeroInflatedNegativeBinomial,
    _ziln_nll, xent_with_ls, similarity_loss, compute_cosine_similarity_matrix,
)


def inv_softplus(x):
    return torch.log(torch.exp(torch.as_tensor(x)) - 1.0)


class MultiOmicsVAE(nn.Module):
    def __init__(
        self,
        feat_dims,
        num_batches,
        modalities,
        config,
        preprocess_info=None,
        diag_integration=False,
        batch_mod_has_data=None,
    ):
        """
        config : 配置对象（CHASM.config.process_config 返回值）
            需包含 network.latent_dim / network.hidden_dim / network.node_feat_dim /
            network.decoder_hidden / network.sigma_gate_trainable / network.sigma_gate_init /
            network.grl_lambda / network.random_effect / network.cell_heterogeneity。
        preprocess_info : dict[mod] -> {"is_count": bool, "likelihood": str}
            由预处理阶段注入，用于决定解码与重构损失的分支。
        """
        super().__init__()
        assert modalities is not None
        net = config.network
        latent_dim = net.latent_dim
        hidden_dim = net.hidden_dim
        decoder_hidden = net.decoder_hidden
        grl_lambda = net.grl_lambda
        node_feat_dim = net.node_feat_dim
        sigma_gate_trainable = net.sigma_gate_trainable
        sigma_gate_init = net.sigma_gate_init
        random_effect = net.random_effect
        assert random_effect in ("graph-smoothed", "unconstrained", "no"), \
            f"random_effect 必须是 'graph-smoothed' / 'unconstrained' / 'no'，实际为 {random_effect}"

        self.modalities = modalities
        self.num_modalities = len(modalities)
        self.num_batches = num_batches
        self.latent_dim = latent_dim
        self.reduced_dim = latent_dim  # ✅ 强制统一（忠实 base）
        self.hidden_dim = hidden_dim
        self.diag_integration = diag_integration
        self.random_effect = random_effect
        self.cell_heterogeneity = net.cell_heterogeneity
        self.use_batch_shift = bool(net.use_batch_shift)  # 推理默认；训练恒为 True

        self.feat_dims = {m: int(feat_dims[m]) for m in modalities}
        self.feat_total = sum(self.feat_dims.values())

        # ===== preprocess info（核心）=====
        self.preprocess_info = preprocess_info
        requested = config.masking.modalities
        self.masking_modalities = (
            list(modalities) if requested is None and config.masking.enabled
            else list(requested or []))
        if set(self.masking_modalities) - set(modalities):
            raise ValueError(f"Unknown masking modalities; use exact input names: {modalities}")
        self.feature_masking = bool(self.masking_modalities)
        if self.feature_masking:
            noncount = [m for m in self.masking_modalities if not preprocess_info[m]["is_count"]]
            if noncount:
                import warnings
                warnings.warn(
                    f"Random masking for non-count modalities {noncount} directly zeros "
                    "the existing encoder input without re-normalization. Its preprocessing "
                    "may already depend on hidden features; this does not simulate missing "
                    "raw measurements or validate the existing likelihood.",
                    UserWarning, stacklevel=2)
            overrides = (set(config.masking.max_fraction_by_modality.to_dict()) |
                         set(config.masking.min_features_by_modality.to_dict()))
            if overrides - set(modalities):
                raise ValueError("Masking overrides contain unknown modalities")
            self.register_buffer("feature_mask_training_steps", torch.zeros((), dtype=torch.long))

        # ===== slices =====
        self.slices = {}
        start = 0
        for m in modalities:
            end = start + self.feat_dims[m]
            self.slices[m] = (start, end)
            start = end

        # ===== encoders =====
        self.encoders = nn.ModuleDict({
            m: Encoder(self.feat_dims[m], hidden_dim, latent_dim, feature_masking=m in self.masking_modalities)
            for m in modalities
        })

        # 保留参数结构，保证开关两种取值的 state_dict 键一致。
        self.z_random_nets = nn.ModuleDict({
            m: Encoder2(hidden_dim, 256, self.feat_dims[m])
            for m in modalities
        })

        # ===== decoder =====
        self.decoder_fh = nn.ModuleDict({
            m: NeuralNetwork(latent_dim, decoder_hidden, self.feat_dims[m], activation='sigmoid')
            for m in modalities
        })

        # ===== parameters =====
        self.theta = nn.ParameterDict({
            m: nn.Parameter(inv_softplus(0.1) * torch.ones(self.feat_dims[m]))
            for m in modalities
        })
        if random_effect == 'unconstrained':
            # ---- 直接逐 batch 可学习参数（α[m]/β[m]: [num_batches, feat_dim]）----
            self.alpha = nn.ParameterDict({
                m: nn.Parameter(torch.ones(num_batches, self.feat_dims[m])) for m in modalities
            })
            if 'met' in self.modalities:
                self.alpha['met'].data.mul_(-1)
            self.beta = nn.ParameterDict({
                m: nn.Parameter(torch.zeros(num_batches, self.feat_dims[m])) for m in modalities
            })
        elif random_effect == 'no':
            # ---- 无随机效应：全局固定 α/β [1, feat_dim]，无逐 batch 索引、无 delta 网络 ----
            self.alpha = nn.ParameterDict({
                m: nn.Parameter(torch.ones(1, self.feat_dims[m])) for m in modalities
            })
            if 'met' in self.modalities:
                self.alpha['met'].data.mul_(-1)
            self.beta = nn.ParameterDict({
                m: nn.Parameter(torch.zeros(1, self.feat_dims[m])) for m in modalities
            })
        else:
            # ---- graph-smoothed 模式：全局 α/β + 网络生成偏移 ----
            self.alpha = nn.ParameterDict({
                m: nn.Parameter(torch.ones(1, self.feat_dims[m])) for m in modalities
            })
            self.alpha1 = nn.ParameterDict({
                m: nn.Parameter(torch.ones(1, self.feat_dims[m])) for m in modalities
            })
            self.alpha2 = nn.ParameterDict({
                m: nn.Parameter(torch.ones(1, self.feat_dims[m])) for m in modalities
            })
            if 'met' in self.modalities:
                self.alpha['met'].data.mul_(-1)
                self.alpha1['met'].data.mul_(-1)
                self.alpha2['met'].data.mul_(-1)

            self.beta = nn.ParameterDict({
                m: nn.Parameter(torch.zeros(1, self.feat_dims[m])) for m in modalities
            })

            self.batch_delta_net_a = nn.Sequential(
                nn.Linear(self.reduced_dim + num_batches, 128),
                nn.SiLU(),
                nn.Linear(128, 1),
            )
            self.batch_delta_net_b = nn.Sequential(
                nn.Linear(self.reduced_dim + num_batches, 128),
                nn.SiLU(),
                nn.Linear(128, 1),
            )
            # ---- batch affine delta scale (anneal) ----
            self.delta_scale_alpha = nn.ParameterDict({
                m: nn.Parameter(torch.tensor(0.0)) for m in modalities
            })
            self.delta_scale_beta = nn.ParameterDict({
                m: nn.Parameter(torch.tensor(0.0)) for m in modalities
            })
            self.delta_scale_a = nn.Parameter(torch.tensor(0.1))
            self.delta_scale_b = nn.Parameter(torch.tensor(0.1))

        # ===== graph =====
        self.node_feat = NodeFeat(self.feat_total, node_feat_dim)

        self.GCN = FeatureGCN(
            in_dim=node_feat_dim,
            hidden_dim=256,
            out_dim=latent_dim,
            signed=True
        )

        # 样本相关偏移 Σ
        self.Sigma = nn.Parameter(torch.zeros(self.feat_total, self.reduced_dim))

        # random path gating/anneal
        if sigma_gate_trainable:
            self.sigma_gate = nn.Parameter(torch.tensor(float(sigma_gate_init)))
        else:
            self.register_buffer("sigma_gate", torch.tensor(float(sigma_gate_init)))
        self.graph_L = None

        # 对抗项
        self.grl = GRL(grl_lambda)
        self.batch_discriminator = BatchDiscriminator(latent_dim, num_batches)
        self.modal_discriminator = ModalDiscriminator(latent_dim, len(modalities))

        # mosaic mask: (batch, modality) has data
        if batch_mod_has_data is not None:
            self.batch_mod_has_data = {
                m: torch.as_tensor(batch_mod_has_data[m], dtype=torch.bool)
                for m in self.modalities
            }
        else:
            self.batch_mod_has_data = None

    @torch.no_grad()
    def _sum_counts(self, y):
        return y.sum(dim=1)

    def kl_gcn_prior(self, reduced_embed: torch.Tensor) -> torch.Tensor:
        per_node_kl = 0.5 * torch.sum(reduced_embed ** 2, dim=1)
        return per_node_kl.mean()

    def set_delta_scale(self, value: float):
        """Anneal batch affine strength from 0 -> 1 (or other). Call in training loop.
        仅 graph-smoothed 模式有 delta_scale 参数；unconstrained / no 均为 no-op。"""
        if self.random_effect != 'graph-smoothed':
            return
        v = float(value)
        for m in self.modalities:
            with torch.no_grad():
                self.delta_scale_alpha[m].copy_(torch.tensor(v, device=self.delta_scale_alpha[m].device))
                self.delta_scale_beta[m].copy_(torch.tensor(v, device=self.delta_scale_beta[m].device))

    def set_sigma_gate(self, value: float):
        """Call this in your training loop to anneal sigma contribution."""
        if isinstance(self.sigma_gate, nn.Parameter):
            with torch.no_grad():
                self.sigma_gate.copy_(torch.tensor(float(value), device=self.sigma_gate.device))
        else:
            self.sigma_gate = torch.tensor(float(value), device=self.sigma_gate.device)

    def _present_mask(self, m, device):
        """返回该模态在哪些 batch 存在数据（[G] bool）；batch_mod_has_data 缺失时回退全 True。"""
        if self.batch_mod_has_data is None:
            return torch.ones(self.num_batches, dtype=torch.bool, device=device)
        return self.batch_mod_has_data[m].to(device)

    def forward(
            self,
            X_dict,
            Y_dict,
            batch_idx,
            corr_mat_llm,
            corr_mat_kg,
            mask_dict,
            use_batch_shift=None,
            feature_masks=None,
            target_masks=None,
    ):
        """Encode visible inputs and decode all modalities.

        ``mask_dict`` controls encoders, pooling, random effects and adversaries.
        ``target_masks`` optionally retains measured targets hidden from inputs;
        it affects reconstruction supervision only. Target library sizes scale
        count likelihoods but never enter the encoders or relative predictions.
        """
        device = batch_idx.device
        B = batch_idx.shape[0]
        if target_masks is None:
            target_masks = mask_dict
        else:
            if set(target_masks) != set(self.modalities) or set(mask_dict) != set(self.modalities):
                raise ValueError('Input and target masks must cover all model modalities')
            for m in self.modalities:
                for mask in (mask_dict[m], target_masks[m]):
                    if mask.dtype != torch.bool or mask.shape != (B,) or mask.device != device:
                        raise ValueError('Input and target masks must be boolean batch vectors on the model device')
                if (mask_dict[m] & ~target_masks[m]).any():
                    raise ValueError('Visible inputs must be a subset of measured targets')
            if not torch.stack(list(mask_dict.values())).any(dim=0).all():
                raise ValueError('Each cell must retain at least one visible input modality')
        if use_batch_shift is None:
            use_batch_shift = self.use_batch_shift
        use_batch_shift = bool(use_batch_shift)

        if feature_masks is not None and not self.feature_masking:
            raise ValueError("Feature masks require selected masking modalities")
        feature_masks = {} if feature_masks is None else feature_masks
        if set(feature_masks) - set(self.masking_modalities):
            raise ValueError("Feature masks supplied for unselected modalities")
        visible = {}
        if self.feature_masking:
            from .masking import normalize_visible
            X_dict = dict(X_dict)
            for m in self.masking_modalities:
                visible[m] = feature_masks.get(
                    m, torch.ones(self.feat_dims[m], dtype=torch.bool, device=device)).to(device)
                panel = visible[m]
                if panel.dtype != torch.bool or panel.ndim != 1 or panel.numel() != self.feat_dims[m] or not panel.any():
                    raise ValueError("Feature masks must be boolean vectors retaining at least one feature")
                if self.preprocess_info[m]["is_count"]:
                    X_dict[m] = normalize_visible(Y_dict[m], mask_dict[m], panel)
                else:
                    X_dict[m] = X_dict[m].masked_fill(~panel, 0)

        # ===== encode =====
        z_mu = {m: torch.zeros(B, self.latent_dim, device=device) for m in self.modalities}
        z_logv = {m: torch.zeros(B, self.latent_dim, device=device) for m in self.modalities}
        z_samp = {m: torch.zeros(B, self.latent_dim, device=device) for m in self.modalities}
        h_rep = {m: torch.zeros(B, self.hidden_dim, device=device) for m in self.modalities}
        z_rand_mu = {m: torch.zeros(B, self.feat_dims[m], device=device) for m in self.modalities}
        z_rand_logv = {m: torch.zeros(B, self.feat_dims[m], device=device) for m in self.modalities}
        z_samp_norm = {m: torch.zeros(B, self.latent_dim, device=device) for m in self.modalities}
        for m in self.modalities:
            mask = mask_dict[m]
            if mask.any():
                h, mu, logv = self.encoders[m](X_dict[m][mask].to(device), visible.get(m))
                eps = torch.randn_like(mu)
                z = mu + eps * torch.exp(0.5 * logv)

                z_norm = F.layer_norm(z, (self.latent_dim,))
                h_rep[m][mask] = h
                z_mu[m][mask] = mu
                z_logv[m][mask] = logv
                z_samp[m][mask] = z
                z_samp_norm[m][mask] = z_norm

        # ===== pooling =====
        z_sum = torch.zeros(B, self.latent_dim, device=device)
        count = torch.zeros(B, 1, device=device)

        for m in self.modalities:
            mask = mask_dict[m].unsqueeze(1).float()
            z_sum += z_samp[m] * mask
            count += mask

        z_multi = z_sum / torch.clamp(count, min=1.0)

        # 批次对抗 & 模态对抗
        batch_logits = self.batch_discriminator(self.grl(z_multi))

        M_total = self.num_modalities

        modal_logits = torch.zeros(B, M_total, M_total, device=device)
        modal_targets = torch.full((B, M_total), -100, dtype=torch.long, device=device)
        modal_available = torch.zeros(B, M_total, dtype=torch.bool, device=device)
        for i, m in enumerate(self.modalities):
            mask = mask_dict[m]
            if mask.any():
                pred = self.modal_discriminator(self.grl(z_samp_norm[m][mask]))
                b_idx = torch.nonzero(mask, as_tuple=False).squeeze(1)
                modal_logits[b_idx, i, :] = pred
                modal_targets[b_idx, i] = i
                modal_available[b_idx, i] = True

        # ---- 基于图的特征嵌入 ----
        # A_graph 使用 LLM+KG 融合图，保留 signed 边；监督矩阵采用 corr_mat_kg (KG)
        A_graph = corr_mat_llm.to(device)  # [F, F] 用于 GCN 传播
        X0 = self.node_feat()  # [F, node_feat_dim]
        reduced_embed = self.GCN(X0, A_graph)  # [F, R]
        reduced_embed0 = F.normalize(reduced_embed, p=2, dim=1)
        F_total = self.feat_total
        G = self.num_batches

        # ---- 每个 batch 一条 delta（仅 graph-smoothed 模式用网络生成）----
        if self.random_effect == 'graph-smoothed':
            E_g = reduced_embed0.unsqueeze(0).expand(G, -1, -1)  # [G, F, R]

            batch_1h_all = F.one_hot(torch.arange(G, device=device), num_classes=G).float()  # [G, G]
            Bh_g = batch_1h_all.unsqueeze(1).expand(G, F_total, G)  # [G, F, G]

            H_g = torch.cat([E_g, Bh_g], dim=2)  # [G, F, R+G]

            delta_b_by_batch = torch.tanh(self.batch_delta_net_b(H_g).squeeze(-1)) * self.delta_scale_b  # [G, F]
            delta_a_by_batch = self.batch_delta_net_a(H_g).squeeze(-1) * self.delta_scale_a  # [G, F]
        else:
            delta_a_by_batch = None
            delta_b_by_batch = None

        # z_random per-feature 偏移 + Sigma 融合
        z_random_cat = torch.zeros(B, self.feat_total, device=device)
        if self.cell_heterogeneity:
            for m in self.modalities:
                mask = mask_dict[m]
                if mask.any():
                    mu_r, logv_r = self.z_random_nets[m](h_rep[m][mask])
                    eps = torch.randn_like(mu_r)
                    z_r = (mu_r + eps * torch.exp(0.5 * logv_r))
                    s, e = self.slices[m]
                    z_random_cat[mask, s:e] = z_r
                    z_rand_mu[m][mask] = mu_r
                    z_rand_logv[m][mask] = logv_r

            Sigma_contrib = torch.einsum('bi,ij->bij', z_random_cat, self.Sigma)
            gate = torch.sigmoid(self.sigma_gate)
            if gate.item() == 0.0:
                R = reduced_embed0.unsqueeze(0).expand(B, -1, -1)
            else:
                R = reduced_embed0.unsqueeze(0) + gate * Sigma_contrib
        else:
            R = reduced_embed0.unsqueeze(0).expand(B, -1, -1)  # [B,F,R]

        decoder_input_all = torch.bmm(R, z_multi.unsqueeze(2)).squeeze(2)  # [B, F]

        # ===== decode =====
        mean_exp = {}
        ziln_params = {}
        fh = {}
        fw_out = {}

        for m in self.modalities:
            s, e = self.slices[m]
            di = decoder_input_all[:, s:e]

            if self.random_effect == 'unconstrained':
                # 直接逐 batch 可学习参数：α/β [num_batches, feat]
                if use_batch_shift:
                    a = self.alpha[m][batch_idx]
                    b = self.beta[m][batch_idx]
                else:
                    # 平均该模态存在的 batch（nodelta 重构）
                    present = self._present_mask(m, device)
                    a = self.alpha[m][present].mean(dim=0).unsqueeze(0).expand(B, -1)
                    b = self.beta[m][present].mean(dim=0).unsqueeze(0).expand(B, -1)
            elif self.random_effect == 'no':
                # 无随机效应：全局固定 α/β，不索引 batch、无 delta
                a = self.alpha[m]
                b = self.beta[m]
            else:
                alpha_global = self.alpha[m]
                beta_global = self.beta[m]
                alpha_1 = self.alpha1[m]
                alpha_2 = self.alpha2[m]
                sa = torch.clamp(self.delta_scale_alpha[m], 0.0, 1.0)
                sb = torch.clamp(self.delta_scale_beta[m], 0.0, 1.0)

                if use_batch_shift:
                    delta_a = delta_a_by_batch[batch_idx][:, s:e]
                    delta_b = delta_b_by_batch[batch_idx][:, s:e]
                else:
                    # 平均该模态存在的 batch（nodelta 重构）
                    present = self._present_mask(m, device)
                    delta_a = delta_a_by_batch[present][:, s:e].mean(dim=0).unsqueeze(0).expand(B, -1)
                    delta_b = delta_b_by_batch[present][:, s:e].mean(dim=0).unsqueeze(0).expand(B, -1)

                a = alpha_global + alpha_1 * (sa * delta_a)
                b = beta_global + alpha_2 * (sb * delta_b)

            logits_main = (a * di + b)

            fh[m] = self.decoder_fh[m](z_multi)

            is_count = self.preprocess_info[m]["is_count"]

            if is_count:
                fw = torch.softmax(logits_main, dim=1)
                fw_out[m] = fw
                lib = Y_dict[m].sum(dim=1, keepdim=True)
                mean_exp[m] = fw * lib
            else:
                ziln_params[m] = logits_main
                mean_exp[m] = logits_main

        return dict(
            z_mu=z_mu, z_logv=z_logv, z=z_multi,
            mean_exp=mean_exp, fh=fh, alpha=self.alpha, theta=self.theta,
            reduced_embed=reduced_embed, reduced_embed0=reduced_embed0, R=R, corr_target=corr_mat_kg,
            masks=mask_dict, target_masks=target_masks,
            X=X_dict, Y=Y_dict, z_random_cat=z_random_cat,
            z_random_mu=z_rand_mu, z_random_logv=z_rand_logv,
            ziln_params=ziln_params,
            fw=fw_out,
            modal_logits=modal_logits,
            modal_targets=modal_targets,
            modal_available=modal_available,
            batch_logits=batch_logits,
            z_samp=z_samp
        )

    def compute_loss(self, batch_idx, outputs):
        device = batch_idx.device
        B = batch_idx.shape[0]

        recon = torch.zeros(B, device=device)
        kl_z = torch.zeros(B, device=device)
        kl_rand = torch.zeros(B, device=device)

        # Reconstruction includes measured targets hidden from the encoders.
        for m in self.modalities:
            mask = outputs.get('target_masks', outputs['masks'])[m]
            if not mask.any():
                continue

            is_count = self.preprocess_info[m]["is_count"]
            y = outputs['Y'][m][mask]
            if is_count:
                mean = outputs['mean_exp'][m][mask]
                theta = F.softplus(self.theta[m]) + 1e-6
                probs = mean / (mean + theta)

                dist = ZeroInflatedNegativeBinomial(
                    mean,
                    probs,
                    outputs['fh'][m][mask]
                )
                nll = -dist.log_prob(y).sum(dim=1)
            else:
                mu = outputs['ziln_params'][m][mask]
                logvar = F.softplus(self.theta[m]) + 1e-6
                pi = outputs['fh'][m][mask]
                nll = _ziln_nll(mu, logvar, pi, y)
            recon[mask] += nll

        # KL applies only to posteriors actually inferred from visible inputs.
        for m in self.modalities:
            mask = outputs['masks'][m]
            if not mask.any():
                continue
            mu_z = outputs['z_mu'][m][mask]
            logv_z = outputs['z_logv'][m][mask]
            kl = -0.5 * torch.sum(
                1 + logv_z - mu_z.pow(2) - torch.exp(logv_z),
                dim=1
            )
            kl_z[mask] += kl

            if self.cell_heterogeneity:
                mu_r = outputs['z_random_mu'][m][mask]
                logv_r = outputs['z_random_logv'][m][mask]
                kl_r = -0.5 * torch.sum(
                    1 + logv_r - mu_r.pow(2) - torch.exp(logv_r),
                    dim=1
                )
                kl_rand[mask] += kl_r

        logits_all = outputs['modal_logits']
        targets_all = outputs['modal_targets']
        avail_all = outputs['modal_available']
        if avail_all.any():
            valid_mask = avail_all.view(-1)
            num_mod = logits_all.size(-1)
            logits_flat = logits_all.view(-1, num_mod)[valid_mask]
            targets_flat = targets_all.view(-1)[valid_mask]
            counts = avail_all.sum(dim=0).float().clamp_min(1.0)
            inv = 1.0 / counts
            weights_modal = inv / inv.mean()
            sample_weights = weights_modal[targets_flat]
            ce = xent_with_ls(logits_flat, targets_flat, eps=0.05)
            adv_modal = (ce * sample_weights).sum() / (sample_weights.sum() + 1e-8)
        else:
            adv_modal = torch.tensor(0.0, device=device)

        adv_batch = F.cross_entropy(outputs['batch_logits'], batch_idx, reduction='mean')

        cos_sim = compute_cosine_similarity_matrix(outputs['reduced_embed'])
        correlation_matrix_tensor_kg_refined = outputs['corr_target'].to(device)
        graph_recon = similarity_loss(cos_sim, correlation_matrix_tensor_kg_refined)

        kl_gcn = self.kl_gcn_prior(outputs['reduced_embed'])

        if self.diag_integration:
            align_adv_mmd = 10.0 * adv_modal + 0.0 * adv_batch
            recon_loss = recon.mean()
        else:
            align_adv_mmd = 10.0 * adv_modal + 10.0 * adv_batch
            recon_loss = recon.mean()

        return (
            recon_loss,
            kl_z.mean(),
            align_adv_mmd,
            1.0 * graph_recon,
            kl_gcn,
            kl_rand.mean()
        )
