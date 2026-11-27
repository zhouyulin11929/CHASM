# -*- coding: utf-8 -*-
"""基础网络层：编码器、GCN、判别器、分布、相似度损失。"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-6


# ===================== 图卷积 + 辅助模块 =====================
class FeatureGCN(nn.Module):
    """
    支持：
      - 正权图：仅使用非负边（clamp>=0），再对称归一化；
      - 签名图：保留正负边，度使用 sum(|A_ij|) 对称归一化。

    当前实例化时使用 signed=True，即保留 KG / 融合图中的正负权重。
    """

    def __init__(self, in_dim, hidden_dim=256, out_dim=30, dropout=0.0,
                 signed=False, add_self_loops=True, self_loop_weight=1.0, eps=1e-8):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden_dim, bias=False)
        self.lin2 = nn.Linear(hidden_dim, out_dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        nn.init.kaiming_normal_(self.lin1.weight, mode='fan_out', nonlinearity='relu')
        nn.init.kaiming_normal_(self.lin2.weight, mode='fan_out', nonlinearity='relu')

        self.signed = bool(signed)
        self.add_self_loops = bool(add_self_loops)
        self.self_loop_weight = float(self_loop_weight)
        self.eps = float(eps)

    @staticmethod
    def _sym_norm_adj_pos(A: torch.Tensor, eps: float, add_self_loops: bool, w: float):
        # 正权图：仅保留非负边，再可选 +I，最后对称归一化
        A = torch.clamp(A, min=0.0)
        if add_self_loops:
            n = A.size(0)
            A = A + w * torch.eye(n, device=A.device, dtype=A.dtype)
        deg = torch.clamp(A.sum(dim=1), min=eps)
        inv_sqrt = torch.pow(deg, -0.5)
        return (inv_sqrt[:, None] * A) * inv_sqrt[None, :]

    @staticmethod
    def _sym_norm_adj_signed(A: torch.Tensor, eps: float, add_self_loops: bool, w: float):
        # 签名图：保留正负边，度为 sum(|A_ij|)
        if add_self_loops:
            n = A.size(0)
            A = A + w * torch.eye(n, device=A.device, dtype=A.dtype)
        deg = torch.clamp(torch.sum(torch.abs(A), dim=1), min=eps)
        inv_sqrt = torch.pow(deg, -0.5)
        return (inv_sqrt[:, None] * A) * inv_sqrt[None, :]

    def forward(self, X0: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        # 先强制对称并清零对角，再统一加自环
        A = 0.5 * (A + A.T)
        A.fill_diagonal_(0.0)

        if self.signed:
            Ahat = self._sym_norm_adj_signed(A, self.eps, self.add_self_loops, self.self_loop_weight)
        else:
            Ahat = self._sym_norm_adj_pos(A, self.eps, self.add_self_loops, self.self_loop_weight)

        H1 = torch.relu(Ahat @ self.lin1(X0))
        H1 = self.dropout(H1)
        H2 = Ahat @ self.lin2(H1)
        return H2


class NodeFeat(nn.Module):
    """每个节点（特征）一份可学习的初始向量。"""

    def __init__(self, num_nodes: int, dim: int):
        super().__init__()
        self.feat = nn.Parameter(torch.empty(num_nodes, dim))
        nn.init.xavier_uniform_(self.feat)

    def forward(self):
        return self.feat


class ResidualBlock(nn.Module):
    def __init__(self, d, p=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d), nn.GELU(), nn.Dropout(p),
            nn.Linear(d, d), nn.GELU(), nn.Dropout(p),
            nn.Linear(d, d),
        )

    def forward(self, x):
        return x + self.net(x)


class ModalDiscriminator(nn.Module):
    """模态判别器：多层残差+谱归一化，输出每个模态的 logits。"""

    def __init__(self, latent_dim, num_modalities, hidden_dim=256, p=0.1, depth=3, temperature=0.7):
        super().__init__()
        self.temperature = temperature
        self.inp = nn.utils.parametrizations.spectral_norm(nn.Linear(latent_dim, hidden_dim))
        blocks = [ResidualBlock(hidden_dim, p=p) for _ in range(depth)]
        self.body = nn.Sequential(*blocks)
        self.head = nn.utils.parametrizations.spectral_norm(nn.Linear(hidden_dim, num_modalities))

    def forward(self, z):
        z = F.layer_norm(z, (z.shape[-1],))
        h = F.gelu(self.inp(z))
        h = self.body(h)
        logits = self.head(h)
        return logits / max(self.temperature, 1e-6)


def xent_with_ls(logits, targets, eps=0.0, reduction='mean'):
    """交叉熵 + label smoothing。"""
    n_cls = logits.size(-1)
    logp = F.log_softmax(logits, dim=-1)
    with torch.no_grad():
        y = torch.zeros_like(logits).scatter_(1, targets.unsqueeze(1), 1)
        if eps > 0:
            y = y * (1 - eps) + eps / n_cls
    loss = -(y * logp).sum(dim=1)
    if reduction == 'none':
        return loss
    return loss.mean()


class NeuralNetwork(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, activation='none'):
        super().__init__()
        dims = [in_dim] + list(hidden) + [out_dim]
        layers = []
        for i in range(len(dims) - 2):
            layers += [nn.Linear(dims[i], dims[i + 1]), nn.ReLU()]
        layers += [nn.Linear(dims[-2], dims[-1])]
        self.net = nn.Sequential(*layers)
        self.act = activation

    def forward(self, x):
        x = self.net(x)
        if self.act == 'sigmoid':
            x = torch.sigmoid(x)
        if self.act == 'relu':
            x = torch.relu(x)
        return x


class Encoder(nn.Module):
    def __init__(self, in_dim, hidden_dim, z_dim, feature_masking=False):
        super().__init__()
        self.h = nn.Sequential(
            nn.Linear(in_dim, 2 * hidden_dim), nn.ReLU(),
            nn.Linear(2 * hidden_dim, hidden_dim), nn.ReLU(),
        )
        self.missing_projection = None
        if feature_masking:
            self.missing_projection = nn.Linear(in_dim, 2 * hidden_dim, bias=False)
            nn.init.zeros_(self.missing_projection.weight)
        self.mu = nn.Linear(hidden_dim, z_dim)
        self.logv = nn.Linear(hidden_dim, z_dim)

    def forward(self, x, visible=None):
        if visible is None:
            h = self.h(x)
        else:
            if self.missing_projection is None:
                raise ValueError("Feature masking was not enabled for this encoder")
            h = self.h[0](x) + self.missing_projection((~visible).to(x.dtype))
            for layer in list(self.h)[1:]:
                h = layer(h)
        return h, self.mu(h), self.logv(h)


class Encoder2(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(in_dim, 2 * hidden_dim), nn.ReLU(),
            nn.Linear(2 * hidden_dim, hidden_dim), nn.ReLU()
        )
        self.mu = nn.Linear(hidden_dim, out_dim)
        self.logv = nn.Linear(hidden_dim, out_dim)

    def forward(self, h):
        t = self.body(h)
        return self.mu(t), self.logv(t)


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


class GRL(nn.Module):
    def __init__(self, lambd=1.0, max_steps=2000, schedule='sigmoid'):
        super().__init__()
        self.base = float(lambd)
        self.max_steps = max_steps
        self.schedule = schedule
        self.register_buffer('step', torch.zeros([], dtype=torch.long))

    def coeff(self):
        t = self.step.clamp(max=self.max_steps).float() / max(1, self.max_steps)
        if self.schedule == 'linear':
            return self.base * t
        else:
            return self.base * (2 / (1 + torch.exp(-10 * (t - 0.5))) - 1)

    def forward(self, x):
        self.step += 1
        return GradReverse.apply(x, self.coeff().item())


class BatchDiscriminator(nn.Module):
    def __init__(self, z_dim, num_batch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, 128), nn.ReLU(),
            nn.Linear(128, num_batch)
        )

    def forward(self, z):
        return self.net(z)


def compute_cosine_similarity_matrix(E):
    """E: [feat_total, reduced_dim]。返回余弦相似度矩阵。"""
    En = F.normalize(E, p=2, dim=1)
    return torch.matmul(En, En.t())


def similarity_loss(pred, target, gamma=1.0, threshold=-1):
    """
    图结构重构损失：对强边加权 MSE。
      - W = |target|^gamma
      - 仅对 |target|>threshold 且非对角元素计算。
    """
    W = torch.abs(target).pow(gamma)
    mask = (torch.abs(target) > threshold).to(target.dtype)
    W = W * mask
    I = torch.eye(target.size(0), device=target.device, dtype=target.dtype)
    W = W * (1 - I)
    return torch.sum(W * (pred - target) ** 2) / (W.sum() + 1e-8)


def similarity_loss2(pred, target):
    """图结构重构损失：简单 MSE。"""
    return torch.mean((pred - target) ** 2)


def cosine_loss(x, y):
    x = F.normalize(x, dim=1)
    y = F.normalize(y, dim=1)
    return 1 - (x * y).sum(dim=1).mean()


@torch.no_grad()
def _offdiag_mask(n, device):
    I = torch.eye(n, dtype=torch.bool, device=device)
    return ~I


# ===================== 概率分布工具函数 =====================
def log_nb_prob_from_mu_p(x, mu, p, eps=1e-8):
    """
    给定均值 mu 和成功概率 p（0<p<1），计算负二项分布 log prob。
    r = mu * (1-p)/p。
    """
    p = torch.clamp(p, eps, 1 - eps)
    mu = torch.clamp(mu, eps, None)
    r = mu * (1 - p) / p + eps
    return (torch.lgamma(x + r) - torch.lgamma(r) - torch.lgamma(x + 1)
            + r * torch.log1p(-p) + x * torch.log(p))


class NegativeBinomial(nn.Module):
    """NB(mean, p)，构造时传入的是 mean 和 p（概率），不是 logits。"""

    def __init__(self, mean, probs):
        super().__init__()
        self.mean = mean
        self.probs = probs
        self.eps = EPS

    def log_prob(self, x):
        return log_nb_prob_from_mu_p(x, self.mean, self.probs, self.eps)


class ZeroInflatedNegativeBinomial(nn.Module):
    """
    ZINB(mean, p, pi)，其中：
      - mean: NB 的均值；
      - probs: NB 的成功概率 p（0<p<1）；
      - zero_logits: 实际上传入的是 "零膨胀概率 pi"，范围应在 (0,1)，
        只是沿用原变量名，为兼容旧代码（名称为 logits，但语义为 prob）。
    """

    def __init__(self, mean, probs, zero_logits):
        super().__init__()
        self.mean = mean
        self.probs = probs
        self.zero_logits = zero_logits  # 实际为 pi∈(0,1)
        self.eps = EPS

    def log_prob(self, x):
        nb_lp = log_nb_prob_from_mu_p(x, self.mean, self.probs, self.eps)
        pi = torch.clamp(self.zero_logits, self.eps, 1 - self.eps)
        nb0 = torch.exp(log_nb_prob_from_mu_p(torch.zeros_like(x), self.mean, self.probs, self.eps))
        zero_term = torch.log(pi + (1 - pi) * nb0 + self.eps)
        pos_term = torch.log1p(-pi + self.eps) + nb_lp
        return torch.where(x <= 0, zero_term, pos_term)


class BernoulliLogits(nn.Module):
    """二项分布，构造参数为 logits。"""

    def __init__(self, logits):
        super().__init__()
        self.logits = logits

    def log_prob(self, x):
        return -F.binary_cross_entropy_with_logits(self.logits, x, reduction='none')


def _lognormal_nll(mu_log, logvar_log, x_pos, eps=1e-12):
    """
    Lognormal 的负对数似然：
      X>0, log X ~ N(mu_log, sigma^2)，其中 logvar_log = log sigma^2。
    """
    var_log = torch.exp(logvar_log).clamp_min(1e-12)
    y = torch.log(x_pos + eps)
    return 0.5 * (math.log(2 * math.pi) + logvar_log) + (y - mu_log) ** 2 / (2.0 * var_log) + torch.log(x_pos + eps)


def _ziln_nll(mu_log, logvar_log, logit_pi0, x, eps=1e-12):
    """
    ZILN:
      P(X=0)=π;  P(X>0)=(1-π)·LogNormal。
    此处 logit_pi0 实际传入的是 "零膨胀概率 pi0"，命名沿用原变量。
    """
    pi0 = logit_pi0
    is_zero = (x <= eps).float()
    is_pos = 1.0 - is_zero
    nll_zero = -torch.log(pi0 + eps)
    nll_pos = -torch.log(1 - pi0 + eps) + _lognormal_nll(mu_log, logvar_log, x.clamp_min(eps), eps)
    nll = (is_zero * nll_zero + is_pos * nll_pos).sum(dim=1)
    return nll
