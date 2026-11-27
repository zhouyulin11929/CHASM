# -*- coding: utf-8 -*-
"""模型配置：分层的嵌套配置结构与合并逻辑。

默认配置按逻辑区块（network / preprocess / graphs / loss / training）分组，
可用点号链式访问（如 config.network.latent_dim、config.loss.w_rec），
并通过 CHASM(config={...}) 以同名嵌套 dict 做增量覆盖（未给出的项取默认值）。

  - reduced_dim 强制等于 latent_dim（图嵌入降维维度 = 潜在空间维度）；
  - likelihood 为二元自动判定（is_count -> ZINB，否则 ZILN），无通用 likelihood 体系；
  - 非 count 模态 log1p（不做 normalize_total），count 模态 normalize_total + log1p，
    随后均做 scale(max_value=10)；
  - KG 缺失时用 Pearson 相关 + top-k 稀疏化作为兜底图。
"""
from copy import deepcopy
import math


# ===================== 默认配置（嵌套） =====================
def default_config():
    """返回完整的嵌套默认配置 dict（CHASM(config={...}) 中未给出的项取这里）。"""
    return {
        # ---- 网络结构 ----
        'network': {
            'latent_dim': 30,                # 潜在空间维度（reduced_dim 强制等于此值）
            'hidden_dim': 256,               # 编码器隐藏维度
            'node_feat_dim': 64,             # 图节点可学习特征维度
            'decoder_hidden': [256],         # 解码头隐藏层
            'cell_heterogeneity': True,       # 细胞特异的 z_random / Sigma 偏移及对应 KL
            'sigma_gate_trainable': True,    # Sigma 门控是否可学习
            'sigma_gate_init': 0.0,          # Sigma 门控初始值
            'grl_lambda': 1.0,               # 梯度反转强度
            'random_effect': 'graph-smoothed',   # 随机效应类型：'graph-smoothed'=网络生成偏移（现状）；'unconstrained'=直接逐 batch 可学习参数；'no'=无随机效应（全局固定 α/β）
            'use_batch_shift': False,         # 推理时是否逐 batch 偏移（默认 False=平均该模态存在的 batch；True=逐 batch 偏移；训练恒为 True）
        },
        # ---- 特征选择 / 预处理 ----
        'preprocess': {
            'modal_min': 2000,               # 每模态最少特征数
            'ann_max_genes': 2000,           # HVG 上限
            'min_cells': 3,
            'small_batch_min_cells': 50,
            'spans': (0.3, 0.6, 0.9),        # seurat_v3 的 loess span 候选
            'fallback_flavor': 'cell_ranger',     # seurat_v3 失败时的回退 flavor
            'varp_key': 'net',               # mdata.varp 中 KG 邻接矩阵的列名
            'batch_key': 'batch',            # obs 中批次信息列名
        },
        # ---- LLM 语义图 / KG 融合 ----
        'graphs': {
            'topk_k': 5,                     # KG 缺失时 Pearson 兜底图的 top-k 稀疏化
        },
        # ---- 损失权重 ----
        'loss': {
            'w_rec': 1.0, 'w_kl': 1.0, 'w_adv': 1.0,
            'w_graph': 1.0, 'w_klgcn': 1.0, 'w_klr': 1.0,
        },
        'masking': {
            'enabled': False,
            'modalities': None,  # explicit names; [] disables; None supports legacy enabled=True
            'max_fraction': 0.5,
            'full_probability': 0.2,
            'min_features': 10,
            'max_fraction_by_modality': {},
            'min_features_by_modality': {},
        },
        'modality_masking': {
            'enabled': False,  # 每 minibatch / 观测组合均匀采样非空模态子集
        },
        # ---- 训练 ----
        'training': {
            'warmup_fraction': 0.3,          # batch 仿射偏移 warmup 轮数占比
        },
    }


# ===================== 递归命名空间 =====================
class _NS:
    """递归命名空间：对嵌套 dict 提供属性访问（config.network.latent_dim）。"""
    def __init__(self, data):
        object.__setattr__(self, "_data", data)
        for k, v in data.items():
            object.__setattr__(self, k, _NS(v) if isinstance(v, dict) else v)

    def to_dict(self):
        out = {}
        for k, v in vars(self).items():
            if k == "_data":
                continue
            out[k] = v.to_dict() if isinstance(v, _NS) else v
        return out

    def __repr__(self):
        return repr(self._data)


def _deep_merge(base, override):
    """深度合并 override 到 base（均视为 dict），返回新 dict。"""
    result = deepcopy(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = deepcopy(v)
    return result


def process_config(config=None):
    """合并用户嵌套 dict 与默认配置，返回带分层属性访问的配置对象。

    用法：
        cfg = process_config({'network': {'latent_dim': 64}})
        cfg.network.latent_dim   # 64
        cfg.loss.w_rec           # 1.0（默认）
        cfg.to_dict()            # 完整嵌套 dict
    """
    config = dict(filter(lambda item: item[1] is not None, (config or {}).items()))
    merged = _deep_merge(default_config(), config)
    if not isinstance(merged['network']['cell_heterogeneity'], bool):
        raise ValueError('network.cell_heterogeneity must be boolean')
    modality_task = merged['modality_masking']
    if (not isinstance(modality_task, dict)
            or set(modality_task) != {'enabled'}
            or not isinstance(modality_task['enabled'], bool)):
        raise ValueError('modality_masking accepts only a boolean enabled setting')
    task = merged["masking"]
    allowed = set(default_config()["masking"])
    if set(task) - allowed:
        raise ValueError("Unknown masking settings; legacy source/target/weight tasks are not supported")
    if not isinstance(task["enabled"], bool):
        raise ValueError("masking.enabled must be boolean")
    selected = task["modalities"]
    if selected is not None:
        if not isinstance(selected, (list, tuple, set)) or any(not isinstance(m, str) or not m for m in selected):
            raise ValueError("masking.modalities must be a collection of modality names")
        if len(set(selected)) != len(selected):
            raise ValueError("masking.modalities must not contain duplicates")
        task["modalities"] = sorted(selected) if isinstance(selected, set) else list(selected)
        explicit = config.get("masking", {})
        if "enabled" in explicit and task["enabled"] != bool(selected):
            raise ValueError("masking.enabled conflicts with masking.modalities")
        task["enabled"] = bool(selected)
    for key in ("max_fraction_by_modality", "min_features_by_modality"):
        if not isinstance(task[key], dict):
            raise ValueError(f"masking.{key} must be a dict")
    for value in [task["max_fraction"], *task["max_fraction_by_modality"].values()]:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 0.5:
            raise ValueError("masking fractions must lie in [0, 0.5]")
    value = task["full_probability"]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("masking.full_probability must lie in [0, 1]")
    for value in [task["min_features"], *task["min_features_by_modality"].values()]:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("masking minimum feature counts must be positive integers")
    return _NS(merged)
