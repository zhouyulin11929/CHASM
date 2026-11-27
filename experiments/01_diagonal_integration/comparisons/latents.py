# -*- coding: utf-8 -*-
"""把 5_diagonal_integration 各方法的原始产出统一成 latent DataFrame。

统一约定
--------
- 返回 DataFrame：index = 细胞名（h5mu 的 obs_names，方法内部顺序不同则由这里
  重建为与产出一致），列 = 潜在维度（z0 ... z{d-1}）。
- 每个方法行数 = 该产出实际覆盖的细胞数；不同方法的行序/覆盖可以不彼此相同，
  make_umap 会按 index 与 data_hvg.h5mu 元信息对齐。
- 若方法结果文件缺失，显式抛 FileNotFoundError（由调用方决定跳过）。

各方法读取规则（与 run/ 下脚本一一对应，顺序务必一致）：
- CHASM   : CHASM/CHASM.csv，index 即 obs_names（atac 段 + rna 段）。
- GLUE    : GLUE/glue.h5mu，逐模态取 obsm['X_glue']，按模态先后拼行；
            index = 各模态 obs_names。
- mmAAVI  : mmAAVI/mmAAVI.h5mu，统一潜在 mdata.obsm['mmAAVI_z']，index = obs_names。
- scMoMaT : scMoMaT/scMoMaT.npy + data_hvg.h5mu；批次顺序镜像 run/scMoMaT.py
            （muto2021 按批次值排序；triple/MOP5b 按 f"{mod}|{batch}" 排序），
            每个批次内 = 该模态该批次的细胞（模态 obs 顺序）。
- SCOT    : SCOT/SCOT.npy，行 = 成对模态拼接（见 datasets.SCOT_MODS），顺序同
            run/SCOT.py 的 vstack([aligned_domain1, aligned_domain2])。
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments" / "common"))

import numpy as np
import pandas as pd
import mudata as md

from datasets import data_path, method_out_dir, require_dataset, SCOT_MODS
from integration_helpers import (load_metadata, as_latent_dataframe as _as_zdf,
                                  read_csv_latent as _read_csv_latent)


def load_mdata(dataset):
    return md.read_h5mu(data_path(dataset))


# ---------------------------------------------------------------- CHASM
def read_CHASM(dataset):
    path = method_out_dir(dataset, "CHASM", _REP) / "CHASM.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    return _read_csv_latent(path)


# ---------------------------------------------------------------- GLUE
def read_glue(dataset):
    path = method_out_dir(dataset, "GLUE", _REP) / "glue.h5mu"
    if not path.exists():
        raise FileNotFoundError(path)
    m = md.read_h5mu(str(path))
    parts, dim = [], None
    for modname, mod in m.mod.items():
        if "X_glue" not in mod.obsm:
            continue
        z = mod.obsm["X_glue"]
        dim = z.shape[1] if dim is None else dim
        if z.shape[1] != dim:
            raise ValueError(f"GLUE 模态 {modname} 潜在维度不一致: {z.shape[1]} vs {dim}")
        parts.append(_as_zdf(z, mod.obs_names))
    if not parts:
        raise FileNotFoundError(f"{path}: 没有任何模态含 obsm['X_glue']")
    return pd.concat(parts, axis=0)


# ---------------------------------------------------------------- mmAAVI
def read_mmaavi(dataset):
    path = method_out_dir(dataset, "mmAAVI", _REP) / "mmAAVI.h5mu"
    if not path.exists():
        raise FileNotFoundError(path)
    m = md.read_h5mu(str(path))
    for key in ("mmAAVI_z", "z", "latent"):
        if key in m.obsm:
            return _as_zdf(m.obsm[key], m.obs_names)
    # 兜底：模态级潜在（mmAAVI 老版本把潜在写到各模态 obsm）
    parts = []
    for modname, mod in m.mod.items():
        for key in ("mmAAVI_z", "z", "latent"):
            if key in mod.obsm:
                parts.append(_as_zdf(mod.obsm[key], mod.obs_names))
                break
    if parts:
        return pd.concat(parts, axis=0)
    raise FileNotFoundError(
        f"{path}: 未找到统一潜在（mdata.obsm 无 mmAAVI_z/z/latent）"
    )


# ---------------------------------------------------------------- scMoMaT
def _scmomat_combos(mdata, dataset):
    """镜像 run/scMoMaT.py 的批次顺序。返回 [(sortkey, mod, batch_value)]。"""
    combos = []
    for modname, mod in mdata.mod.items():
        for b in mod.obs["batch"].astype(str).unique():
            if dataset == "muto2021":
                # muto2021: 批次名自带模态前缀（atac_<uuid>/rna_<uuid>），
                # run 脚本直接 sorted(batches_rna | batches_atac)
                combos.append((b, modname, b))
            else:
                # triple / MOP5b: 跨模态批次值可能碰撞，run 脚本用 f"{mod}|{batch}"
                combos.append((f"{modname}|{b}", modname, b))
    combos.sort(key=lambda x: x[0])
    return combos


def _scmomat_cell_order(mdata, dataset):
    cells = []
    for _, modname, b in _scmomat_combos(mdata, dataset):
        mod = mdata.mod[modname]
        mask = (mod.obs["batch"].astype(str) == b).values
        cells.extend(list(mod.obs_names[mask]))
    return cells


def read_scmomat(dataset):
    path = method_out_dir(dataset, "scMoMaT", _REP) / "scMoMaT.npy"
    if not path.exists():
        raise FileNotFoundError(path)
    z = np.load(str(path))
    mdata = load_mdata(dataset)
    cells = _scmomat_cell_order(mdata, dataset)
    if len(cells) != z.shape[0]:
        raise ValueError(
            f"scMoMaT 行数 {z.shape[0]} 与按 run 脚本重建的细胞数 {len(cells)} 不一致，"
            "请检查该数据集的批次顺序约定"
        )
    return _as_zdf(z, cells)


# ---------------------------------------------------------------- SCOT
def read_scot(dataset):
    path = method_out_dir(dataset, "SCOT", _REP) / "SCOT.npy"
    if not path.exists():
        raise FileNotFoundError(path)
    z = np.load(str(path))
    mdata = load_mdata(dataset)
    mods = SCOT_MODS[dataset]
    parts = []
    for modname in mods:
        parts.append(list(mdata.mod[modname].obs_names))
    cells = parts[0] + parts[1] if len(parts) == 2 else np.concatenate(parts)
    if len(cells) != z.shape[0]:
        raise ValueError(
            f"SCOT 行数 {z.shape[0]} 与 {mods} 的细胞总数 {len(cells)} 不一致，"
            "请核对 datasets.SCOT_MODS 的模态顺序"
        )
    return _as_zdf(z, cells)


# ---------------------------------------------------------------- Palette
def read_palette(dataset):
    path = method_out_dir(dataset, "Palette", _REP) / "integ.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    return _read_csv_latent(path)


# ---------------------------------------------------------------- dispatch
_READERS = {
    "CHASM": read_CHASM,
    "GLUE": read_glue,
    "mmAAVI": read_mmaavi,
    "scMoMaT": read_scmomat,
    "SCOT": read_scot,
    "Palette": read_palette,
}


def load_latent(dataset, method, rep):
    global _REP
    _REP = rep
    require_dataset(dataset)
    if method not in _READERS:
        raise ValueError(f"未知方法 {method!r}，可选：{list(_READERS)}")
    z = _READERS[method](dataset)
    if not z.index.is_unique:
        raise ValueError('Unexpected duplicate cell IDs')
    return z
