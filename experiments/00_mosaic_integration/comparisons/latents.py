# -*- coding: utf-8 -*-
"""把 comparisons 各整合方法 rep 目录内的产出统一成 latent DataFrame。

按数据集、方法和重复编号读取，路径为
``<dataset>/<method>/rep{k>/<固定文件名>``（见 datasets.method_out_dir）。
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments" / "common"))

import pandas as pd
import mudata as md
import anndata as ad

from datasets import data_path, method_out_dir, require_dataset
from integration_helpers import (load_metadata, as_latent_dataframe as _as_zdf,
                                  read_csv_latent as _read_csv_latent)


def load_mdata(dataset):
    return md.read_h5mu(data_path(dataset))


def _csv_latent(dataset, method, rep, filename):
    path = method_out_dir(dataset, method, rep) / filename
    if not path.exists():
        raise FileNotFoundError(path)
    return _read_csv_latent(path)


def read_CHASM(dataset, rep):
    return _csv_latent(dataset, "CHASM", rep, "z.csv")


def read_scmomat(dataset, rep):
    return _csv_latent(dataset, "scMoMaT", rep, "scMoMaT.csv")


def read_midas(dataset, rep):
    return _csv_latent(dataset, "MIDAS", rep, "MIDAS.csv")


def read_scvaeit(dataset, rep):
    return _csv_latent(dataset, "scVAEIT", rep, "scVAEIT.csv")


def read_mmaavi(dataset, rep):
    path = method_out_dir(dataset, "mmAAVI", rep) / "mmAAVI.h5mu"
    if not path.exists():
        raise FileNotFoundError(path)
    m = md.read_h5mu(str(path))
    for key in ("mmAAVI_z", "z", "latent"):
        if key in m.obsm:
            return _as_zdf(m.obsm[key], m.obs_names)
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


def read_ace(dataset, rep):
    path = method_out_dir(dataset, "ACE", rep) / "stage2_integ.h5ad"
    if not path.exists():
        raise FileNotFoundError(path)
    a = ad.read_h5ad(str(path))
    X = a.X
    if hasattr(X, "toarray"):
        X = X.toarray()
    return _as_zdf(X, a.obs_names)



def read_stabmap(dataset, rep):
    return _csv_latent(dataset, "StabMap", rep, "StabMap.csv")


def read_palette(dataset, rep):
    return _csv_latent(dataset, "Palette", rep, "integ.csv")


_READERS = {
    "CHASM": read_CHASM,
    "scMoMaT": read_scmomat,
    "MIDAS": read_midas,
    "scVAEIT": read_scvaeit,
    "mmAAVI": read_mmaavi,
    "ACE": read_ace,
    "StabMap": read_stabmap,
    "Palette": read_palette,
}


def load_latent(dataset, method, rep):
    require_dataset(dataset)
    if method not in _READERS:
        raise ValueError(f"未知方法 {method!r}，可选：{list(_READERS)}")
    return _READERS[method](dataset, rep)
