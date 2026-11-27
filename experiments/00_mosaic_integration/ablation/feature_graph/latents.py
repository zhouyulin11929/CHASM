# -*- coding: utf-8 -*-
"""把 6_integration_llm 各 LLM 方法（method）的 res/ 产出统一成 latent DataFrame。

统一约定
--------
- 每个方法通过 run_CHASM.py（整合版）把全局融合 latent z 存为
  <method>/z.csv；本模块直接读取该文件。
- 返回 DataFrame：index = 细胞名（与 data_hvg.h5mu 的 obs_names 一致），
  列 = 潜在维度（z0 ... z{d-1}）。

用法: conda activate CHASM && python make_umap.py --dataset PBMC
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import mudata as md

from datasets import data_path, res_dir, require_dataset


def load_mdata(dataset):
    return md.read_h5mu(data_path(dataset))


def load_metadata(mdata):
    """从 h5mu 提取 batch / cell_type 元信息（index = obs_names）。

    顶层 obs 为空时，从各模态 obs combine_first 合并（mosaic 数据不同模态
    覆盖不同细胞）。
    """
    meta = pd.DataFrame(index=mdata.obs_names)
    for col in ("batch", "cell_type"):
        if col in mdata.obs.columns:
            meta[col] = mdata.obs[col].astype(str)
        else:
            found = None
            for m in mdata.mod.keys():
                if col in mdata.mod[m].obs.columns:
                    s = mdata.mod[m].obs[col].astype(str).reindex(mdata.obs_names)
                    found = s if found is None else found.combine_first(s)
            if found is not None:
                meta[col] = found.astype(str)
    return meta


def _read_csv_latent(path):
    df = pd.read_csv(path, index_col=0)
    df.columns = [f"z{i}" for i in range(df.shape[1])]
    return df


def load_latent(dataset, method):
    require_dataset(dataset)
    path = res_dir(dataset) / method / "z.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    return _read_csv_latent(path)
