
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parents[1])
import os
import os.path as osp
import logging
from argparse import ArgumentParser

import numpy as np
if not hasattr(np, "NaN"):
    np.NaN = np.nan
import pandas as pd
import anndata as ad
import scanpy as sc
import biothings_client as bc
from mudata import MuData
from scipy import sparse as sp
from tqdm import tqdm
from mmAAVI.genomic import Bed
from mmAAVI.preprocess import log1p_norm, lsi
import torch
from mmAAVI import MMAAVI
from mmAAVI.preprocess import merge_obs_from_all_modalities
use_gpu = True  # set it to True to use GPU and False to use CPU
device = torch.device("cuda:0")
import mudata as md
mdata = md.read_h5mu(os.path.expanduser(str(__import__("pathlib").Path(__import__("os").environ["MOSAIC_ROOT"]).joinpath('experiments/00_mosaic_integration/comparison/PBMC_imbalance/data/data_hvg_norm.h5mu'))))

model = MMAAVI(
    # input_key="log1p_norm",   # the key of mudata.mod[xxx].obsm which will be fed into model
    # output_key=None,          # the key of mudata.mod[xxx].obsm which will be reconstracted, None means mudata.mod[xxx].X
    # batch_key="batch",        # the key of mudata.obs[xxx] which will be considered as batch indices
    # # sslabel_key="sslabel",  # the key of mudata.obs[xxx] which will be considered as semi-supervised label, np.NaN or NA will be considered as unlabeled.
    # net_key="net",  # the key of mudata.varp[xxx] which will be considered as guidance graph
    # dim_c=10,
    # num_workers=0,
    dim_c=8,
    input_key="log1p_norm",
    net_key="net",
    balance_sample="max",
    num_workers=4,
    #max_epochs=1,  # 修改训练轮数
)
model.fit(mdata)

mdata.write("mmAAVI/mmAAVI.h5mu")


