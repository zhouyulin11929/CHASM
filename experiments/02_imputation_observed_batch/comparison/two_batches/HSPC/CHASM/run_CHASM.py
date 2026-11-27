
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parents[1])
import numpy as np
if not hasattr(np, "NaN"):
    np.NaN = np.nan

import os
# HuggingFace 模型本地缓存（服务器无外网）：SapBERT 在 /Data/models/hub
os.environ.setdefault("HF_HUB_CACHE", "/Data/models/hub")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import pandas as pd
import torch
import mudata as md


from CHASM import CHASM, preprocess

DATA_PATH = str(__import__("pathlib").Path(__import__("os").environ["MOSAIC_ROOT"]).joinpath('data/HSPC/data_hvg.h5mu'))
BATCH_MASKS = ["donor_13176_cite", "donor_31800_cite"]
OUT_CSV = "CHASM/pred_CHASM.csv"


device = "cuda:0" if torch.cuda.is_available() else "cpu"

config = {
    "preprocess": {"modal_min": 5000, "ann_max_genes": 5000},
    "masking": {"enabled": True},
    "modality_masking": {"enabled": True},
}

mdata = md.read_h5mu(DATA_PATH)
mask = ~mdata.mod['protein'].obs['batch'].isin(BATCH_MASKS)
mdata.mod['protein'] = mdata.mod['protein'][mask]
mdata.update()

prep = preprocess(mdata, config=config)

feature_names = prep.in_data["feature_names"]
feat_total = prep.in_data["feat_total"]
llm_graph = None  # no_llm: disable language-model graph expansion
model = CHASM(prep, llm_graph=llm_graph, device=device)
model.train(num_epoch=300)

imp = model.impute_modality('protein', batch=BATCH_MASKS)
imp.to_csv(OUT_CSV)
print(f"saved to {OUT_CSV}")
