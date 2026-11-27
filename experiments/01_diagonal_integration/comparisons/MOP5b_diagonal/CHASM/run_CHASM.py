
from pathlib import Path
import json
import os
os.chdir(Path(__file__).resolve().parents[1])

# comparisons paired training seeds; mandatory launcher inputs
SEED = int(os.environ['REP_SEED'])
REP_DIR = os.environ['REP_DIR']
os.makedirs(REP_DIR, exist_ok=True)
import random
import numpy as np
random.seed(SEED)
np.random.seed(SEED)
try:
    import torch
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
except ImportError:
    pass
print('REP_SEED=', SEED, 'REP_DIR=', REP_DIR, flush=True)

import numpy as np
if not hasattr(np, "NaN"):
    np.NaN = np.nan

import pandas as pd
import torch
import mudata as md
import os


from CHASM import CHASM, preprocess

DATA_PATH = str(str(__import__("pathlib").Path(__import__("os").environ["MOSAIC_ROOT"]) / "experiments/01_diagonal_integration/comparisons/MOP5b_diagonal/data_hvg.h5mu"))
OUT_CSV = os.path.join(REP_DIR, 'CHASM.csv')

device = "cuda:0" if torch.cuda.is_available() else "cpu"

config = {
    "preprocess": {"modal_min": 5000, "ann_max_genes": 5000},
}

mdata = md.read_h5mu(DATA_PATH)
prep = preprocess(mdata, config=config)
selection = {"config": config, "selected_features": {m: int(n) for m, n in prep.in_data["feat_dims"].items()}}
Path(os.path.join(REP_DIR, 'feature_selection.json')).write_text(json.dumps(selection, indent=2))
print("Feature selection:", selection, flush=True)

feature_names = prep.in_data["feature_names"]
feat_total = prep.in_data["feat_total"]
llm_graph = None  # no_llm: disable language-model graph expansion
# no_llm: 使用 KG（或 Pearson 兜底）作为特征传播图
model = CHASM(prep, llm_graph=llm_graph, device=device, seed=SEED)

# 训练 CHASM；语言模型特征扩图已关闭。
model.train(num_epoch=300)

z, z_mod = model.get_latent_z()
pd.DataFrame(z, index=model.obs_names).to_csv(OUT_CSV)
