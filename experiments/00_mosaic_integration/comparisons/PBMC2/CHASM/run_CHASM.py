
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parents[1])

# ---- comparisons rep/seed protocol (auto-injected; see README.md) ----
import os as _rp_os
SEED = int(_rp_os.environ["REP_SEED"])
REP_DIR = _rp_os.environ["REP_DIR"]
_rp_os.makedirs(REP_DIR, exist_ok=True)
import random as _rp_random
import numpy as _rp_np
_rp_random.seed(SEED)
_rp_np.random.seed(SEED % 2**32)
try:
    import torch as _rp_torch
    _rp_torch.manual_seed(SEED)
    _rp_torch.cuda.manual_seed_all(SEED)
except Exception:
    pass
try:
    import tensorflow as _rp_tf
    _rp_tf.random.set_seed(SEED)
except Exception:
    pass
for _rp_pl_name in ("lightning.pytorch", "pytorch_lightning"):
    try:
        __import__(_rp_pl_name).seed_everything(SEED)
        break
    except Exception:
        continue
# ---- end comparisons seed/rep protocol ----

import numpy as np
if not hasattr(np, "NaN"):
    np.NaN = np.nan

import pandas as pd
import torch
import mudata as md
import os

# HuggingFace 模型本地缓存（服务器无外网）：SapBERT 在 /Data/models/hub
os.environ.setdefault("HF_HUB_CACHE", "/Data/models/hub")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from CHASM import CHASM, preprocess

DATA_PATH = os.path.expanduser(str(__import__("pathlib").Path(__import__("os").environ["MOSAIC_ROOT"]) / "data/PBMC2/data_hvg.h5mu"))
OUT_DIR = REP_DIR          # 整合 latent（z.csv）输出目录

# 设置与 5_random_effect_modelling_integration 的 graph-smoothed 完全一致：
# preprocess modal_min/ann_max_genes=2000，network.random_effect='graph-smoothed'
RANDOM_EFFECT = "graph-smoothed"


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    config = {
        "preprocess": {"modal_min": 2000, "ann_max_genes": 2000},
        "network": {"random_effect": RANDOM_EFFECT},
        "masking": {"enabled": True},
        "modality_masking": {"enabled": True},
    }

    mdata = md.read_h5mu(DATA_PATH)
    prep = preprocess(mdata, config=config)

    feature_names = prep.in_data["feature_names"]
    feat_total = prep.in_data["feat_total"]
    llm_graph = None  # no_llm: disable language-model graph expansion
    # no_llm: 使用 KG（或 Pearson 兜底）作为特征传播图
    model = CHASM(prep, llm_graph=llm_graph, device=device, seed=SEED)

    # 训练 CHASM；语言模型特征扩图已关闭。
    model.train(num_epoch=300)

    z, z_mod = model.get_latent_z()

    # 只需要整合结果（latent），重建/bias 不在此输出
    os.makedirs(OUT_DIR, exist_ok=True)
    pd.DataFrame(z, index=model.obs_names).to_csv(os.path.join(OUT_DIR, "z.csv"))
    print(f"saved to {OUT_DIR}/z.csv")


if __name__ == "__main__":
    main()
