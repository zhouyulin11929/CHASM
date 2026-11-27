from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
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
import argparse


from CHASM import CHASM, preprocess

DATA_PATHS = {
    "BMMC": str(__import__("pathlib").Path(__import__("os").environ["MOSAIC_ROOT"]).joinpath('data/BMMC/data_hvg.h5mu')),
    "HSPC": str(__import__("pathlib").Path(__import__("os").environ["MOSAIC_ROOT"]).joinpath('data/HSPC/data_hvg.h5mu')),
    "PBMC": str(__import__("pathlib").Path(__import__("os").environ["MOSAIC_ROOT"]).joinpath('data/PBMC/data_hvg.h5mu')),
}
# 各数据集被敲除（遮蔽后插补）的蛋白批次
BATCH_MASKS = {
    "BMMC": "s1d1_cite",
    "HSPC": "donor_13176_cite",
    "PBMC": "batch_1",
}
OUT_CSV_TEMPLATE = "{random_effect}/pred_CHASM.csv"



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="BMMC", choices=list(DATA_PATHS),
                        help="数据集（决定 data 路径与默认敲除批次）")
    parser.add_argument("--batch_mask", default=None,
                        help="覆盖该数据集默认的敲除批次名")
    parser.add_argument("--random_effect", type=str, default="graph-smoothed",
                        choices=["graph-smoothed", "unconstrained", "no"],
                        help="批次效应建模方式")
    parser.add_argument("--cuda", type=int, default=0, help="使用的 GPU 编号")
    parser.add_argument("--epochs", type=int, default=300, help="训练轮数")
    args = parser.parse_args()

    data_path = os.path.expanduser(DATA_PATHS[args.dataset])
    batch_mask = args.batch_mask if args.batch_mask is not None else BATCH_MASKS[args.dataset]
    device = f"cuda:{args.cuda}" if torch.cuda.is_available() else "cpu"

    config = {
        "preprocess": {"modal_min": 5000, "ann_max_genes": 5000},
        "network": {"random_effect": args.random_effect},
    }

    mdata = md.read_h5mu(data_path)
    mask = mdata.mod['protein'].obs['batch'] != batch_mask
    mdata.mod['protein'] = mdata.mod['protein'][mask]
    mdata.update()

    prep = preprocess(mdata, config=config)

    feature_names = prep.in_data["feature_names"]
    feat_total = prep.in_data["feat_total"]
    llm_graph = None  # no_llm: disable language-model graph expansion
    model = CHASM(prep, llm_graph=llm_graph, device=device)
    model.train(num_epoch=args.epochs)

    imp = model.impute_modality('protein', batch=batch_mask)
    out_csv = OUT_CSV_TEMPLATE.format(random_effect=args.random_effect)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    imp.to_csv(out_csv)
    print(f"saved to {out_csv}")


if __name__ == "__main__":
    main()
