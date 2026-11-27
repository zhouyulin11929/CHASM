"""PBMC cell-heterogeneity ablation, using the PBMC CHASM configuration.

Run on the GPU server with the CHASM conda environment. Both masking tasks are off.
"""
from pathlib import Path
import argparse
import json
import os
import random

import numpy as np
if not hasattr(np, "NaN"):
    np.NaN = np.nan
import pandas as pd
import torch
import mudata as md

ROOT = Path(__file__).resolve().parents[5]
os.chdir(ROOT)
from CHASM import CHASM, preprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell-heterogeneity", choices=["on", "off"], required=True)
    parser.add_argument("--cuda", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    enabled = args.cell_heterogeneity == "on"
    config = {
        "preprocess": {"modal_min": 2000, "ann_max_genes": 2000},
        "network": {"random_effect": "graph-smoothed", "cell_heterogeneity": enabled},
        "masking": {"enabled": False},
        "modality_masking": {"enabled": False},
    }
    output = Path(__file__).resolve().parent / args.cell_heterogeneity
    output.mkdir(parents=True, exist_ok=True)
    with (output / "run_config.json").open("w") as handle:
        json.dump({"config": config, "seed": args.seed, "epochs": 300,
                   "data": "data/PBMC/data_hvg.h5mu", "device": f"cuda:{args.cuda}"},
                  handle, indent=2)

    mdata = md.read_h5mu(str(__import__("pathlib").Path(__import__("os").environ["MOSAIC_ROOT"]).joinpath('data/PBMC/data_hvg.h5mu')))
    prep = preprocess(mdata, config=config)
    model = CHASM(prep, llm_graph=None, device=f"cuda:{args.cuda}")
    model.train(num_epoch=300)
    z, _ = model.get_latent_z()
    pd.DataFrame(z, index=model.obs_names).to_csv(output / "z.csv")
    print(f"Saved {output / 'z.csv'}", flush=True)


if __name__ == "__main__":
    main()
