"""Train one CHASM batch-effect variant on imbalanced PBMC without masking."""
from pathlib import Path
import argparse
import os

import numpy as np
if not hasattr(np, "NaN"):
    np.NaN = np.nan
import pandas as pd
import torch
import mudata as md
from CHASM import CHASM, preprocess

HERE = Path(__file__).resolve().parent
VARIANTS = ("graph-smoothed", "unconstrained", "no")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--random-effect", required=True, choices=VARIANTS)
    parser.add_argument("--cuda", type=int, default=0)
    args = parser.parse_args()
    os.chdir(HERE)

    config = {
        "preprocess": {"modal_min": 2000, "ann_max_genes": 2000},
        "network": {"random_effect": args.random_effect},
        "masking": {"enabled": False},
        "modality_masking": {"enabled": False},
    }
    mdata = md.read_h5mu(HERE / "data/data_hvg.h5mu")
    prep = preprocess(mdata, config=config)
    device = f"cuda:{args.cuda}" if torch.cuda.is_available() else "cpu"
    model = CHASM(prep, llm_graph=None, device=device)
    model.train(num_epoch=300)
    z, _ = model.get_latent_z()
    out_dir = HERE / "CHASM" / args.random_effect
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(z, index=model.obs_names).to_csv(out_dir / "z.csv")
    print(f"saved {out_dir / 'z.csv'}", flush=True)


if __name__ == "__main__":
    main()
