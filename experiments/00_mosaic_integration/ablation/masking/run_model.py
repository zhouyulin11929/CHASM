#!/usr/bin/env python3
"""Train one matched CHASM mosaic-integration ablation model."""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
TASK = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "experiments" / "common"))
os.environ.setdefault("HF_HUB_CACHE", "/Data/models/hub")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import mudata as md
import numpy as np
import pandas as pd
import torch
from CHASM import CHASM, preprocess
from CHASM.utils import set_seed
from make_umap import collect_metadata, generate_umap

DATASETS = ("BMMC", "HSPC", "PBMC", "PBMC2")
METHODS = ("no_masking", "masking")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if "modality_masking" not in CHASM.default_config():
        raise RuntimeError("The imported CHASM package does not support modality masking")

    output = TASK / args.dataset / args.method
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    data_path = ROOT / "data" / args.dataset / "data_hvg.h5mu"
    mdata = md.read_h5mu(data_path)
    config = {
        "preprocess": {"modal_min": 2000, "ann_max_genes": 2000},
        "network": {"random_effect": "graph-smoothed"},
        "masking": {"enabled": args.method == "masking"},
        "modality_masking": {"enabled": args.method == "masking"},
    }
    set_seed(args.seed)
    prepared = preprocess(mdata, config=config)
    set_seed(args.seed)
    model = CHASM(prepared, llm_graph=None, device=args.device, seed=args.seed)
    history = model.train(num_epoch=args.epochs, batch_size=256, learning_rate=5e-4)
    losses = np.asarray(history["train_losses"], dtype=float)
    if len(losses) != args.epochs or not np.isfinite(losses).all():
        raise RuntimeError("Training did not produce finite loss values for every epoch")

    set_seed(args.seed)
    latent, _ = model.get_latent_z(batch_size=256)
    if not np.isfinite(latent).all():
        raise RuntimeError("Latent representation contains non-finite values")
    latent = pd.DataFrame(latent, index=model.obs_names)
    latent.to_csv(output / "latent.csv")
    generate_umap(latent, collect_metadata(mdata), args.method, output)
    print(f"COMPLETE {args.dataset} {args.method}: {output}", flush=True)


if __name__ == "__main__":
    main()
