#!/usr/bin/env python3
"""Train the BMMC CHASM reference with random whole-modality masking."""
import argparse
import json
from pathlib import Path
import sys

import mudata as md
import torch

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "experiments").is_dir() and (p / "data").is_dir())
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "experiments/common"))
from CHASM import CHASM, preprocess
from CHASM.utils import set_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(4)
    set_seed(args.seed)
    reference = md.read_h5mu(ROOT / "data/BMMC/data_hvg.h5mu")
    prepared = preprocess(reference, config={
        "preprocess": {"modal_min": 5000, "ann_max_genes": 5000},
        "masking": {"enabled": True},
        "modality_masking": {"enabled": True},
    })
    model = CHASM(prepared, llm_graph=None, device=args.device, seed=args.seed)
    history = model.train(num_epoch=args.epochs, batch_size=256, learning_rate=5e-4)
    if len(history["train_losses"]) != args.epochs:
        raise RuntimeError("Training did not complete all requested epochs")
    model.save_model(HERE / "CHASM.pt")
    if model.corrs is None:
        raise RuntimeError("Training completed without reference graphs")
    torch.save({
        "corr_llm": model.corrs[0].detach().cpu(),
        "corr_kg": model.corrs[1].detach().cpu(),
        "modalities": list(model.modalities),
        "features_by_mod": {m: list(model.in_data["hvgs_by_mod"][m]) for m in model.modalities},
    }, HERE / "CHASM_graphs.pt")
    (HERE / "training.json").write_text(json.dumps({
        "reference": "BMMC", "epochs": args.epochs, "seed": args.seed,
        "batch_size": 256, "learning_rate": 5e-4, "modality_masking": True,
        "final_train_loss": history["train_losses"][-1],
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
