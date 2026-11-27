#!/usr/bin/env python3
"""Train a PBMC CHASM reference with random whole-modality masking."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import sys

import mudata as md
import numpy as np
import torch

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "experiments").is_dir() and (p / "data").is_dir())
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "experiments/common"))
from CHASM import CHASM, preprocess
from CHASM.utils import set_seed


def save_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if (HERE / "CHASM.pt").exists():
        raise FileExistsError("Refusing to overwrite the PBMC modality-masking checkpoint")
    if "modality_masking" not in CHASM.default_config():
        raise RuntimeError("Installed CHASM does not support modality masking")
    reference = md.read_h5mu(ROOT / "data/PBMC/data_hvg.h5mu")
    set_seed(args.seed)
    prepared = preprocess(reference, config={
        "preprocess": {"modal_min": 5000, "ann_max_genes": 5000},
        "masking": {"enabled": True}, "modality_masking": {"enabled": True},
    })
    model = CHASM(prepared, llm_graph=None, device=args.device, seed=args.seed)
    package = Path(__import__("inspect").getfile(CHASM)).parent
    metadata = {
        "method": "CHASM", "reference": "PBMC",
        "epochs": args.epochs, "seed": args.seed, "batch_size": 256,
        "learning_rate": 5e-4, "config": model.config.to_dict(),
        "package_directory": str(package),
        "package_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in sorted(package.glob("*.py"))},
        "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
        "reference_cells": len(model.obs_names), "training_complete": False,
    }
    save_json(HERE / "training.json", metadata)
    start = time.monotonic()
    history = model.train(num_epoch=args.epochs, batch_size=256, learning_rate=5e-4)
    losses = history["train_losses"]
    if len(losses) != args.epochs or not np.isfinite(losses).all():
        raise RuntimeError("Training was incomplete or nonfinite")
    if model.corrs is None:
        raise RuntimeError("Training completed without reference graphs")
    model.save_model(HERE / "CHASM.pt")
    torch.save({
        "corr_llm": model.corrs[0].detach().cpu(),
        "corr_kg": model.corrs[1].detach().cpu(),
        "modalities": list(model.modalities),
        "features_by_mod": {m: list(model.in_data["hvgs_by_mod"][m]) for m in model.modalities},
    }, HERE / "CHASM_graphs.pt")
    save_json(HERE / "history.json", history)
    metadata.update(training_complete=True, training_seconds=time.monotonic() - start,
                    final_train_loss=losses[-1])
    save_json(HERE / "training.json", metadata)


if __name__ == "__main__":
    main()
