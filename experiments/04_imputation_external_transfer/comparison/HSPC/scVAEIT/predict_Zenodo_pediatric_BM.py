#!/usr/bin/env python3
"""Predict pediatric bone marrow ADT from HSPC RNA using saved scVAEIT."""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")

import mudata as md
import numpy as np
import pandas as pd
import tensorflow as tf

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "experiments").is_dir() and (p / "data").is_dir())
MODEL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL_DIR))
from scVAEIT_utils import build_reference_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
    tf.keras.utils.set_random_seed(args.seed)

    reference = md.read_h5mu(ROOT / "data" / "HSPC" / "data_hvg.h5mu")
    model, _ = build_reference_model(reference)
    model_dir = MODEL_DIR
    checkpoint_dir = model_dir / "model"
    checkpoint = tf.train.latest_checkpoint(str(checkpoint_dir))
    if checkpoint is None or not (model_dir / "metadata.npz").is_file():
        raise FileNotFoundError(f"No completed HSPC scVAEIT model in {model_dir}")
    with np.load(model_dir / "metadata.npz", allow_pickle=False) as meta:
        dims, offsets = meta["dims"], meta["offsets"]
        batches = meta["decode_batches"].astype(str).tolist()
        features = [meta[f"features_{name}"].astype(str).tolist()
                    for name in ("rna", "atac", "protein")]
    model.load_model(str(checkpoint_dir))

    query_dir = Path(__file__).resolve().parents[1] / "datasets/Zenodo_pediatric_BM/processed/all"
    with np.load(query_dir / "query_rna.npz", allow_pickle=False) as z:
        cells = pd.Index(z["cells"].astype(str))
        query_rna_features = z["reference_features"].astype(str).tolist()
        query_rna = z["counts"].astype(np.float32)
    with np.load(query_dir / "query_protein.npz", allow_pickle=False) as z:
        protein_cells = pd.Index(z["cells"].astype(str))
        protein_features = z["reference_features"].astype(str).tolist()
        truth = z["counts"].astype(np.float64)
    if not cells.equals(protein_cells):
        raise ValueError("RNA/ADT cell order mismatch")

    rpos = pd.Index(features[0]).get_indexer(query_rna_features)
    ppos = pd.Index(features[2]).get_indexer(protein_features)
    if (rpos < 0).any() or (ppos < 0).any():
        raise ValueError("Query feature outside the trained HSPC model vocabulary")
    query_x = np.zeros((len(cells), int(dims.sum())), dtype=np.float32)
    query_x[:, rpos] = query_rna
    query_mask = np.full((1, int(dims.sum())), -1.0, dtype=np.float32)
    query_mask[:, rpos] = 0.0
    pred = np.zeros((len(cells), dims[2]), dtype=np.float64)
    for batch in batches:
        covariate = model.cat_enc.transform(np.full((len(cells), 1), batch, dtype=object)).toarray().astype(np.float32)
        dataset = tf.data.Dataset.from_tensor_slices((query_x, covariate,
                    np.zeros(len(cells), dtype=np.int32), np.arange(len(cells), dtype=np.int32)))
        options = tf.data.Options()
        options.threading.private_threadpool_size = 2
        dataset = dataset.with_options(options).batch(128).prefetch(1)
        recon = model.vae.get_recon(dataset, len(cells), False, masks=tf.constant(query_mask),
                                    zero_out=True, return_mean=True, L=args.samples, training=False)
        values = np.maximum(recon[:, offsets[2]:offsets[3]], 0.0)
        pred += values / np.maximum(values.sum(axis=1, keepdims=True), 1e-12) / len(batches)
    pred = pred[:, ppos]
    pred /= np.maximum(pred.sum(axis=1, keepdims=True), 1e-12)
    truth /= np.maximum(truth.sum(axis=1, keepdims=True), 1.0)
    output = Path(__file__).resolve().parent / "Zenodo_pediatric_BM"
    output.mkdir(exist_ok=True)
    pd.DataFrame(truth, index=cells, columns=protein_features).to_csv(output / "true_relative.csv")
    pd.DataFrame(pred, index=cells, columns=protein_features).to_csv(output / "pred_relative.csv")
    print(f"HSPC pediatric BM: {len(cells)} cells x {len(protein_features)} proteins", flush=True)


if __name__ == "__main__":
    main()
