#!/usr/bin/env python3
"""Predict external BMMC ADT from a previously trained scVAEIT model."""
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

ROOT = Path(__file__).resolve().parents[6]
DATASET_DIR = Path(__file__).resolve().parent
TEST_DIR = ROOT / "experiments/04_imputation_external_transfer/comparison/BMMC/scVAEIT"
MODEL_DIR = ROOT / "experiments/04_imputation_external_transfer/comparison/BMMC"
sys.path.insert(0, str(TEST_DIR))
from scVAEIT_utils import build_reference_model


def predict(model, dims, offsets, batches, features, query_dir, samples, output):
    with np.load(query_dir / "query_rna.npz", allow_pickle=False) as z:
        cells = pd.Index(z["cells"].astype(str)); qfeatures = z["reference_features"].astype(str).tolist()
        qcounts = z["counts"].astype(np.float32)
    with np.load(query_dir / "query_protein.npz", allow_pickle=False) as z:
        target_cells = pd.Index(z["cells"].astype(str)); pfeatures = z["reference_features"].astype(str).tolist()
        truth = z["counts"].astype(np.float64)
    if not cells.equals(target_cells):
        raise ValueError("RNA/ADT cell order mismatch")
    rpos = pd.Index(features[0]).get_indexer(qfeatures)
    ppos = pd.Index(features[2]).get_indexer(pfeatures)
    if (rpos < 0).any() or (ppos < 0).any():
        raise ValueError("Query feature outside reference vocabulary")
    query_x = np.zeros((len(cells), int(dims.sum())), dtype=np.float32)
    query_x[:, rpos] = qcounts
    query_mask = np.full((1, int(dims.sum())), -1.0, dtype=np.float32)
    query_mask[:, rpos] = 0.0
    pred = np.zeros((len(cells), dims[2]), dtype=np.float64)
    for batch in batches:
        covariate = model.cat_enc.transform(np.full((len(cells), 1), batch, dtype=object)).toarray().astype(np.float32)
        dataset = tf.data.Dataset.from_tensor_slices((query_x, covariate,
                    np.zeros(len(cells), dtype=np.int32), np.arange(len(cells), dtype=np.int32)))
        options = tf.data.Options(); options.threading.private_threadpool_size = 2
        dataset = dataset.with_options(options).batch(128).prefetch(1)
        recon = model.vae.get_recon(dataset, len(cells), False, masks=tf.constant(query_mask),
                                    zero_out=True, return_mean=True, L=samples, training=False)
        values = np.maximum(recon[:, offsets[2]:offsets[3]], 0.0)
        pred += values / np.maximum(values.sum(axis=1, keepdims=True), 1e-12) / len(batches)
    pred = pred[:, ppos]; pred /= np.maximum(pred.sum(axis=1, keepdims=True), 1e-12)
    truth /= np.maximum(truth.sum(axis=1, keepdims=True), 1.0)
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(truth, index=cells, columns=pfeatures).to_csv(output / "true_relative.csv")
    pd.DataFrame(pred, index=cells, columns=pfeatures).to_csv(output / "pred_relative.csv")
    print(f"{query_dir.parent.name}/{query_dir.name}: {len(cells)} cells x {len(pfeatures)} proteins", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("BMMC", "HSPC"), required=True)
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
    tf.keras.utils.set_random_seed(args.seed)
    reference = md.read_h5mu(ROOT / "data" / args.dataset / "data_hvg.h5mu")
    model, _ = build_reference_model(reference)
    model_dir = MODEL_DIR / "scVAEIT"
    checkpoint_dir = model_dir / "model"
    checkpoint = tf.train.latest_checkpoint(str(checkpoint_dir))
    metadata_path = model_dir / "metadata.npz"
    if checkpoint is None or not metadata_path.is_file():
        raise FileNotFoundError(
            f"No completed scVAEIT model for {args.dataset}: expected a TensorFlow "
            f"checkpoint in {checkpoint_dir} and metadata at {metadata_path}. "
            f"Run test/{args.dataset}/train_scVAEIT.py first."
        )
    with np.load(metadata_path, allow_pickle=False) as meta:
        dims = meta["dims"]
        offsets = meta["offsets"]
        batches = meta["decode_batches"].astype(str).tolist()
        features = [meta[f"features_{name}"].astype(str).tolist()
                    for name in ("rna", "atac", "protein")]
    model.load_model(str(checkpoint_dir))
    extroot = DATASET_DIR / "processed"
    names = sorted(path.name for path in extroot.iterdir() if path.is_dir() and (path / "query.h5mu").is_file()) if args.dataset == "BMMC" else ["BF21-CD34", "BM27-CD34", "WF26-CD34", "WM34-CD34"]
    for name in names:
        query_dir = extroot / name
        result_name = DATASET_DIR.name if name == "all" else f"{DATASET_DIR.name}_{name}"
        output = ROOT / "experiments/04_imputation_external_transfer/comparison/BMMC/scVAEIT" / result_name
        predict(model, dims, offsets, batches, features, query_dir, args.samples, output)


if __name__ == "__main__":
    main()
