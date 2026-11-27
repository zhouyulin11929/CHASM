#!/usr/bin/env python3
"""Run the saved BMMC scVAEIT model on all prepared samples."""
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
HERE = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "experiments/04_imputation_external_transfer/comparison/BMMC/scVAEIT"
sys.path.insert(0, str(MODEL_DIR))
from scVAEIT_utils import build_reference_model


def predict(model, dims, offsets, batches, features, query_dir, samples):
    with np.load(query_dir / "query_rna.npz", allow_pickle=False) as data:
        cells = pd.Index(data["cells"].astype(str))
        query_features = data["reference_features"].astype(str).tolist()
        counts = data["counts"].astype(np.float32)
    with np.load(query_dir / "query_protein.npz", allow_pickle=False) as data:
        target_cells = pd.Index(data["cells"].astype(str))
        protein_features = data["reference_features"].astype(str).tolist()
        truth = data["counts"].astype(np.float64)
    if not cells.equals(target_cells):
        raise ValueError(f"RNA/ADT cell mismatch in {query_dir.name}")
    rna_positions = pd.Index(features[0]).get_indexer(query_features)
    protein_positions = pd.Index(features[2]).get_indexer(protein_features)
    if (rna_positions < 0).any() or (protein_positions < 0).any():
        raise ValueError(f"Features outside trained reference vocabulary in {query_dir.name}")
    query_x = np.zeros((len(cells), int(dims.sum())), dtype=np.float32)
    query_x[:, rna_positions] = counts
    query_mask = np.full((1, int(dims.sum())), -1.0, dtype=np.float32)
    query_mask[:, rna_positions] = 0.0
    prediction = np.zeros((len(cells), dims[2]), dtype=np.float64)
    for batch in batches:
        covariate = model.cat_enc.transform(np.full((len(cells), 1), batch, dtype=object)).toarray().astype(np.float32)
        dataset = tf.data.Dataset.from_tensor_slices((query_x, covariate,
                    np.zeros(len(cells), dtype=np.int32), np.arange(len(cells), dtype=np.int32)))
        options = tf.data.Options()
        options.threading.private_threadpool_size = 2
        dataset = dataset.with_options(options).batch(128).prefetch(1)
        recon = model.vae.get_recon(dataset, len(cells), False, masks=tf.constant(query_mask),
                                    zero_out=True, return_mean=True, L=samples, training=False)
        values = np.maximum(recon[:, offsets[2]:offsets[3]], 0.0)
        prediction += values / np.maximum(values.sum(axis=1, keepdims=True), 1e-12) / len(batches)
    prediction = prediction[:, protein_positions]
    prediction /= np.maximum(prediction.sum(axis=1, keepdims=True), 1e-12)
    truth /= np.maximum(truth.sum(axis=1, keepdims=True), 1.0)
    output = ROOT / "experiments/04_imputation_external_transfer/comparison/BMMC/scVAEIT" / query_dir.parent.name / query_dir.name
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(truth, index=cells, columns=protein_features).to_csv(output / "true_relative.csv")
    pd.DataFrame(prediction, index=cells, columns=protein_features).to_csv(output / "pred_relative.csv")
    print(f"scVAEIT {query_dir.name}: {len(cells)} cells x {len(protein_features)} proteins", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.shard_count:
        raise ValueError("shard-index must be in [0, shard-count)")
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
    tf.keras.utils.set_random_seed(1234)
    reference = md.read_h5mu(ROOT / "data/BMMC/data_hvg.h5mu")
    model, _ = build_reference_model(reference)
    checkpoint_dir = MODEL_DIR / "model"
    checkpoint = tf.train.latest_checkpoint(str(checkpoint_dir))
    metadata_path = MODEL_DIR / "metadata.npz"
    if checkpoint is None or not metadata_path.is_file():
        raise FileNotFoundError("Completed BMMC scVAEIT checkpoint or metadata not found")
    with np.load(metadata_path, allow_pickle=False) as metadata:
        dims = metadata["dims"]
        offsets = metadata["offsets"]
        batches = metadata["decode_batches"].astype(str).tolist()
        features = [metadata[f"features_{name}"].astype(str).tolist()
                    for name in ("rna", "atac", "protein")]
    model.load_model(str(checkpoint_dir))
    query_dirs = sorted(p.parent for p in (HERE / "processed").rglob("query_rna.npz"))
    query_dirs = query_dirs[args.shard_index::args.shard_count]
    failures = []
    for query_dir in query_dirs:
        output = ROOT / "experiments/04_imputation_external_transfer/comparison/BMMC/scVAEIT" / query_dir.parent.name / query_dir.name
        if ((output / "pred_relative.csv").is_file()
                and (output / "true_relative.csv").is_file()):
            print(f"SKIP scVAEIT {query_dir.parent.name}/{query_dir.name}: prediction already exists", flush=True)
            continue
        try:
            predict(model, dims, offsets, batches, features, query_dir, args.samples)
        except Exception as error:
            failures.append((query_dir.name, repr(error)))
            print(f"ERROR scVAEIT {query_dir.name}: {error!r}", flush=True)
    if failures:
        raise SystemExit(f"{len(failures)} samples failed; see logs/scVAEIT.log")


if __name__ == "__main__":
    main()
