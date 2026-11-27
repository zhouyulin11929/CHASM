#!/usr/bin/env python
"""Leave-one-batch-out scVAEIT RNA-to-protein prediction."""
import argparse
import os
import tempfile
from pathlib import Path

os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")

import mudata as md
import numpy as np
import pandas as pd
import tensorflow as tf
from scipy import sparse
from scVAEIT import VAEIT

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[5]
MODALITIES = ("rna", "atac", "protein")


def dense_counts(adata):
    x = adata.layers["y"] if "y" in adata.layers else adata.X
    x = x.toarray() if sparse.issparse(x) else np.asarray(x)
    x = x.astype(np.float32)
    if not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("scVAEIT expects finite nonnegative counts")
    return x


def aligned_block(adata, cells, values):
    pos = adata.obs_names.get_indexer(cells)
    present = pos >= 0
    out = np.zeros((len(cells), values.shape[1]), dtype=np.float32)
    out[present] = values[pos[present]]
    return out, present


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("PBMC", "BMMC", "HSPC"), required=True)
    parser.add_argument("--holdout", required=True)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--samples", type=int, default=50)
    args = parser.parse_args()

    truth_path, pred_path = HERE / "true_relative.csv", HERE / "pred_relative.csv"
    if pred_path.exists():
        raise FileExistsError(f"Prediction already exists: {pred_path}")
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
    tf.keras.utils.set_random_seed(args.seed)

    data = md.read_h5mu(ROOT / "data" / args.dataset / "data_hvg.h5mu")
    mods = [data.mod[name] for name in MODALITIES]
    # Build batch metadata and cell universe directly from scVAEIT's input data.
    batches = pd.Series(index=data.obs_names, dtype=object)
    for modality in mods:
        labels = modality.obs["batch"].astype(str)
        prior = batches.reindex(labels.index)
        if not (prior.isna() | (prior.to_numpy() == labels.to_numpy())).all():
            raise ValueError("Inconsistent batch labels across modalities")
        batches.loc[labels.index] = labels.to_numpy()
    if batches.isna().any():
        raise ValueError("Some cells have no batch label")
    if args.holdout not in set(batches):
        raise ValueError(f"Batch not found: {args.holdout}")

    # The selected batch is entirely absent from fitting. Query cells must have
    # both RNA input and protein truth; only RNA is passed to the model at test time.
    rna, atac, protein = mods
    query_cells = protein.obs_names[
        (batches.reindex(protein.obs_names).to_numpy() == args.holdout)
        & protein.obs_names.isin(rna.obs_names)
    ]
    train_cells = data.obs_names[batches.to_numpy() != args.holdout]
    if len(query_cells) == 0 or len(train_cells) == 0:
        raise ValueError("Empty training set or held-out RNA/protein cell intersection")

    values = [dense_counts(modality) for modality in mods]
    blocks, present = zip(*(aligned_block(modality, train_cells, x)
                            for modality, x in zip(mods, values)))
    dims = np.asarray([x.shape[1] for x in blocks], dtype=int)
    offsets = np.r_[0, np.cumsum(dims)]
    train_x = np.concatenate(blocks, axis=1)
    train_mask = np.full(train_x.shape, -1.0, dtype=np.float32)
    for i, observed in enumerate(present):
        train_mask[observed, offsets[i]:offsets[i + 1]] = 0.0
    train_x[train_mask < 0] = 0.0

    query_x = np.zeros((len(query_cells), int(dims.sum())), dtype=np.float32)
    query_rna = values[0][rna.obs_names.get_indexer(query_cells)]
    query_x[:, :dims[0]] = query_rna
    query_mask = np.full((1, int(dims.sum())), -1.0, dtype=np.float32)
    query_mask[:, :dims[0]] = 0.0

    train_batches = batches.reindex(train_cells).to_numpy().reshape(-1, 1)
    decode_batches = sorted(set(train_batches[:, 0]))
    config = {
        "dim_input_arr": dims, "dim_block": dims.copy(), "dist_block": ["NB"] * 3,
        "dim_block_enc": np.array([128, 128, 64]), "dim_block_dec": np.array([128, 128, 64]),
        "dim_block_embed": np.array([128, 128, 64]), "dimensions": [128, 64], "dim_latent": 32,
        "beta_unobs": 0.9, "beta_modal": np.array([0.30, 0.30, 0.40]), "p_feat": 0.5,
    }
    model = VAEIT(config, train_x, train_mask, None, train_batches, None)
    with tempfile.TemporaryDirectory(prefix=f"scvaeit-{args.dataset}-") as checkpoint_dir:
        history = model.train(valid=False, num_epoch=args.epochs, batch_size=256, verbose=True,
                              save_every_epoch=100, checkpoint_dir=checkpoint_dir,
                              delete_existing=False)
        losses = np.asarray(history["train"]["total"])
        if len(losses) != args.epochs or not np.isfinite(losses).all():
            raise RuntimeError("Training incomplete or nonfinite loss")

        prediction = np.zeros((len(query_cells), dims[2]), dtype=np.float64)
        for batch in decode_batches:
            covariate = model.cat_enc.transform(
                np.full((len(query_cells), 1), batch, dtype=object)
            ).toarray().astype(np.float32)
            ds = tf.data.Dataset.from_tensor_slices((
                query_x, covariate, np.zeros(len(query_cells), dtype=np.int32),
                np.arange(len(query_cells), dtype=np.int32),
            ))
            options = tf.data.Options()
            options.threading.private_threadpool_size = 2
            ds = ds.with_options(options).batch(128).prefetch(1)
            recon = model.vae.get_recon(ds, len(query_cells), False,
                                        masks=tf.constant(query_mask), zero_out=True,
                                        return_mean=True, L=args.samples, training=False)
            pred = np.maximum(recon[:, offsets[2]:offsets[3]], 0.0)
            prediction += pred / np.maximum(pred.sum(axis=1, keepdims=True), 1e-12) / len(decode_batches)

    truth = values[2][protein.obs_names.get_indexer(query_cells)].astype(np.float64)
    truth /= np.maximum(truth.sum(axis=1, keepdims=True), 1.0)
    if not np.isfinite(prediction).all() or (prediction.sum(axis=1) <= 0).any():
        raise RuntimeError("Invalid protein predictions")
    pd.DataFrame(truth, index=query_cells, columns=protein.var_names).to_csv(truth_path)
    pd.DataFrame(prediction, index=query_cells, columns=protein.var_names).to_csv(pred_path)
    print(f"Trained without {args.holdout} ({len(train_cells)} cells); predicted protein from RNA for {len(query_cells)} held-out cells.")


if __name__ == "__main__":
    main()
