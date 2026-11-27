#!/usr/bin/env python
"""Train an independent PBMC scVAEIT reference and predict external protein."""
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

ROOT = Path(__file__).resolve().parents[5]
METHOD = Path(__file__).resolve().parent
MODALITIES = ("rna", "atac", "protein")


def dense_counts(adata):
    x = adata.layers["y"] if "y" in adata.layers else adata.X
    x = x.toarray() if sparse.issparse(x) else np.asarray(x)
    x = x.astype(np.float32)
    if not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("scVAEIT expects finite nonnegative counts")
    return x


def align_block(adata, cells, values):
    positions = adata.obs_names.get_indexer(cells)
    present = positions >= 0
    block = np.zeros((len(cells), values.shape[1]), dtype=np.float32)
    block[present] = values[positions[present]]
    return block, present


def train_reference(reference, epochs):
    modalities = [reference.mod[name] for name in MODALITIES]
    cells = reference.obs_names
    batches = pd.Series(index=cells, dtype=object)
    for adata in modalities:
        labels = adata.obs["batch"].astype(str)
        old = batches.reindex(labels.index)
        if not (old.isna() | (old.to_numpy() == labels.to_numpy())).all():
            raise ValueError("Inconsistent reference batch labels")
        batches.loc[labels.index] = labels.to_numpy()
    if batches.isna().any():
        raise ValueError("Reference cells are missing batch labels")

    values = [dense_counts(adata) for adata in modalities]
    aligned = [align_block(adata, cells, x) for adata, x in zip(modalities, values)]
    blocks = [item[0] for item in aligned]
    present = [item[1] for item in aligned]
    dims = np.asarray([x.shape[1] for x in blocks], dtype=int)
    offsets = np.r_[0, np.cumsum(dims)]
    x = np.concatenate(blocks, axis=1)
    mask = np.full(x.shape, -1.0, dtype=np.float32)
    for i, observed in enumerate(present):
        mask[observed, offsets[i]:offsets[i + 1]] = 0.0
    x[mask < 0] = 0.0
    labels = batches.reindex(cells).to_numpy().reshape(-1, 1)
    decode_batches = sorted(set(labels[present[2], 0]))

    config = {
        "dim_input_arr": dims, "dim_block": dims.copy(), "dist_block": ["NB"] * 3,
        "dim_block_enc": np.array([128, 128, 64]), "dim_block_dec": np.array([128, 128, 64]),
        "dim_block_embed": np.array([128, 128, 64]), "dimensions": [128, 64], "dim_latent": 32,
        "beta_unobs": 0.9, "beta_modal": np.array([0.30, 0.30, 0.40]), "p_feat": 0.5,
    }
    model = VAEIT(config, x, mask, None, labels, None)
    checkpoint = tempfile.TemporaryDirectory(prefix="scvaeit_external_")
    history = model.train(valid=False, num_epoch=epochs, batch_size=256, verbose=True,
                          save_every_epoch=100, checkpoint_dir=checkpoint.name,
                          delete_existing=False)
    losses = np.asarray(history["train"]["total"])
    if len(losses) != epochs or not np.isfinite(losses).all():
        checkpoint.cleanup()
        raise RuntimeError("scVAEIT training incomplete or nonfinite")
    features = {name: list(reference.mod[name].var_names) for name in MODALITIES}
    return model, dims, offsets, decode_batches, features, checkpoint


def predict_external(model, dims, offsets, decode_batches, features, name,
                     prepared_dir, samples):
    with np.load(prepared_dir / f"{name}_rna.npz", allow_pickle=False) as query:
        cells = pd.Index(query["cells"].astype(str))
        query_features = query["reference_features"].astype(str).tolist()
        query_counts = query["counts"].astype(np.float32)
    with np.load(prepared_dir / f"{name}_protein.npz", allow_pickle=False) as target:
        target_cells = pd.Index(target["cells"].astype(str))
        protein_features = target["reference_features"].astype(str).tolist()
    if not cells.equals(target_cells):
        raise ValueError(f"RNA/protein query cells are misaligned for {name}")
    rna_positions = pd.Index(features["rna"]).get_indexer(query_features)
    protein_positions = pd.Index(features["protein"]).get_indexer(protein_features)
    if (rna_positions < 0).any() or (protein_positions < 0).any():
        raise ValueError("Prepared query uses a feature outside scVAEIT's own panel")

    query_x = np.zeros((len(cells), int(dims.sum())), dtype=np.float32)
    query_x[:, rna_positions] = query_counts
    query_mask = np.full((1, int(dims.sum())), -1.0, dtype=np.float32)
    query_mask[:, rna_positions] = 0.0
    full_prediction = np.zeros((len(cells), dims[2]), dtype=np.float64)
    for batch in decode_batches:
        covariate = model.cat_enc.transform(
            np.full((len(cells), 1), batch, dtype=object)
        ).toarray().astype(np.float32)
        dataset = tf.data.Dataset.from_tensor_slices((
            query_x, covariate, np.zeros(len(cells), dtype=np.int32),
            np.arange(len(cells), dtype=np.int32),
        ))
        options = tf.data.Options()
        options.threading.private_threadpool_size = 2
        dataset = dataset.with_options(options).batch(128).prefetch(1)
        recon = model.vae.get_recon(dataset, len(cells), False,
                                    masks=tf.constant(query_mask), zero_out=True,
                                    return_mean=True, L=samples, training=False)
        prediction = np.maximum(recon[:, offsets[2]:offsets[3]], 0.0)
        full_prediction += prediction / np.maximum(prediction.sum(axis=1, keepdims=True), 1e-12) / len(decode_batches)

    prediction = full_prediction[:, protein_positions]
    prediction /= np.maximum(prediction.sum(axis=1, keepdims=True), 1e-12)
    with np.load(prepared_dir / f"{name}_protein.npz", allow_pickle=False) as target:
        truth = target["counts"].astype(np.float64)
    truth /= np.maximum(truth.sum(axis=1, keepdims=True), 1.0)
    if not np.isfinite(prediction).all() or not np.isfinite(truth).all():
        raise ValueError("Truth or prediction contains nonfinite values")

    output = METHOD / name
    output.mkdir(parents=True, exist_ok=True)
    if (output / "true_relative.csv").exists() or (output / "pred_relative.csv").exists():
        raise FileExistsError(f"Move existing outputs before rerunning: {output}")
    pd.DataFrame(truth, index=cells, columns=protein_features).to_csv(output / "true_relative.csv")
    pd.DataFrame(prediction, index=cells, columns=protein_features).to_csv(output / "pred_relative.csv")
    print(f"{name}: {len(cells)} cells, {len(rna_positions)} shared RNA features, "
          f"{len(protein_features)} shared proteins", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--dataset", choices=("all", "CBMC", "REAPseq"), default="all")
    parser.add_argument("--prepared-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.epochs < 1 or args.samples < 1:
        parser.error("epochs and samples must be positive")
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
    tf.keras.utils.set_random_seed(args.seed)

    reference = md.read_h5mu(ROOT / "data/PBMC/data_hvg.h5mu")
    model, dims, offsets, decode_batches, features, checkpoint = train_reference(reference, args.epochs)
    try:
        names = ("CBMC", "REAPseq") if args.dataset == "all" else (args.dataset,)
        for name in names:
            predict_external(model, dims, offsets, decode_batches, features, name,
                             args.prepared_dir, args.samples)
    finally:
        checkpoint.cleanup()


if __name__ == "__main__":
    main()
