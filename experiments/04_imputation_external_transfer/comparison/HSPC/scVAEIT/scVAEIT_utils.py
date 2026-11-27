"""Shared reference-model preparation and training helpers for scVAEIT."""
import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")

import numpy as np
import pandas as pd
import tensorflow as tf
from scipy import sparse
from scVAEIT import VAEIT

MODALITIES = ("rna", "atac", "protein")


def dense_counts(adata):
    x = adata.layers["y"] if "y" in adata.layers else adata.X
    x = x.toarray() if sparse.issparse(x) else np.asarray(x)
    x = x.astype(np.float32)
    if not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("scVAEIT expects finite nonnegative counts")
    return x


def build_reference_model(reference):
    """Construct a fresh scVAEIT model from a reference without training it."""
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
    blocks, present = [], []
    for adata, value in zip(modalities, values):
        positions = adata.obs_names.get_indexer(cells)
        observed = positions >= 0
        block = np.zeros((len(cells), value.shape[1]), dtype=np.float32)
        block[observed] = value[positions[observed]]
        blocks.append(block)
        present.append(observed)

    dims = np.asarray([block.shape[1] for block in blocks], dtype=int)
    offsets = np.r_[0, np.cumsum(dims)]
    x = np.concatenate(blocks, axis=1)
    mask = np.full(x.shape, -1.0, dtype=np.float32)
    for i, observed in enumerate(present):
        mask[observed, offsets[i]:offsets[i + 1]] = 0.0
    x[mask < 0] = 0.0

    labels = batches.reindex(cells).to_numpy().reshape(-1, 1)
    decode_batches = sorted(set(labels[present[2], 0]))
    config = {
        "dim_input_arr": dims,
        "dim_block": dims.copy(),
        "dist_block": ["NB"] * len(MODALITIES),
        "dim_block_enc": np.array([128, 128, 64]),
        "dim_block_dec": np.array([128, 128, 64]),
        "dim_block_embed": np.array([128, 128, 64]),
        "dimensions": [128, 64],
        "dim_latent": 32,
        "beta_unobs": 0.9,
        "beta_modal": np.array([0.30, 0.30, 0.40]),
        "p_feat": 0.5,
    }
    model = VAEIT(config, x, mask, None, labels, None)
    features = [list(mod.var_names.astype(str)) for mod in modalities]
    metadata = {
        "dims": dims,
        "offsets": offsets,
        "decode_batches": np.asarray(decode_batches, dtype=str),
        "features_rna": np.asarray(features[0], dtype=str),
        "features_atac": np.asarray(features[1], dtype=str),
        "features_protein": np.asarray(features[2], dtype=str),
    }
    return model, metadata


def train_and_save(reference, epochs, model_dir, seed=1234):
    tf.keras.utils.set_random_seed(seed)
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
    model, metadata = build_reference_model(reference)
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="scvaeit_training_") as tempdir:
        history = model.train(
            valid=False,
            num_epoch=epochs,
            batch_size=256,
            verbose=True,
            save_every_epoch=100,
            checkpoint_dir=tempdir,
            delete_existing=False,
        )
    losses = np.asarray(history["train"]["total"])
    if len(losses) != epochs or not np.isfinite(losses).all():
        raise RuntimeError("scVAEIT training incomplete or nonfinite")
    model.save_model(str(model_dir / "model"))
    np.savez_compressed(model_dir / "metadata.npz", **metadata)
    with open(model_dir / "training.json", "w") as handle:
        json.dump({"epochs": epochs, "seed": seed, "batch_size": 256,
                   "modalities": list(MODALITIES), "final_train_loss": float(losses[-1])},
                  handle, indent=2)
    return float(losses[-1])
