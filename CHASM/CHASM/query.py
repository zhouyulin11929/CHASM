"""Frozen-reference inference with optional feature-panel alignment.

Legacy models normalize query biological batches. Masking models normalize
visible raw counts within each inference minibatch in model.forward.
This is cohort-level inference, not independent single-cell inference. No target
values, query graphs, query HVGs, or new batch parameters are used.
"""
import numpy as np
import pandas as pd
import torch
import anndata as ad
import mudata as md
import scanpy as sc
from scipy import sparse
from torch.utils.data import DataLoader

from .preprocess import MultiOmicsDataset, align_to_all, collate_fn


def build_query_dataset(reference, query, target_modality, partial_features='error'):
    """Align raw query measurements to the frozen reference feature order.

    AnnData means RNA input; use MuData for other modalities. Extra features are
    ignored. Partial panels require an explicitly enabled, masking-trained model.
    A supplied target modality is always ignored, including its expression values.
    """
    if partial_features not in ("error", "mask"):
        raise ValueError("partial_features must be 'error' or 'mask'")
    enabled = reference.model.feature_masking
    if partial_features == "mask" and (
            not enabled or reference.model.feature_mask_training_steps.item() == 0):
        raise ValueError("Partial panels require a reference trained with feature masking")
    feature_panels = {}
    if isinstance(query, ad.AnnData):
        mods = {"rna": query}
        obs_names, global_obs = query.obs_names, query.obs
    elif isinstance(query, md.MuData):
        mods = query.mod
        obs_names, global_obs = query.obs_names, query.obs
    else:
        raise TypeError("query must be AnnData (RNA) or MuData")
    obs_names = pd.Index(obs_names).copy()
    if not obs_names.is_unique or len(obs_names) == 0:
        raise ValueError("Query cell names must be unique and nonempty")
    unknown = set(mods) - set(reference.modalities)
    if unknown:
        raise ValueError(f"Unknown query modalities: {sorted(unknown)}")

    X, Y, masks = {}, {}, {}
    for m in reference.modalities:
        features = pd.Index(reference.in_data["hvgs_by_mod"][m])
        if not features.is_unique:
            raise ValueError(f"Reference features for {m} must be unique")
        shape = (len(obs_names), len(features))
        X[m] = torch.zeros(shape, dtype=torch.float32)
        Y[m] = torch.zeros(shape, dtype=torch.float32)
        masks[m] = torch.zeros(len(obs_names), dtype=torch.bool)
        if m == target_modality or m not in mods or mods[m].n_obs == 0:
            continue
        source = mods[m]
        if not source.obs_names.is_unique or not source.var_names.is_unique:
            raise ValueError(f"Query {m}: cell and feature names must be unique")
        if not source.obs_names.isin(obs_names).all():
            raise ValueError(f"Query {m}: modality cells are absent from global obs")
        missing = features.difference(source.var_names)
        selected = m in reference.model.masking_modalities
        if len(missing) and (partial_features == 'error' or not selected):
            raise ValueError(
                f"Query {m} is missing {len(missing)} reference features "
                f"(e.g. {missing[:5].tolist()}); partial panels are not supported"
            )
        # A copy protects the caller's raw data and honors reference feature order.
        present = features.isin(source.var_names)
        if not present.any():
            raise ValueError(f"Query {m} has no shared reference features")
        if selected:
            feature_panels[m] = torch.as_tensor(present, dtype=torch.bool)
        aligned = source[:, features[present]].copy()
        raw = aligned.X
        values = raw.data if sparse.issparse(raw) else np.asarray(raw)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Query {m} must contain finite nonnegative raw measurements")
        if reference.batch_key in aligned.obs:
            batches = aligned.obs[reference.batch_key]
        elif reference.batch_key in global_obs:
            batches = global_obs.loc[aligned.obs_names, reference.batch_key]
        else:
            batches = pd.Series("query", index=aligned.obs_names)
        if batches.isna().any():
            raise ValueError(f"Query {m} contains missing batch labels")
        batches = batches.astype(str).to_numpy()
        transformed = np.zeros(aligned.shape, dtype=np.float32)
        for b in pd.unique(batches):
            rows = np.flatnonzero(batches == b)
            if selected and reference.preprocess_info[m]["is_count"]:
                continue
            if len(rows) < 2:
                raise ValueError(
                    f"Query {m}, batch {b}: at least two cells are required "
                    "for query-batch standardization"
                )
            sub = aligned[rows].copy()
            if reference.preprocess_info[m]["is_count"]:
                sc.pp.normalize_total(sub, target_sum=1e4)
            sc.pp.log1p(sub)
            sc.pp.scale(sub, max_value=10)
            block = sub.X.toarray() if sparse.issparse(sub.X) else np.asarray(sub.X)
            if not np.isfinite(block).all():
                raise ValueError(f"Query preprocessing produced nonfinite values in {m}")
            transformed[rows] = block
        raw = raw.toarray() if sparse.issparse(raw) else np.asarray(raw)
        if selected and reference.preprocess_info[m]["is_count"]:
            transformed = np.zeros(shape=(aligned.n_obs, len(features)), dtype=np.float32)
        elif len(missing):
            expanded_x = np.zeros((aligned.n_obs, len(features)), dtype=np.float32)
            expanded_x[:, present] = transformed
            transformed = expanded_x
        if len(missing):
            expanded = np.zeros((aligned.n_obs, len(features)), dtype=np.float32)
            expanded[:, present] = raw
            raw = expanded
        X[m], masks[m] = align_to_all(
            aligned.obs_names, torch.as_tensor(transformed), obs_names
        )
        Y[m], _ = align_to_all(
            aligned.obs_names, torch.as_tensor(raw, dtype=torch.float32), obs_names
        )
    observed = torch.stack(list(masks.values())).any(dim=0)
    if not observed.all():
        absent = obs_names[~observed.numpy()][:5].tolist()
        raise ValueError(f"Query cells have no observed non-target modality: {absent}")
    # Placeholder only: inference below ALWAYS disables per-batch lookup.
    dataset = MultiOmicsDataset(X, Y, masks, torch.zeros(len(obs_names), dtype=torch.long))
    dataset.feature_panels = feature_panels
    return dataset, obs_names


def predict_new(reference, query, target_modality="protein", output="relative",
                batch_size=256, n_samples=1, seed=1234, partial_features="error"):
    """Predict a count modality on new cells without modifying the reference.

    Returns a DataFrame of relative abundances (rows sum to one over the fixed
    target panel). Requires an existing trained reference with built graphs.
    Explicit latent sampling in the original model is retained. A fixed seed is
    reproducible for the same batching; n_samples averages forward samples.
    Torch RNG states and module training modes are restored after prediction.
    partial_features='mask' aligns a subset to the reference vocabulary and
    encodes missingness explicitly. Enabled models use minibatch statistics,
    so prediction depends on cohort order and batch_size, even at full coverage.
    """
    if target_modality not in reference.modalities:
        raise ValueError(f"Unknown target modality: {target_modality}")
    if output != "relative":
        raise ValueError("Only output='relative' is supported; absolute counts need a library estimate")
    if not reference.preprocess_info[target_modality]["is_count"]:
        raise ValueError("Relative output currently supports count target modalities only")
    if reference.corrs is None:
        raise RuntimeError("Reference graphs are missing; train the reference first")
    for name, value in (("batch_size", batch_size), ("n_samples", n_samples)):
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    dataset, obs_names = build_query_dataset(reference, query, target_modality, partial_features)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    device = reference.device
    cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    modes = [(module, module.training) for module in reference.model.modules()]
    # The existing GRL increments its step buffer even in eval mode. Keep the
    # training state intact without modifying that shared training implementation.
    buffers = [(buffer, buffer.clone()) for buffer in reference.model.buffers()]
    predictions = []
    try:
        reference.model.eval()
        with torch.random.fork_rng(devices=cuda_devices), torch.no_grad():
            if seed is not None:
                torch.random.default_generator.manual_seed(seed)
                for index in cuda_devices:
                    torch.cuda.default_generators[index].manual_seed(seed)
            for X, Y, bidx, masks, _ in loader:
                X = {m: v.to(device) for m, v in X.items()}
                Y = {m: v.to(device) for m, v in Y.items()}
                masks = {m: v.to(device) for m, v in masks.items()}
                bidx = bidx.to(device)
                estimate = None
                for _ in range(n_samples):
                    out = reference.model(
                        X, Y, bidx, reference.corrs[0], reference.corrs[1],
                        masks, use_batch_shift=False,
                        feature_masks=dataset.feature_panels if reference.model.feature_masking else None,
                    )
                    fw = out["fw"][target_modality]
                    estimate = fw.clone() if estimate is None else estimate + fw
                predictions.append((estimate / n_samples).cpu().numpy())
    finally:
        with torch.no_grad():
            for buffer, saved in buffers:
                buffer.copy_(saved)
        for module, training in modes:
            module.training = training
    values = np.concatenate(predictions)
    if not np.isfinite(values).all():
        raise RuntimeError("Nonfinite query predictions")
    return pd.DataFrame(values, index=obs_names,
                        columns=reference.in_data["hvgs_by_mod"][target_modality])
