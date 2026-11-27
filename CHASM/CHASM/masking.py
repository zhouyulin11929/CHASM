"""Shared-panel masking for count inputs; no auxiliary objective."""
import math
import torch


def sample_modality_masks(observed):
    """Sample a uniform nonempty subset per observed pattern in a minibatch.

    Cells with the same measured modalities share a draw. Different mosaic
    patterns are sampled separately so every cell keeps an available input.
    Full subsets are included; single-modality cells are unchanged. Only input
    visibility changes: callers must retain ``observed`` for target supervision.
    """
    names = list(observed)
    if not names:
        raise ValueError('At least one observed modality is required')
    if any(v.dtype != torch.bool or v.ndim != 1 for v in observed.values()):
        raise ValueError('Observed modality masks must be one-dimensional booleans')
    measured = torch.stack([observed[m] for m in names], dim=1)
    if not measured.any(dim=1).all():
        raise ValueError('Each cell must have at least one observed modality')
    patterns, groups = torch.unique(measured, dim=0, return_inverse=True)
    selected = patterns.clone()
    for i, pattern in enumerate(patterns):
        indices = pattern.nonzero(as_tuple=True)[0]
        if indices.numel() == 1:
            continue
        # Fair coin flips conditioned on a nonempty result sample all 2**k-1
        # subsets uniformly, without enumerating them or limiting k to 64 bits.
        keep = torch.rand(indices.numel(), device=measured.device) < 0.5
        while not keep.any():
            keep = torch.rand(indices.numel(), device=measured.device) < 0.5
        selected[i, indices] = keep
    visible = selected[groups]
    return {m: visible[:, i] for i, m in enumerate(names)}


def sample_panels(raw, config, modalities=None):
    """One independently sampled feature panel per modality, shared by cells."""
    selected = modalities if modalities is not None else config.modalities
    panels = {}
    for m, y in raw.items():
        if selected is not None and m not in selected:
            continue
        n = y.shape[1]
        minimum = config.min_features_by_modality.to_dict().get(m, config.min_features)
        cap = config.max_fraction_by_modality.to_dict().get(m, config.max_fraction)
        hidden = 0
        if torch.rand((), device=y.device).item() >= config.full_probability:
            fraction = torch.rand((), device=y.device).item() * cap
            hidden = min(math.floor(n * fraction), max(0, n - minimum))
        panel = torch.ones(n, dtype=torch.bool, device=y.device)
        if hidden:
            panel[torch.randperm(n, device=y.device)[:hidden]] = False
        panels[m] = panel
    return panels


def normalize_visible(raw, observed, visible):
    """Normalize visible counts, log1p, sample-SD scale over observed rows.

    No hidden counts or unmeasured cells contribute to input statistics.
    Singleton modality subsets retain log-normalized values (no estimable SD).
    """
    if visible.dtype != torch.bool or visible.ndim != 1 or visible.numel() != raw.shape[1]:
        raise ValueError("feature masks must be boolean vectors matching the feature vocabulary")
    if not visible.any():
        raise ValueError("An input modality must retain at least one feature")
    result = torch.zeros_like(raw)
    if not observed.any():
        return result
    values = raw[observed][:, visible]
    if not torch.isfinite(values).all() or (values < 0).any():
        raise ValueError("Visible counts must be finite and nonnegative")
    totals = values.sum(1, keepdim=True)
    values = torch.log1p(values * (1e4 / totals.clamp_min(1)))
    if values.shape[0] > 1:
        mean = values.mean(0)
        sd = values.std(0, unbiased=True)
        sd = torch.where(sd < 1e-6, torch.ones_like(sd), sd)
        values = (values - mean) / sd
    values = values.clamp(max=10)
    block = torch.zeros((values.shape[0], raw.shape[1]), dtype=raw.dtype, device=raw.device)
    block[:, visible] = values
    result[observed] = block
    return result
