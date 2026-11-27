#!/usr/bin/env python3
"""Predict CBMC/REAPseq using the local PBMC modality-masking checkpoint."""
import argparse
import json
import os
from pathlib import Path
import sys

import mudata as md
import numpy as np
import pandas as pd
import torch
from scipy import sparse

os.environ.setdefault("HF_HUB_CACHE", "/Data/models/hub")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
METHOD = Path(__file__).resolve().parent
TASK = METHOD.parent
ROOT = next(p for p in TASK.parents if (p / "experiments").is_dir() and (p / "data").is_dir())
sys.path.insert(0, str(ROOT / "experiments/common"))
from CHASM import CHASM, preprocess
from CHASM.utils import set_seed


def canonical_gene(value):
    return str(value).removeprefix("rna:").upper().replace("_", "-").replace(".", "-")


def align_rna(rna, reference_features):
    ref = pd.DataFrame({"feature": reference_features,
                        "key": [canonical_gene(x) for x in reference_features]})
    ext = pd.DataFrame({"feature": rna.var_names.astype(str),
                        "key": [canonical_gene(x) for x in rna.var_names]})
    ambiguous = (set(ref.loc[ref.key.duplicated(False), "key"])
                 | set(ext.loc[ext.key.duplicated(False), "key"]))
    mapping = ref.merge(ext, on="key", suffixes=("_ref", "_ext"), how="left")
    mapping = mapping[~mapping.key.isin(ambiguous) & mapping.feature_ext.notna()]
    if mapping.empty:
        raise ValueError("No unambiguous shared RNA features")
    query = rna[:, mapping.feature_ext.tolist()].copy()
    query.var_names = mapping.feature_ref.tolist()
    return query


def align_proteins(name, protein, reference_features):
    reference = set(reference_features)
    simple = {"CD56": "C56(DNCAM)", "HLA-DRA": "HLA-DR", "CD155": "CD155(PVR)",
              "CCR5": "CD195", "CCR7": "CD197"}
    cbmc = {"CD3": "CD3-1", "CD4": "CD4-2"}
    reap = {"CD11b": "CD11b-1", "CD45": "CD45-2", "CD3": "CD3-2", "CD158E1": "CD158e1"}
    reap_clones = {"CD4_GTCCAGGC": "CD4-2", "CD4_CACGATTC": "CD4-1",
                   "CD8_CAATCCCT": "CD8"}
    shared = []
    for external_feature, row in protein.var.iterrows():
        original = str(row.get("original_feature", external_feature))
        antigen = str(row.get("antigen", original))
        target = simple.get(antigen, antigen)
        if name == "CBMC":
            target = cbmc.get(antigen, target)
        if name == "REAPseq":
            target = reap.get(antigen, target)
            target = reap_clones.get(original, target)
            if original == "CD8_GTATCGAG":
                continue
        target = "protein:" + target
        if target in reference:
            shared.append((str(external_feature), target))
    if not shared:
        raise ValueError(f"No shared protein features for {name}")
    targets = [target for _, target in shared]
    if len(set(targets)) != len(targets):
        raise ValueError(f"Ambiguous duplicate protein mapping for {name}")
    return shared


def dense(x):
    return x.toarray() if sparse.issparse(x) else np.asarray(x)


def predict_external(model, name, samples, seed):
    data = md.read_h5mu(ROOT / "data" / name / "data.h5mu")
    if set(data.obs_names) & set(model.obs_names):
        raise ValueError("External cells overlap the PBMC training reference")
    query = align_rna(data.mod["rna"], model.in_data["hvgs_by_mod"]["rna"])
    mapping = align_proteins(name, data.mod["protein"], model.in_data["hvgs_by_mod"]["protein"])
    pred = model.predict_new(query, partial_features="mask", n_samples=samples, seed=seed)
    protein_features = model.in_data["hvgs_by_mod"]["protein"]
    positions = pd.Index(protein_features).get_indexer([ref for _, ref in mapping])
    if (positions < 0).any():
        raise ValueError("Mapped protein is absent from the trained CHASM feature panel")
    columns = [ref for _, ref in mapping]
    prediction = pred.loc[:, columns].to_numpy(dtype=np.float64, copy=True)
    prediction /= np.maximum(prediction.sum(axis=1, keepdims=True), 1e-12)

    truth = dense(data.mod["protein"][pred.index, [ext for ext, _ in mapping]].X).astype(np.float64)
    truth /= np.maximum(truth.sum(axis=1, keepdims=True), 1.0)
    if not np.isfinite(prediction).all() or not np.isfinite(truth).all():
        raise ValueError("Truth or prediction contains nonfinite values")
    output = METHOD / name
    output.mkdir(parents=True, exist_ok=True)
    true_path, pred_path = output / "true_relative.csv", output / "pred_relative.csv"
    if true_path.exists() or pred_path.exists():
        raise FileExistsError(f"Move existing outputs before rerunning: {output}")
    pd.DataFrame(truth, index=pred.index, columns=columns).to_csv(true_path)
    pd.DataFrame(prediction, index=pred.index, columns=columns).to_csv(pred_path)
    print(f"{name}: saved {len(pred.index)} cells × {len(columns)} proteins", flush=True)


def load_reference(args):
    metadata = json.loads((METHOD / "training.json").read_text())
    if not metadata.get("training_complete") or metadata.get("seed") != args.seed:
        raise ValueError("PBMC modality-masking checkpoint is incomplete or seed differs")
    reference = md.read_h5mu(ROOT / "data/PBMC/data_hvg.h5mu")
    set_seed(args.seed)
    prepared = preprocess(reference, config={
        "preprocess": {"modal_min": 5000, "ann_max_genes": 5000},
        "masking": {"enabled": True}, "modality_masking": {"enabled": True},
    })
    model = CHASM(prepared, llm_graph=None, device=args.device, seed=args.seed)
    if json.loads(json.dumps(model.config.to_dict())) != metadata["config"]:
        raise ValueError("PBMC modality-masking configuration differs from saved checkpoint")
    model.load_model(METHOD / "CHASM.pt")
    state = torch.load(METHOD / "CHASM_graphs.pt", map_location="cpu", weights_only=True)
    features = {m: list(model.in_data["hvgs_by_mod"][m]) for m in model.modalities}
    if state["modalities"] != list(model.modalities) or state["features_by_mod"] != features:
        raise ValueError("PBMC modality-masking graph features differ from the reference")
    model.corrs = (state["corr_llm"].to(model.device), state["corr_kg"].to(model.device))
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("samples must be positive")
    for name in ("CBMC", "REAPseq"):
        for filename in ("true_relative.csv", "pred_relative.csv"):
            if (METHOD / name / filename).exists():
                raise FileExistsError(METHOD / name / filename)
    torch.set_num_threads(4)
    model = load_reference(args)
    checkpoint = METHOD
    manifest = dict(method=METHOD.name, checkpoint=str(checkpoint / "CHASM.pt"),
                    training_metadata=str(checkpoint / "training.json"),
                    samples=args.samples, seed=args.seed, status="running",
                    query_datasets=["CBMC", "REAPseq"], retrained=False)
    (METHOD / "prediction.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for name in ("CBMC", "REAPseq"):
        predict_external(model, name, args.samples, args.seed)
    manifest["status"] = "complete"
    (METHOD / "prediction.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
