#!/usr/bin/env python
"""Export feature-aligned external matrices for the older scVAEIT environment."""
import argparse
from pathlib import Path

import mudata as md
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[5]


def canonical_gene(value):
    return str(value).removeprefix("rna:").upper().replace("_", "-").replace(".", "-")


def align_rna(rna, reference_features):
    reference = pd.DataFrame({"feature": reference_features,
                              "key": [canonical_gene(x) for x in reference_features]})
    external = pd.DataFrame({"feature": rna.var_names.astype(str),
                             "key": [canonical_gene(x) for x in rna.var_names]})
    ambiguous = (set(reference.loc[reference.key.duplicated(False), "key"])
                 | set(external.loc[external.key.duplicated(False), "key"]))
    matched = reference.merge(external, on="key", suffixes=("_ref", "_ext"), how="left")
    matched = matched[~matched.key.isin(ambiguous) & matched.feature_ext.notna()]
    if matched.empty:
        raise ValueError("No unambiguous shared RNA features")
    return matched.feature_ref.tolist(), matched.feature_ext.tolist()


def align_protein(name, protein, reference_features):
    reference = set(reference_features)
    aliases = {"CD56": "C56(DNCAM)", "HLA-DRA": "HLA-DR", "CD155": "CD155(PVR)",
               "CCR5": "CD195", "CCR7": "CD197"}
    cbmc_aliases = {"CD3": "CD3-1", "CD4": "CD4-2"}
    reap_aliases = {"CD11b": "CD11b-1", "CD45": "CD45-2", "CD3": "CD3-2",
                    "CD158E1": "CD158e1"}
    reap_clones = {"CD4_GTCCAGGC": "CD4-2", "CD4_CACGATTC": "CD4-1",
                   "CD8_CAATCCCT": "CD8"}
    mapping = []
    for feature, row in protein.var.iterrows():
        original = str(row.get("original_feature", feature))
        antigen = str(row.get("antigen", original))
        target = aliases.get(antigen, antigen)
        if name == "CBMC":
            target = cbmc_aliases.get(antigen, target)
        elif name == "REAPseq":
            target = reap_aliases.get(antigen, target)
            target = reap_clones.get(original, target)
            if original == "CD8_GTATCGAG":
                continue
        target = "protein:" + target
        if target in reference:
            mapping.append((str(feature), target))
    targets = [feature for _, feature in mapping]
    if not targets or len(set(targets)) != len(targets):
        raise ValueError(f"No unique shared proteins for {name}")
    return mapping


def dense_counts(adata):
    x = adata.layers["y"] if "y" in adata.layers else adata.X
    x = x.toarray() if sparse.issparse(x) else np.asarray(x)
    x = x.astype(np.float32)
    if not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("Expected finite nonnegative count matrices")
    return x


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reference = md.read_h5mu(ROOT / "data/PBMC/data_hvg.h5mu")
    rna_features = list(reference.mod["rna"].var_names)
    protein_features = list(reference.mod["protein"].var_names)

    for name in ("CBMC", "REAPseq"):
        external = md.read_h5mu(ROOT / "data" / name / "data.h5mu")
        rna, protein = external.mod["rna"], external.mod["protein"]
        cells = rna.obs_names[rna.obs_names.isin(protein.obs_names)]
        ref_rna, ext_rna = align_rna(rna, rna_features)
        protein_map = align_protein(name, protein, protein_features)
        ext_protein, ref_protein = zip(*protein_map)

        rna_counts = dense_counts(rna[cells, list(ext_rna)])
        protein_counts = dense_counts(protein[cells, list(ext_protein)])
        np.savez_compressed(args.output_dir / f"{name}_rna.npz",
                            cells=np.asarray(cells, dtype=str),
                            reference_features=np.asarray(ref_rna, dtype=str),
                            external_features=np.asarray(ext_rna, dtype=str),
                            counts=rna_counts)
        np.savez_compressed(args.output_dir / f"{name}_protein.npz",
                            cells=np.asarray(cells, dtype=str),
                            reference_features=np.asarray(ref_protein, dtype=str),
                            counts=protein_counts)
        print(f"{name}: {len(cells)} cells, {len(ref_rna)} RNA, "
              f"{len(ref_protein)} protein features", flush=True)


if __name__ == "__main__":
    main()
