#!/usr/bin/env python3
"""Create BMMC-aligned per-sample queries from the deposited 10x matrices."""
import json
import re
from pathlib import Path

import anndata as ad
import h5py
import mudata as md
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[6]
HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
RAW_AML = RAW / "E-MTAB-16321_AML"
RAW_HEALTHY = RAW / "E-MTAB-16321_Healthy"
RAW_METADATA = RAW / "metadata"
PROCESSED = HERE / "processed"


def norm(value):
    value = re.sub(r"^(protein:|rna:|HU[._]|HUMAN[._]|ADT[._])", "", str(value), flags=re.I)
    return re.sub(r"[^A-Za-z0-9]", "", value).upper()


def read_10x(path):
    with h5py.File(path) as handle:
        group = handle["matrix"]
        cells = [x.decode() if isinstance(x, bytes) else str(x) for x in group["barcodes"][:]]
        features = group["features"]
        names = [x.decode() if isinstance(x, bytes) else str(x) for x in features["name"][:]]
        types = [x.decode() if isinstance(x, bytes) else str(x) for x in features["feature_type"][:]]
        matrix = sparse.csc_matrix(
            (group["data"][:], group["indices"][:], group["indptr"][:]),
            shape=tuple(group["shape"][:]),
        ).T.tocsr()
    return matrix, pd.Index(cells), pd.Index(names), np.asarray(types)


def map_rna(external, reference):
    positions = {}
    for i, feature in enumerate(external):
        positions.setdefault(norm(feature), []).append(i)
    ref_counts = pd.Series([norm(feature) for feature in reference]).value_counts()
    return [(j, positions[norm(feature)][0]) for j, feature in enumerate(reference)
            if ref_counts[norm(feature)] == 1 and len(positions.get(norm(feature), [])) == 1]


def map_protein(external, reference, reference_data):
    aliases = {}
    for feature, value in zip(reference, reference_data.var["alias"].astype(str)):
        for alias in [feature.removeprefix("protein:"), *value.split(",")]:
            aliases.setdefault(norm(alias), []).append(feature)
    mapped = []
    for i, feature in enumerate(external):
        targets = set(aliases.get(norm(feature), []))
        if len(targets) == 1:
            mapped.append((i, next(iter(targets))))
    counts = pd.Series([target for _, target in mapped]).value_counts()
    return [(i, target) for i, target in mapped if counts[target] == 1]


def main():
    reference = md.read_h5mu(ROOT / "data/BMMC/data_hvg.h5mu")
    genes = pd.Index(reference.mod["rna"].var_names)
    proteins = pd.Index(reference.mod["protein"].var_names)
    sdrf_path = RAW_METADATA / "E-MTAB-16321.sdrf.txt"
    sdrf = pd.read_csv(sdrf_path, sep="\t", dtype=str).fillna("")
    matrices = sorted(path for path in RAW_AML.glob("P*_filtered_feature_bc_matrix.h5")
                      if re.fullmatch(r"P\d+[DR]_filtered_feature_bc_matrix\.h5", path.name))
    if not matrices:
        raise FileNotFoundError(f"No patient feature matrices found in {RAW_AML}")
    manifest = []
    for path in matrices:
        sample = path.name.split("_filtered_feature_bc_matrix.h5")[0]
        matrix, barcodes, names, feature_types = read_10x(path)
        rna_mask = feature_types == "Gene Expression"
        protein_mask = feature_types == "Antibody Capture"
        rna_features, protein_features = names[rna_mask], names[protein_mask]
        rna_pairs = map_rna(rna_features, genes)
        protein_pairs = map_protein(protein_features, proteins, reference.mod["protein"])
        if not rna_pairs or not protein_pairs:
            print(f"SKIP {sample}: no usable RNA/protein feature overlap", flush=True)
            continue
        r_ref, r_ext = zip(*rna_pairs)
        p_ext, p_ref = zip(*protein_pairs)
        cells = pd.Index([f"{sample}:{barcode}" for barcode in barcodes])
        r_counts = matrix[:, np.flatnonzero(rna_mask)[list(r_ext)]].tocsr()
        p_counts = matrix[:, np.flatnonzero(protein_mask)[list(p_ext)]].tocsr()
        r_features = genes[list(r_ref)]
        p_features = pd.Index(p_ref)
        out = PROCESSED / "E-MTAB-16321_AML" / sample
        out.mkdir(parents=True, exist_ok=True)
        query = md.MuData({
            "rna": ad.AnnData(r_counts, obs=pd.DataFrame(index=cells), var=pd.DataFrame(index=r_features)),
            "protein": ad.AnnData(p_counts, obs=pd.DataFrame(index=cells), var=pd.DataFrame(index=p_features)),
        })
        query.write_h5mu(out / "query.h5mu", compression="gzip")
        np.savez_compressed(out / "query_rna.npz", cells=np.asarray(cells, dtype=str),
                            reference_features=np.asarray(r_features, dtype=str),
                            counts=r_counts.toarray().astype(np.float32))
        np.savez_compressed(out / "query_protein.npz", cells=np.asarray(cells, dtype=str),
                            reference_features=np.asarray(p_features, dtype=str),
                            counts=p_counts.toarray().astype(np.float32))
        row = sdrf[sdrf["Derived Array Data File"] == path.name]
        metadata = {"cohort": "E-MTAB-16321_AML", "sample": sample, "cells": len(cells), "raw_features": len(names),
                    "shared_rna_features": len(rna_pairs), "shared_protein_features": len(protein_pairs),
                    "individual": "", "age": "", "sex": "", "disease_staging": ""}
        if not row.empty:
            row = row.iloc[0]
            metadata.update({"individual": row.get("Characteristics[individual]", ""),
                             "age": row.get("Characteristics[age]", ""),
                             "sex": row.get("Characteristics[sex]", ""),
                             "disease_staging": row.get("Factor Value[disease staging]", "")})
        (out / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
        manifest.append(metadata)
        print(f"{sample}: {len(cells)} cells; RNA {len(rna_pairs)}; ADT {len(protein_pairs)}", flush=True)

    healthy_path = RAW_HEALTHY / "healthy_filtered_cells.csv"
    healthy_matrices = sorted(RAW_HEALTHY.glob("Healthy_*_raw_feature_bc_matrix.h5"))
    if healthy_matrices:
        if not healthy_path.is_file():
            raise FileNotFoundError(f"Healthy filtered-cell manifest not found: {healthy_path}")
        healthy_cells = pd.read_csv(healthy_path, dtype=str).fillna("")
        for path in healthy_matrices:
            file_sample = path.name.removesuffix("_raw_feature_bc_matrix.h5")
            sample_id = file_sample.removeprefix("Healthy_") + "_Healthy"
            if file_sample.startswith("Healthy_JD_"):
                sample_id = file_sample.removeprefix("Healthy_") + "_Healthy"
            selected = healthy_cells[healthy_cells["sample_id"] == sample_id]
            if selected.empty:
                print(f"SKIP {file_sample}: no matching filtered healthy cells in Seurat metadata", flush=True)
                continue
            matrix, barcodes, names, feature_types = read_10x(path)
            barcode_pos = {barcode: i for i, barcode in enumerate(barcodes)}
            missing = [barcode for barcode in selected["barcode"] if barcode not in barcode_pos]
            if missing:
                raise ValueError(f"{file_sample}: {len(missing)} filtered barcodes missing from BioStudies matrix")
            cell_positions = [barcode_pos[barcode] for barcode in selected["barcode"]]
            cells = pd.Index([f"{file_sample}:{barcode}" for barcode in selected["barcode"]])
            rna_mask = feature_types == "Gene Expression"
            protein_mask = feature_types == "Antibody Capture"
            rna_features, protein_features = names[rna_mask], names[protein_mask]
            rna_pairs = map_rna(rna_features, genes)
            protein_pairs = map_protein(protein_features, proteins, reference.mod["protein"])
            if not rna_pairs or not protein_pairs:
                print(f"SKIP {file_sample}: no usable RNA/protein feature overlap", flush=True)
                continue
            r_ref, r_ext = zip(*rna_pairs)
            p_ext, p_ref = zip(*protein_pairs)
            r_counts = matrix[cell_positions, :][:, np.flatnonzero(rna_mask)[list(r_ext)]].tocsr()
            p_counts = matrix[cell_positions, :][:, np.flatnonzero(protein_mask)[list(p_ext)]].tocsr()
            r_features = genes[list(r_ref)]
            p_features = pd.Index(p_ref)
            out = PROCESSED / "E-MTAB-16321_Healthy" / file_sample.removeprefix("Healthy_")
            out.mkdir(parents=True, exist_ok=True)
            query = md.MuData({
                "rna": ad.AnnData(r_counts, obs=pd.DataFrame(index=cells), var=pd.DataFrame(index=r_features)),
                "protein": ad.AnnData(p_counts, obs=pd.DataFrame(index=cells), var=pd.DataFrame(index=p_features)),
            })
            query.write_h5mu(out / "query.h5mu", compression="gzip")
            np.savez_compressed(out / "query_rna.npz", cells=np.asarray(cells, dtype=str),
                                reference_features=np.asarray(r_features, dtype=str),
                                counts=r_counts.toarray().astype(np.float32))
            np.savez_compressed(out / "query_protein.npz", cells=np.asarray(cells, dtype=str),
                                reference_features=np.asarray(p_features, dtype=str),
                                counts=p_counts.toarray().astype(np.float32))
            metadata = {"cohort": "E-MTAB-16321_Healthy", "sample": file_sample.removeprefix("Healthy_"), "source_sample": file_sample, "source_sample_id": sample_id, "cells": len(cells),
                        "raw_features": len(names), "shared_rna_features": len(rna_pairs),
                        "shared_protein_features": len(protein_pairs), "group": "healthy"}
            (out / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
            manifest.append(metadata)
            print(f"{file_sample}: {len(cells)} filtered cells; RNA {len(rna_pairs)}; "
                  f"ADT {len(protein_pairs)}", flush=True)
    (PROCESSED / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"Prepared {len(manifest)} samples", flush=True)


if __name__ == "__main__":
    main()
