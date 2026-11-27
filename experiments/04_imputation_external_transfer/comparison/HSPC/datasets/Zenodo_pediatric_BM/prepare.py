#!/usr/bin/env python3
"""Build an HSPC-only, model-aligned query from the pediatric BM CITE-seq archive."""
import csv
import gzip
import json
import re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import anndata as ad
import mudata as md
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "experiments").is_dir() and (p / "data").is_dir())
DATASET = Path(__file__).resolve().parent
ARCHIVE = DATASET / "raw" / "20250917_cite.zip"
METADATA = DATASET / "processed" / "annotated_object_metadata.tsv"

# These names differ because the atlas uses antibody clone names. The mapping
# was checked against the antigen panel and saved in model_feature_overlap.json.
ANTIGEN_ALIASES = {
    "CD105": "Hu.CD105_43A3", "CD14": "Hu.CD14_M5E2", "CD20": "Hu.CD20_2H7",
    "CD226": "Hu.CD226_11A8", "CD278": "HuMsRt.CD278", "CD3": "Hu.CD3_UCHT1",
    "CD38": "Hu.CD38_HIT2", "CD4": "Hu.CD4_RPA.T4", "CD44": "HuMs.CD44",
    "CD45": "Hu.CD45_HI30", "CD49f": "HuMs.CD49f", "HLA-A-B-C": "Hu.HLA.ABC",
    "HLA-DR": "Hu.HLA.DR", "HLA-E": "Hu.HLA.E", "LOX-1": "Hu.LOX.1",
    "TCR": "Hu.TCR.AB", "TCRVa7.2": "Hu.TCR.Va7.2", "TCRVd2": "Hu.TCR.Vd2",
    "integrinB7": "HuMs.integrin.b7",
}


def norm(value):
    value = re.sub(r"^(protein:|rna:|HU[._]|HUMAN[._]|ADT[._])", "", str(value), flags=re.I)
    return re.sub(r"[^A-Za-z0-9]", "", value).upper()


def read_metadata():
    selected = []
    with METADATA.open(newline="") as stream:
        reader = csv.reader(stream, delimiter="\t")
        columns = next(reader)
        positions = {name: i + 1 for i, name in enumerate(columns)}
        needed = ("library", "orig.ident", "donor", "age", "agegroup", "enrichment", "ann_l1", "ann_l3")
        for row in reader:
            if row[positions["ann_l1"]] != "HSPC":
                continue
            selected.append({
                "cell_id": row[0],
                **{name: row[positions[name]] for name in needed},
                "barcode": row[0].split("_", 1)[1],
            })
    return selected


def feature_maps(reference):
    rna_features = list(reference.mod["rna"].var_names.astype(str))
    protein_features = list(reference.mod["protein"].var_names.astype(str))
    ext_features = {}
    with ZipFile(ARCHIVE) as z:
        path = next(n for n in z.namelist() if "/filtered_feature_bc_matrix/features.tsv.gz" in n)
        with z.open(path) as packed, gzip.GzipFile(fileobj=packed) as stream:
            rows = [line.decode().rstrip("\r\n").split("\t") for line in stream]
    genes = [(i, row[1]) for i, row in enumerate(rows) if len(row) > 2 and row[2] == "Gene Expression"]
    antibodies = [(i, row[1]) for i, row in enumerate(rows) if len(row) > 2 and row[2] == "Antibody Capture"]

    external_gene_rows = {}
    for i, name in genes:
        external_gene_rows.setdefault(name, []).append(i)
    target_gene_names = [name.removeprefix("rna:") for name in rna_features]
    reference_gene_counts = Counter(target_gene_names)
    # Match gene symbols exactly, preserving version suffixes. When a symbol
    # occurs on multiple Ensembl rows in 10x, sum those rows into that symbol.
    rna_pairs = [(j, external_gene_rows[name]) for j, name in enumerate(target_gene_names)
                 if reference_gene_counts[name] == 1 and name in external_gene_rows]
    mapped_external = {}
    for target_name, external_name in ANTIGEN_ALIASES.items():
        mapped_external[external_name] = "protein:" + target_name
    exact_targets = {name.removeprefix("protein:"): name for name in protein_features}
    for _, name in antibodies:
        if name in mapped_external:
            continue
        canonical = re.sub(r"^(?:HuMsRt|HuMs|Hu)\.", "", name, flags=re.I)
        if canonical in exact_targets:
            mapped_external[name] = exact_targets[canonical]
    for i, name in antibodies:
        # Most antibody labels match the reference aliases after removing Hu.;
        # the 19 clone/punctuation variants use the explicit antigen mapping.
        if name in mapped_external:
            continue
        key = norm(name)
        matches = []
        protein_var = reference.mod["protein"].var
        for target_name, row in protein_var.iterrows():
            aliases = [str(target_name).removeprefix("protein:"), *str(row["alias"]).split(",")]
            if any(norm(alias) == key for alias in aliases):
                matches.append(str(target_name))
        if len(set(matches)) == 1:
            mapped_external[name] = matches[0]
    protein_index = {name: i for i, name in enumerate(protein_features)}
    antibody_pairs = []
    for i, name in antibodies:
        target = mapped_external.get(name)
        if target in protein_index:
            antibody_pairs.append((i, target))
    # Keep at most one query feature per model feature, preserving model order.
    by_target = {}
    for i, target in antibody_pairs:
        by_target.setdefault(target, []).append(i)
    protein_pairs = [(by_target[name][0], name) for name in protein_features
                     if len(by_target.get(name, [])) == 1]
    if len(rna_pairs) != 4787:
        raise ValueError(f"Expected 4,787 matched HSPC RNA features, got {len(rna_pairs)}")
    if len(protein_pairs) != 134:
        missing = [name for name in protein_features if name not in by_target]
        raise ValueError(f"Expected 134 mapped biological ADTs, got {len(protein_pairs)}; unmatched={missing}")
    return rna_features, protein_features, rna_pairs, protein_pairs


def find_members(z, library):
    stem = f"20250917_cite/raw_data/{library}/"
    base = next(n.rsplit("/", 1)[0] for n in z.namelist()
                if n.startswith(stem) and n.endswith("/filtered_feature_bc_matrix/features.tsv.gz"))
    return (base + "/features.tsv.gz", base + "/barcodes.tsv.gz", base + "/matrix.mtx.gz")


def main():
    reference = md.read_h5mu(ROOT / "data" / "HSPC" / "data_hvg.h5mu")
    rna_features, protein_features, rna_pairs, protein_pairs = feature_maps(reference)
    selected = read_metadata()
    by_library = {}
    for item in selected:
        by_library.setdefault(item["library"], []).append(item)
    all_rna, all_protein, all_obs = [], [], []

    with ZipFile(ARCHIVE) as z:
        for library, rows in sorted(by_library.items()):
            feature_path, barcode_path, matrix_path = find_members(z, library)
            with z.open(feature_path) as packed, gzip.GzipFile(fileobj=packed) as stream:
                features = [line.decode().rstrip("\r\n").split("\t") for line in stream]
            with z.open(barcode_path) as packed, gzip.GzipFile(fileobj=packed) as stream:
                barcodes = [line.decode().rstrip("\r\n") for line in stream]
            barcode_index = {name: i for i, name in enumerate(barcodes)}
            missing = [row["barcode"] for row in rows if row["barcode"] not in barcode_index]
            if missing:
                raise ValueError(f"{library}: {len(missing)} HSPC barcodes are absent from its matrix")
            cell_indices = [barcode_index[row["barcode"]] for row in rows]

            with z.open(matrix_path) as packed, gzip.GzipFile(fileobj=packed) as stream:
                feature_by_type = [x[2] if len(x) > 2 else "" for x in features]
                matrix = mmread(stream).tocsr()
            if matrix.shape != (len(features), len(barcodes)):
                raise ValueError(f"{library}: matrix dimensions do not match features/barcodes")
            rna_external = [i for i, t in enumerate(feature_by_type) if t == "Gene Expression"]
            # Pair indices point into the full feature table. A tiny sparse
            # projection maps the single repeated RNA symbol by summing its
            # corresponding Ensembl rows.
            map_rows, map_cols = [], []
            for target_i, external_rows in enumerate(rna_pairs):
                map_rows.extend([target_i] * len(external_rows[1]))
                map_cols.extend(external_rows[1])
            rna_projection = sparse.csr_matrix(
                (np.ones(len(map_rows), dtype=np.float32), (map_rows, map_cols)),
                shape=(len(rna_pairs), len(features)),
            )
            rna_x = (rna_projection @ matrix)[:, cell_indices].T.tocsr().astype(np.float32)
            protein_x = matrix[[i for i, _ in protein_pairs], :][:, cell_indices].T.tocsr().astype(np.float32)
            all_rna.append(rna_x)
            all_protein.append(protein_x)
            all_obs.extend(rows)
            print(f"{library}: selected {len(rows)} HSPC cells", flush=True)

    cell_ids = [row["cell_id"] for row in all_obs]
    if len(cell_ids) != 22247 or len(set(cell_ids)) != len(cell_ids):
        raise ValueError(f"Expected 22,247 unique annotated HSPC cells; found {len(cell_ids)}")
    rna_counts = sparse.vstack(all_rna, format="csr")
    protein_counts = sparse.vstack(all_protein, format="csr")
    obs = pd.DataFrame(all_obs).set_index("cell_id")
    rna_var = pd.DataFrame(index=pd.Index([rna_features[i] for i, _ in rna_pairs], name="feature"))
    protein_var = pd.DataFrame(index=pd.Index([name for _, name in protein_pairs], name="feature"))
    query = md.MuData({
        "rna": ad.AnnData(rna_counts, obs=obs, var=rna_var),
        "protein": ad.AnnData(protein_counts, obs=obs, var=protein_var),
    })
    query.update()
    out = DATASET / "processed" / "all"
    out.mkdir(parents=True, exist_ok=True)
    query.write_h5mu(out / "query.h5mu", compression="gzip")
    np.savez_compressed(out / "query_rna.npz", cells=np.asarray(cell_ids, dtype=str),
                        reference_features=np.asarray(rna_var.index.astype(str).tolist(), dtype=str),
                        counts=rna_counts.toarray().astype(np.float32))
    np.savez_compressed(out / "query_protein.npz", cells=np.asarray(cell_ids, dtype=str),
                        reference_features=np.asarray(protein_var.index.astype(str).tolist(), dtype=str),
                        counts=protein_counts.toarray().astype(np.float32))
    report = {
        "cells": len(cell_ids), "rna_features": rna_counts.shape[1],
        "protein_features": protein_counts.shape[1], "donors": int(obs["donor"].nunique()),
        "libraries": int(obs["library"].nunique()), "ann_l3_counts": obs["ann_l3"].value_counts().to_dict(),
        "donor_counts": obs["donor"].value_counts().to_dict(),
        "enrichment_counts": obs["enrichment"].value_counts().to_dict(),
    }
    (out / "query_info.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
