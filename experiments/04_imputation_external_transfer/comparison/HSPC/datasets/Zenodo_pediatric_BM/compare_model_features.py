#!/usr/bin/env python3
"""Compare atlas RNA/ADT features with the project's trained BMMC/HSPC panels."""
from gzip import GzipFile
from pathlib import Path
from zipfile import ZipFile
import json
import mudata as md


ROOT = Path(__file__).resolve().parent
PROJECT = Path(str(__import__("pathlib").Path(__import__("os").environ["MOSAIC_ROOT"]).joinpath('')))
ZIP = ROOT / "raw" / "20250917_cite.zip"
ALIASES = {
    "CD105": "Hu.CD105_43A3", "CD14": "Hu.CD14_M5E2", "CD20": "Hu.CD20_2H7",
    "CD226": "Hu.CD226_11A8", "CD278": "HuMsRt.CD278", "CD3": "Hu.CD3_UCHT1",
    "CD38": "Hu.CD38_HIT2", "CD4": "Hu.CD4_RPA.T4", "CD44": "HuMs.CD44",
    "CD45": "Hu.CD45_HI30", "CD49f": "HuMs.CD49f", "HLA-A-B-C": "Hu.HLA.ABC",
    "HLA-DR": "Hu.HLA.DR", "HLA-E": "Hu.HLA.E", "LOX-1": "Hu.LOX.1",
    "TCR": "Hu.TCR.AB", "TCRVa7.2": "Hu.TCR.Va7.2", "TCRVd2": "Hu.TCR.Vd2",
    "integrinB7": "HuMs.integrin.b7",
}


with ZipFile(ZIP) as z:
    path = next(n for n in z.namelist() if "/filtered_feature_bc_matrix/features.tsv.gz" in n)
    with z.open(path) as zipped:
        rows = [line.decode().rstrip().split("\t") for line in GzipFile(fileobj=zipped)]
dataset_features = {r[1] for r in rows if len(r) > 2 and r[2] == "Antibody Capture"}
dataset_proteins = {x.removeprefix("Hu."): x for x in dataset_features if not x.startswith("Isotype_")}
report = {"atlas_cells": 90710, "atlas_library_count": 16, "adt_panel_size": len(dataset_features), "datasets": {}}
for name in ("BMMC", "HSPC"):
    data = md.read_h5mu(PROJECT / "data" / name / "data_hvg.h5mu")
    rna = {x.removeprefix("rna:") for x in data.mod["rna"].var_names.astype(str)}
    protein = {x.removeprefix("protein:") for x in data.mod["protein"].var_names.astype(str)}
    exact = protein & dataset_proteins.keys()
    remapped = {x for x in protein if x in dataset_proteins or ALIASES.get(x) in dataset_features}
    missing = sorted(protein - remapped)
    rna_overlap = len(rna & {r[1] for r in rows if len(r) > 2 and r[2] == "Gene Expression"})
    report["datasets"][name] = {
        "reference_rna_features": len(rna), "rna_exact_overlap": rna_overlap,
        "reference_protein_features": len(protein), "protein_exact_overlap": len(exact),
        "protein_overlap_after_documented_antigen_aliases": len(remapped),
        "unmatched_reference_proteins": missing,
        "antigen_aliases_used": {x: ALIASES[x] for x in sorted(protein) if x in ALIASES and ALIASES[x] in dataset_features},
    }
    print(name, json.dumps(report["datasets"][name], ensure_ascii=False))
(ROOT / "processed" / "model_feature_overlap.json").write_text(json.dumps(report, indent=2) + "\n")
