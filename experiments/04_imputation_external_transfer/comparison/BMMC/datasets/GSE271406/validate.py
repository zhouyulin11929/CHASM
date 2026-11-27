#!/usr/bin/env python3
"""Check paired RNA/ADT matrices and feature panels in GSE271406."""
import gzip
import json
import re
import csv
import tarfile
from pathlib import Path


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "raw" / "GSE271406_RAW.tar"
OUT = HERE / "processed"
RAW = HERE / "raw"
ROOT = next(p for p in HERE.parents if (p / "experiments").is_dir() and (p / "data").is_dir())


def read_gzip_member(tar, name):
    stream = tar.extractfile(name)
    if stream is None:
        raise FileNotFoundError(name)
    return gzip.GzipFile(fileobj=stream)


def read_lines(tar, name):
    with read_gzip_member(tar, name) as stream:
        return [line.decode("utf-8").rstrip("\r\n") for line in stream]


def matrix_shape(tar, name):
    with read_gzip_member(tar, name) as stream:
        for line in stream:
            if not line.startswith(b"%"):
                rows, cols, nnz = map(int, line.split())
                return rows, cols, nnz
    raise ValueError(f"No MatrixMarket dimensions in {name}")


def gz_lines(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [line.rstrip("\r\n") for line in stream]


def mtx_shape(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if not line.startswith("%"):
                return tuple(map(int, line.split()))
    raise ValueError(f"No MatrixMarket dimensions in {path}")


def norm(value):
    value = re.sub(r"^(protein:|rna:|HU[._]|HUMAN[._]|ADT[._])", "", str(value), flags=re.I)
    value = re.sub(r"_TotalSeq$", "", value, flags=re.I)
    return re.sub(r"[^A-Za-z0-9]", "", value).upper()


def main():
    if not ARCHIVE.is_file():
        raise FileNotFoundError(ARCHIVE)
    donors = {}
    with tarfile.open(ARCHIVE) as tar:
        members = [m.name for m in tar.getmembers() if m.isfile()]
        for name in members:
            match = re.search(r"GSM\d+_HD([123])_(GEX|ADT)_(barcodes|features|matrix)\.tsv\.gz$|GSM\d+_HD([123])_(GEX|ADT)_matrix\.mtx\.gz$", name)
            if not match:
                continue
            donor = match.group(1) or match.group(4)
            assay = match.group(2) or match.group(5)
            kind = match.group(3) or "matrix"
            donors.setdefault(donor, {}).setdefault(assay, {})[kind] = name

        report = {"archive_bytes": ARCHIVE.stat().st_size, "archive_members": len(members), "donors": {}, "aml_samples": {}}
        for donor, assays in sorted(donors.items()):
            gex, adt = assays["GEX"], assays["ADT"]
            gex_cells = read_lines(tar, gex["barcodes"])
            adt_cells = read_lines(tar, adt["barcodes"])
            gex_features = read_lines(tar, gex["features"])
            adt_features = read_lines(tar, adt["features"])
            gex_shape = matrix_shape(tar, gex["matrix"])
            adt_shape = matrix_shape(tar, adt["matrix"])
            overlap = sorted(set(gex_cells) & set(adt_cells))
            record = {
                "gex_sample": gex["barcodes"].split("_")[0],
                "adt_sample": adt["barcodes"].split("_")[0],
                "gex_cells": len(gex_cells), "adt_cells": len(adt_cells),
                "paired_cells": len(overlap),
                "gex_overlap_fraction": len(overlap) / max(len(gex_cells), 1),
                "adt_overlap_fraction": len(overlap) / max(len(adt_cells), 1),
                "gex_matrix_shape": gex_shape, "adt_matrix_shape": adt_shape,
                "gex_features": len(gex_features), "adt_features": len(adt_features),
                "adt_feature_names": [line.split("\t")[1] if "\t" in line else line for line in adt_features],
            }
            if gex_shape[1] != len(gex_cells) or adt_shape[1] != len(adt_cells):
                record["matrix_barcode_dimension_check"] = False
            else:
                record["matrix_barcode_dimension_check"] = True
            report["donors"][f"HD{donor}"] = record
            print(f"HD{donor}: GEX={len(gex_cells):,}, ADT={len(adt_cells):,}, paired={len(overlap):,}; "
                  f"GEX/ADT features={len(gex_features)}/{len(adt_features)}", flush=True)

    samples = ("PDAML1_EOC2", "PDAML2", "PDAML3", "PDAML4", "PDAML5_EOC2",
               "PDAML6", "PDAML7", "PDAML8", "PDAML9", "PDAML10")
    for sample in samples:
        prefix = RAW / f"GSE271406_{sample}"
        cells = gz_lines(prefix.with_name(prefix.name + "_barcodes.tsv.gz"))
        features = gz_lines(prefix.with_name(prefix.name + "_features.tsv.gz"))
        shape = mtx_shape(prefix.with_name(prefix.name + "_matrix.mtx.gz"))
        type_counts = {}
        proteins = []
        for row in features:
            fields = row.split("\t")
            kind = fields[2] if len(fields) > 2 else ""
            type_counts[kind] = type_counts.get(kind, 0) + 1
            if kind == "Antibody Capture":
                proteins.append(fields[1])
        report["aml_samples"][sample] = {
            "cells": len(cells), "features": len(features), "matrix_shape": shape,
            "feature_type_counts": type_counts,
            "matrix_barcode_feature_check": shape[:2] == (len(features), len(cells)),
            "duplicate_cells": len(cells) - len(set(cells)),
            "duplicate_features": len(features) - len(set(features)),
            "adt_features": proteins,
        }
        print(f"{sample}: {len(cells):,} cells, {len(features):,} features, "
              f"ADT={len(proteins)}; matrix={shape[0]:,}x{shape[1]:,}", flush=True)

    # Compare exact biological target names after stripping the study's
    # TotalSeq suffix, with a small set of standard antigen aliases.
    import mudata as md
    model = md.read_h5mu(ROOT / "data" / "BMMC" / "data_hvg.h5mu")
    model_proteins = model.mod["protein"]
    aliases = {}
    for name, value in zip(model_proteins.var_names.astype(str), model_proteins.var["alias"].astype(str)):
        for alias in [name.removeprefix("protein:"), *value.split(",")]:
            aliases.setdefault(norm(alias), []).append(name)
    all_adt = sorted({name.removesuffix("_TotalSeq") for r in report["aml_samples"].values() for name in r["adt_features"]})
    matches = []
    for external in all_adt:
        targets = aliases.get(norm(external), [])
        if len(set(targets)) == 1:
            matches.append((external, targets[0]))
    target_counts = {}
    for _, target in matches:
        target_counts[target] = target_counts.get(target, 0) + 1
    matched = sorted(external for external, target in matches if target_counts[target] == 1)
    report["bmmc_model_feature_overlap"] = {
        "model_proteins": len(model_proteins.var_names), "external_unique_adt_targets": len(all_adt),
        "unique_alias_matches": len(matched), "matched_external_targets": matched,
        "unmatched_external_targets": sorted(set(all_adt) - set(matched)),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"BMMC model feature overlap after alias disambiguation: {len(matched)}/{len(all_adt)} ADT targets")
    print(f"Wrote {OUT / 'validation.json'}")


if __name__ == "__main__":
    main()
