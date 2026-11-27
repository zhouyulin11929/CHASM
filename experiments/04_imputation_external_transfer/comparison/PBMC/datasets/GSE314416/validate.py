#!/usr/bin/env python3
"""Validate GSE314416 processed H5 pairs without expanding the full archive."""
import csv
import hashlib
import json
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import muon as mu

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
RAW = HERE / "raw"
OUT = HERE / "processed" / "validation.json"
ARCHIVE = RAW / "GSE314416_RAW.tar"
REFERENCE = ROOT / "data" / "PBMC" / "data_hvg.h5mu"
FEATURE_REF = RAW / "GSE314416_TotalSeqC_feature_ref.csv.gz"
BASELINE_META = RAW / "GSE314416_cell_metadata_baseline.rds"
FOLLOWUP_META = RAW / "GSE314416_cell_metadata_followup.rds"


def decode(values):
    return [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in values]


def norm(value):
    value = re.sub(r"^(protein:|rna:|adt:)", "", str(value).strip(), flags=re.I)
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def protein_key(value):
    """Normalize labels while retaining channel-separating numeric hyphens."""
    value = str(value).strip().lower()
    value = re.sub(r"\b(cd\d+)-(\d+)\b", r"\1~\2", value)
    return re.sub(r"[^a-z0-9~]+", "", value)


def antibody_marker(value):
    """Extract the manufacturer's surface-marker label, not its gene symbol."""
    value = str(value).strip()
    value = re.sub(r"^anti[-_]human(?:[-_]|$)", "", value, flags=re.I)
    value = re.sub(r"[-_]TotalSeqC$", "", value, flags=re.I)
    return value


def match_antibody(value, exact_lookup, alias_lookup):
    marker = antibody_marker(value)
    key = protein_key(marker)
    exact = sorted(exact_lookup.get(key, set()))
    if len(exact) == 1:
        return {"marker": marker, "channels": exact, "status": "exact_channel_name"}
    if len(exact) > 1:
        return {"marker": marker, "channels": exact, "status": "duplicate_exact_channel_name"}
    # GEO labels often append synonyms in parentheses, e.g. CD274-(B7-H1,-PD-L1).
    # Use only the leading canonical marker when it exactly names a model channel.
    primary = re.match(r"^[A-Za-z0-9]+", marker)
    primary_key = protein_key(primary.group(0)) if primary else ""
    primary_channels = sorted(exact_lookup.get(primary_key, set())) if primary_key else []
    if len(primary_channels) == 1:
        return {"marker": marker, "channels": primary_channels, "status": "exact_primary_marker"}
    if len(primary_channels) > 1:
        return {"marker": marker, "channels": primary_channels, "status": "duplicate_primary_marker"}
    aliases = sorted(alias_lookup.get(key, set()))
    if len(aliases) == 1:
        return {"marker": marker, "channels": aliases, "status": "unique_alias"}
    if len(aliases) > 1:
        return {"marker": marker, "channels": aliases, "status": "ambiguous_alias"}
    primary_aliases = sorted(alias_lookup.get(primary_key, set())) if primary_key else []
    if len(primary_aliases) == 1:
        return {"marker": marker, "channels": primary_aliases, "status": "unique_primary_alias"}
    if len(primary_aliases) > 1:
        return {"marker": marker, "channels": primary_aliases, "status": "ambiguous_primary_alias"}
    return {"marker": marker, "channels": [], "status": "unmatched"}


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inspect_h5(stream, member_name, reference_rna, exact_lookup, alias_lookup, temp_dir):
    temp_path = Path(temp_dir) / Path(member_name).name
    with temp_path.open("wb") as dest:
        shutil.copyfileobj(stream, dest, length=8 * 1024 * 1024)
    with h5py.File(temp_path, "r") as handle:
        if "matrix" not in handle:
            raise ValueError(f"No 10x matrix group in {member_name}; groups={list(handle.keys())}")
        matrix = handle["matrix"]
        shape = [int(x) for x in matrix["shape"][:]]
        barcodes = decode(matrix["barcodes"][:])
        feature_names = decode(matrix["features"]["name"][:])
        feature_types = decode(matrix["features"]["feature_type"][:])
        sampled = matrix["data"][: min(100_000, len(matrix["data"]))]
        nnz = int(len(matrix["data"]))
    kind_counts = {}
    for kind in feature_types:
        kind_counts[kind] = kind_counts.get(kind, 0) + 1
    protein_positions = [i for i, kind in enumerate(feature_types) if "antibody capture" in kind.lower()]
    rna_positions = [i for i, kind in enumerate(feature_types) if "gene expression" in kind.lower()]
    protein_match_details = {
        feature_names[i]: match_antibody(feature_names[i], exact_lookup, alias_lookup)
        for i in protein_positions
    }
    matched_proteins = {
        name: result["channels"] for name, result in protein_match_details.items()
        if result["status"] in {"exact_channel_name", "exact_primary_marker", "unique_alias", "unique_primary_alias"}
    }
    return {
        "member": member_name,
        "cells": len(barcodes), "features": len(feature_names), "nnz": nnz,
        "matrix_shape_features_cells": shape,
        "dimension_matches": shape == [len(feature_names), len(barcodes)],
        "unique_barcodes": len(set(barcodes)) == len(barcodes),
        "barcode_sha256": hashlib.sha256("\n".join(barcodes).encode()).hexdigest(),
        "feature_types": kind_counts,
        "rna_features": len(rna_positions), "antibody_features": len(protein_positions),
        "rna_shared_with_pbmc_reference": len({norm(feature_names[i]) for i in rna_positions} & reference_rna),
        "protein_shared_model_channels": len({m for vals in matched_proteins.values() for m in vals}),
        "protein_matches_to_reference": matched_proteins,
        "protein_match_details": protein_match_details,
        "unmatched_antibody_features": [name for name, result in protein_match_details.items() if result["status"] == "unmatched"],
        "sample_values_integer_like": bool(np.equal(sampled, np.floor(sampled)).all()),
        "sample_value_min": float(sampled.min()) if len(sampled) else None,
        "sample_value_max": float(sampled.max()) if len(sampled) else None,
    }


def inspect_metadata():
    # Use the already-installed server R environment to inspect, never install packages.
    rscript = Path(__import__("os").environ["MOSAIC_ENVS_DIR"]) / "R/bin/Rscript"
    if not rscript.exists():
        return {"status": "Rscript unavailable; RDS retained for later donor/timepoint mapping"}
    script = HERE / "inspect_metadata.R"
    run = subprocess.run([str(rscript), str(script), str(BASELINE_META), str(FOLLOWUP_META)],
                         check=True, capture_output=True, text=True)
    result_path = HERE / "processed" / "metadata_summary.json"
    result_path.write_text(run.stdout)
    return json.loads(run.stdout)


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    required = [ARCHIVE, FEATURE_REF, BASELINE_META, FOLLOWUP_META]
    missing = [str(path) for path in required if not path.exists() or path.stat().st_size == 0]
    if missing:
        raise SystemExit(f"Missing or empty downloaded files: {missing}")
    reference = mu.read_h5mu(str(REFERENCE))
    reference_rna = {norm(x) for x in reference.mod["rna"].var_names}
    ref_proteins = reference.mod["protein"].var
    exact_lookup = {}
    alias_lookup = {}
    for feature, row in ref_proteins.iterrows():
        model_name = re.sub(r"^protein:", "", str(feature), flags=re.I)
        exact_lookup.setdefault(protein_key(model_name), set()).add(model_name)
        if "alias" in row and pd.notna(row["alias"]):
            for alias in re.split(r"[,;|]", str(row["alias"])):
                if protein_key(alias) and protein_key(alias) != "*":
                    alias_lookup.setdefault(protein_key(alias), set()).add(model_name)
    with gzip_open_text(FEATURE_REF) as handle:
        feature_reference = pd.read_csv(handle)
    with tempfile.TemporaryDirectory(prefix="gse314416_h5_") as temp_dir, tarfile.open(ARCHIVE, "r:") as archive:
        members = [m for m in archive.getmembers() if m.isfile() and m.name.lower().endswith(".h5")]
        if len(members) != 108:
            raise ValueError(f"Expected 108 H5 members, found {len(members)}")
        records = []
        for index, member in enumerate(members, 1):
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError(f"Could not read archive member: {member.name}")
            with stream:
                records.append(inspect_h5(stream, member.name, reference_rna, exact_lookup, alias_lookup, temp_dir))
            if index % 12 == 0 or index == len(members):
                print(f"inspected {index}/{len(members)} archive H5 members", flush=True)
    # GEO assigns a different GSM accession to each modality; pair on the
    # shared sample/well label after the accession instead.
    def sample_stem(member):
        name = Path(member).name
        name = re.sub(r"^GSM\d+_", "", name)
        return name.removesuffix("_GEX.h5").removesuffix("_ADT.h5")
    gex = {sample_stem(record["member"]): record for record in records
           if Path(record["member"]).name.endswith("_GEX.h5")}
    adt = {sample_stem(record["member"]): record for record in records
           if Path(record["member"]).name.endswith("_ADT.h5")}
    if len(gex) != 54 or len(adt) != 54 or set(gex) != set(adt):
        raise ValueError(f"GEX/ADT filename pairing mismatch: GEX={len(gex)}, ADT={len(adt)}, shared={len(set(gex)&set(adt))}")
    # Read the representative matrices again to compare actual ordered barcodes, not only hashes in H5 summaries.
    paired_barcode_results = []
    with tempfile.TemporaryDirectory(prefix="gse314416_pair_") as temp_dir, tarfile.open(ARCHIVE, "r:") as archive:
        member_by_name = {sample_stem(m.name) + "_" + Path(m.name).name.rsplit("_", 1)[-1]: m
                          for m in archive.getmembers() if m.isfile()}
        for stem in sorted(gex):
            pair = []
            for suffix in ("GEX", "ADT"):
                member = member_by_name[f"{stem}_{suffix}.h5"]
                stream = archive.extractfile(member)
                temp_path = Path(temp_dir) / Path(member.name).name
                with temp_path.open("wb") as dest:
                    shutil.copyfileobj(stream, dest, length=8 * 1024 * 1024)
                with h5py.File(temp_path, "r") as handle:
                    pair.append(decode(handle["matrix"]["barcodes"][:]))
                temp_path.unlink()
            paired_barcode_results.append({
                "pair": stem, "gex_cells": len(pair[0]), "adt_cells": len(pair[1]),
                "same_ordered_barcodes": pair[0] == pair[1],
                "same_barcode_set": set(pair[0]) == set(pair[1]),
                "shared_cells": len(set(pair[0]) & set(pair[1])),
            })
    feature_error = None
    adt_representative = next(row for row in records if row["antibody_features"])
    mapping_details = adt_representative["protein_match_details"]
    mapping_counts = {}
    for item in mapping_details.values():
        mapping_counts[item["status"]] = mapping_counts.get(item["status"], 0) + 1
    confident_mappings = {
        reagent: item["channels"] for reagent, item in mapping_details.items()
        if item["status"] in {"exact_channel_name", "exact_primary_marker", "unique_alias", "unique_primary_alias"}
    }
    confident_channels = {channel for channels in confident_mappings.values() for channel in channels}
    report = {
        "accession": "GSE314416",
        "source": "NCBI GEO processed H5 archive and accompanying TotalSeq-C feature reference / donor metadata",
        "archive": {"file": ARCHIVE.name, "bytes": ARCHIVE.stat().st_size,
                    "expected_bytes": 1_251_246_080, "size_matches_geo": ARCHIVE.stat().st_size == 1_251_246_080,
                    "sha256": file_sha256(ARCHIVE), "h5_member_count": len(records)},
        "file_count": {"gex_h5": len(gex), "adt_h5": len(adt), "paired_wells": len(gex)},
        "all_dimensions_match": all(row["dimension_matches"] for row in records),
        "all_barcodes_unique_per_library": all(row["unique_barcodes"] for row in records),
        "all_sampled_values_integer_like": all(row["sample_values_integer_like"] for row in records),
        "adt_matrix_data_availability": {
            "total_adt_libraries": len(adt),
            "nonzero_adt_libraries": sum(row["nnz"] > 0 for row in adt.values()),
            "zero_nnz_adt_libraries": [row["member"] for row in adt.values() if row["nnz"] == 0],
            "cells_in_nonzero_adt_libraries": sum(row["cells"] for row in adt.values() if row["nnz"] > 0),
        },
        "all_rna_libraries_have_gene_expression": all("Gene Expression" in row["feature_types"] for row in gex.values()),
        "all_adt_libraries_have_antibody_capture": all(any("antibody" in k.lower() for k in row["feature_types"]) for row in adt.values()),
        "paired_barcode_results": paired_barcode_results,
        "all_pairs_same_ordered_barcodes": all(row["same_ordered_barcodes"] for row in paired_barcode_results),
        "all_pairs_same_barcode_sets": all(row["same_barcode_set"] for row in paired_barcode_results),
        "library_records": records,
        "feature_reference": {"file": FEATURE_REF.name, "rows": len(feature_reference) if feature_reference is not None else None,
                              "columns": feature_reference.columns.astype(str).tolist() if feature_reference is not None else None,
                              "read_error": feature_error},
        "pbmc_protein_panel_mapping": {
            "model_panel_channels": len(ref_proteins),
            "confidently_mapped_model_channels": len(confident_channels),
            "confidently_mapped_adt_reagent_features": len(confident_mappings),
            "total_adt_reagent_features": len(feature_reference),
            "status_counts": mapping_counts,
            "confident_mappings": confident_mappings,
            "ambiguous_or_unmatched_mappings": {
                reagent: item for reagent, item in mapping_details.items()
                if item["status"] not in {"exact_channel_name", "exact_primary_marker", "unique_alias", "unique_primary_alias"}
            },
            "matching_policy": "Exact antibody marker label to model channel name first, then its leading canonical marker when GEO appends parenthetical synonyms; otherwise a unique exact alias token. GEO target_gene_name is retained as annotation but excluded from protein-channel mapping to avoid collapsing isoforms (e.g. PTPRC/CD45RA). Multi-channel matches are marked ambiguous.",
        },
        "cell_metadata": inspect_metadata(),
        "reference_panel": "data/PBMC/data_hvg.h5mu",
    }
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in report.items() if k != "library_records"}, indent=2, ensure_ascii=False))


def gzip_open_text(path):
    import gzip
    return gzip.open(path, "rt", encoding="utf-8")


if __name__ == "__main__":
    main()
