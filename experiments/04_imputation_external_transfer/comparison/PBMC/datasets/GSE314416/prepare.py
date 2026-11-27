#!/usr/bin/env python3
"""Assemble donor-wise GEX and reliable one-to-one ADT query objects."""
import gzip
import json
import re
import shutil
import tarfile
import tempfile
from collections import defaultdict
from pathlib import Path

import anndata as ad
import h5py
import mudata as md
import numpy as np
import pandas as pd
from scipy import sparse
import muon as mu

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
RAW = HERE / "raw"
OUT = HERE / "processed"
ARCHIVE = RAW / "GSE314416_RAW.tar"
REPORT = OUT / "validation.json"
META_DIR = OUT / "metadata_tables"


def norm(value):
    return re.sub(r"[^a-z0-9]+", "", re.sub(r"^(rna:|protein:|adt:)", "", str(value), flags=re.I).lower())


def decode(values):
    return [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in values]


def load_matrix(stream, temp_dir, name):
    path = Path(temp_dir) / Path(name).name
    with path.open("wb") as handle:
        while True:
            chunk = stream.read(8 * 1024 * 1024)
            if not chunk:
                break
            handle.write(chunk)
    with h5py.File(path, "r") as handle:
        m = handle["matrix"]
        shape = tuple(int(x) for x in m["shape"][:])
        features = decode(m["features"]["name"][:])
        kinds = decode(m["features"]["feature_type"][:])
        barcodes = decode(m["barcodes"][:])
        counts = sparse.csc_matrix((m["data"][:], m["indices"][:], m["indptr"][:]), shape=shape).T.tocsr()
    if counts.shape != (len(barcodes), len(features)):
        raise ValueError(f"Matrix shape mismatch in {name}")
    return counts, barcodes, features, np.asarray(kinds)


def shared_rna_reference_positions(features, kinds, ref_rna, ref_lookup):
    ext_lookup = defaultdict(list)
    for pos, (feature, kind) in enumerate(zip(features, kinds)):
        if kind == "Gene Expression":
            ext_lookup[norm(feature)].append(pos)
    return {
        ref_pos for ref_pos, ref_name in enumerate(ref_rna)
        if len(ext_lookup.get(norm(ref_name), [])) == 1 and len(ref_lookup[norm(ref_name)]) == 1
    }


def safe_name(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))


def sample_stem(name):
    name = re.sub(r"^GSM\d+_", "", Path(name).name)
    return name.removesuffix("_GEX.h5").removesuffix("_ADT.h5")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    metadata_paths = [META_DIR / "baseline_metadata.tsv", META_DIR / "followup_metadata.tsv"]
    if not all(path.exists() for path in metadata_paths):
        raise SystemExit("Metadata TSVs missing; run export_metadata.R first")
    metadata = pd.concat([pd.read_csv(path, sep="\t", dtype=str) for path in metadata_paths], ignore_index=True).fillna("")
    required = {"cell_id", "orig.ident", "sample", "timepoint"}
    if not required.issubset(metadata.columns):
        raise ValueError(f"Missing metadata fields: {sorted(required - set(metadata.columns))}")
    metadata = metadata.set_index("cell_id", drop=False)
    if metadata.index.has_duplicates:
        raise ValueError("Duplicate metadata cell IDs")

    validation = json.loads(REPORT.read_text())
    panel = validation["pbmc_protein_panel_mapping"]
    mappings = panel["confident_mappings"]
    if len(mappings) != panel["confidently_mapped_model_channels"]:
        raise ValueError("Reliable mapping is not one-to-one; refusing to prepare an ambiguous panel")
    protein_labels = list(mappings.keys())
    protein_channels = [mappings[label][0] for label in protein_labels]
    if len(set(protein_channels)) != len(protein_channels):
        raise ValueError("Two ADT features map to the same PBMC channel")

    reference = mu.read_h5mu(ROOT / "data" / "PBMC" / "data_hvg.h5mu")
    ref_rna = list(reference.mod["rna"].var_names.astype(str))
    ref_lookup = defaultdict(list)
    for i, feature in enumerate(ref_rna):
        ref_lookup[norm(feature)].append(i)

    accum = defaultdict(lambda: {"rna": [], "protein": [], "cells": [], "celltype": []})
    expected_cell_ids = set(metadata.index)
    observed_cell_ids = set()
    with tempfile.TemporaryDirectory(prefix="gse314416_prepare_") as temp_dir, tarfile.open(ARCHIVE, "r:") as archive:
        members = [m for m in archive.getmembers() if m.isfile() and m.name.lower().endswith(".h5")]
        member_map = {sample_stem(m.name) + "_" + Path(m.name).name.rsplit("_", 1)[-1]: m for m in members}
        stems = sorted({sample_stem(m.name) for m in members})
        common_ref_positions = set(range(len(ref_rna)))
        for stem in stems:
            member = member_map[f"{stem}_GEX.h5"]
            path = Path(temp_dir) / Path(member.name).name
            with archive.extractfile(member) as source, path.open("wb") as dest:
                shutil.copyfileobj(source, dest, length=8 * 1024 * 1024)
            with h5py.File(path, "r") as handle:
                matrix = handle["matrix"]
                names = decode(matrix["features"]["name"][:])
                kinds = decode(matrix["features"]["feature_type"][:])
            common_ref_positions &= shared_rna_reference_positions(names, kinds, ref_rna, ref_lookup)
        selected_ref_positions = sorted(common_ref_positions)
        if len(selected_ref_positions) < 4000:
            raise ValueError(f"Only {len(selected_ref_positions)} unambiguous RNA features are shared across all wells")
        print(f"using {len(selected_ref_positions)} RNA features shared by all 54 wells", flush=True)
        for pair_index, stem in enumerate(stems, 1):
            gex_member = member_map[f"{stem}_GEX.h5"]
            adt_member = member_map[f"{stem}_ADT.h5"]
            with archive.extractfile(gex_member) as stream:
                gex, gex_barcodes, gex_features, gex_kinds = load_matrix(stream, temp_dir, gex_member.name)
            with archive.extractfile(adt_member) as stream:
                adt, adt_barcodes, adt_features, adt_kinds = load_matrix(stream, temp_dir, adt_member.name)
            if gex_barcodes != adt_barcodes:
                raise ValueError(f"Ordered GEX/ADT barcodes differ for {stem}")

            # These GEO barcode fields already include the originating pool/well prefix.
            composite_ids = list(gex_barcodes)
            meta = metadata.reindex(composite_ids)
            if meta["sample"].isna().any():
                missing = int(meta["sample"].isna().sum())
                raise ValueError(f"{missing} cells from {stem} are absent from donor metadata")
            if (meta["orig.ident"].astype(str).to_numpy() != stem).any():
                raise ValueError(f"Metadata orig.ident disagrees with archive well {stem}")
            observed_cell_ids.update(composite_ids)

            rna_positions = np.flatnonzero(gex_kinds == "Gene Expression")
            ext_lookup = defaultdict(list)
            for pos in rna_positions:
                ext_lookup[norm(gex_features[pos])].append(int(pos))
            rna_pairs = []
            for ref_pos, ref_name in enumerate(ref_rna):
                matches = ext_lookup.get(norm(ref_name), [])
                if len(matches) == 1 and len(ref_lookup[norm(ref_name)]) == 1:
                    rna_pairs.append((ref_pos, matches[0]))
            if len(rna_pairs) < 4000:
                raise ValueError(f"Only {len(rna_pairs)} unambiguous shared RNA features in {stem}")
            ref_to_ext = dict(rna_pairs)
            ext_positions = [ref_to_ext[pos] for pos in selected_ref_positions if pos in ref_to_ext]
            if len(ext_positions) != len(selected_ref_positions):
                raise ValueError(f"Shared RNA feature intersection changed in {stem}")
            rna_counts = gex[:, np.asarray(ext_positions)].tocsr()
            target_positions = []
            for label in protein_labels:
                matches = [i for i, feature in enumerate(adt_features) if feature == label]
                if len(matches) != 1:
                    raise ValueError(f"Expected unique ADT feature {label} in {stem}; found {len(matches)}")
                target_positions.append(matches[0])
            adt_counts = adt[:, target_positions].tocsr()

            meta_values = meta.reset_index(drop=True)
            for timepoint, donor in meta_values[["timepoint", "sample"]].drop_duplicates().itertuples(index=False, name=None):
                row_positions = np.flatnonzero((meta_values["timepoint"].to_numpy() == timepoint) &
                                               (meta_values["sample"].to_numpy() == donor))
                key = (str(timepoint), str(donor))
                accum[key]["rna"].append(rna_counts[row_positions])
                accum[key]["protein"].append(adt_counts[row_positions])
                accum[key]["cells"].extend([f"{safe_name(donor)}:{gex_barcodes[i]}" for i in row_positions])
                celltype_col = "manual.celltype" if "manual.celltype" in meta_values else "predicted.manual.celltype"
                accum[key]["celltype"].extend(meta_values.iloc[row_positions][celltype_col].astype(str).tolist())
            if pair_index % 6 == 0 or pair_index == len(stems):
                print(f"prepared matrix pair {pair_index}/{len(stems)}", flush=True)

    missing_ids = len(expected_cell_ids - observed_cell_ids)
    extra_ids = len(observed_cell_ids - expected_cell_ids)
    if missing_ids or extra_ids:
        raise ValueError(f"Archive/metadata cell-ID coverage differs: missing={missing_ids}, extra={extra_ids}")

    query_root = OUT / "donors"
    query_root.mkdir(parents=True, exist_ok=True)
    samples = []
    total_cells = 0
    for (timepoint, donor), block in sorted(accum.items()):
        sample_id = f"{timepoint}_{safe_name(donor)}"
        sample_dir = query_root / sample_id
        sample_dir.mkdir(parents=True, exist_ok=True)
        rna_counts = sparse.vstack(block["rna"], format="csr").astype(np.float32)
        adt_counts = sparse.vstack(block["protein"], format="csr").astype(np.float32)
        cells = pd.Index(block["cells"], name="cell_id")
        if len(cells) != len(set(cells)):
            raise ValueError(f"Duplicate assembled cell IDs in {sample_id}")
        obs = pd.DataFrame({"sample": donor, "timepoint": timepoint, "celltype": block["celltype"]}, index=cells)
        rna = ad.AnnData(X=rna_counts, obs=obs.copy(), var=pd.DataFrame(index=pd.Index([ref_rna[i] for i in selected_ref_positions])))
        protein = ad.AnnData(X=adt_counts, obs=obs.copy(), var=pd.DataFrame(index=pd.Index(protein_channels)))
        query = md.MuData({"rna": rna, "protein": protein})
        query.write_h5mu(sample_dir / "query.h5mu", compression="gzip")
        np.savez_compressed(sample_dir / "query_rna.npz", cells=np.asarray(cells, dtype=str),
                            reference_features=np.asarray(rna.var_names, dtype=str), counts=rna_counts.toarray())
        np.savez_compressed(sample_dir / "query_adt.npz", cells=np.asarray(cells, dtype=str),
                            features=np.asarray(protein_channels, dtype=str), counts=adt_counts.toarray())
        samples.append({"sample": donor, "timepoint": timepoint, "sample_id": sample_id,
                        "cells": len(cells), "rna_features": rna.n_vars, "protein_targets": protein.n_vars})
        total_cells += len(cells)
        print(f"{sample_id}: {len(cells)} cells, {rna.n_vars} RNA, {protein.n_vars} proteins", flush=True)

    preparation = {
        "dataset": "GSE314416", "reference": "PBMC", "total_cells": total_cells,
        "protein_target_count": len(protein_channels), "protein_channels": protein_channels,
        "target_to_reference_features": {channel: [f"protein:{channel}"] for channel in protein_channels},
        "feature_policy": f"{len(selected_ref_positions)} unique normalized RNA symbol matches shared by all pool/well libraries; conservative one-to-one ADT channel mappings only",
        "qc_policy": "retain GEO filtered barcodes; no additional cell filtering; cells with zero counts across the scored protein panel are excluded from metrics",
        "samples": samples,
        "timepoint_summary": {tp: {"donors": sum(x["timepoint"] == tp for x in samples),
                                   "cells": sum(x["cells"] for x in samples if x["timepoint"] == tp)}
                              for tp in sorted({x["timepoint"] for x in samples})},
        "mapping_source": "processed/validation.json pbmc_protein_panel_mapping.confident_mappings",
    }
    (OUT / "preparation.json").write_text(json.dumps(preparation, indent=2, ensure_ascii=False))
    print(json.dumps({"samples": len(samples), "total_cells": total_cells,
                      "protein_targets": len(protein_channels), "timepoints": preparation["timepoint_summary"]}, indent=2))


if __name__ == "__main__":
    main()
