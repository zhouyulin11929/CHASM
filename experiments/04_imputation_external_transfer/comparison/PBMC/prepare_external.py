#!/usr/bin/env python
"""Prepare reusable count MuData. All data operations run on the GPU server."""
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile

import anndata as ad
import h5py
import mudata as md
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[4]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_matrix(handle, sep):
    # File orientation is features x cells. Read in chunks to limit peak memory.
    blocks, names = [], []
    columns = None
    for frame in pd.read_csv(handle, sep=sep, index_col=0, chunksize=256):
        if columns is None:
            columns = frame.columns.astype(str)
        assert columns.equals(frame.columns.astype(str))
        values = frame.to_numpy(dtype=np.float32)
        assert np.isfinite(values).all() and (values >= 0).all()
        assert np.allclose(values, np.round(values))
        blocks.append(sparse.csr_matrix(values))
        names.extend(frame.index.astype(str))
    assert len(set(names)) == len(names) and columns.is_unique
    return sparse.vstack(blocks, format="csr").T.tocsr(), pd.Index(names), columns


def write_dataset(name, rna, protein, details, sources, overwrite=False):
    directory = ROOT / "data" / name
    directory.mkdir(exist_ok=True)
    path = directory / "data.h5mu"
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    assert rna.obs_names.equals(protein.obs_names)
    assert rna.obs_names.is_unique and rna.var_names.is_unique and protein.var_names.is_unique
    rna.var_names = "rna:" + rna.var_names
    protein.var_names = "protein:" + protein.var_names
    data = md.MuData({"rna": rna, "protein": protein})
    data.obs["batch"] = rna.obs["batch"].astype(str)
    data.uns["counts_only"] = True
    data.uns["preprocessing_scope"] = "RNA QC only; no reference feature intersection or expression normalization"
    data.write_h5mu(path, compression="gzip")
    rna.var.to_csv(directory / "rna_features.csv")
    protein.var.to_csv(directory / "protein_features.csv")
    rna.obs.to_csv(directory / "cells.csv")
    details.update({"dataset": name, "cells": data.n_obs, "rna_features": rna.n_vars,
                    "protein_features": protein.n_vars, "counts_preserved": True,
                    "source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in sources},
                    "output": str(path), "status": "complete"})
    (directory / "preprocessing.json").write_text(json.dumps(details, indent=2))
    (directory / "README.md").write_text(
        "# " + name + "\n\n"
        "data.h5mu stores QC-filtered raw counts in rna/protein modalities. "
        "It has not been normalized, restricted to a model vocabulary, or used to train the PBMC reference.\n\n"
        "Feature provenance: rna_features.csv and protein_features.csv. "
        "QC and source hashes: preprocessing.json. Antibody-to-reference mappings are experiment-specific.\n")
    print(json.dumps(details, indent=2), flush=True)


def cbmc():
    directory = ROOT / "data/raw/CBMC"
    rp = directory / "GSE100866_CBMC_8K_13AB_10X-RNA_umi.csv.gz"
    pp = directory / "GSE100866_CBMC_8K_13AB_10X-ADT_umi.csv.gz"
    x, genes, cells = read_matrix(rp, ",")
    y, proteins, pcells = read_matrix(pp, ",")
    assert set(cells) == set(pcells)
    y = y[pcells.get_indexer(cells)]
    human = genes.str.startswith("HUMAN_")
    x, genes = x[:, human].tocsr(), genes[human]
    original = genes.copy()
    genes = genes.str.removeprefix("HUMAN_")
    detected = np.asarray((x > 0).sum(axis=1)).ravel()
    # Fixed published/repository cell whitelist, no protein-value selection.
    curated_path = ROOT / "envs/scVAEIT/Reproducibility materials/data/cbmc.h5seurat"
    with h5py.File(curated_path) as handle:
        curated_cells = pd.Index(handle["cell.names"][:].astype(str))
    assert curated_cells.isin(cells).all()
    keep = cells.isin(curated_cells) & (detected >= 200)
    x, y = x[keep], y[keep]
    expressed = np.asarray((x > 0).sum(axis=0)).ravel()
    keep_genes = expressed >= 10
    x = x[:, keep_genes].tocsr()
    obs = pd.DataFrame({"batch": "CBMC", "original_barcode": cells[keep],
                        "rna_detected_genes": detected[keep]}, index="CBMC:" + cells[keep])
    rv = pd.DataFrame({"original_feature": original[keep_genes],
                       "gene_symbol": genes[keep_genes],
                       "n_cells_expressed": expressed[keep_genes]}, index=genes[keep_genes])
    pv = pd.DataFrame({"original_feature": proteins, "antigen": proteins}, index=proteins)
    write_dataset("CBMC", ad.AnnData(x, obs=obs.copy(), var=rv),
                  ad.AnnData(y, obs=obs.copy(), var=pv),
                  {"input_cells": len(cells), "curated_cells": len(curated_cells),
                   "qc": "human genes only; repository CBMC cell whitelist; >=200 detected human genes; genes in >=10 cells",
                   "protein_policy": "retain all 13 raw antibodies; intersect with reference only at evaluation"},
                  [rp, pp, curated_path])


def reap(overwrite=False):
    archive = ROOT / "data/raw/REAPseq/GSE100501_RAW.tar"
    pieces_r, pieces_p = [], []
    with tarfile.open(archive) as handle:
        for sample, ri, pi in (("2", "2685238", "2685243"), ("3", "2685239", "2685244")):
            rn = f"GSM{ri}_mRNA_{sample}_PBMCs_matrix.txt.gz"
            pn = f"GSM{pi}_protein_{sample}_PBMCs_matrix.txt.gz"
            with gzip.open(handle.extractfile(rn), "rt") as stream:
                x, genes, cells = read_matrix(stream, "\t")
            with gzip.open(handle.extractfile(pn), "rt") as stream:
                y, proteins, pcells = read_matrix(stream, "\t")
            assert set(cells) == set(pcells)
            y = y[pcells.get_indexer(cells)]
            detected = np.asarray((x > 0).sum(axis=1)).ravel()
            total = np.asarray(x.sum(axis=1)).ravel()
            mt = np.asarray(x[:, genes.str.upper().str.startswith("MT-")].sum(axis=1)).ravel()
            mt_pct = 100 * mt / np.maximum(total, 1)
            keep = (detected >= 200) & (mt_pct < 5)
            obs = pd.DataFrame({"batch": "REAPseq_" + sample, "original_barcode": cells[keep],
                                "rna_detected_genes": detected[keep], "percent_mt": mt_pct[keep]},
                               index="REAPseq_" + sample + ":" + cells[keep])
            rv = pd.DataFrame({"original_feature": genes, "gene_symbol": genes}, index=genes)
            pv = pd.DataFrame({"original_feature": proteins, "antigen": proteins.str.split("_").str[0]}, index=proteins)
            pieces_r.append(ad.AnnData(x[keep], obs=obs.copy(), var=rv))
            pieces_p.append(ad.AnnData(y[keep], obs=obs.copy(), var=pv))
    rna = ad.concat(pieces_r, join="outer", merge="first")
    protein = ad.concat(pieces_p, join="outer", merge="first")
    assert rna.obs_names.equals(protein.obs_names)
    expressed = np.asarray((rna.X > 0).sum(axis=0)).ravel()
    rna.var["n_cells_expressed"] = expressed
    # Preserve the measured panel, matching the actual scVAEIT R script.
    # The manuscript says >=500 cells, but that would retain only 1792 genes here.
    drop = protein.var["antigen"].isin(["Control", "Mouse", "Blank"]) | (protein.var_names == "CD45_TCTCGACT")
    protein = protein[:, ~drop].copy()
    write_dataset("REAPseq", rna, protein,
                  {"input_cells": 7488,
                   "samples": ["GSM2685238/GSM2685243", "GSM2685239/GSM2685244"],
                   "qc": ">=200 detected genes; mitochondrial counts <5%; all raw RNA genes retained, matching scVAEIT R code",
                   "qc_note": "Paper gene-filter prose differs from released code; expression prevalence is retained in var for optional downstream filtering",
                   "protein_policy": "remove Control/Mouse/Blank and CD45_TCTCGACT per scVAEIT; retain distinct antibody barcodes"},
                  [archive], overwrite=overwrite)


if __name__ == "__main__":
    for name, function in (("CBMC", cbmc), ("REAPseq", reap)):
        if (ROOT / "data" / name / "data.h5mu").exists():
            raise FileExistsError(f"{name} already prepared; refusing to overwrite")
        function()
