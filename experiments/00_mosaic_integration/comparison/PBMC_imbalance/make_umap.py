"""Create per-method UMAPs for the PBMC cell-type-imbalance comparison."""
from pathlib import Path
import sys
import argparse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "experiments/common"))
from integration_helpers import load_metadata, read_csv_latent, as_latent_dataframe, compute_method_umap
import anndata as ad
import mudata as md
import numpy as np
import pandas as pd

METHOD_FILES = {
    "CHASM_graph-smoothed": "CHASM/graph-smoothed/z.csv",
    "CHASM_unconstrained": "CHASM/unconstrained/z.csv",
    "CHASM_no": "CHASM/no/z.csv",
    "scMoMaT": "scMoMaT/scMoMaT.csv",
    "MIDAS": "MIDAS/MIDAS.csv",
    "scVAEIT": "scVAEIT/scVAEIT.csv",
    "mmAAVI": "mmAAVI/mmAAVI.h5mu",
    "ACE": "ACE/stage2_integ.h5ad",
    "GAMMI": "GAMMI/final_embeddings.csv",
    "StabMap": "StabMap/StabMap.csv",
    "Palette": "Palette/integ.csv",
}


def read_latent(method, path):
    if method == "mmAAVI":
        m = md.read_h5mu(path)
        for key in ("mmAAVI_z", "z", "latent"):
            if key in m.obsm:
                return as_latent_dataframe(m.obsm[key], m.obs_names)
        raise ValueError("mmAAVI latent not found")
    if method == "ACE":
        a = ad.read_h5ad(path)
        z = a.X.toarray() if hasattr(a.X, "toarray") else a.X
        return as_latent_dataframe(z, a.obs_names)
    return read_csv_latent(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true", help="Require all 11 methods")
    args = ap.parse_args()
    mdata = md.read_h5mu(HERE / "data/data_hvg.h5mu")
    meta = load_metadata(mdata)
    expected = set(mdata.obs_names)
    summary = HERE / "summary"
    summary.mkdir(exist_ok=True)
    parts = []
    missing = []
    for method, rel in METHOD_FILES.items():
        path = HERE / rel
        if not path.exists():
            missing.append(method)
            print(f"missing {method}: {path}", flush=True)
            continue
        latent = read_latent(method, path)
        assert latent.index.is_unique, f"{method}: duplicate cell IDs"
        assert set(latent.index) == expected, f"{method}: cell IDs differ from input"
        assert np.isfinite(latent.to_numpy()).all(), f"{method}: non-finite latent"
        out = summary / f"umap_{method}.png"
        part_path = summary / f"umap_{method}.csv"
        if part_path.exists() and out.exists() and part_path.stat().st_mtime >= path.stat().st_mtime:
            part = pd.read_csv(part_path, index_col=0)
            assert set(part.index) == expected and (part["method"] == method).all()
        else:
            part = compute_method_umap(latent, meta, method, out)
            part.to_csv(part_path)
        assert len(part) == len(expected)
        parts.append(part)
        print(f"UMAP ready: {method}", flush=True)
    if args.strict and missing:
        raise RuntimeError(f"Missing results: {missing}")
    if not parts:
        raise RuntimeError("No method results available")
    suffix = "" if args.strict else "_partial"
    all_umap = pd.concat(parts, ignore_index=True)
    all_umap.to_csv(summary / f"umap{suffix}.csv", index=False)
    print(f"saved UMAPs for {len(parts)} methods; missing {missing}", flush=True)


if __name__ == "__main__":
    main()
