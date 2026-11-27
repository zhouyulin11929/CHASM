"""Make the unpaired MOP5b benchmark from the five-batch source MuData.

The old supplement identifies batch 1 as paired RNA/ATAC, batches 2 and 4
as RNA only, and batches 3 and 5 as ATAC only.  Excluding batch 1 yields
66,645 distinct cells without changing the feature panels or guidance graph.
Run this script on gpu, in the CHASM environment.
"""
from pathlib import Path

import mudata as md


ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "data" / "MOP5b"
DEST = Path(__file__).resolve().parent
EXPECTED = {"rna": {2: 40166, 4: 14249}, "atac": {3: 8718, 5: 3512}}


def prepare(name: str) -> None:
    source = md.read_h5mu(SOURCE / name)
    assert list(source.mod) == ["atac", "rna"]
    subset = {}
    for mod, batches in EXPECTED.items():
        adata = source.mod[mod]
        mask = adata.obs["batch"].isin(batches)
        subset[mod] = adata[mask].copy()
        actual = subset[mod].obs["batch"].value_counts().to_dict()
        assert actual == batches, (mod, actual)

    result = md.MuData({mod: subset[mod] for mod in source.mod})
    result.varp["net"] = source.varp["net"].copy()
    assert result.n_obs == 66645
    assert len(result.mod["rna"].obs_names.intersection(result.mod["atac"].obs_names)) == 0
    assert result.varp["net"].shape == (result.n_vars, result.n_vars)
    result.write_h5mu(DEST / name)
    print(name, result, flush=True)


if __name__ == "__main__":
    prepare("data_hvg.h5mu")
    prepare("data_hvg_norm.h5mu")
