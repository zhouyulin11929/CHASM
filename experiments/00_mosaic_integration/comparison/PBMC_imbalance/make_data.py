"""Create the PBMC cell-type-imbalanced benchmark described in the old draft.

Only B cells are retained in batch_1; batches 2--4 are unchanged. Both raw
HVG and normalized HVG inputs are subset by the same cell IDs.
"""
from pathlib import Path
import json
import h5py
import mudata as md
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
DATA.mkdir(exist_ok=True)


def write_legacy_compatible_strings(path):
    """Avoid nullable-string HDF5 encoding unsupported by baseline environments."""
    with h5py.File(path, "r+") as h5:
        names = []
        def collect(name, item):
            if isinstance(item, h5py.Group) and item.attrs.get("encoding-type") == "nullable-string-array":
                names.append(name)
        h5.visititems(collect)
        for name in names:
            group = h5[name]
            assert not group["mask"][:].any(), f"Missing strings in {name}"
            values = group["values"][:]
            parent, key = name.rsplit("/", 1)
            temp = key + "_legacy_tmp"
            h5[parent].create_dataset(temp, data=values, dtype=h5py.string_dtype("utf-8"))
            del h5[name]
            h5[parent].move(temp, key)
            h5[name].attrs["encoding-type"] = "string-array"
            h5[name].attrs["encoding-version"] = "0.2.0"
        print(f"legacy-compatible strings: {path}, converted {len(names)}", flush=True)

source = md.read_h5mu(ROOT / "data/PBMC/data_hvg.h5mu")
meta = source.mod["protein"].obs[["batch", "cell_type"]]
selection = (meta["batch"] != "batch_1") | (meta["cell_type"] == "Bcell")
keep = source.obs_names[selection.reindex(source.obs_names).to_numpy()]
assert len(keep) == 12374, len(keep)

for name in ("data_hvg.h5mu", "data_hvg_norm.h5mu"):
    dest = DATA / name
    if dest.exists():
        existing = md.read_h5mu(dest, backed="r")
        assert existing.n_obs == len(keep) and existing.obs_names.equals(keep)
        existing.file.close()
        write_legacy_compatible_strings(dest)
        continue
    mdata = source if name == "data_hvg.h5mu" else md.read_h5mu(ROOT / "data/PBMC" / name)
    assert mdata.obs_names.equals(source.obs_names)
    subset = mdata[keep, :].copy()
    assert subset.n_obs == len(keep)
    assert set(subset.mod["protein"].obs_names) == set(keep)
    subset.write_h5mu(dest)
    write_legacy_compatible_strings(dest)
    print(f"wrote {dest}: {subset.n_obs} cells", flush=True)

counts = pd.crosstab(meta.loc[keep, "batch"], meta.loc[keep, "cell_type"])
assert (counts.loc["batch_1"].drop("Bcell") == 0).all()
counts.to_csv(HERE / "cell_counts.csv")
(HERE / "data_manifest.json").write_text(json.dumps({
    "source": "data/PBMC/data_hvg.h5mu",
    "rule": "batch_1 retains Bcell only; batches 2-4 unchanged",
    "n_source": len(meta), "n_selected": len(keep),
    "selected_ids": "data/data_hvg.h5mu:obs_names",
}, indent=2) + "\n")
