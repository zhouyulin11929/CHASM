"""Write equivalent diagonal inputs with the older mmAAVI MuData writer.

GLUE and mmAAVI environments cannot read nullable-string-array written by the
newer CHASM environment. Run this with the existing mmAAVI Python environment.
"""
from pathlib import Path

import mudata as md


root = Path(__file__).resolve().parents[4]
source = root / "data" / "MOP5b"
dest = Path(__file__).resolve().parent
expected = {"atac": {3: 8718, 5: 3512}, "rna": {2: 40166, 4: 14249}}

for name in ("data_hvg.h5mu", "data_hvg_norm.h5mu"):
    mdata = md.read_h5mu(source / name)
    parts = {}
    for mod in mdata.mod:
        parts[mod] = mdata.mod[mod][mdata.mod[mod].obs["batch"].isin(expected[mod])].copy()
        assert parts[mod].obs["batch"].value_counts().to_dict() == expected[mod]
    result = md.MuData(parts)
    result.varp["net"] = mdata.varp["net"].copy()
    assert result.n_obs == 66645
    assert not result.mod["atac"].obs_names.intersection(result.mod["rna"].obs_names).size
    path = dest / ("legacy_" + name)
    result.write_h5mu(path)
    print(path, result.shape, flush=True)
