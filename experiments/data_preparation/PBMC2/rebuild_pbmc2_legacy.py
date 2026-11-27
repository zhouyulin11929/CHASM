# -*- coding: utf-8 -*-
"""用兼容旧 anndata 格式的环境重建 data/PBMC2（敲除蛋白 batch_2/batch_4）。

说明：mmVAE 环境(anndata 0.13)写出的 h5mu 是 nullable-string-array，
旧环境（mmAAVI anndata 0.9.2 / R MuData）读不了。本脚本在 GAMMI 环境
（anndata 0.11.4 + mudata 0.3.10）里从 PBMC 源重建，写出 string-array 0.2.0
旧格式，保证所有方法都能读取。

用法: conda activate GAMMI && python rebuild_pbmc2_legacy.py
"""
import os

import h5py
import mudata as md

SRC = str(__import__("pathlib").Path(__import__("os").environ["MOSAIC_ROOT"]).joinpath('data/PBMC'))
DST = str(__import__("pathlib").Path(__import__("os").environ["MOSAIC_ROOT"]).joinpath('data/PBMC2'))
KEEP = {"batch_1", "batch_3"}
FILES = ["data", "data_hvg", "data_hvg_norm"]

if __name__ == "__main__":
    for name in FILES:
        src = os.path.join(SRC, f"{name}.h5mu")
        dst = os.path.join(DST, f"{name}.h5mu")
        m = md.read(src)
        p = m.mod["protein"]
        b = p.obs["batch"].astype(str)
        keep_ix = b.isin(KEEP)
        dropped = b[~keep_ix].value_counts().to_dict()
        m.mod["protein"] = p[keep_ix].copy()
        m.update()
        m.write(dst)
        enc = None
        with h5py.File(dst, "r") as h:
            enc = dict(h["/mod/protein/obs/_index"].attrs).get("encoding-type")
        print(f"[OK] {name}: protein {p.n_obs} -> {m.mod['protein'].n_obs} "
              f"drop={ {k: int(v) for k, v in dropped.items()} } encoding={enc} -> {dst}")
