# -*- coding: utf-8 -*-
"""从完整 PBMC 数据集构造 PBMC2（完全镶嵌子集）。

构造说明
--------
完整 PBMC 有 4 个批次：batch_1/2 为 RNA + protein（CITE-seq），
batch_3/4 为 ATAC + protein（ASAP-seq）。

PBMC2 = PBMC 中人为敲除蛋白(ADT)模态的 batch_2 与 batch_4：
    batch 1 : RNA + protein (5023)
    batch 2 : RNA only      (3666)
    batch 3 : ATAC + protein(3517)
    batch 4 : ATAC only     (4849)

即"无任何批次包含所有模态，且无任何模态在所有批次共享"的完全镶嵌设置，
与手稿 表 S1（PBMC2）、图 S8、图 S5a、表 S6 一致。
参考实现: Mosaic_old/PBMC_old/pbmc_missing2.h5mu。

对 PBMC 目录下每个源文件（data.h5mu / data_hvg.h5mu / data_hvg_norm.h5mu）
做同一操作：蛋白模态只保留 KEEP_BATCHES 中的批次，其余模态原样保留，
写入 PBMC2 目录并保持同名。

用法: conda activate mmVAE && python 0_build_from_PBMC.py
可覆盖默认路径/保留批次: python 0_build_from_PBMC.py --src ... --dst ...
"""
import argparse
import os

import mudata as md

SRC = str(__import__("pathlib").Path(__import__("os").environ["MOSAIC_ROOT"]).joinpath('data/PBMC'))
DST = str(__import__("pathlib").Path(__import__("os").environ["MOSAIC_ROOT"]).joinpath('data/PBMC2'))

KEEP_BATCHES = ["batch_1", "batch_3"]
DROP_BATCHES = ["batch_2", "batch_4"]

FILES = ["data", "data_hvg", "data_hvg_norm"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", default=SRC)
    parser.add_argument("--dst", default=DST)
    parser.add_argument("--keep-batches", nargs="*", default=KEEP_BATCHES,
                        help="蛋白模态保留的批次（默认: %(default)s）")
    parser.add_argument("--drop-batches", nargs="*", default=DROP_BATCHES,
                        help="蛋白模态敲除的批次（默认: %(default)s）")
    args = parser.parse_args()

    keep = set(args.keep_batches)
    drop = set(args.drop_batches)
    if not keep or (keep & drop):
        raise ValueError("keep 非空且与 drop 不相交")

    os.makedirs(args.dst, exist_ok=True)

    for name in FILES:
        src = os.path.join(args.src, f"{name}.h5mu")
        dst = os.path.join(args.dst, f"{name}.h5mu")
        m = md.read_h5mu(src)
        prot = m.mod["protein"]
        b = prot.obs["batch"].astype(str)
        keep_ix = b.isin(keep)
        n_before = prot.n_obs
        dropped = b[~keep_ix].value_counts().to_dict()
        m.mod["protein"] = prot[keep_ix].copy()
        m.update()
        m.write_h5mu(dst)
        print(f"[OK] {name}: protein {n_before} -> {m.mod['protein'].n_obs} "
              f"drop={ {k: int(v) for k, v in dropped.items()} } -> {dst}")


if __name__ == "__main__":
    main()
