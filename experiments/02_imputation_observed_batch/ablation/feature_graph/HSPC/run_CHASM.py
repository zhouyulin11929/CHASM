from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
import numpy as np
if not hasattr(np, "NaN"):
    np.NaN = np.nan

import os
from pathlib import Path
# HuggingFace 模型本地缓存（服务器无外网）：SapBERT 在 /Data/models/hub
os.environ.setdefault("HF_HUB_CACHE", "/Data/models/hub")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import pandas as pd
import torch
import mudata as md
import argparse

from CHASM import CHASM, preprocess, build_llm_graph

DATA_PATHS = {
    "BMMC": str(__import__("pathlib").Path(__import__("os").environ["MOSAIC_ROOT"]).joinpath('data/BMMC/data_hvg.h5mu')),
    "HSPC": str(__import__("pathlib").Path(__import__("os").environ["MOSAIC_ROOT"]).joinpath('data/HSPC/data_hvg.h5mu')),
    "PBMC": str(__import__("pathlib").Path(__import__("os").environ["MOSAIC_ROOT"]).joinpath('data/PBMC/data_hvg.h5mu')),
}
# 各数据集被敲除（遮蔽后插补）的蛋白批次
BATCH_MASKS = {
    "BMMC": "s1d1_cite",
    "HSPC": "donor_13176_cite",
    "PBMC": "batch_1",
}
ASK_RES_ROOT = str(Path(__file__).resolve().parents[5] / "experiments/common/ask_llm/res")
OUT_CSV_TEMPLATE = "{method}/pred_CHASM.csv"

LLM_MODEL_PATH = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"  # 本地路径或 HuggingFace ID
SAPBERT_THRESHOLD = 0.9   # SapBERT（现版本）图阈值，固定


def read_names(path):
    with open(path, "r") as f:
        return [line.strip() for line in f if line.strip()]


def build_ask_llm_graph(sapbert_graph, feature_names, model, threshold):
    """以 SapBERT(0.9) 图为基底，将 ask_llm 已覆盖的 rna-protein / protein-protein
    边替换为 ask_llm 概率二值化（>= threshold -> 1，否则 0）后的结果。

    - rna-rna：ask_llm 跳过（未询问）→ 保留 SapBERT(0.9)
    - 涉及 atac 的边：ask_llm 未覆盖 → 保留 SapBERT(0.9)
    """
    res_dir = os.path.join(ASK_RES_ROOT, model)
    prob = np.load(os.path.join(res_dir, "prob.npy"))
    names = read_names(os.path.join(res_dir, "names.txt"))
    N = len(names)
    upper = np.triu_indices(N, 1)
    ask_matrix = np.full((N, N), -1.0, dtype=np.float32)
    ask_matrix[upper[0], upper[1]] = prob
    ask_matrix[upper[1], upper[0]] = prob
    np.fill_diagonal(ask_matrix, 1.0)

    pos = {name: i for i, name in enumerate(names)}
    F = len(feature_names)
    sel_pos = np.array([pos.get(f, -1) for f in feature_names], dtype=np.int32)
    mods = np.array([f.split(":", 1)[0] for f in feature_names], dtype=object)

    rna = mods == "rna"
    protein = mods == "protein"

    # 覆盖边：两端都在 {rna, protein} 且至少一端为 protein
    # （= rna-protein / protein-protein；排除 rna-rna 与含 atac 的边）
    both_rna_prot = (rna | protein)[:, None] & (rna | protein)[None, :]
    covered = both_rna_prot & (protein[:, None] | protein[None, :])
    covered &= (sel_pos[:, None] >= 0) & (sel_pos[None, :] >= 0)

    i, j = np.where(covered)
    vals = (ask_matrix[sel_pos[i], sel_pos[j]] >= threshold).astype(np.float32)

    graph = sapbert_graph.copy()
    graph[i, j] = vals
    graph[j, i] = vals
    return graph


def build_graph_for_method(method, feature_names, feat_total, device):
    if method == "no_llm":
        print("[method] no_llm → llm_graph=None")
        return None

    if method == "sapbert" or method.startswith("ask_llm-"):
        print(f"[method] building SapBERT base (threshold={SAPBERT_THRESHOLD}) ...")
        graph = build_llm_graph(feature_names, model_path=LLM_MODEL_PATH,
                                threshold=SAPBERT_THRESHOLD, device=device)
        if method == "sapbert":
            pass
        else:
            rest = method[len("ask_llm-"):]
            if "-t" not in rest:
                raise ValueError(f"无法解析 ask_llm 方法名: {method!r}")
            ask_model, th = rest.rsplit("-t", 1)
            threshold = float(th)
            print(f"[method] ask_llm-{ask_model} threshold={threshold}: "
                  f"替换 rna-protein / protein-protein 边 ...")
            graph = build_ask_llm_graph(graph, feature_names, ask_model, threshold)
    else:
        raise ValueError(
            f"未知 method {method!r}；可选 no_llm | sapbert | "
            "ask_llm-<model>-t<threshold>")

    assert graph.shape == (feat_total, feat_total)
    return graph


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="BMMC", choices=list(DATA_PATHS),
                        help="数据集（决定 data 路径与默认敲除批次）")
    parser.add_argument("--batch_mask", default=None,
                        help="覆盖该数据集默认的敲除批次名")
    parser.add_argument("--method", required=True,
                        help="no_llm | sapbert | ask_llm-<model>-t<threshold>")
    parser.add_argument("--cuda", type=int, default=0, help="使用的 GPU 编号")
    parser.add_argument("--epochs", type=int, default=300, help="训练轮数")
    args = parser.parse_args()

    data_path = os.path.expanduser(DATA_PATHS[args.dataset])
    batch_mask = args.batch_mask if args.batch_mask is not None else BATCH_MASKS[args.dataset]
    device = f"cuda:{args.cuda}" if torch.cuda.is_available() else "cpu"

    config = {
        "preprocess": {"modal_min": 5000, "ann_max_genes": 5000},
    }

    mdata = md.read_h5mu(data_path)
    mask = mdata.mod['protein'].obs['batch'] != batch_mask
    mdata.mod['protein'] = mdata.mod['protein'][mask]
    mdata.update()

    prep = preprocess(mdata, config=config)

    feature_names = prep.in_data["feature_names"]
    feat_total = prep.in_data["feat_total"]
    llm_graph = build_graph_for_method(args.method, feature_names, feat_total, device)

    model = CHASM(prep, llm_graph=llm_graph, device=device)
    model.train(num_epoch=args.epochs)

    imp = model.impute_modality('protein', batch=batch_mask)
    out_csv = OUT_CSV_TEMPLATE.format(method=args.method)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    imp.to_csv(out_csv)
    print(f"saved to {out_csv}")


if __name__ == "__main__":
    main()
