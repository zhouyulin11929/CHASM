from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
import numpy as np
if not hasattr(np, "NaN"):
    np.NaN = np.nan

import pandas as pd
import torch
import mudata as md
import os
import argparse

# HuggingFace 模型本地缓存（服务器无外网）：SapBERT 在 /Data/models/hub
os.environ.setdefault("HF_HUB_CACHE", "/Data/models/hub")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


from CHASM import CHASM, preprocess

DATA_PATH = str(__import__("pathlib").Path(__import__("os").environ["MOSAIC_ROOT"]).joinpath('data/PBMC2/data_hvg.h5mu'))
OUT_DIR_TEMPLATE = "{random_effect}"  # latent / recon 均存于此（res/ 下直接按变量名分文件夹）


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--random_effect", type=str, default="no",
                        choices=["graph-smoothed", "unconstrained", "no"],
                        help="random effect 设置")
    parser.add_argument("--cuda", type=int, default=0, help="使用的 GPU 编号")
    args = parser.parse_args()

    device = f"cuda:{args.cuda}" if torch.cuda.is_available() else "cpu"

    config = {
        "preprocess": {"modal_min": 2000, "ann_max_genes": 2000},
        'network': {'random_effect': args.random_effect}
    }

    mdata = md.read_h5mu(DATA_PATH)
    prep = preprocess(mdata, config=config)

    feature_names = prep.in_data["feature_names"]
    feat_total = prep.in_data["feat_total"]
    llm_graph = None  # no_llm: disable language-model graph expansion
    # no_llm: 使用 KG（或 Pearson 兜底）作为特征传播图
    model = CHASM(prep, llm_graph=llm_graph, device=device)

    # 训练 CHASM；语言模型特征扩图已关闭。
    model.train(num_epoch=300)

    z, z_mod = model.get_latent_z()

    # 输出目录：res/{random_effect}/
    out_dir = OUT_DIR_TEMPLATE.format(random_effect=args.random_effect)
    os.makedirs(out_dir, exist_ok=True)

    # 全局融合 latent
    pd.DataFrame(z, index=model.obs_names).to_csv(os.path.join(out_dir, "z.csv"))

    # 重构值（非缺失模态预测），每模态一张 CSV（行=细胞，列=该模态特征）
    recon = model.reconstruct()
    for m in model.modalities:
        pd.DataFrame(recon[m], index=model.obs_names,
                     columns=prep.in_data["hvgs_by_mod"][m]).to_csv(
                         os.path.join(out_dir, f"recon_{m}.csv"))

    # Batch-specific feature bias（仅 graph-smoothed 生效），存到 out_dir/bias_csv/
    if args.random_effect == "graph-smoothed":
        bias_dir = os.path.join(out_dir, "bias_csv")
        os.makedirs(bias_dir, exist_ok=True)
        bias = model.get_batch_feature_bias()
        for q in ('delta_a', 'delta_b', 'a', 'b'):
            for m, df in bias[q].items():
                df.to_csv(os.path.join(bias_dir, f"{q}_{m}.csv"))
        print(f"bias saved to {bias_dir}")

    print(f"saved to {out_dir}")


if __name__ == "__main__":
    main()
