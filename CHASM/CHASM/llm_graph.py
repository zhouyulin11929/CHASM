# -*- coding: utf-8 -*-
"""外部构建 LLM 语义图（0-1 矩阵）的独立模块。

将 LLM 图的构建流程（模型加载 / 特征名编码 / 相似度计算 / 阈值二值化）与库的
建图流程完全隔离：用户调用 build_llm_graph 得到 0-1 矩阵，再作为 llm_graph
传入 CHASM(...)。库的建图流程（graphs.py）本身不再加载任何语言模型。
"""
import numpy as np
import torch
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoTokenizer, AutoModel
from tqdm.auto import tqdm

DEFAULT_MODEL_PATH = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"


def build_llm_graph(feature_names, model_path=DEFAULT_MODEL_PATH, bs=128,
                    threshold=0.9, device=None, progress=True):
    """
    用预训练生物医学语言模型对特征名编码，返回 0-1 二值化的特征-特征相似图。

    Parameters
    ----------
    feature_names : list[str]
        preprocess 后选中的特征名列表（prep.in_data["feature_names"]）。
    model_path : str
        本地模型目录或 HuggingFace 模型 ID。
        默认 cambridgeltl/SapBERT-from-PubMedBERT-fulltext。
    bs : int
        编码批大小，默认 128。
    threshold : float
        二值化阈值：相似度 > threshold 记为 1，否则 0（阈值由调用方决定）。
    device : torch.device or str, optional
        计算设备；默认有 GPU 用 cuda:0，否则 cpu。
    progress : bool
        是否显示编码进度条，默认 True。

    Returns
    -------
    np.ndarray [F, F] float32
        0-1 矩阵（对角线为 1）。行列顺序与 feature_names 一致，
        可直接作为 CHASM(..., llm_graph=...) 的输入。
    """
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModel.from_pretrained(model_path).to(device)

    all_embs = []
    iterator = np.arange(0, len(feature_names), bs)
    if progress:
        iterator = tqdm(iterator)
    for i in iterator:
        toks = tokenizer(
            feature_names[i:i + bs],
            padding=True,
            truncation=True,
            return_tensors="pt",
        ).to(device)
        cls_rep = model(**toks)[0][:, 0, :]
        all_embs.append(cls_rep.detach().cpu().numpy())

    all_embs = np.concatenate(all_embs, axis=0)

    sim = cosine_similarity(all_embs)
    graph = (sim > threshold).astype(np.float32)

    return graph
