# -*- coding: utf-8 -*-
"""随机种子与设备工具。"""
import random

import numpy as np
import torch


def set_seed(seed=1234):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def default_device():
    """有 GPU 用 cuda:0，否则 cpu。"""
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
