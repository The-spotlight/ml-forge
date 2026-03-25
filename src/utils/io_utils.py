"""
IO 工具 — 配置加载、序列化、日志
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import yaml


def load_config(config_path: str | Path) -> dict[str, Any]:
    """加载 YAML 配置"""
    with open(config_path) as f:
        return yaml.safe_load(f)


def setup_logging(
    level: str = "INFO",
    log_file: str | Path | None = None,
) -> logging.Logger:
    """配置日志"""
    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    handlers = [logging.StreamHandler(sys.stdout)]

    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))

    logging.basicConfig(level=getattr(logging, level.upper()), format=fmt, handlers=handlers)
    return logging.getLogger("seed2.0")


def set_seed(seed: int = 42) -> None:
    """设置全局随机种子，确保实验可复现"""
    import os
    import random
    import numpy as np

    # 设置 Python 哈希种子，确保字典/集合迭代顺序一致
    os.environ["PYTHONHASHSEED"] = str(seed)

    random.seed(seed)
    np.random.seed(seed)

    # 设置 sklearn 的全局随机状态
    try:
        from sklearn.utils import check_random_state
        check_random_state(seed)
    except ImportError:
        pass

    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # 确保 CUDA 运算确定性
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
