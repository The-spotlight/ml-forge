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
    config_path = Path(config_path)
    try:
        with open(config_path, encoding="utf-8") as f:
            config = yaml.safe_load(f)
            if config is None:
                config = {}
            return config
    except FileNotFoundError:
        raise FileNotFoundError(f"配置文件不存在: {config_path.resolve()}")
    except yaml.YAMLError as e:
        raise ValueError(f"YAML 格式错误: {config_path.resolve()} - {e}")
    except Exception as e:
        raise RuntimeError(f"加载配置文件失败: {config_path.resolve()} - {e}")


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
    """设置全局随机种子"""
    import os
    import random

    os.environ["PYTHONHASHSEED"] = str(seed)

    random.seed(seed)

    import numpy as np
    np.random.seed(seed)

    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
