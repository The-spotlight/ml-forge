"""
数据加载器 — 支持 CSV / Parquet / JSON / 数据库
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


class DataLoader:
    """统一数据加载接口"""

    SUPPORTED_FORMATS = {".csv", ".parquet", ".json", ".jsonl", ".xlsx"}

    def __init__(self, data_dir: str | Path = "data/raw"):
        self.data_dir = Path(data_dir)

    def load(
        self,
        filename: str,
        target_col: Optional[str] = None,
        **kwargs,
    ) -> tuple[pd.DataFrame, Optional[pd.Series]]:
        """
        加载数据并分离特征/目标。

        Returns:
            (features_df, target_series | None)
        """
        path = self.data_dir / filename
        logger.info(f"Loading data from {path}")

        fmt = path.suffix.lower()
        if fmt not in self.SUPPORTED_FORMATS:
            raise ValueError(f"Unsupported format: {fmt}. Use {self.SUPPORTED_FORMATS}")

        loaders = {
            ".csv": pd.read_csv,
            ".parquet": pd.read_parquet,
            ".json": pd.read_json,
            ".jsonl": lambda p, **kw: pd.read_json(p, lines=True, **kw),
            ".xlsx": pd.read_excel,
        }

        df = loaders[fmt](path, **kwargs)
        logger.info(f"Loaded {len(df)} rows × {len(df.columns)} columns")

        if target_col and target_col in df.columns:
            return df.drop(columns=[target_col]), df[target_col]
        return df, None

    def load_split(
        self,
        train_file: str,
        test_file: str,
        target_col: str,
    ) -> dict:
        """加载训练/测试集"""
        X_train, y_train = self.load(train_file, target_col)
        X_test, y_test = self.load(test_file, target_col)
        return {
            "X_train": X_train, "y_train": y_train,
            "X_test": X_test, "y_test": y_test,
        }
