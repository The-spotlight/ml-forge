"""
推理预测器 — 批量/单条预测，支持概率输出
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class Predictor:
    """模型推理封装"""

    def __init__(self, model_path: str | Path, threshold: float = 0.5):
        self.model_path = Path(model_path)
        self.threshold = threshold
        self.model: Optional[Any] = None

    def load(self) -> None:
        """加载模型"""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        self.model = joblib.load(self.model_path)
        logger.info(f"Model loaded from {self.model_path}")

    def predict(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        """预测类别/值"""
        if self.model is None:
            self.load()
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray | pd.DataFrame) -> Optional[np.ndarray]:
        """预测概率"""
        if self.model is None:
            self.load()
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(X)
        logger.warning("Model does not support predict_proba")
        return None

    def predict_with_confidence(
        self,
        X: np.ndarray | pd.DataFrame,
    ) -> dict:
        """
        带置信度的预测。

        Returns:
            {
                "predictions": [...],
                "probabilities": [[...], ...] | None,
                "confidence": [float, ...],
            }
        """
        predictions = self.predict(X)
        proba = self.predict_proba(X)

        result = {
            "predictions": predictions.tolist(),
            "probabilities": proba.tolist() if proba is not None else None,
            "confidence": [None] * len(predictions),
        }

        if proba is not None:
            result["confidence"] = proba.max(axis=1).tolist()

        return result

    def predict_batch(
        self,
        X: np.ndarray | pd.DataFrame,
        batch_size: int = 256,
    ) -> np.ndarray:
        """批量预测（处理大数据集）"""
        if self.model is None:
            self.load()

        n = len(X)
        predictions = []
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch = X[start:end] if isinstance(X, np.ndarray) else X.iloc[start:end]
            preds = self.model.predict(batch)
            predictions.append(preds)

        return np.concatenate(predictions)
