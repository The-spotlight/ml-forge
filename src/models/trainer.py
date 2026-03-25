"""
模型训练器 — 支持 sklearn 模型的训练与交叉验证
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.base import BaseEstimator

logger = logging.getLogger(__name__)

MODEL_REGISTRY = {
    "random_forest": {
        "classification": RandomForestClassifier,
        "regression": RandomForestRegressor,
    },
    "logistic_regression": {
        "classification": LogisticRegression,
        "regression": LogisticRegression,
    },
}


class ModelTrainer:
    """模型训练器"""

    def __init__(
        self,
        model_type: str = "random_forest",
        task: str = "classification",
        model_params: Optional[dict[str, Any]] = None,
        cv_folds: int = 5,
        scoring: str = "f1_weighted",
        seed: int = 42,
    ):
        self.model_type = model_type
        self.task = task
        self.model_params = model_params or {}
        self.cv_folds = cv_folds
        self.scoring = scoring
        self.seed = seed
        self.model: Optional[BaseEstimator] = None

        self._init_model()

    def _init_model(self) -> None:
        """初始化模型"""
        if self.model_type not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model type: {self.model_type}")

        model_cls = MODEL_REGISTRY[self.model_type].get(self.task)
        if model_cls is None:
            raise ValueError(f"Model {self.model_type} not supported for task {self.task}")

        params = {"random_state": self.seed, **self.model_params}
        self.model = model_cls(**params)

    def train(self, X: np.ndarray, y: np.ndarray) -> BaseEstimator:
        """训练模型"""
        if self.model is None:
            self._init_model()
        self.model.fit(X, y)
        logger.info(f"Model {self.model_type} trained on {X.shape[0]} samples")
        return self.model

    def cross_validate(self, X: np.ndarray, y: np.ndarray) -> dict[str, float]:
        """交叉验证"""
        if self.model is None:
            self._init_model()

        scores = cross_val_score(
            self.model, X, y,
            cv=self.cv_folds,
            scoring=self.scoring,
        )

        results = {
            "mean_score": float(scores.mean()),
            "std_score": float(scores.std()),
            "fold_scores": scores.tolist(),
        }

        logger.info(f"CV Score: {results['mean_score']:.4f} ± {results['std_score']:.4f}")
        return results

    def save(self, path: str | Path) -> Path:
        """保存模型"""
        model_path = Path(path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, model_path)
        logger.info(f"Model saved to {model_path}")
        return model_path

    def get_feature_importance(self) -> Optional[np.ndarray]:
        """获取特征重要性"""
        if self.model is None:
            return None
        if hasattr(self.model, "feature_importances_"):
            return self.model.feature_importances_
        if hasattr(self.model, "coef_"):
            return np.abs(self.model.coef_).flatten()
        return None
