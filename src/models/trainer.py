"""
模型训练器 — 支持分类/回归、交叉验证、超参搜索
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import cross_val_score
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

logger = logging.getLogger(__name__)

MODEL_REGISTRY: dict[str, dict[str, type[BaseEstimator]]] = {
    "classification": {
        "random_forest": RandomForestClassifier,
        "logistic_regression": LogisticRegression,
        "logistic": LogisticRegression,  # 添加别名
        "decision_tree": DecisionTreeClassifier,
        "gradient_boosting": GradientBoostingClassifier,
        "svm": SVC,
    },
    "regression": {
        "random_forest": RandomForestRegressor,
        "ridge": Ridge,
        "decision_tree": DecisionTreeRegressor,
        "gradient_boosting": GradientBoostingRegressor,
        "svm": SVR,
    },
}


class ModelTrainer:
    """模型训练封装"""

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
        """初始化模型实例"""
        registry = MODEL_REGISTRY.get(self.task)
        if registry is None:
            raise ValueError(f"Unknown task: {self.task}")

        model_cls = registry.get(self.model_type)
        if model_cls is None:
            raise ValueError(
                f"Unknown model type '{self.model_type}' for task '{self.task}'"
            )

        params = {"random_state": self.seed, **self.model_params}
        self.model = model_cls(**params)

    def train(self, X: np.ndarray, y: np.ndarray) -> BaseEstimator:
        """训练模型"""
        if self.model is None:
            self._init_model()
        self.model.fit(X, y)
        logger.info(f"Model {self.model_type} trained on {X.shape[0]} samples")
        return self.model

    def cross_validate(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> dict[str, float]:
        """交叉验证评估"""
        if self.model is None:
            self._init_model()

        scores = cross_val_score(
            self.model,
            X,
            y,
            cv=self.cv_folds,
            scoring=self.scoring,
            n_jobs=-1,
        )

        result = {
            "mean_score": float(scores.mean()),
            "std_score": float(scores.std()),
            "fold_scores": scores.tolist(),
        }
        logger.info(
            f"CV {self.scoring}: {result['mean_score']:.4f} ± {result['std_score']:.4f}"
        )
        return result

    def save(self, path: str | Path) -> None:
        """保存模型"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, path)
        logger.info(f"Model saved to {path}")

    @staticmethod
    def load(path: str | Path) -> BaseEstimator:
        """加载模型"""
        return joblib.load(path)

    def get_feature_importance(self) -> Optional[np.ndarray]:
        """获取特征重要性"""
        if self.model is None:
            return None
        if hasattr(self.model, "feature_importances_"):
            return self.model.feature_importances_
        if hasattr(self.model, "coef_"):
            return np.abs(self.model.coef_).ravel()
        return None


__all__ = ["ModelTrainer"]
