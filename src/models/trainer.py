"""
模型训练器 — 分类/回归、交叉验证、保存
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
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

logger = logging.getLogger(__name__)

MODELS = {
    "random_forest": {
        "classification": RandomForestClassifier,
        "regression": RandomForestRegressor,
    },
    "logistic_regression": {
        "classification": LogisticRegression,
    },
    "decision_tree": {
        "classification": DecisionTreeClassifier,
        "regression": DecisionTreeRegressor,
    },
}


class ModelTrainer:
    """模型训练器"""

    def __init__(
        self,
        model_type: str = "random_forest",
        task: str = "classification",
        model_params: Optional[dict] = None,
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
        self.model: Optional[Any] = None

    def _build_model(self) -> Any:
        """构建模型实例"""
        if self.model_type not in MODELS:
            raise ValueError(f"Unknown model type: {self.model_type}")

        if self.task not in MODELS[self.model_type]:
            raise ValueError(f"Model {self.model_type} not supported for task {self.task}")

        model_cls = MODELS[self.model_type][self.task]
        params = self.model_params.copy()
        if hasattr(model_cls, "random_state"):
            params["random_state"] = self.seed
        return model_cls(**params)

    def train(self, X: np.ndarray, y: np.ndarray) -> Any:
        """训练模型"""
        self.model = self._build_model()
        self.model.fit(X, y)
        logger.info(f"Model trained: {self.model_type}")
        return self.model

    def cross_validate(self, X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
        """交叉验证"""
        model = self._build_model()
        scores = cross_val_score(
            model, X, y, cv=self.cv_folds, scoring=self.scoring, n_jobs=-1
        )
        result = {
            "scores": scores.tolist(),
            "mean_score": float(scores.mean()),
            "std_score": float(scores.std()),
            "cv_folds": self.cv_folds,
            "scoring": self.scoring,
        }
        logger.info(
            f"Cross-validation: {result['mean_score']:.4f} ± {result['std_score']:.4f}"
        )
        return result

    def save(self, path: str | Path) -> None:
        """保存模型"""
        if self.model is None:
            raise RuntimeError("No trained model to save.")

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, path)
        logger.info(f"Model saved to {path}")

    def load(self, path: str | Path) -> Any:
        """加载模型"""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Model not found: {path}")
        self.model = joblib.load(path)
        logger.info(f"Model loaded from {path}")
        return self.model

    def get_feature_importance(self) -> Optional[np.ndarray]:
        """获取特征重要性"""
        if self.model is None:
            return None
        if hasattr(self.model, "feature_importances_"):
            return self.model.feature_importances_
        if hasattr(self.model, "coef_"):
            return np.abs(self.model.coef_).flatten()
        return None
