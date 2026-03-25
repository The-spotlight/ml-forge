"""
模型训练器
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.model_selection import cross_val_score
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

logger = logging.getLogger(__name__)

MODELS = {
    "classification": {
        "random_forest": RandomForestClassifier,
        "logistic_regression": LogisticRegression,
        "svm": SVC,
        "decision_tree": DecisionTreeClassifier,
    },
    "regression": {
        "random_forest": RandomForestRegressor,
        "linear_regression": LinearRegression,
        "svm": SVR,
        "decision_tree": DecisionTreeRegressor,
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
        scoring: Optional[str] = None,
        seed: int = 42,
    ):
        self.model_type = model_type
        self.task = task
        self.model_params = model_params or {}
        self.cv_folds = cv_folds
        self.scoring = scoring or ("f1_weighted" if task == "classification" else "r2")
        self.seed = seed
        self.model: Optional[Any] = None

    def _get_model_cls(self):
        task_models = MODELS.get(self.task, MODELS["classification"])
        if self.model_type not in task_models:
            raise ValueError(f"Unknown model type: {self.model_type} for task {self.task}")
        return task_models[self.model_type]

    def train(self, X: np.ndarray, y: np.ndarray) -> Any:
        """训练模型"""
        model_cls = self._get_model_cls()
        params = {"random_state": self.seed} if self.model_type not in ["linear_regression"] else {}
        params.update(self.model_params)
        self.model = model_cls(**params)
        self.model.fit(X, y)
        logger.info(f"Trained {self.model_type} model")
        return self.model

    def cross_validate(self, X: np.ndarray, y: np.ndarray) -> dict:
        """交叉验证"""
        model_cls = self._get_model_cls()
        params = {"random_state": self.seed} if self.model_type not in ["linear_regression"] else {}
        params.update(self.model_params)
        model = model_cls(**params)
        scores = cross_val_score(model, X, y, cv=self.cv_folds, scoring=self.scoring)
        mean_score = float(np.mean(scores))
        std_score = float(np.std(scores))
        logger.info(f"Cross-validation: {mean_score:.4f} ± {std_score:.4f}")
        return {
            "mean_score": mean_score,
            "std_score": std_score,
            "scores": scores.tolist(),
        }

    def get_feature_importance(self) -> Optional[np.ndarray]:
        """获取特征重要性"""
        if self.model is None:
            return None
        if hasattr(self.model, "feature_importances_"):
            return self.model.feature_importances_
        return None

    def save(self, path: str | Path) -> None:
        """保存模型"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, path)
        logger.info(f"Model saved to {path}")

    def load(self, path: str | Path) -> None:
        """加载模型"""
        path = Path(path)
        self.model = joblib.load(path)
        logger.info(f"Model loaded from {path}")


__all__ = ["ModelTrainer"]
