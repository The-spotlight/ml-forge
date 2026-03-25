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

logger = logging.getLogger(__name__)

MODELS = {
    "classification": {
        "random_forest": RandomForestClassifier,
        "logistic_regression": LogisticRegression,
    },
    "regression": {
        "random_forest": RandomForestRegressor,
        "linear_regression": LinearRegression,
    },
}


class ModelTrainer:
    """
    模型训练器
    """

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
        self.model: Optional[Any] = None

    def _get_model_class(self):
        task_models = MODELS.get(self.task, {})
        model_cls = task_models.get(self.model_type)
        if model_cls is None:
            raise ValueError(f"Unsupported model type: {self.model_type} for task {self.task}")
        return model_cls

    def train(self, X: np.ndarray, y: np.ndarray) -> Any:
        model_cls = self._get_model_class()
        self.model = model_cls(random_state=self.seed, **self.model_params)
        self.model.fit(X, y)
        logger.info(f"Model trained: {self.model_type}")
        return self.model

    def cross_validate(self, X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
        model_cls = self._get_model_class()
        model = model_cls(random_state=self.seed, **self.model_params)
        scores = cross_val_score(model, X, y, cv=self.cv_folds, scoring=self.scoring)
        mean_score = float(np.mean(scores))
        std_score = float(np.std(scores))
        logger.info(f"Cross-validation: {mean_score:.4f} ± {std_score:.4f}")
        return {
            "mean_score": mean_score,
            "std_score": std_score,
            "scores": scores.tolist(),
        }

    def save(self, model_path: str | Path) -> None:
        model_path = Path(model_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, model_path)
        logger.info(f"Model saved to {model_path}")

    def get_feature_importance(self) -> Optional[np.ndarray]:
        if hasattr(self.model, "feature_importances_"):
            return self.model.feature_importances_
        elif hasattr(self.model, "coef_"):
            return np.abs(self.model.coef_)
        return None
