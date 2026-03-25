"""
模型训练器 — 支持分类/回归，交叉验证，超参数模板
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import cross_validate
from sklearn.svm import SVC, SVR

logger = logging.getLogger(__name__)


class ModelTrainer:
    """
    模型训练器 — 支持多种算法，内置交叉验证

    Supported model_type: random_forest, logistic_regression, svm, ridge
    """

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
        self._cv_results: Optional[dict] = None

    def _get_model(self) -> Any:
        """根据配置实例化模型"""
        params = {"random_state": self.seed}
        params.update(self.model_params)

        if self.task == "classification":
            if self.model_type == "random_forest":
                return RandomForestClassifier(**params)
            elif self.model_type == "logistic_regression":
                return LogisticRegression(max_iter=1000, **params)
            elif self.model_type == "svm":
                return SVC(probability=True, **params)
            else:
                raise ValueError(f"Unknown model_type: {self.model_type}")
        else:  # regression
            if self.model_type == "random_forest":
                return RandomForestRegressor(**params)
            elif self.model_type == "ridge":
                return Ridge(**params)
            elif self.model_type == "svm":
                return SVR(**params)
            else:
                raise ValueError(f"Unknown model_type: {self.model_type}")

    def train(self, X: np.ndarray, y: np.ndarray) -> Any:
        """训练最终模型"""
        self.model = self._get_model()
        self.model.fit(X, y)
        logger.info(f"Model trained: {self.model_type}")
        return self.model

    def cross_validate(self, X: np.ndarray, y: np.ndarray) -> dict:
        """交叉验证"""
        model = self._get_model()
        cv_results = cross_validate(
            model, X, y,
            cv=self.cv_folds,
            scoring=self.scoring,
            return_train_score=True,
        )
        self._cv_results = {
            "mean_score": float(np.mean(cv_results["test_score"])),
            "std_score": float(np.std(cv_results["test_score"])),
            "train_scores": cv_results["train_score"].tolist(),
            "test_scores": cv_results["test_score"].tolist(),
        }
        logger.info(
            f"CV Results: {self._cv_results['mean_score']:.4f} "
            f"± {self._cv_results['std_score']:.4f}"
        )
        return self._cv_results

    def get_feature_importance(self) -> Optional[np.ndarray]:
        """获取特征重要性"""
        if self.model is None:
            return None
        if hasattr(self.model, "feature_importances_"):
            return self.model.feature_importances_
        if hasattr(self.model, "coef_"):
            return np.abs(self.model.coef_).flatten()
        return None

    def save(self, path: str | Path) -> None:
        """保存模型"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, path)
        logger.info(f"Model saved to {path}")

    def load(self, path: str | Path) -> None:
        """加载模型"""
        self.model = joblib.load(path)
        logger.info(f"Model loaded from {path}")
