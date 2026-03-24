"""
模型训练器 — 模型训练、交叉验证、特征重要性
"""
from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import (
    LeaveOneOut,
    StratifiedKFold,
    KFold,
    cross_val_score,
)
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

logger = logging.getLogger(__name__)

CLASSIFIERS = {
    "random_forest": RandomForestClassifier,
    "gradient_boosting": GradientBoostingClassifier,
    "logistic_regression": LogisticRegression,
    "decision_tree": DecisionTreeClassifier,
    "svm": SVC,
}

REGRESSORS = {
    "random_forest": RandomForestRegressor,
    "gradient_boosting": GradientBoostingRegressor,
    "ridge": Ridge,
    "decision_tree": DecisionTreeRegressor,
    "svm": SVR,
}


class ModelTrainer:
    """模型训练器，支持多种模型类型和交叉验证"""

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
        self._actual_cv_folds: int = cv_folds

    def _get_model_class(self):
        """获取模型类"""
        if self.task == "classification":
            model_cls = CLASSIFIERS.get(self.model_type)
        else:
            model_cls = REGRESSORS.get(self.model_type)

        if model_cls is None:
            raise ValueError(f"Unknown model type: {self.model_type} for task: {self.task}")

        return model_cls

    def _create_model(self) -> Any:
        """创建模型实例"""
        model_cls = self._get_model_class()
        params = {**self.model_params}
        if "random_state" not in params and hasattr(model_cls, "random_state"):
            params["random_state"] = self.seed
        return model_cls(**params)

    def _get_cv_strategy(self, y: np.ndarray) -> Any:
        """
        获取交叉验证策略，自动处理小数据集情况。

        当最小类别样本数 < n_splits 时，自动降级为 LeaveOneOut 或调整 fold 数。
        """
        n_splits = self.cv_folds
        self._actual_cv_folds = n_splits

        if self.task == "classification":
            unique_classes, class_counts = np.unique(y, return_counts=True)
            min_class_count = class_counts.min()
            total_samples = len(y)

            if min_class_count < n_splits:
                warnings.warn(
                    f"The least populated class has only {min_class_count} sample(s), "
                    f"which is fewer than n_splits={n_splits}. "
                    f"Automatically adjusting cross-validation strategy.",
                    UserWarning,
                )
                logger.warning(
                    f"Small dataset detected: min_class_count={min_class_count}, "
                    f"requested n_splits={n_splits}"
                )

                if min_class_count == 1 or total_samples <= 10:
                    logger.info("Falling back to LeaveOneOut cross-validation")
                    self._actual_cv_folds = total_samples
                    return LeaveOneOut()
                else:
                    adjusted_folds = min(min_class_count, n_splits)
                    logger.info(f"Adjusting n_splits from {n_splits} to {adjusted_folds}")
                    self._actual_cv_folds = adjusted_folds
                    return StratifiedKFold(
                        n_splits=adjusted_folds,
                        shuffle=True,
                        random_state=self.seed,
                    )

            return StratifiedKFold(
                n_splits=n_splits,
                shuffle=True,
                random_state=self.seed,
            )
        else:
            if len(y) < n_splits:
                warnings.warn(
                    f"Dataset has only {len(y)} samples, which is fewer than n_splits={n_splits}. "
                    f"Automatically adjusting cross-validation strategy.",
                    UserWarning,
                )
                logger.warning(
                    f"Small dataset detected: n_samples={len(y)}, requested n_splits={n_splits}"
                )

                if len(y) <= 10:
                    logger.info("Falling back to LeaveOneOut cross-validation")
                    self._actual_cv_folds = len(y)
                    return LeaveOneOut()
                else:
                    adjusted_folds = len(y)
                    logger.info(f"Adjusting n_splits from {n_splits} to {adjusted_folds}")
                    self._actual_cv_folds = adjusted_folds
                    return KFold(
                        n_splits=adjusted_folds,
                        shuffle=True,
                        random_state=self.seed,
                    )

            return KFold(
                n_splits=n_splits,
                shuffle=True,
                random_state=self.seed,
            )

    def train(self, X: np.ndarray, y: np.ndarray) -> Any:
        """
        训练模型。

        Args:
            X: 特征矩阵
            y: 目标变量

        Returns:
            训练好的模型
        """
        self.model = self._create_model()
        self.model.fit(X, y)
        logger.info(f"Model trained: {self.model_type} ({self.task})")
        return self.model

    def cross_validate(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> dict[str, Any]:
        """
        执行交叉验证。

        Args:
            X: 特征矩阵
            y: 目标变量

        Returns:
            {
                "mean_score": float,
                "std_score": float,
                "cv_folds": int,
                "scores": list[float],
            }
        """
        model = self._create_model()
        cv = self._get_cv_strategy(y)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scores = cross_val_score(model, X, y, cv=cv, scoring=self.scoring)

        result = {
            "mean_score": float(scores.mean()),
            "std_score": float(scores.std()),
            "cv_folds": self._actual_cv_folds,
            "scores": scores.tolist(),
        }

        logger.info(
            f"Cross-validation ({self._actual_cv_folds} folds): "
            f"{result['mean_score']:.4f} ± {result['std_score']:.4f}"
        )

        return result

    def get_feature_importance(self) -> Optional[np.ndarray]:
        """
        获取特征重要性。

        Returns:
            特征重要性数组，如果模型不支持则返回 None
        """
        if self.model is None:
            logger.warning("Model not trained, cannot get feature importance")
            return None

        if hasattr(self.model, "feature_importances_"):
            return self.model.feature_importances_
        elif hasattr(self.model, "coef_"):
            return np.abs(self.model.coef_).flatten()

        logger.warning(f"Model {self.model_type} does not support feature importance")
        return None

    def save(self, path: str | Path) -> None:
        """保存模型到文件"""
        if self.model is None:
            raise RuntimeError("No model to save. Train a model first.")

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, path)
        logger.info(f"Model saved to {path}")

    @classmethod
    def load(cls, path: str | Path) -> "ModelTrainer":
        """从文件加载模型"""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")

        model = joblib.load(path)
        trainer = cls()
        trainer.model = model
        logger.info(f"Model loaded from {path}")
        return trainer
