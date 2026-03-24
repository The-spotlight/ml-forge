"""
模型训练器 — 支持分类/回归任务，交叉验证，超参搜索
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.model_selection import (
    StratifiedKFold,
    KFold,
    LeaveOneOut,
    cross_val_score,
)

logger = logging.getLogger(__name__)


class ModelTrainer:
    """模型训练器，支持交叉验证和特征重要性提取"""

    MODELS = {
        "random_forest": {
            "classification": RandomForestClassifier,
            "regression": RandomForestRegressor,
        },
        "logistic": {
            "classification": LogisticRegression,
            "regression": LinearRegression,
        },
    }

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

    def _get_model_class(self):
        """获取模型类"""
        if self.model_type not in self.MODELS:
            raise ValueError(f"Unknown model type: {self.model_type}")
        return self.MODELS[self.model_type][self.task]

    def _create_cv_splitter(self, X: np.ndarray, y: np.ndarray):
        """
        创建交叉验证分割器，根据数据量自动降级处理。
        Bug #3 修复：当数据量很小，某些类别样本数 < n_splits 时自动降级。
        """
        n_samples = len(y)

        if self.task == "classification":
            # 检查每个类别的样本数
            unique, counts = np.unique(y, return_counts=True)
            min_class_count = counts.min()

            # 如果最小类别的样本数小于 n_splits，需要降级
            if min_class_count < self.cv_folds:
                # 如果样本数很少，使用 LeaveOneOut
                if n_samples <= 10:
                    logger.warning(
                        f"Sample size ({n_samples}) is very small. "
                        f"Using LeaveOneOut instead of {self.cv_folds}-fold CV."
                    )
                    return LeaveOneOut()

                # 否则调整 fold 数为最小类别样本数
                adjusted_folds = max(2, min_class_count)
                logger.warning(
                    f"Least populated class has {min_class_count} members, "
                    f"which is less than n_splits={self.cv_folds}. "
                    f"Adjusting to {adjusted_folds}-fold CV."
                )
                return StratifiedKFold(
                    n_splits=adjusted_folds, shuffle=True, random_state=self.seed
                )

            return StratifiedKFold(
                n_splits=self.cv_folds, shuffle=True, random_state=self.seed
            )
        else:
            # 回归任务
            if n_samples < self.cv_folds:
                adjusted_folds = max(2, n_samples // 2) if n_samples > 2 else 2
                logger.warning(
                    f"Sample size ({n_samples}) is less than n_splits={self.cv_folds}. "
                    f"Adjusting to {adjusted_folds}-fold CV."
                )
                return KFold(n_splits=adjusted_folds, shuffle=True, random_state=self.seed)

            return KFold(n_splits=self.cv_folds, shuffle=True, random_state=self.seed)

    def train(self, X: np.ndarray, y: np.ndarray) -> Any:
        """训练模型"""
        model_cls = self._get_model_class()

        # 设置随机种子
        params = self.model_params.copy()
        if "random_state" in model_cls().get_params():
            params["random_state"] = self.seed

        self.model = model_cls(**params)
        self.model.fit(X, y)
        logger.info(f"Model {self.model_type} trained on {X.shape[0]} samples")
        return self.model

    def cross_validate(self, X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
        """
        交叉验证。
        Bug #3 修复：自动处理小数据集情况。
        """
        model_cls = self._get_model_class()

        # 设置随机种子
        params = self.model_params.copy()
        if "random_state" in model_cls().get_params():
            params["random_state"] = self.seed

        model = model_cls(**params)

        # 获取自动调整的 CV 分割器
        cv = self._create_cv_splitter(X, y)
        actual_folds = getattr(cv, "n_splits", len(y))  # LeaveOneOut 没有 n_splits

        scores = cross_val_score(model, X, y, cv=cv, scoring=self.scoring)

        logger.info(
            f"CV ({actual_folds}-fold) {self.scoring}: "
            f"{scores.mean():.4f} (+/- {scores.std():.4f})"
        )

        return {
            "mean_score": scores.mean(),
            "std_score": scores.std(),
            "scores": scores.tolist(),
            "folds": actual_folds,
        }

    def get_feature_importance(self) -> Optional[np.ndarray]:
        """
        获取特征重要性。
        Bug #2 修复：确保返回的 importance 数组长度与 feature_names 一致。
        """
        if self.model is None:
            logger.warning("Model not trained yet")
            return None

        if hasattr(self.model, "feature_importances_"):
            importance = self.model.feature_importances_
            logger.debug(f"Feature importance shape: {importance.shape}")
            return importance
        elif hasattr(self.model, "coef_"):
            # 线性模型
            coef = self.model.coef_
            if len(coef.shape) > 1:
                coef = np.abs(coef).mean(axis=0)
            logger.debug(f"Feature importance (coef) shape: {coef.shape}")
            return np.abs(coef)

        logger.warning(f"Model {self.model_type} does not support feature importance")
        return None

    def save(self, path: str | Path) -> None:
        """保存模型"""
        if self.model is None:
            raise RuntimeError("Model not trained yet")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, path)
        logger.info(f"Model saved to {path}")
