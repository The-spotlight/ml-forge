"""
模型训练器 — 支持分类/回归任务，包含交叉验证
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np
from sklearn.model_selection import StratifiedKFold, KFold, LeaveOneOut, cross_val_score
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
import joblib

logger = logging.getLogger(__name__)

MODEL_CLASSES = {
    "random_forest": {
        "classification": RandomForestClassifier,
        "regression": RandomForestRegressor,
    },
    "logistic_regression": {
        "classification": LogisticRegression,
    },
    "linear_regression": {
        "regression": LinearRegression,
    },
    "svm": {
        "classification": SVC,
        "regression": SVR,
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
        model_params: Optional[Dict[str, Any]] = None,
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

    def train(self, X: np.ndarray, y: np.ndarray) -> Any:
        """训练模型"""
        model_cls = MODEL_CLASSES.get(self.model_type, {}).get(self.task)
        if not model_cls:
            raise ValueError(f"Unsupported model type: {self.model_type} for task: {self.task}")

        params = self.model_params.copy()
        if "random_state" in model_cls.__init__.__code__.co_varnames:
            params["random_state"] = self.seed

        self.model = model_cls(**params)
        self.model.fit(X, y)
        logger.info(f"Model trained: {self.model_type} for {self.task}")
        return self.model

    def cross_validate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """交叉验证"""
        model_cls = MODEL_CLASSES.get(self.model_type, {}).get(self.task)
        if not model_cls:
            raise ValueError(f"Unsupported model type: {self.model_type} for task: {self.task}")

        params = self.model_params.copy()
        if "random_state" in model_cls.__init__.__code__.co_varnames:
            params["random_state"] = self.seed

        model = model_cls(**params)

        # 自动检测并调整交叉验证策略
        if self.task == "classification":
            # 检查每个类别的样本数
            unique, counts = np.unique(y, return_counts=True)
            min_class_count = min(counts)
            
            if min_class_count < 2:
                logger.warning(f"Extremely small dataset: minimum class count ({min_class_count}) < 2")
                logger.warning("Falling back to LeaveOneOut cross-validation")
                cv = LeaveOneOut()
            elif min_class_count < self.cv_folds:
                logger.warning(f"Small dataset: minimum class count ({min_class_count}) < cv_folds ({self.cv_folds})")
                logger.warning(f"Adjusting cv_folds to {min_class_count}")
                cv = StratifiedKFold(n_splits=min_class_count, random_state=self.seed, shuffle=True)
            else:
                cv = StratifiedKFold(n_splits=self.cv_folds, random_state=self.seed, shuffle=True)
        else:
            # 回归任务
            if len(y) < 2:
                logger.warning(f"Extremely small dataset: sample count ({len(y)}) < 2")
                logger.warning("Falling back to LeaveOneOut cross-validation")
                cv = LeaveOneOut()
            elif len(y) < self.cv_folds:
                logger.warning(f"Small dataset: sample count ({len(y)}) < cv_folds ({self.cv_folds})")
                logger.warning(f"Adjusting cv_folds to {len(y)}")
                cv = KFold(n_splits=len(y), random_state=self.seed, shuffle=True)
            else:
                cv = KFold(n_splits=self.cv_folds, random_state=self.seed, shuffle=True)

        scores = cross_val_score(model, X, y, cv=cv, scoring=self.scoring)
        logger.info(f"Cross-validation scores: {scores}")

        return {
            "mean_score": scores.mean(),
            "std_score": scores.std(),
            "scores": scores.tolist(),
        }

    def get_feature_importance(self) -> Optional[np.ndarray]:
        """获取特征重要性"""
        if not self.model:
            return None
        if hasattr(self.model, "feature_importances_"):
            return self.model.feature_importances_
        if hasattr(self.model, "coef_"):
            return np.abs(self.model.coef_).flatten() if self.task == "classification" else np.abs(self.model.coef_)
        return None

    def save(self, path: str) -> None:
        """保存模型"""
        if not self.model:
            raise RuntimeError("Model not trained yet")
        joblib.dump(self.model, path)
        logger.info(f"Model saved to {path}")
