"""
特征工程 — 特征构建、选择、变换
参考: feature-engine, sklearn feature_selection
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import (
    SelectKBest,
    chi2,
    f_classif,
    mutual_info_classif,
    mutual_info_regression,
)

logger = logging.getLogger(__name__)

SCORE_FUNCTIONS_CLASSIFICATION = {
    "mutual_info": mutual_info_classif,
    "f_classif": f_classif,
    "chi2": chi2,
}

SCORE_FUNCTIONS_REGRESSION = {
    "mutual_info": mutual_info_regression,
    "f_regression": f_classif,  # Note: f_classif can work with regression too
}


class FeatureEngineer:
    """特征工程管道"""

    def __init__(
        self,
        selection_method: str = "mutual_info",
        top_k: int = 20,
        task: str = "classification",
        pca_components: Optional[int] = None,
    ):
        self.selection_method = selection_method
        self.top_k = top_k
        self.task = task
        self.pca_components = pca_components
        self._selector: Optional[SelectKBest] = None
        self._pca: Optional[PCA] = None
        # 记录实际选择的 k 值
        self._actual_k: int = 0

    # ---- 特征构建 ----

    @staticmethod
    def create_interaction_features(
        df: pd.DataFrame,
        columns: list[str],
    ) -> pd.DataFrame:
        """创建交互特征 (两两乘积)"""
        result = df.copy()
        for i, col_a in enumerate(columns):
            for col_b in columns[i + 1:]:
                result[f"{col_a}_x_{col_b}"] = df[col_a] * df[col_b]
        logger.info(f"Created {len(result.columns) - len(df.columns)} interaction features")
        return result

    @staticmethod
    def create_polynomial_features(
        df: pd.DataFrame,
        columns: list[str],
        degree: int = 2,
    ) -> pd.DataFrame:
        """创建多项式特征"""
        result = df.copy()
        for col in columns:
            for d in range(2, degree + 1):
                result[f"{col}^{d}"] = df[col] ** d
        return result

    @staticmethod
    def create_aggregation_features(
        df: pd.DataFrame,
        group_col: str,
        value_cols: list[str],
    ) -> pd.DataFrame:
        """分组聚合特征"""
        result = df.copy()
        agg_funcs = ["mean", "std", "min", "max"]
        for col in value_cols:
            grouped = df.groupby(group_col)[col]
            for func in agg_funcs:
                result[f"{col}_group_{func}"] = grouped.transform(func)
        return result

    # ---- 特征选择 ----

    def select_features(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Optional[list[str]] = None,
    ) -> tuple[np.ndarray, list[int]]:
        """
        选择 top_k 最重要特征。

        Bug #2 修复：
        1. 日志输出实际选择的 k 值（而不是配置的 k 值）
        2. 确保返回的索引与实际数据维度对齐

        Returns:
            (selected_X, selected_indices)
        """
        # 根据任务类型选择评分函数
        if self.task == "classification":
            score_func = SCORE_FUNCTIONS_CLASSIFICATION.get(
                self.selection_method,
                mutual_info_classif,
            )
        else:
            score_func = SCORE_FUNCTIONS_REGRESSION.get(
                self.selection_method,
                mutual_info_regression,
            )

        # 计算实际的 k 值（不能超过特征数）
        actual_k = min(self.top_k, X.shape[1])
        self._actual_k = actual_k
        
        self._selector = SelectKBest(score_func=score_func, k=actual_k)
        X_selected = self._selector.fit_transform(X, y)
        indices = self._selector.get_support(indices=True)

        # Bug #2 修复：日志输出实际选择的 k 值
        if feature_names:
            selected_names = [feature_names[i] for i in indices]
            logger.info(
                f"Selected {actual_k} features (requested {self.top_k}, "
                f"available {X.shape[1]}): {selected_names[:10]}..."
            )
        else:
            logger.info(
                f"Selected {actual_k} features (requested {self.top_k}, "
                f"available {X.shape[1]})"
            )

        return X_selected, indices.tolist()

    def transform_selection(self, X: np.ndarray) -> np.ndarray:
        if self._selector is None:
            raise RuntimeError("Selector not fitted. Call select_features first.")
        return self._selector.transform(X)

    def get_feature_scores(self) -> Optional[np.ndarray]:
        """获取特征评分"""
        if self._selector is None:
            return None
        return self._selector.scores_

    def get_actual_k(self) -> int:
        """获取实际选择的特征数量"""
        return self._actual_k

    # ---- 降维 ----

    def fit_pca(self, X: np.ndarray, n_components: int = 10) -> np.ndarray:
        """PCA 降维"""
        n_components = min(n_components, X.shape[1], X.shape[0])
        self._pca = PCA(n_components=n_components)
        X_reduced = self._pca.fit_transform(X)
        explained = self._pca.explained_variance_ratio_.sum()
        logger.info(f"PCA: {n_components} components, explained variance: {explained:.2%}")
        return X_reduced

    def transform_pca(self, X: np.ndarray) -> np.ndarray:
        if self._pca is None:
            raise RuntimeError("PCA not fitted.")
        return self._pca.transform(X)
