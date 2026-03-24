"""
数据预处理 — 缺失值处理、编码、标准化
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    LabelEncoder,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)

logger = logging.getLogger(__name__)

SCALERS = {
    "standard": StandardScaler,
    "minmax": MinMaxScaler,
    "robust": RobustScaler,
}


class DataPreprocessor:
    """构建 sklearn ColumnTransformer 进行统一预处理"""

    def __init__(
        self,
        numeric_strategy: str = "standard",
        numeric_missing: str = "median",
        categorical_strategy: str = "onehot",
        categorical_missing: str = "most_frequent",
        max_categories: int | None = 50,
    ):
        self.numeric_strategy = numeric_strategy
        self.numeric_missing = numeric_missing
        self.categorical_strategy = categorical_strategy
        self.categorical_missing = categorical_missing
        self.max_categories = max_categories
        self._preprocessor: Optional[ColumnTransformer] = None
        self._label_encoder: Optional[LabelEncoder] = None
        # 记录被丢弃的列
        self._dropped_columns: list[str] = []
        # 记录原始列顺序
        self._fitted_columns: list[str] = []

    def build(self, X: pd.DataFrame) -> ColumnTransformer:
        """根据数据自动构建预处理管道
        
        Bug #1 修复：
        1. 添加警告日志提示被丢弃的高基数列
        2. 支持 max_categories=None 保留所有类别列
        """
        numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
        cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

        # 限制类别数
        if cat_cols and self.max_categories is not None:
            original_cat_cols = cat_cols.copy()
            cat_cols = [
                c for c in cat_cols
                if X[c].nunique() <= self.max_categories
            ]
            # 记录被丢弃的列
            self._dropped_columns = [c for c in original_cat_cols if c not in cat_cols]
            if self._dropped_columns:
                logger.warning(
                    f"Dropped {len(self._dropped_columns)} high-cardinality categorical columns "
                    f"(>{self.max_categories} unique values): {self._dropped_columns}"
                )
        elif cat_cols and self.max_categories is None:
            logger.info("max_categories is None, keeping all categorical columns")

        transformers = []

        if numeric_cols:
            scaler_cls = SCALERS.get(self.numeric_strategy, StandardScaler)
            numeric_pipe = Pipeline([
                ("imputer", SimpleImputer(strategy=self.numeric_missing)),
                ("scaler", scaler_cls()),
            ])
            transformers.append(("numeric", numeric_pipe, numeric_cols))

        if cat_cols:
            if self.categorical_strategy == "ordinal":
                encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
            else:
                encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

            cat_pipe = Pipeline([
                ("imputer", SimpleImputer(strategy=self.categorical_missing)),
                ("encoder", encoder),
            ])
            transformers.append(("categorical", cat_pipe, cat_cols))

        self._preprocessor = ColumnTransformer(
            transformers=transformers,
            remainder="drop",
            verbose_feature_names_out=True,
        )
        
        # 记录拟合时使用的列
        self._fitted_columns = numeric_cols + cat_cols
        
        logger.info(
            f"Preprocessor built: {len(numeric_cols)} numeric, "
            f"{len(cat_cols)} categorical columns"
        )
        if self._dropped_columns:
            logger.warning(
                f"Total columns to be processed: {len(self._fitted_columns)}, "
                f"dropped: {len(self._dropped_columns)}"
            )
        return self._preprocessor

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        if self._preprocessor is None:
            self.build(X)
        # 记录训练时的列
        self._fitted_columns = list(X.columns)
        return self._preprocessor.fit_transform(X)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """转换数据
        
        Bug #1 修复：处理测试集列顺序变化问题
        """
        if self._preprocessor is None:
            raise RuntimeError("Preprocessor not fitted. Call fit_transform first.")
        
        # 检查列是否对齐
        current_cols = list(X.columns)
        if current_cols != self._fitted_columns:
            # 检查是否有缺失列
            missing_cols = set(self._fitted_columns) - set(current_cols)
            extra_cols = set(current_cols) - set(self._fitted_columns)
            
            if missing_cols:
                logger.warning(
                    f"Test set is missing columns that were present during training: {missing_cols}"
                )
                # 为缺失列填充 NaN
                for col in missing_cols:
                    X[col] = np.nan
            
            if extra_cols:
                logger.warning(
                    f"Test set has extra columns not seen during training: {extra_cols}"
                )
            
            # 重新排序列以匹配训练时的顺序
            X = X[self._fitted_columns]
            logger.info("Reordered test set columns to match training set")
        
        return self._preprocessor.transform(X)

    def get_feature_names_out(self) -> list[str]:
        if self._preprocessor is None:
            return []
        return self._preprocessor.get_feature_names_out().tolist()

    def get_dropped_columns(self) -> list[str]:
        """获取被丢弃的高基数列名"""
        return self._dropped_columns.copy()

    def encode_target(self, y: pd.Series) -> np.ndarray:
        """编码目标变量（分类任务）"""
        self._label_encoder = LabelEncoder()
        return self._label_encoder.fit_transform(y)

    def decode_target(self, y_encoded: np.ndarray) -> np.ndarray:
        if self._label_encoder is None:
            return y_encoded
        return self._label_encoder.inverse_transform(y_encoded)
