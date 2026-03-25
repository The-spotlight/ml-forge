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
        max_categories: int = 50,
    ):
        self.numeric_strategy = numeric_strategy
        self.numeric_missing = numeric_missing
        self.categorical_strategy = categorical_strategy
        self.categorical_missing = categorical_missing
        self.max_categories = max_categories
        self._preprocessor: Optional[ColumnTransformer] = None
        self._label_encoder: Optional[LabelEncoder] = None

    def build(self, X: pd.DataFrame) -> ColumnTransformer:
        """根据数据自动构建预处理管道"""
        numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
        cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

        if cat_cols:
            cat_cols = [
                c for c in cat_cols
                if X[c].nunique() <= self.max_categories
            ]

        processed_cols = set(numeric_cols) | set(cat_cols)
        remainder_cols = [c for c in X.columns if c not in processed_cols]

        if remainder_cols:
            logger.warning(
                f"Warning: {len(remainder_cols)} columns will be dropped (non-numeric, non-categorical): "
                f"{remainder_cols[:10]}{'...' if len(remainder_cols) > 10 else ''}"
            )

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
        logger.info(
            f"Preprocessor built: {len(numeric_cols)} numeric, "
            f"{len(cat_cols)} categorical columns"
        )
        return self._preprocessor

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        if self._preprocessor is None:
            self.build(X)
        return self._preprocessor.fit_transform(X)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if self._preprocessor is None:
            raise RuntimeError("Preprocessor not fitted. Call fit_transform first.")
        return self._preprocessor.transform(X)

    def get_feature_names_out(self) -> list[str]:
        if self._preprocessor is None:
            return []
        return self._preprocessor.get_feature_names_out().tolist()

    def encode_target(self, y: pd.Series) -> np.ndarray:
        """编码目标变量（分类任务）"""
        self._label_encoder = LabelEncoder()
        return self._label_encoder.fit_transform(y)

    def decode_target(self, y_encoded: np.ndarray) -> np.ndarray:
        if self._label_encoder is None:
            return y_encoded
        return self._label_encoder.inverse_transform(y_encoded)
