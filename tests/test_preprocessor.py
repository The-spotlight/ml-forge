"""
DataPreprocessor 完整测试
"""
import logging
import numpy as np
import pandas as pd
import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.preprocessor import DataPreprocessor


class TestDataPreprocessorBasic:
    """基础功能测试"""

    def test_fit_transform_numeric_only(self):
        """纯数值特征处理"""
        df = pd.DataFrame({
            "num1": [1.0, 2.0, 3.0, 4.0, 5.0],
            "num2": [10.0, 20.0, 30.0, 40.0, 50.0],
        })
        
        pp = DataPreprocessor()
        X_out = pp.fit_transform(df)
        
        assert X_out.shape == (5, 2)
        assert len(pp.get_feature_names_out()) == 2

    def test_fit_transform_categorical_only(self):
        """纯类别特征处理"""
        df = pd.DataFrame({
            "cat1": ["a", "b", "a", "b", "a"],
            "cat2": ["x", "y", "x", "y", "x"],
        })
        
        pp = DataPreprocessor()
        X_out = pp.fit_transform(df)
        
        # OneHot 编码后应该有 4 列 (2+2)
        assert X_out.shape == (5, 4)

    def test_fit_transform_mixed_types(self):
        """混合类型特征处理"""
        df = pd.DataFrame({
            "num": [1.0, 2.0, 3.0, 4.0, 5.0],
            "cat": ["a", "b", "a", "b", "a"],
        })
        
        pp = DataPreprocessor()
        X_out = pp.fit_transform(df)
        
        # 1 numeric + 2 one-hot = 3 columns
        assert X_out.shape == (5, 3)

    def test_different_scalers(self):
        """测试不同缩放器"""
        df = pd.DataFrame({
            "num": [1.0, 2.0, 3.0, 4.0, 5.0],
        })
        
        for scaler in ["standard", "minmax", "robust"]:
            pp = DataPreprocessor(numeric_strategy=scaler)
            X_out = pp.fit_transform(df)
            assert X_out.shape == (5, 1), f"Scaler {scaler} failed"

    def test_ordinal_encoding(self):
        """测试序数编码"""
        df = pd.DataFrame({
            "cat": ["a", "b", "c", "a", "b"],
        })
        
        pp = DataPreprocessor(categorical_strategy="ordinal")
        X_out = pp.fit_transform(df)
        
        assert X_out.shape == (5, 1)
        # 序数编码应该是整数
        assert np.issubdtype(X_out.dtype, np.integer) or np.issubdtype(X_out.dtype, np.floating)


class TestDataPreprocessorMissingValues:
    """缺失值处理测试"""

    def test_numeric_missing_mean(self):
        """数值缺失值 - mean 策略"""
        df = pd.DataFrame({
            "num": [1.0, 2.0, None, 4.0, 5.0],
        })
        
        pp = DataPreprocessor(numeric_missing="mean")
        X_out = pp.fit_transform(df)
        
        assert not np.isnan(X_out).any()

    def test_numeric_missing_median(self):
        """数值缺失值 - median 策略"""
        df = pd.DataFrame({
            "num": [1.0, 2.0, None, 4.0, 5.0],
        })
        
        pp = DataPreprocessor(numeric_missing="median")
        X_out = pp.fit_transform(df)
        
        assert not np.isnan(X_out).any()

    def test_categorical_missing_most_frequent(self):
        """类别缺失值 - most_frequent 策略"""
        df = pd.DataFrame({
            "cat": ["a", "a", None, "a", "b"],
        })
        
        pp = DataPreprocessor(categorical_missing="most_frequent")
        X_out = pp.fit_transform(df)
        
        assert not np.isnan(X_out).any()

    def test_all_missing_column(self):
        """全缺失列处理 - sklearn 会跳过全缺失列"""
        df = pd.DataFrame({
            "num": [np.nan, np.nan, np.nan],
            "cat": ["a", "b", "a"],
        })
        
        pp = DataPreprocessor()
        
        # sklearn 会发出警告并跳过全缺失列
        # 这是一个已知行为，我们只验证不抛出异常
        try:
            X_out = pp.fit_transform(df)
            # 如果成功，验证输出
            assert X_out.shape[0] == 3
        except ValueError as e:
            # 如果抛出异常，验证是预期的错误
            assert "0 feature" in str(e) or "Skipping features" in str(e)


class TestDataPreprocessorHighCardinality:
    """高基数类别列处理测试 (Bug #1)"""

    def test_high_cardinality_columns_dropped(self, caplog):
        """高基数列被正确丢弃"""
        caplog.set_level(logging.WARNING)
        
        df = pd.DataFrame({
            "num": [1.0, 2.0, 3.0, 4.0, 5.0],
            "high_card": [f"unique_{i}" for i in range(5)],  # 5 unique > max_categories=3
            "low_card": ["a", "b", "a", "b", "a"],  # 2 unique <= max_categories=3
        })
        
        pp = DataPreprocessor(max_categories=3)
        
        with caplog.at_level(logging.WARNING):
            X_out = pp.fit_transform(df)
        
        # 验证警告
        assert "Dropped" in caplog.text
        assert "high_card" in caplog.text
        
        # 验证高基数列被丢弃
        dropped = pp.get_dropped_columns()
        assert "high_card" in dropped
        
        # 输出应该是: 1 numeric + 2 one-hot (low_card) = 3
        assert X_out.shape[1] == 3

    def test_max_categories_none_keeps_all(self):
        """max_categories=None 保留所有类别列"""
        df = pd.DataFrame({
            "cat": [f"cat_{i}" for i in range(100)],  # 100 unique values
        })
        
        pp = DataPreprocessor(max_categories=None)
        X_out = pp.fit_transform(df)
        
        # 应该保留所有 100 个类别
        assert X_out.shape[1] == 100
        assert len(pp.get_dropped_columns()) == 0

    def test_exactly_max_categories_boundary(self):
        """边界测试：正好等于 max_categories"""
        df = pd.DataFrame({
            "cat": [f"cat_{i % 50}" for i in range(100)],  # 50 unique values
        })
        
        pp = DataPreprocessor(max_categories=50)
        X_out = pp.fit_transform(df)
        
        # 应该保留（<= max_categories）
        assert X_out.shape[1] == 50
        assert len(pp.get_dropped_columns()) == 0

    def test_one_over_max_categories_boundary(self):
        """边界测试：比 max_categories 多 1"""
        df = pd.DataFrame({
            "cat": [f"cat_{i % 51}" for i in range(100)],  # 51 unique values
        })
        
        pp = DataPreprocessor(max_categories=50)
        X_out = pp.fit_transform(df)
        
        # 应该被丢弃（> max_categories）
        assert len(pp.get_dropped_columns()) == 1
        assert "cat" in pp.get_dropped_columns()


class TestDataPreprocessorTransformAlignment:
    """训练集/测试集对齐测试 (Bug #1)"""

    def test_transform_with_same_columns(self):
        """测试集列与训练集完全一致"""
        train_df = pd.DataFrame({
            "num": [1.0, 2.0, 3.0],
            "cat": ["a", "b", "a"],
        })
        
        pp = DataPreprocessor()
        pp.fit_transform(train_df)
        
        test_df = pd.DataFrame({
            "num": [4.0, 5.0],
            "cat": ["a", "b"],
        })
        
        X_test = pp.transform(test_df)
        assert X_test.shape[0] == 2

    def test_transform_with_reordered_columns(self, caplog):
        """测试集列顺序不同"""
        caplog.set_level(logging.WARNING)
        
        train_df = pd.DataFrame({
            "num1": [1.0, 2.0, 3.0],
            "num2": [10.0, 20.0, 30.0],
            "cat": ["a", "b", "a"],
        })
        
        pp = DataPreprocessor()
        pp.fit_transform(train_df)
        
        # 列顺序不同
        test_df = pd.DataFrame({
            "cat": ["a", "b"],
            "num1": [4.0, 5.0],
            "num2": [40.0, 50.0],
        })
        
        with caplog.at_level(logging.WARNING):
            X_test = pp.transform(test_df)
        
        assert X_test.shape[0] == 2

    def test_transform_with_missing_columns(self, caplog):
        """测试集缺少训练集中的列"""
        caplog.set_level(logging.WARNING)
        
        train_df = pd.DataFrame({
            "num1": [1.0, 2.0, 3.0],
            "num2": [10.0, 20.0, 30.0],
            "cat": ["a", "b", "a"],
        })
        
        pp = DataPreprocessor()
        pp.fit_transform(train_df)
        
        # 缺少 num2 列
        test_df = pd.DataFrame({
            "num1": [4.0, 5.0],
            "cat": ["a", "b"],
        })
        
        with caplog.at_level(logging.WARNING):
            X_test = pp.transform(test_df)
        
        assert "missing columns" in caplog.text.lower()
        assert X_test.shape[0] == 2

    def test_transform_with_extra_columns(self, caplog):
        """测试集有训练集中没有的列"""
        caplog.set_level(logging.WARNING)
        
        train_df = pd.DataFrame({
            "num": [1.0, 2.0, 3.0],
            "cat": ["a", "b", "a"],
        })
        
        pp = DataPreprocessor()
        pp.fit_transform(train_df)
        
        # 有额外的列
        test_df = pd.DataFrame({
            "num": [4.0, 5.0],
            "cat": ["a", "b"],
            "extra": [100.0, 200.0],
        })
        
        with caplog.at_level(logging.WARNING):
            X_test = pp.transform(test_df)
        
        assert "extra columns" in caplog.text.lower()
        assert X_test.shape[0] == 2

    def test_transform_without_fit(self):
        """未 fit 直接 transform 应该报错"""
        pp = DataPreprocessor()
        test_df = pd.DataFrame({"num": [1.0, 2.0]})
        
        with pytest.raises(RuntimeError, match="not fitted"):
            pp.transform(test_df)


class TestDataPreprocessorTargetEncoding:
    """目标变量编码测试"""

    def test_encode_decode_target(self):
        """目标变量编码和解码"""
        y = pd.Series(["cat", "dog", "cat", "bird", "dog"])
        
        pp = DataPreprocessor()
        y_encoded = pp.encode_target(y)
        
        # 验证编码
        assert len(y_encoded) == len(y)
        assert len(np.unique(y_encoded)) == 3
        
        # 验证解码
        y_decoded = pp.decode_target(y_encoded)
        assert list(y_decoded) == list(y.values)

    def test_decode_without_encode(self):
        """未编码直接解码返回原值"""
        pp = DataPreprocessor()
        y = np.array([0, 1, 2])
        
        y_decoded = pp.decode_target(y)
        assert np.array_equal(y, y_decoded)


class TestDataPreprocessorEdgeCases:
    """边界条件测试"""

    def test_empty_dataframe(self):
        """空 DataFrame"""
        df = pd.DataFrame()
        pp = DataPreprocessor()
        
        X_out = pp.fit_transform(df)
        assert X_out.shape == (0, 0)

    def test_single_row(self):
        """单行数据"""
        df = pd.DataFrame({
            "num": [1.0],
            "cat": ["a"],
        })
        
        pp = DataPreprocessor()
        X_out = pp.fit_transform(df)
        
        assert X_out.shape[0] == 1

    def test_single_column_numeric(self):
        """单列数值特征"""
        df = pd.DataFrame({"num": [1.0, 2.0, 3.0]})
        
        pp = DataPreprocessor()
        X_out = pp.fit_transform(df)
        
        assert X_out.shape == (3, 1)

    def test_single_column_categorical(self):
        """单列类别特征"""
        df = pd.DataFrame({"cat": ["a", "b", "a"]})
        
        pp = DataPreprocessor()
        X_out = pp.fit_transform(df)
        
        # One-hot 编码后应该是 2 列
        assert X_out.shape == (3, 2)

    def test_all_same_category(self):
        """所有样本类别相同"""
        df = pd.DataFrame({
            "cat": ["a", "a", "a", "a"],
        })
        
        pp = DataPreprocessor()
        X_out = pp.fit_transform(df)
        
        # One-hot 编码后应该是 1 列
        assert X_out.shape == (4, 1)

    def test_large_number_of_categories(self):
        """大量类别值"""
        df = pd.DataFrame({
            "cat": [f"cat_{i}" for i in range(1000)],
        })
        
        pp = DataPreprocessor(max_categories=None)
        X_out = pp.fit_transform(df)
        
        assert X_out.shape == (1000, 1000)

    def test_special_characters_in_categories(self):
        """类别值包含特殊字符"""
        df = pd.DataFrame({
            "cat": ["a@b", "c#d", "e$f", "a@b"],
        })
        
        pp = DataPreprocessor()
        X_out = pp.fit_transform(df)
        
        assert X_out.shape == (4, 3)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
