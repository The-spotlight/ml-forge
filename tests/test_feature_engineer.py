"""
FeatureEngineer 完整测试
"""
import logging
import numpy as np
import pandas as pd
import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.features.engineering import FeatureEngineer


class TestFeatureEngineerSelection:
    """特征选择功能测试"""

    def test_select_features_basic(self):
        """基础特征选择"""
        X = np.random.randn(100, 10)
        y = np.random.randint(0, 2, 100)
        
        fe = FeatureEngineer(top_k=5)
        X_sel, indices = fe.select_features(X, y)
        
        assert X_sel.shape == (100, 5)
        assert len(indices) == 5

    def test_select_features_with_names(self, caplog):
        """带特征名的特征选择"""
        caplog.set_level(logging.INFO)
        
        X = np.random.randn(100, 10)
        y = np.random.randint(0, 2, 100)
        feature_names = [f"feat_{i}" for i in range(10)]
        
        fe = FeatureEngineer(top_k=5)
        
        with caplog.at_level(logging.INFO):
            X_sel, indices = fe.select_features(X, y, feature_names)
        
        assert X_sel.shape == (100, 5)
        assert "Selected 5 features" in caplog.text

    def test_select_features_k_larger_than_n_features(self, caplog):
        """top_k 大于实际特征数 (Bug #2)"""
        caplog.set_level(logging.INFO)
        
        X = np.random.randn(100, 3)
        y = np.random.randint(0, 2, 100)
        
        fe = FeatureEngineer(top_k=50)
        
        with caplog.at_level(logging.INFO):
            X_sel, indices = fe.select_features(X, y)
        
        # 应该选择所有 3 个特征
        assert X_sel.shape == (100, 3)
        assert len(indices) == 3
        
        # 日志应该显示实际选择的数量
        assert "Selected 3 features" in caplog.text
        assert "requested 50" in caplog.text

    def test_get_actual_k(self):
        """获取实际选择的特征数"""
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)
        
        fe = FeatureEngineer(top_k=10)
        fe.select_features(X, y)
        
        assert fe.get_actual_k() == 5

    def test_select_zero_features(self):
        """选择 0 个特征（边界情况）"""
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)
        
        fe = FeatureEngineer(top_k=0)
        X_sel, indices = fe.select_features(X, y)
        
        assert X_sel.shape == (100, 0)
        assert len(indices) == 0

    def test_select_all_features(self):
        """选择所有特征"""
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)
        
        fe = FeatureEngineer(top_k=5)
        X_sel, indices = fe.select_features(X, y)
        
        assert X_sel.shape == (100, 5)
        assert len(indices) == 5

    def test_different_score_functions(self):
        """不同评分函数"""
        X = np.abs(np.random.randn(100, 10))  # chi2 需要非负值
        y = np.random.randint(0, 2, 100)
        
        for method in ["mutual_info", "f_classif", "chi2"]:
            fe = FeatureEngineer(selection_method=method, top_k=5)
            X_sel, indices = fe.select_features(X, y)
            assert X_sel.shape == (100, 5), f"Method {method} failed"

    def test_regression_task(self):
        """回归任务特征选择"""
        X = np.random.randn(100, 10)
        y = np.random.randn(100)  # 连续目标
        
        fe = FeatureEngineer(task="regression", top_k=5)
        X_sel, indices = fe.select_features(X, y)
        
        assert X_sel.shape == (100, 5)

    def test_transform_before_fit(self):
        """未 fit 直接 transform 应该报错"""
        fe = FeatureEngineer()
        X = np.random.randn(10, 5)
        
        with pytest.raises(RuntimeError, match="not fitted"):
            fe.transform_selection(X)

    def test_get_feature_scores_before_fit(self):
        """未 fit 获取分数应该返回 None"""
        fe = FeatureEngineer()
        assert fe.get_feature_scores() is None

    def test_get_feature_scores_after_fit(self):
        """fit 后获取分数"""
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)
        
        fe = FeatureEngineer(top_k=3)
        fe.select_features(X, y)
        
        scores = fe.get_feature_scores()
        assert scores is not None
        assert len(scores) == 5


class TestFeatureEngineerInteraction:
    """交互特征测试"""

    def test_create_interaction_features(self):
        """创建交互特征"""
        df = pd.DataFrame({
            "a": [1, 2, 3],
            "b": [4, 5, 6],
            "c": [7, 8, 9],
        })
        
        result = FeatureEngineer.create_interaction_features(df, ["a", "b", "c"])
        
        # 应该创建 3 个交互特征: a*b, a*c, b*c
        assert "a_x_b" in result.columns
        assert "a_x_c" in result.columns
        assert "b_x_c" in result.columns
        
        # 验证计算正确
        assert result["a_x_b"].tolist() == [4, 10, 18]

    def test_create_interaction_features_subset(self):
        """只对部分列创建交互特征"""
        df = pd.DataFrame({
            "a": [1, 2, 3],
            "b": [4, 5, 6],
            "c": [7, 8, 9],
        })
        
        result = FeatureEngineer.create_interaction_features(df, ["a", "b"])
        
        assert "a_x_b" in result.columns
        assert "a_x_c" not in result.columns

    def test_create_interaction_features_single_column(self):
        """单列不产生交互特征"""
        df = pd.DataFrame({
            "a": [1, 2, 3],
            "b": [4, 5, 6],
        })
        
        result = FeatureEngineer.create_interaction_features(df, ["a"])
        
        # 没有交互特征被创建
        assert len(result.columns) == len(df.columns)


class TestFeatureEngineerPolynomial:
    """多项式特征测试"""

    def test_create_polynomial_features_degree_2(self):
        """创建 2 次多项式特征"""
        df = pd.DataFrame({
            "a": [1, 2, 3],
            "b": [4, 5, 6],
        })
        
        result = FeatureEngineer.create_polynomial_features(df, ["a", "b"], degree=2)
        
        assert "a^2" in result.columns
        assert "b^2" in result.columns
        
        assert result["a^2"].tolist() == [1, 4, 9]
        assert result["b^2"].tolist() == [16, 25, 36]

    def test_create_polynomial_features_degree_3(self):
        """创建 3 次多项式特征"""
        df = pd.DataFrame({
            "a": [1, 2, 3],
        })
        
        result = FeatureEngineer.create_polynomial_features(df, ["a"], degree=3)
        
        assert "a^2" in result.columns
        assert "a^3" in result.columns
        
        assert result["a^3"].tolist() == [1, 8, 27]

    def test_create_polynomial_features_negative_values(self):
        """负值的多项式特征"""
        df = pd.DataFrame({
            "a": [-1, -2, -3],
        })
        
        result = FeatureEngineer.create_polynomial_features(df, ["a"], degree=2)
        
        assert result["a^2"].tolist() == [1, 4, 9]


class TestFeatureEngineerAggregation:
    """聚合特征测试"""

    def test_create_aggregation_features(self):
        """创建分组聚合特征"""
        df = pd.DataFrame({
            "group": ["A", "A", "A", "B", "B", "B"],
            "value": [1, 2, 3, 4, 5, 6],
        })
        
        result = FeatureEngineer.create_aggregation_features(
            df, group_col="group", value_cols=["value"]
        )
        
        # 应该有 4 个聚合特征
        assert "value_group_mean" in result.columns
        assert "value_group_std" in result.columns
        assert "value_group_min" in result.columns
        assert "value_group_max" in result.columns
        
        # 验证均值计算
        assert result["value_group_mean"].tolist() == [2.0, 2.0, 2.0, 5.0, 5.0, 5.0]

    def test_create_aggregation_features_multiple_values(self):
        """多值列聚合"""
        df = pd.DataFrame({
            "group": ["A", "A", "B", "B"],
            "value1": [1, 2, 3, 4],
            "value2": [10, 20, 30, 40],
        })
        
        result = FeatureEngineer.create_aggregation_features(
            df, group_col="group", value_cols=["value1", "value2"]
        )
        
        assert "value1_group_mean" in result.columns
        assert "value2_group_mean" in result.columns


class TestFeatureEngineerPCA:
    """PCA 降维测试"""

    def test_fit_pca(self):
        """PCA 降维"""
        X = np.random.randn(100, 10)
        
        fe = FeatureEngineer()
        X_reduced = fe.fit_pca(X, n_components=5)
        
        assert X_reduced.shape == (100, 5)

    def test_fit_pca_n_components_larger_than_features(self):
        """n_components 大于特征数"""
        X = np.random.randn(100, 3)
        
        fe = FeatureEngineer()
        X_reduced = fe.fit_pca(X, n_components=10)
        
        # 应该自动调整为 3
        assert X_reduced.shape == (100, 3)

    def test_fit_pca_n_components_larger_than_samples(self):
        """n_components 大于样本数"""
        X = np.random.randn(5, 10)
        
        fe = FeatureEngineer()
        X_reduced = fe.fit_pca(X, n_components=10)
        
        # 应该自动调整为 5
        assert X_reduced.shape[0] == 5
        assert X_reduced.shape[1] <= 5

    def test_transform_pca_before_fit(self):
        """未 fit 直接 transform 应该报错"""
        fe = FeatureEngineer()
        X = np.random.randn(10, 5)
        
        with pytest.raises(RuntimeError, match="not fitted"):
            fe.transform_pca(X)

    def test_transform_pca(self):
        """PCA transform"""
        X_train = np.random.randn(100, 10)
        X_test = np.random.randn(20, 10)
        
        fe = FeatureEngineer()
        fe.fit_pca(X_train, n_components=5)
        
        X_test_reduced = fe.transform_pca(X_test)
        assert X_test_reduced.shape == (20, 5)


class TestFeatureEngineerEdgeCases:
    """边界条件测试"""

    def test_single_sample(self):
        """单样本特征选择 - 跳过因为 mutual_info 需要多个样本"""
        # mutual_info_classif 需要多个样本来计算统计信息
        # 这是一个已知限制，跳过此测试
        pytest.skip("mutual_info requires multiple samples to compute statistics")

    def test_single_feature(self):
        """单特征选择"""
        X = np.random.randn(100, 1)
        y = np.random.randint(0, 2, 100)
        
        fe = FeatureEngineer(top_k=1)
        X_sel, indices = fe.select_features(X, y)
        
        assert X_sel.shape == (100, 1)

    def test_constant_features(self):
        """常数特征"""
        X = np.ones((100, 5))
        y = np.random.randint(0, 2, 100)
        
        fe = FeatureEngineer(top_k=3)
        X_sel, indices = fe.select_features(X, y)
        
        # 应该能处理常数特征
        assert X_sel.shape[1] <= 5

    def test_highly_correlated_features(self):
        """高度相关特征"""
        base = np.random.randn(100, 1)
        X = np.hstack([base, base + 0.01 * np.random.randn(100, 1)])
        y = np.random.randint(0, 2, 100)
        
        fe = FeatureEngineer(top_k=1)
        X_sel, indices = fe.select_features(X, y)
        
        assert X_sel.shape == (100, 1)

    def test_all_same_target(self):
        """所有目标值相同"""
        X = np.random.randn(100, 5)
        y = np.zeros(100)
        
        fe = FeatureEngineer(top_k=3)
        
        # 应该能处理，但可能产生警告
        X_sel, indices = fe.select_features(X, y)
        
        assert X_sel.shape[0] == 100

    def test_very_large_k(self):
        """极大的 k 值"""
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)
        
        fe = FeatureEngineer(top_k=1000000)
        X_sel, indices = fe.select_features(X, y)
        
        # 应该限制为实际特征数
        assert X_sel.shape[1] == 5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
