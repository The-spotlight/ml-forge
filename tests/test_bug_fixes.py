"""
Bug 修复验证测试
"""
import logging
import numpy as np
import pandas as pd
import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.preprocessor import DataPreprocessor
from src.features.engineering import FeatureEngineer
from src.models import ModelTrainer


# 设置日志级别以查看警告
logging.basicConfig(level=logging.DEBUG)


class TestBug1HighCardinalityColumns:
    """Bug #1: 预处理管道在混合类型列上崩溃"""

    def test_warning_on_high_cardinality_columns(self, caplog):
        """测试高基数列被丢弃时是否有警告日志"""
        caplog.set_level(logging.WARNING)
        
        # 创建包含高基数类别列的数据
        df = pd.DataFrame({
            "num1": [1.0, 2.0, 3.0, 4.0, 5.0],
            "num2": [10.0, 20.0, 30.0, 40.0, 50.0],
            "num3": [100.0, 200.0, 300.0, 400.0, 500.0],
            "high_card_cat": [f"cat_{i}" for i in range(5)],  # 5 unique values
            "target": [0, 1, 0, 1, 0],
        })
        
        # 设置 max_categories=3，这样 high_card_cat 会被丢弃
        pp = DataPreprocessor(max_categories=3)
        X = df.drop(columns=["target"])
        
        with caplog.at_level(logging.WARNING):
            pp.fit_transform(X)
        
        # 验证有警告日志
        assert "Dropped" in caplog.text
        assert "high_card_cat" in caplog.text
        
        # 验证被丢弃的列被记录
        dropped = pp.get_dropped_columns()
        assert "high_card_cat" in dropped

    def test_max_categories_none_keeps_all_columns(self):
        """测试 max_categories=None 保留所有类别列"""
        df = pd.DataFrame({
            "num1": [1.0, 2.0, 3.0, 4.0, 5.0],
            "cat": [f"cat_{i}" for i in range(5)],  # 5 unique values
            "target": [0, 1, 0, 1, 0],
        })
        
        # max_categories=None 应该保留所有列
        pp = DataPreprocessor(max_categories=None)
        X = df.drop(columns=["target"])
        X_out = pp.fit_transform(X)
        
        # 验证类别列被保留并编码（OneHotEncoder 会产生 5 列）
        assert X_out.shape[1] >= 6  # 1 numeric + 5 one-hot

    def test_transform_with_column_order_change(self, caplog):
        """测试测试集列顺序变化时的处理"""
        caplog.set_level(logging.WARNING)
        
        # 训练数据
        train_df = pd.DataFrame({
            "num1": [1.0, 2.0, 3.0],
            "num2": [10.0, 20.0, 30.0],
            "cat": ["a", "b", "a"],
        })
        
        pp = DataPreprocessor(max_categories=50)
        pp.fit_transform(train_df)
        
        # 测试数据 - 列顺序不同
        test_df = pd.DataFrame({
            "cat": ["a", "b"],
            "num1": [4.0, 5.0],
            "num2": [40.0, 50.0],
        })
        
        with caplog.at_level(logging.WARNING):
            X_test = pp.transform(test_df)
        
        # 验证转换成功
        assert X_test.shape[0] == 2


class TestBug2FeatureSelectionAlignment:
    """Bug #2: 特征选择后特征名与数据维度不匹配"""

    def test_actual_k_logged_correctly(self, caplog):
        """测试日志输出实际选择的 k 值而非配置的 k 值"""
        caplog.set_level(logging.INFO)
        
        # 创建只有 5 个特征的数据
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)
        feature_names = [f"feat_{i}" for i in range(5)]
        
        # 配置 top_k=50，但只有 5 个特征
        fe = FeatureEngineer(top_k=50)
        
        with caplog.at_level(logging.INFO):
            X_sel, indices = fe.select_features(X, y, feature_names)
        
        # 验证日志显示实际选择的 5 个特征，而不是 50
        assert "Selected 5 features" in caplog.text
        assert "requested 50" in caplog.text
        assert "available 5" in caplog.text
        
        # 验证返回的数据维度正确
        assert X_sel.shape[1] == 5
        assert len(indices) == 5

    def test_get_actual_k_method(self):
        """测试 get_actual_k 方法返回正确的值"""
        X = np.random.randn(100, 3)
        y = np.random.randint(0, 2, 100)
        
        fe = FeatureEngineer(top_k=10)
        fe.select_features(X, y)
        
        # 实际只选择了 3 个特征
        assert fe.get_actual_k() == 3

    def test_feature_importance_alignment_after_selection(self):
        """测试特征选择后特征重要性与特征名对齐"""
        # 创建数据
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)
        feature_names = [f"feat_{i}" for i in range(5)]
        
        # 特征选择 - 只选 3 个
        fe = FeatureEngineer(top_k=3)
        X_sel, indices = fe.select_features(X, y, feature_names)
        
        # 更新特征名
        selected_names = [feature_names[i] for i in indices]
        
        # 训练模型
        trainer = ModelTrainer(task="classification")
        trainer.train(X_sel, y)
        
        # 获取特征重要性
        importance = trainer.get_feature_importance()
        
        # 验证重要性数组长度与特征名长度一致
        assert len(importance) == len(selected_names)
        assert len(importance) == 3


class TestBug3SmallDatasetCV:
    """Bug #3: 交叉验证在小数据集上报 ValueError"""

    def test_auto_downgrade_for_small_dataset(self, caplog):
        """测试小数据集自动降级 CV"""
        caplog.set_level(logging.WARNING)
        
        # 创建小数据集：30 条样本，类别分布为 [20, 8, 2]
        X = np.random.randn(30, 5)
        y = np.array([0] * 20 + [1] * 8 + [2] * 2)
        
        # 默认 5-fold CV 应该自动降级
        trainer = ModelTrainer(task="classification", cv_folds=5)
        
        with caplog.at_level(logging.WARNING):
            cv_results = trainer.cross_validate(X, y)
        
        # 验证有警告日志
        assert "Least populated class has 2 members" in caplog.text
        assert "Adjusting to 2-fold CV" in caplog.text
        
        # 验证 CV 成功执行并返回结果
        assert "mean_score" in cv_results
        assert cv_results["folds"] == 2

    def test_leave_one_out_for_very_small_dataset(self, caplog):
        """测试极小数据集使用 LeaveOneOut"""
        caplog.set_level(logging.WARNING)
        
        # 创建极小数据集：8 条样本
        X = np.random.randn(8, 3)
        y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        
        trainer = ModelTrainer(task="classification", cv_folds=5)
        
        with caplog.at_level(logging.WARNING):
            cv_results = trainer.cross_validate(X, y)
        
        # 验证使用 LeaveOneOut
        assert "Using LeaveOneOut" in caplog.text
        
        # 验证 CV 成功执行
        assert "mean_score" in cv_results

    def test_no_error_with_sufficient_samples(self):
        """测试正常数据集不触发降级"""
        # 创建足够大的数据集
        X = np.random.randn(200, 5)
        y = np.random.randint(0, 2, 200)
        
        trainer = ModelTrainer(task="classification", cv_folds=5)
        cv_results = trainer.cross_validate(X, y)
        
        # 验证使用配置的 fold 数
        assert cv_results["folds"] == 5
        assert len(cv_results["scores"]) == 5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
