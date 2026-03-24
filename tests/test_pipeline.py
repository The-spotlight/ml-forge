"""
Pipeline 单元测试
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification, make_regression

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.preprocessor import DataPreprocessor
from src.features.engineering import FeatureEngineer
from src.models import ModelTrainer
from src.evaluation import ModelEvaluator


@pytest.fixture
def classification_data():
    X, y = make_classification(
        n_samples=200, n_features=10, n_informative=5,
        n_classes=2, random_state=42,
    )
    df = pd.DataFrame(X, columns=[f"feat_{i}" for i in range(10)])
    df["target"] = y
    return df


@pytest.fixture
def regression_data():
    X, y = make_regression(n_samples=200, n_features=10, random_state=42)
    df = pd.DataFrame(X, columns=[f"feat_{i}" for i in range(10)])
    df["target"] = y
    return df


class TestPreprocessor:
    def test_fit_transform(self, classification_data):
        X = classification_data.drop(columns=["target"])
        pp = DataPreprocessor()
        X_out = pp.fit_transform(X)
        assert X_out.shape[0] == X.shape[0]
        assert len(pp.get_feature_names_out()) > 0

    def test_with_missing_values(self):
        df = pd.DataFrame({
            "a": [1.0, 2.0, None, 4.0],
            "b": ["x", "y", "x", None],
            "target": [0, 1, 0, 1],
        })
        pp = DataPreprocessor()
        X_out = pp.fit_transform(df.drop(columns=["target"]))
        assert not np.isnan(X_out).any()


class TestFeatureEngineer:
    def test_select_features(self, classification_data):
        X = classification_data.drop(columns=["target"]).values
        y = classification_data["target"].values
        fe = FeatureEngineer(top_k=5)
        X_sel, indices = fe.select_features(X, y)
        assert X_sel.shape[1] == 5
        assert len(indices) == 5

    def test_interaction_features(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        result = FeatureEngineer.create_interaction_features(df, ["a", "b"])
        assert "a_x_b" in result.columns
        assert result["a_x_b"].tolist() == [4, 10, 18]


class TestModelTrainer:
    def test_train_classifier(self, classification_data):
        X = classification_data.drop(columns=["target"]).values
        y = classification_data["target"].values
        trainer = ModelTrainer(task="classification")
        model = trainer.train(X, y)
        preds = model.predict(X)
        assert len(preds) == len(y)

    def test_cross_validate(self, classification_data):
        X = classification_data.drop(columns=["target"]).values
        y = classification_data["target"].values
        trainer = ModelTrainer(task="classification", cv_folds=3)
        cv = trainer.cross_validate(X, y)
        assert "mean_score" in cv
        assert 0 <= cv["mean_score"] <= 1


class TestEvaluator:
    def test_classification_metrics(self):
        y_true = np.array([0, 1, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 0, 1])
        ev = ModelEvaluator(task="classification")
        results = ev.evaluate(y_true, y_pred)
        assert "accuracy" in results
        assert "f1" in results
        assert results["accuracy"] == 0.8

    def test_regression_metrics(self):
        y_true = np.array([1.0, 2.0, 3.0, 4.0])
        y_pred = np.array([1.1, 2.1, 2.9, 4.2])
        ev = ModelEvaluator(task="regression")
        results = ev.evaluate(y_true, y_pred)
        assert "mse" in results
        assert "r2" in results
        assert results["r2"] > 0.9


class TestBug1HighCardinalityColumns:
    """Bug #1: 高基数类别列静默丢弃问题"""

    def test_high_cardinality_column_dropped_with_warning(self, caplog):
        """验证高基数列被丢弃并输出警告"""
        import logging
        caplog.set_level(logging.WARNING)

        np.random.seed(42)
        df = pd.DataFrame({
            "num1": np.random.randn(100),
            "num2": np.random.randn(100),
            "num3": np.random.randn(100),
            "high_card_cat": [f"cat_{i}" for i in range(70)] + [f"cat_{i}" for i in range(30)],
            "target": np.random.randint(0, 2, 100),
        })

        pp = DataPreprocessor(max_categories=50)
        X_out = pp.fit_transform(df.drop(columns=["target"]))
        feature_names = pp.get_feature_names_out()

        assert "high_card_cat" not in " ".join(feature_names)
        assert any("Dropped" in record.message for record in caplog.records)
        assert any("high_card_cat" in record.message for record in caplog.records)

    def test_max_categories_none_retains_all_columns(self):
        """验证 max_categories=None 保留所有类别列"""
        np.random.seed(42)
        df = pd.DataFrame({
            "num1": np.random.randn(100),
            "high_card_cat": [f"cat_{i % 70}" for i in range(100)],
            "target": np.random.randint(0, 2, 100),
        })

        pp = DataPreprocessor(max_categories=None)
        X_out = pp.fit_transform(df.drop(columns=["target"]))
        feature_names = pp.get_feature_names_out()

        assert any("high_card_cat" in name for name in feature_names)

    def test_low_cardinality_column_retained(self):
        """验证低基数列被正常保留"""
        np.random.seed(42)
        df = pd.DataFrame({
            "num1": np.random.randn(100),
            "low_card_cat": np.random.choice(["A", "B", "C"], 100),
            "target": np.random.randint(0, 2, 100),
        })

        pp = DataPreprocessor(max_categories=50)
        X_out = pp.fit_transform(df.drop(columns=["target"]))
        feature_names = pp.get_feature_names_out()

        assert any("low_card_cat" in name for name in feature_names)


class TestBug2FeatureSelectionKMismatch:
    """Bug #2: 特征选择后特征名与维度不匹配问题"""

    def test_top_k_greater_than_features_with_warning(self, caplog):
        """验证 top_k 大于实际特征数时输出警告"""
        import logging
        caplog.set_level(logging.WARNING)

        X = np.random.randn(100, 10)
        y = np.random.randint(0, 2, 100)
        feature_names = [f"feat_{i}" for i in range(10)]

        fe = FeatureEngineer(top_k=50)
        X_sel, indices = fe.select_features(X, y, feature_names)

        assert X_sel.shape[1] == 10
        assert len(indices) == 10
        assert any("Requested top_k=50" in record.message for record in caplog.records)
        assert any("only 10 available" in record.message for record in caplog.records)

    def test_actual_k_stored_correctly(self):
        """验证实际使用的 k 值被正确存储"""
        X = np.random.randn(100, 15)
        y = np.random.randint(0, 2, 100)

        fe = FeatureEngineer(top_k=50)
        X_sel, indices = fe.select_features(X, y)

        assert hasattr(fe, "_actual_k")
        assert fe._actual_k == 15

    def test_feature_names_aligned_with_selection(self):
        """验证特征名与选择结果对齐"""
        X = np.random.randn(100, 10)
        y = np.random.randint(0, 2, 100)
        feature_names = [f"feat_{i}" for i in range(10)]

        fe = FeatureEngineer(top_k=5)
        X_sel, indices = fe.select_features(X, y, feature_names)

        selected_names = [feature_names[i] for i in indices]
        assert len(selected_names) == X_sel.shape[1]
        assert len(selected_names) == 5


class TestBug3SmallDatasetCV:
    """Bug #3: 交叉验证在小数据集上报 ValueError"""

    def test_small_dataset_with_imbalanced_classes(self, caplog):
        """验证小数据集不均衡类别自动降级"""
        import logging
        caplog.set_level(logging.WARNING)

        X = np.random.randn(30, 5)
        y = np.array([0] * 20 + [1] * 8 + [2] * 2)

        trainer = ModelTrainer(task="classification", cv_folds=5)
        cv_results = trainer.cross_validate(X, y)

        assert "mean_score" in cv_results
        assert "cv_folds" in cv_results
        assert cv_results["cv_folds"] < 5
        assert any("Small dataset" in record.message for record in caplog.records)

    def test_very_small_dataset_uses_leave_one_out(self, caplog):
        """验证极小数据集使用 LeaveOneOut"""
        import logging
        caplog.set_level(logging.INFO)

        X = np.random.randn(8, 3)
        y = np.array([0, 0, 0, 0, 1, 1, 1, 2])

        trainer = ModelTrainer(task="classification", cv_folds=5)
        cv_results = trainer.cross_validate(X, y)

        assert cv_results["cv_folds"] == 8
        assert any("LeaveOneOut" in record.message for record in caplog.records)

    def test_single_sample_class_adjusts_folds(self, caplog):
        """验证单样本类别自动调整 fold 数"""
        import logging
        caplog.set_level(logging.WARNING)

        X = np.random.randn(20, 4)
        y = np.array([0] * 15 + [1] * 4 + [2])

        trainer = ModelTrainer(task="classification", cv_folds=5)
        cv_results = trainer.cross_validate(X, y)

        assert cv_results["cv_folds"] == 20
        assert any("min_class_count=1" in record.message for record in caplog.records)

    def test_regression_small_dataset(self, caplog):
        """验证回归任务小数据集降级"""
        import logging
        caplog.set_level(logging.WARNING)

        X = np.random.randn(3, 3)
        y = np.random.randn(3)

        trainer = ModelTrainer(task="regression", cv_folds=5)
        cv_results = trainer.cross_validate(X, y)

        assert "mean_score" in cv_results
        assert any("Small dataset" in record.message for record in caplog.records)

    def test_normal_dataset_uses_configured_folds(self):
        """验证正常数据集使用配置的 fold 数"""
        X, y = make_classification(
            n_samples=200, n_features=10, n_classes=2, random_state=42,
        )

        trainer = ModelTrainer(task="classification", cv_folds=5)
        cv_results = trainer.cross_validate(X, y)

        assert cv_results["cv_folds"] == 5
