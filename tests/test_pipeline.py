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


class TestBugFixes:
    def test_high_cardinality_column_warning(self, caplog):
        """Test Bug #1: High cardinality columns should trigger warning"""
        import logging
        caplog.set_level(logging.WARNING)
        
        df = pd.DataFrame({
            "num1": [i for i in range(60)],
            "num2": [i * 10 for i in range(60)],
            "high_card_cat": [f"cat_{i}" for i in range(60)],
            "low_card_cat": ["a", "b", "c", "a", "b"] * 12,
            "target": [0, 1] * 30
        })
        X = df.drop(columns=["target"])
        
        pp = DataPreprocessor(max_categories=50)
        pp.build(X)
        
        assert "Filtered out high cardinality categorical columns" in caplog.text
        assert "high_card_cat" in caplog.text

    def test_feature_selection_logs_actual_k(self, caplog):
        """Test Bug #2: Feature selection should log actual k used"""
        import logging
        caplog.set_level(logging.INFO)
        
        X, y = make_classification(
            n_samples=100, n_features=10, n_informative=5,
            n_classes=2, random_state=42,
        )
        fe = FeatureEngineer(top_k=50)
        fe.select_features(X, y)
        
        assert "Selected 10 features" in caplog.text
        assert "(requested 50)" in caplog.text

    def test_cv_fallback_small_dataset_classification(self):
        """Test Bug #3: CV should handle small classification datasets"""
        X, y = make_classification(
            n_samples=30, n_features=5, n_informative=3,
            n_classes=3, weights=[0.67, 0.27, 0.06],
            random_state=42,
        )
        trainer = ModelTrainer(task="classification", cv_folds=5)
        cv = trainer.cross_validate(X, y)
        assert "mean_score" in cv
        assert "std_score" in cv

    def test_cv_fallback_leave_one_out(self):
        """Test Bug #3: CV should fallback to LeaveOneOut for extremely small datasets"""
        X, y = make_classification(
            n_samples=10, n_features=5, n_informative=3,
            n_classes=2, weights=[0.9, 0.1],
            random_state=42,
        )
        trainer = ModelTrainer(task="classification", cv_folds=5)
        cv = trainer.cross_validate(X, y)
        assert "mean_score" in cv
        assert len(cv["scores"]) == len(y)

    def test_evaluator_log_loss(self):
        """Test log_loss is available in evaluator"""
        y_true = np.array([0, 1, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 0, 1])
        y_proba = np.array([[0.9, 0.1], [0.2, 0.8], [0.7, 0.3], [0.8, 0.2], [0.3, 0.7]])
        ev = ModelEvaluator(task="classification")
        results = ev.evaluate(y_true, y_pred, y_proba, metrics=["log_loss"])
        assert "log_loss" in results

    def test_evaluator_confusion_matrix(self):
        """Test confusion_matrix method is available"""
        y_true = np.array([0, 1, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 0, 1])
        ev = ModelEvaluator(task="classification")
        ev.evaluate(y_true, y_pred)
        cm = ev.get_confusion_matrix()
        assert cm is not None
        assert cm.shape == (2, 2)

    def test_evaluator_classification_report(self):
        """Test classification_report method is available"""
        y_true = np.array([0, 1, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 0, 1])
        ev = ModelEvaluator(task="classification")
        ev.evaluate(y_true, y_pred)
        report = ev.get_classification_report()
        assert report is not None
        assert "precision" in report
