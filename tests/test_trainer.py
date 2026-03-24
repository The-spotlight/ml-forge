"""
ModelTrainer 完整测试
"""
import logging
import numpy as np
import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import ModelTrainer


class TestModelTrainerBasic:
    """基础功能测试"""

    def test_train_classification(self):
        """训练分类模型"""
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)
        
        trainer = ModelTrainer(task="classification")
        model = trainer.train(X, y)
        
        assert model is not None
        assert hasattr(model, "predict")
        
        preds = model.predict(X)
        assert len(preds) == len(y)

    def test_train_regression(self):
        """训练回归模型"""
        X = np.random.randn(100, 5)
        y = np.random.randn(100)
        
        trainer = ModelTrainer(task="regression", model_type="random_forest")
        model = trainer.train(X, y)
        
        assert model is not None
        
        preds = model.predict(X)
        assert len(preds) == len(y)

    def test_different_model_types(self):
        """不同模型类型"""
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)
        
        for model_type in ["random_forest", "logistic"]:
            trainer = ModelTrainer(task="classification", model_type=model_type)
            model = trainer.train(X, y)
            assert model is not None, f"Model type {model_type} failed"

    def test_model_params(self):
        """自定义模型参数"""
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)
        
        trainer = ModelTrainer(
            task="classification",
            model_type="random_forest",
            model_params={"n_estimators": 50, "max_depth": 5}
        )
        model = trainer.train(X, y)
        
        assert model.n_estimators == 50
        assert model.max_depth == 5


class TestModelTrainerCrossValidation:
    """交叉验证测试"""

    def test_cross_validate_classification(self):
        """分类任务交叉验证"""
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)
        
        trainer = ModelTrainer(task="classification", cv_folds=3)
        cv_results = trainer.cross_validate(X, y)
        
        assert "mean_score" in cv_results
        assert "std_score" in cv_results
        assert "scores" in cv_results
        assert len(cv_results["scores"]) == 3
        assert 0 <= cv_results["mean_score"] <= 1

    def test_cross_validate_regression(self):
        """回归任务交叉验证"""
        X = np.random.randn(100, 5)
        y = np.random.randn(100)
        
        trainer = ModelTrainer(task="regression", cv_folds=3)
        cv_results = trainer.cross_validate(X, y)
        
        assert "mean_score" in cv_results
        assert len(cv_results["scores"]) == 3

    def test_cross_validate_different_scoring(self):
        """不同评分指标"""
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)
        
        for scoring in ["accuracy", "precision", "recall", "f1"]:
            trainer = ModelTrainer(
                task="classification",
                cv_folds=3,
                scoring=scoring
            )
            cv_results = trainer.cross_validate(X, y)
            assert "mean_score" in cv_results, f"Scoring {scoring} failed"


class TestModelTrainerSmallDatasetCV:
    """小数据集交叉验证测试 (Bug #3)"""

    def test_auto_downgrade_small_classification(self, caplog):
        """小分类数据集自动降级"""
        caplog.set_level(logging.WARNING)
        
        # 30 条样本，类别分布 [20, 8, 2]
        X = np.random.randn(30, 5)
        y = np.array([0] * 20 + [1] * 8 + [2] * 2)
        
        trainer = ModelTrainer(task="classification", cv_folds=5)
        
        with caplog.at_level(logging.WARNING):
            cv_results = trainer.cross_validate(X, y)
        
        # 应该降级到 2-fold
        assert cv_results["folds"] == 2
        assert "Adjusting to 2-fold CV" in caplog.text

    def test_leave_one_out_very_small(self, caplog):
        """极小数据集使用 LeaveOneOut"""
        caplog.set_level(logging.WARNING)
        
        X = np.random.randn(8, 3)
        y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        
        trainer = ModelTrainer(task="classification", cv_folds=5)
        
        with caplog.at_level(logging.WARNING):
            cv_results = trainer.cross_validate(X, y)
        
        # 应该使用 LeaveOneOut (8 folds)
        assert "LeaveOneOut" in caplog.text
        assert cv_results["folds"] == 8

    def test_small_regression_dataset(self, caplog):
        """小回归数据集自动降级"""
        caplog.set_level(logging.WARNING)
        
        X = np.random.randn(4, 3)
        y = np.random.randn(4)
        
        trainer = ModelTrainer(task="regression", cv_folds=5)
        
        with caplog.at_level(logging.WARNING):
            cv_results = trainer.cross_validate(X, y)
        
        # 应该降级
        assert cv_results["folds"] < 5

    def test_binary_classification_small_class(self, caplog):
        """二分类中一个类别样本很少"""
        caplog.set_level(logging.WARNING)
        
        X = np.random.randn(20, 3)
        y = np.array([0] * 18 + [1] * 2)  # 类别 1 只有 2 个样本
        
        trainer = ModelTrainer(task="classification", cv_folds=5)
        
        with caplog.at_level(logging.WARNING):
            cv_results = trainer.cross_validate(X, y)
        
        # 应该降级到 2-fold
        assert cv_results["folds"] == 2


class TestModelTrainerFeatureImportance:
    """特征重要性测试"""

    def test_get_feature_importance_random_forest(self):
        """随机森林特征重要性"""
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)
        
        trainer = ModelTrainer(task="classification", model_type="random_forest")
        trainer.train(X, y)
        
        importance = trainer.get_feature_importance()
        
        assert importance is not None
        assert len(importance) == 5
        assert np.all(importance >= 0)

    def test_get_feature_importance_logistic(self):
        """逻辑回归特征重要性（系数）"""
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)
        
        trainer = ModelTrainer(task="classification", model_type="logistic")
        trainer.train(X, y)
        
        importance = trainer.get_feature_importance()
        
        assert importance is not None
        assert len(importance) == 5

    def test_get_feature_importance_before_train(self, caplog):
        """训练前获取特征重要性"""
        caplog.set_level(logging.WARNING)
        
        trainer = ModelTrainer(task="classification")
        
        with caplog.at_level(logging.WARNING):
            importance = trainer.get_feature_importance()
        
        assert importance is None
        assert "not trained" in caplog.text.lower()


class TestModelTrainerSaveLoad:
    """模型保存加载测试"""

    def test_save_model(self, tmp_path):
        """保存模型"""
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)
        
        trainer = ModelTrainer(task="classification")
        trainer.train(X, y)
        
        model_path = tmp_path / "test_model.joblib"
        trainer.save(model_path)
        
        assert model_path.exists()

    def test_save_before_train(self):
        """训练前保存应该报错"""
        trainer = ModelTrainer(task="classification")
        
        with pytest.raises(RuntimeError, match="not trained"):
            trainer.save("test.joblib")


class TestModelTrainerEdgeCases:
    """边界条件测试"""

    def test_single_sample(self):
        """单样本训练"""
        X = np.random.randn(1, 5)
        y = np.array([0])
        
        trainer = ModelTrainer(task="classification")
        model = trainer.train(X, y)
        
        assert model is not None

    def test_single_feature(self):
        """单特征训练"""
        X = np.random.randn(100, 1)
        y = np.random.randint(0, 2, 100)
        
        trainer = ModelTrainer(task="classification")
        model = trainer.train(X, y)
        
        preds = model.predict(X)
        assert len(preds) == 100

    def test_single_class(self):
        """单类别目标"""
        X = np.random.randn(100, 5)
        y = np.zeros(100)
        
        trainer = ModelTrainer(task="classification")
        
        # 应该能训练，但可能产生警告
        model = trainer.train(X, y)
        assert model is not None

    def test_many_classes(self):
        """多类别目标"""
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 10, 100)
        
        trainer = ModelTrainer(task="classification")
        model = trainer.train(X, y)
        
        preds = model.predict(X)
        assert len(preds) == 100

    def test_high_dimensional_features(self):
        """高维特征"""
        X = np.random.randn(100, 1000)
        y = np.random.randint(0, 2, 100)
        
        trainer = ModelTrainer(task="classification")
        model = trainer.train(X, y)
        
        assert model is not None

    def test_very_small_n_estimators(self):
        """极小的 n_estimators"""
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)
        
        trainer = ModelTrainer(
            task="classification",
            model_type="random_forest",
            model_params={"n_estimators": 1}
        )
        model = trainer.train(X, y)
        
        assert model is not None

    def test_unknown_model_type(self):
        """未知模型类型"""
        trainer = ModelTrainer(task="classification", model_type="unknown")
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)
        
        with pytest.raises(ValueError, match="Unknown model type"):
            trainer.train(X, y)

    def test_reproducibility_with_seed(self):
        """随机种子可重复性"""
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)
        
        trainer1 = ModelTrainer(task="classification", seed=42)
        trainer1.train(X, y)
        preds1 = trainer1.model.predict(X)
        
        trainer2 = ModelTrainer(task="classification", seed=42)
        trainer2.train(X, y)
        preds2 = trainer2.model.predict(X)
        
        assert np.array_equal(preds1, preds2)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
