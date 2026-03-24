"""
ModelEvaluator 完整测试
"""
import json
import numpy as np
import pytest
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.evaluation import ModelEvaluator


class TestModelEvaluatorClassification:
    """分类任务评估测试"""

    def test_accuracy(self):
        """准确率计算"""
        y_true = np.array([0, 1, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 0, 1])
        
        ev = ModelEvaluator(task="classification")
        results = ev.evaluate(y_true, y_pred)
        
        assert results["accuracy"] == 0.8  # 4/5 correct

    def test_precision(self):
        """精确率计算"""
        y_true = np.array([0, 1, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 0, 1])
        
        ev = ModelEvaluator(task="classification")
        results = ev.evaluate(y_true, y_pred)
        
        assert "precision" in results
        assert 0 <= results["precision"] <= 1

    def test_recall(self):
        """召回率计算"""
        y_true = np.array([0, 1, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 0, 1])
        
        ev = ModelEvaluator(task="classification")
        results = ev.evaluate(y_true, y_pred)
        
        assert "recall" in results
        assert 0 <= results["recall"] <= 1

    def test_f1_score(self):
        """F1 分数计算"""
        y_true = np.array([0, 1, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 0, 1])
        
        ev = ModelEvaluator(task="classification")
        results = ev.evaluate(y_true, y_pred)
        
        assert "f1" in results
        assert 0 <= results["f1"] <= 1

    def test_roc_auc_binary(self):
        """二分类 ROC AUC"""
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 1, 0, 1])
        y_proba = np.array([[0.9, 0.1], [0.4, 0.6], [0.3, 0.7], [0.2, 0.8]])
        
        ev = ModelEvaluator(task="classification")
        results = ev.evaluate(y_true, y_pred, y_proba=y_proba, metrics=["accuracy", "roc_auc"])
        
        assert "roc_auc" in results
        assert 0 <= results["roc_auc"] <= 1

    def test_roc_auc_multiclass(self):
        """多分类 ROC AUC"""
        y_true = np.array([0, 1, 2, 0, 1, 2])
        y_pred = np.array([0, 1, 2, 0, 1, 2])
        y_proba = np.array([
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
            [0.7, 0.2, 0.1],
            [0.2, 0.7, 0.1],
            [0.1, 0.2, 0.7],
        ])
        
        ev = ModelEvaluator(task="classification")
        results = ev.evaluate(y_true, y_pred, y_proba=y_proba, metrics=["accuracy", "roc_auc"])
        
        assert "roc_auc" in results

    def test_confusion_matrix(self):
        """混淆矩阵"""
        y_true = np.array([0, 1, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 0, 1])
        
        ev = ModelEvaluator(task="classification")
        results = ev.evaluate(y_true, y_pred, metrics=["accuracy", "confusion_matrix"])
        
        assert "confusion_matrix" in results
        cm = results["confusion_matrix"]
        assert len(cm) == 2  # 2x2 matrix for binary

    def test_perfect_prediction(self):
        """完美预测"""
        y_true = np.array([0, 1, 0, 1, 0])
        y_pred = np.array([0, 1, 0, 1, 0])
        
        ev = ModelEvaluator(task="classification")
        results = ev.evaluate(y_true, y_pred)
        
        assert results["accuracy"] == 1.0
        assert results["precision"] == 1.0
        assert results["recall"] == 1.0
        assert results["f1"] == 1.0

    def test_all_wrong_prediction(self):
        """全部预测错误"""
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([1, 1, 0, 0])
        
        ev = ModelEvaluator(task="classification")
        results = ev.evaluate(y_true, y_pred)
        
        assert results["accuracy"] == 0.0

    def test_multiclass_metrics(self):
        """多分类指标"""
        y_true = np.array([0, 1, 2, 0, 1, 2])
        y_pred = np.array([0, 1, 2, 0, 1, 2])
        
        ev = ModelEvaluator(task="classification")
        results = ev.evaluate(y_true, y_pred)
        
        assert results["accuracy"] == 1.0
        assert results["precision"] == 1.0
        assert results["recall"] == 1.0

    def test_imbalanced_classes(self):
        """类别不平衡"""
        y_true = np.array([0] * 90 + [1] * 10)
        y_pred = np.array([0] * 100)  # 全部预测为多数类
        
        ev = ModelEvaluator(task="classification")
        results = ev.evaluate(y_true, y_pred)
        
        assert results["accuracy"] == 0.9
        assert results["recall"] < 1.0  # 少数类召回率为 0

    def test_zero_division_handling(self):
        """零除处理"""
        y_true = np.array([0, 0, 0, 0])
        y_pred = np.array([0, 0, 0, 0])
        
        ev = ModelEvaluator(task="classification")
        results = ev.evaluate(y_true, y_pred)
        
        # 应该能处理，不产生错误
        assert "precision" in results


class TestModelEvaluatorRegression:
    """回归任务评估测试"""

    def test_mse(self):
        """均方误差"""
        y_true = np.array([1.0, 2.0, 3.0, 4.0])
        y_pred = np.array([1.1, 2.1, 2.9, 4.2])
        
        ev = ModelEvaluator(task="regression")
        results = ev.evaluate(y_true, y_pred)
        
        assert "mse" in results
        assert results["mse"] >= 0

    def test_rmse(self):
        """均方根误差"""
        y_true = np.array([1.0, 2.0, 3.0, 4.0])
        y_pred = np.array([1.1, 2.1, 2.9, 4.2])
        
        ev = ModelEvaluator(task="regression")
        results = ev.evaluate(y_true, y_pred)
        
        assert "rmse" in results
        assert results["rmse"] >= 0
        assert results["rmse"] == np.sqrt(results["mse"])

    def test_mae(self):
        """平均绝对误差"""
        y_true = np.array([1.0, 2.0, 3.0, 4.0])
        y_pred = np.array([1.1, 2.1, 2.9, 4.2])
        
        ev = ModelEvaluator(task="regression")
        results = ev.evaluate(y_true, y_pred)
        
        assert "mae" in results
        assert results["mae"] >= 0

    def test_r2_score(self):
        """R² 分数"""
        y_true = np.array([1.0, 2.0, 3.0, 4.0])
        y_pred = np.array([1.1, 2.1, 2.9, 4.2])
        
        ev = ModelEvaluator(task="regression")
        results = ev.evaluate(y_true, y_pred)
        
        assert "r2" in results
        assert results["r2"] > 0.9  # 应该接近 1

    def test_mape(self):
        """平均绝对百分比误差"""
        y_true = np.array([100.0, 200.0, 300.0])
        y_pred = np.array([110.0, 190.0, 310.0])
        
        ev = ModelEvaluator(task="regression")
        results = ev.evaluate(y_true, y_pred, metrics=["mse", "mape"])
        
        assert "mape" in results
        assert results["mape"] >= 0

    def test_mape_with_zeros(self):
        """MAPE 处理零值"""
        y_true = np.array([0.0, 200.0, 300.0])
        y_pred = np.array([10.0, 190.0, 310.0])
        
        ev = ModelEvaluator(task="regression")
        results = ev.evaluate(y_true, y_pred, metrics=["mse", "mape"])
        
        # 应该能处理，不产生错误
        assert "mape" in results

    def test_perfect_prediction(self):
        """完美预测"""
        y_true = np.array([1.0, 2.0, 3.0, 4.0])
        y_pred = np.array([1.0, 2.0, 3.0, 4.0])
        
        ev = ModelEvaluator(task="regression")
        results = ev.evaluate(y_true, y_pred)
        
        assert results["mse"] == 0.0
        assert results["rmse"] == 0.0
        assert results["mae"] == 0.0
        assert results["r2"] == 1.0

    def test_constant_prediction(self):
        """常数预测"""
        y_true = np.array([1.0, 2.0, 3.0, 4.0])
        y_pred = np.array([2.5, 2.5, 2.5, 2.5])
        
        ev = ModelEvaluator(task="regression")
        results = ev.evaluate(y_true, y_pred)
        
        assert results["mse"] > 0
        assert results["r2"] < 1.0


class TestModelEvaluatorSaveReport:
    """报告保存测试"""

    def test_save_report(self, tmp_path):
        """保存评估报告"""
        y_true = np.array([0, 1, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 0, 1])
        
        ev = ModelEvaluator(task="classification")
        ev.evaluate(y_true, y_pred)
        
        report_path = ev.save_report(tmp_path, "test_experiment")
        
        assert Path(report_path).exists()
        
        # 验证 JSON 内容
        with open(report_path, "r") as f:
            saved_results = json.load(f)
        
        assert "accuracy" in saved_results
        assert saved_results["accuracy"] == 0.8

    def test_save_report_creates_directory(self, tmp_path):
        """自动创建目录"""
        y_true = np.array([0, 1, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 0, 1])
        
        ev = ModelEvaluator(task="classification")
        ev.evaluate(y_true, y_pred)
        
        nested_path = tmp_path / "nested" / "reports"
        report_path = ev.save_report(nested_path, "test_experiment")
        
        assert nested_path.exists()
        assert Path(report_path).exists()


class TestModelEvaluatorEdgeCases:
    """边界条件测试"""

    def test_single_sample(self):
        """单样本评估"""
        y_true = np.array([1])
        y_pred = np.array([1])
        
        ev = ModelEvaluator(task="classification")
        results = ev.evaluate(y_true, y_pred)
        
        assert results["accuracy"] == 1.0

    def test_two_samples(self):
        """两个样本"""
        y_true = np.array([0, 1])
        y_pred = np.array([0, 1])
        
        ev = ModelEvaluator(task="classification")
        results = ev.evaluate(y_true, y_pred)
        
        assert results["accuracy"] == 1.0

    def test_large_values_regression(self):
        """大数值回归"""
        y_true = np.array([1e6, 2e6, 3e6])
        y_pred = np.array([1.1e6, 1.9e6, 3.1e6])
        
        ev = ModelEvaluator(task="regression")
        results = ev.evaluate(y_true, y_pred)
        
        assert "mse" in results
        assert "r2" in results

    def test_small_values_regression(self):
        """小数值回归"""
        y_true = np.array([1e-6, 2e-6, 3e-6])
        y_pred = np.array([1.1e-6, 1.9e-6, 3.1e-6])
        
        ev = ModelEvaluator(task="regression")
        results = ev.evaluate(y_true, y_pred)
        
        assert "mse" in results
        assert "r2" in results

    def test_negative_values_regression(self):
        """负值回归"""
        y_true = np.array([-3.0, -2.0, -1.0, 0.0, 1.0])
        y_pred = np.array([-2.9, -2.1, -0.9, 0.1, 1.1])
        
        ev = ModelEvaluator(task="regression")
        results = ev.evaluate(y_true, y_pred)
        
        assert "mse" in results
        assert "r2" in results

    def test_many_classes(self):
        """多类别分类"""
        n_classes = 20
        y_true = np.arange(n_classes)
        y_pred = np.arange(n_classes)
        
        ev = ModelEvaluator(task="classification")
        results = ev.evaluate(y_true, y_pred)
        
        assert results["accuracy"] == 1.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
