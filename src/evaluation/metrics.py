"""
评估指标子模块 — 模型评估与报告生成
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """
    模型评估器 — 支持分类和回归任务的评估
    """

    def __init__(self, task: str = "classification"):
        """
        初始化评估器

        Args:
            task: 任务类型，"classification" 或 "regression"
        """
        self.task = task
        self.results: dict[str, Any] = {}

    def evaluate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None,
        metrics: Optional[list[str]] = None,
        outputs: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        """
        评估模型性能

        Args:
            y_true: 真实标签
            y_pred: 预测标签
            y_proba: 预测概率（分类任务）
            metrics: 要计算的指标列表
            outputs: 额外的输出项列表（如 confusion_matrix）

        Returns:
            评估结果字典
        """
        self.results = {}

        # 计算标准指标
        if self.task == "classification":
            self.results = self._evaluate_classification(y_true, y_pred, y_proba, metrics)
        else:
            self.results = self._evaluate_regression(y_true, y_pred, metrics)

        # 处理额外的输出项
        if outputs:
            for output in outputs:
                if output == "confusion_matrix" and self.task == "classification":
                    cm = confusion_matrix(y_true, y_pred)
                    self.results["confusion_matrix"] = cm.tolist()
                    logger.info(f"Confusion matrix computed: {cm.tolist()}")

        return self.results

    def _evaluate_classification(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None,
        metrics: Optional[list[str]] = None,
    ) -> dict[str, float]:
        """分类任务评估"""
        if metrics is None:
            metrics = ["accuracy", "precision", "recall", "f1"]

        results = {}

        if "accuracy" in metrics:
            results["accuracy"] = accuracy_score(y_true, y_pred)
        if "precision" in metrics:
            results["precision"] = precision_score(y_true, y_pred, average="weighted", zero_division=0)
        if "recall" in metrics:
            results["recall"] = recall_score(y_true, y_pred, average="weighted", zero_division=0)
        if "f1" in metrics:
            results["f1"] = f1_score(y_true, y_pred, average="weighted", zero_division=0)
        if "roc_auc" in metrics and y_proba is not None:
            try:
                if y_proba.ndim > 1 and y_proba.shape[1] > 1:
                    # 多分类情况
                    from sklearn.preprocessing import label_binarize
                    classes = np.unique(y_true)
                    if len(classes) == 2:
                        results["roc_auc"] = roc_auc_score(y_true, y_proba[:, 1])
                    else:
                        y_true_bin = label_binarize(y_true, classes=classes)
                        results["roc_auc"] = roc_auc_score(y_true_bin, y_proba, average="weighted", multi_class="ovr")
                else:
                    results["roc_auc"] = roc_auc_score(y_true, y_proba)
            except Exception as e:
                logger.warning(f"ROC AUC calculation failed: {e}")

        return results

    def _evaluate_regression(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        metrics: Optional[list[str]] = None,
    ) -> dict[str, float]:
        """回归任务评估"""
        if metrics is None:
            metrics = ["mse", "rmse", "mae", "r2"]

        results = {}

        if "mse" in metrics:
            results["mse"] = mean_squared_error(y_true, y_pred)
        if "rmse" in metrics:
            results["rmse"] = np.sqrt(mean_squared_error(y_true, y_pred))
        if "mae" in metrics:
            results["mae"] = mean_absolute_error(y_true, y_pred)
        if "r2" in metrics:
            results["r2"] = r2_score(y_true, y_pred)
        if "mape" in metrics:
            # 避免除以零
            mask = y_true != 0
            if mask.any():
                results["mape"] = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
            else:
                results["mape"] = float("inf")

        return results

    def save_report(
        self,
        report_path: str | Path,
        experiment_name: str,
    ) -> Path:
        """
        保存评估报告

        Args:
            report_path: 报告保存路径
            experiment_name: 实验名称

        Returns:
            报告文件路径
        """
        report_path = Path(report_path)
        report_path.mkdir(parents=True, exist_ok=True)

        report_file = report_path / f"{experiment_name}_report.json"

        with open(report_file, "w", encoding="utf-8") as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)

        logger.info(f"Evaluation report saved to {report_file}")
        return report_file
