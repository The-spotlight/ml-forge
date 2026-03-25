"""
评估指标 — 分类/回归任务评估，报告生成
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """
    模型评估器 — 支持分类和回归任务
    """

    def __init__(self, task: str = "classification"):
        self.task = task
        self.results: dict[str, Any] = {}

    def evaluate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None,
        metrics: Optional[list[str]] = None,
    ) -> dict[str, float]:
        """
        评估模型性能

        Args:
            y_true: 真实标签
            y_pred: 预测标签
            y_proba: 预测概率（分类任务）
            metrics: 指定要计算的指标列表

        Returns:
            指标字典
        """
        if self.task == "classification":
            self.results = self._evaluate_classification(y_true, y_pred, y_proba, metrics)
        else:
            self.results = self._evaluate_regression(y_true, y_pred, metrics)

        for name, value in self.results.items():
            logger.info(f"  {name}: {value:.4f}")

        return self.results

    def _evaluate_classification(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray],
        metrics: Optional[list[str]],
    ) -> dict[str, float]:
        """分类任务评估"""
        default_metrics = ["accuracy", "f1", "precision", "recall"]
        metrics = metrics or default_metrics

        results = {}
        if "accuracy" in metrics:
            results["accuracy"] = float(accuracy_score(y_true, y_pred))
        if "f1" in metrics:
            results["f1"] = float(f1_score(y_true, y_pred, average="weighted"))
        if "precision" in metrics:
            results["precision"] = float(precision_score(y_true, y_pred, average="weighted"))
        if "recall" in metrics:
            results["recall"] = float(recall_score(y_true, y_pred, average="weighted"))
        if "roc_auc" in metrics and y_proba is not None:
            if len(np.unique(y_true)) == 2:
                results["roc_auc"] = float(roc_auc_score(y_true, y_proba[:, 1]))
            else:
                results["roc_auc"] = float(roc_auc_score(y_true, y_proba, multi_class="ovr"))

        return results

    def _evaluate_regression(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        metrics: Optional[list[str]],
    ) -> dict[str, float]:
        """回归任务评估"""
        default_metrics = ["mse", "rmse", "mae", "r2"]
        metrics = metrics or default_metrics

        results = {}
        if "mse" in metrics:
            results["mse"] = float(mean_squared_error(y_true, y_pred))
        if "rmse" in metrics:
            results["rmse"] = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        if "mae" in metrics:
            results["mae"] = float(mean_absolute_error(y_true, y_pred))
        if "r2" in metrics:
            results["r2"] = float(r2_score(y_true, y_pred))

        return results

    def save_report(self, report_dir: str | Path, experiment_name: str) -> Path:
        """保存评估报告"""
        report_dir = Path(report_dir)
        report_dir.mkdir(parents=True, exist_ok=True)

        report_path = report_dir / f"{experiment_name}_report.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)

        logger.info(f"Report saved to {report_path}")
        return report_path
