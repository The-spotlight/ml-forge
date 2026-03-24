"""
评估指标 — 分类/回归指标计算与报告生成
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

CLASSIFICATION_METRICS = {
    "accuracy": accuracy_score,
    "f1": lambda y_true, y_pred: f1_score(y_true, y_pred, average="weighted"),
    "precision": lambda y_true, y_pred: precision_score(y_true, y_pred, average="weighted"),
    "recall": lambda y_true, y_pred: recall_score(y_true, y_pred, average="weighted"),
}

REGRESSION_METRICS = {
    "mse": mean_squared_error,
    "rmse": lambda y_true, y_pred: np.sqrt(mean_squared_error(y_true, y_pred)),
    "mae": mean_absolute_error,
    "r2": r2_score,
}


class ModelEvaluator:
    """模型评估器，支持分类和回归任务"""

    def __init__(self, task: str = "classification"):
        self.task = task
        self._results: dict[str, Any] = {}

    def evaluate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None,
        metrics: Optional[list[str]] = None,
    ) -> dict[str, float]:
        """
        计算评估指标。

        Args:
            y_true: 真实标签
            y_pred: 预测标签
            y_proba: 预测概率（可选，用于 AUC）
            metrics: 指定计算的指标列表

        Returns:
            指标名称到值的映射
        """
        if self.task == "classification":
            default_metrics = ["accuracy", "f1", "precision", "recall"]
            metric_funcs = CLASSIFICATION_METRICS
        else:
            default_metrics = ["mse", "rmse", "mae", "r2"]
            metric_funcs = REGRESSION_METRICS

        metrics_to_compute = metrics or default_metrics
        results = {}

        for metric_name in metrics_to_compute:
            if metric_name in metric_funcs:
                try:
                    results[metric_name] = float(metric_funcs[metric_name](y_true, y_pred))
                except Exception as e:
                    logger.warning(f"Failed to compute {metric_name}: {e}")
                    results[metric_name] = float("nan")

        if y_proba is not None and self.task == "classification":
            try:
                if len(y_proba.shape) > 1 and y_proba.shape[1] > 1:
                    results["auc"] = float(roc_auc_score(y_true, y_proba, multi_class="ovr"))
                else:
                    proba = y_proba[:, 1] if len(y_proba.shape) > 1 else y_proba
                    results["auc"] = float(roc_auc_score(y_true, proba))
            except Exception as e:
                logger.warning(f"Failed to compute AUC: {e}")

        self._results = results
        logger.info(f"Evaluation results: {results}")
        return results

    def save_report(
        self,
        report_path: str | Path,
        experiment_name: str,
    ) -> Path:
        """
        保存评估报告。

        Args:
            report_path: 报告目录
            experiment_name: 实验名称

        Returns:
            报告文件路径
        """
        report_dir = Path(report_path)
        report_dir.mkdir(parents=True, exist_ok=True)

        report_file = report_dir / f"{experiment_name}_report.json"

        report_data = {
            "experiment": experiment_name,
            "task": self.task,
            "metrics": self._results,
        }

        with open(report_file, "w") as f:
            json.dump(report_data, f, indent=2)

        logger.info(f"Report saved to {report_file}")
        return report_file

    def get_results(self) -> dict[str, Any]:
        """获取最近的评估结果"""
        return self._results
