"""
评估指标 — 分类/回归指标、混淆矩阵、报告
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)

CLASSIFICATION_METRICS = {
    "accuracy": accuracy_score,
    "precision": precision_score,
    "recall": recall_score,
    "f1": f1_score,
    "roc_auc": roc_auc_score,
}

REGRESSION_METRICS = {
    "mse": mean_squared_error,
    "rmse": lambda y_true, y_pred: np.sqrt(mean_squared_error(y_true, y_pred)),
    "mae": mean_absolute_error,
    "r2": r2_score,
    "mape": mean_absolute_percentage_error,
}


class ModelEvaluator:
    """模型评估器"""

    def __init__(self, task: str = "classification"):
        self.task = task
        self.results: dict[str, Any] = {}

    def evaluate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None,
        metrics: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        """
        评估模型性能。

        Args:
            y_true: 真实标签
            y_pred: 预测标签
            y_proba: 预测概率（仅分类任务）
            metrics: 要计算的指标列表

        Returns:
            评估结果字典
        """
        results = {}

        if self.task == "classification":
            metric_funcs = CLASSIFICATION_METRICS
            if metrics is None:
                metrics = list(metric_funcs.keys())

            for metric in metrics:
                if metric not in metric_funcs:
                    logger.warning(f"Unknown metric: {metric}")
                    continue

                try:
                    if metric == "roc_auc":
                        if y_proba is not None:
                            if y_proba.ndim > 1:
                                if y_proba.shape[1] == 2:
                                    results[metric] = float(metric_funcs[metric](y_true, y_proba[:, 1]))
                                else:
                                    results[metric] = float(metric_funcs[metric](y_true, y_proba, multi_class="ovr"))
                            else:
                                results[metric] = float(metric_funcs[metric](y_true, y_proba))
                    elif metric in ["precision", "recall", "f1"]:
                        if len(np.unique(y_true)) > 2:
                            results[metric] = float(metric_funcs[metric](y_true, y_pred, average="weighted"))
                        else:
                            results[metric] = float(metric_funcs[metric](y_true, y_pred))
                    else:
                        results[metric] = float(metric_funcs[metric](y_true, y_pred))
                except Exception as e:
                    logger.warning(f"Failed to compute {metric}: {e}")

        else:
            metric_funcs = REGRESSION_METRICS
            if metrics is None:
                metrics = list(metric_funcs.keys())

            for metric in metrics:
                if metric not in metric_funcs:
                    logger.warning(f"Unknown metric: {metric}")
                    continue
                try:
                    results[metric] = float(metric_funcs[metric](y_true, y_pred))
                except Exception as e:
                    logger.warning(f"Failed to compute {metric}: {e}")

        self.results = results
        logger.info(f"Evaluation results: {results}")
        return results

    def compute_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> np.ndarray:
        """计算混淆矩阵"""
        if self.task != "classification":
            raise ValueError("Confusion matrix only available for classification tasks")
        cm = confusion_matrix(y_true, y_pred)
        logger.info(f"Confusion matrix:\n{cm}")
        return cm

    def save_report(
        self,
        report_dir: str | Path = "reports/",
        experiment_name: str = "experiment",
    ) -> Path:
        """保存评估报告"""
        report_dir = Path(report_dir)
        report_dir.mkdir(parents=True, exist_ok=True)

        report_path = report_dir / f"{experiment_name}_report.json"

        report = {
            "task": self.task,
            "results": self.results,
        }

        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        logger.info(f"Report saved to {report_path}")
        return report_path
