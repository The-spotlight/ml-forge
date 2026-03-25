"""评估指标子模块"""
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
    "precision": lambda y_true, y_pred: precision_score(y_true, y_pred, average="weighted", zero_division=0),
    "recall": lambda y_true, y_pred: recall_score(y_true, y_pred, average="weighted", zero_division=0),
    "f1": lambda y_true, y_pred: f1_score(y_true, y_pred, average="weighted", zero_division=0),
    "roc_auc": lambda y_true, y_pred, y_proba=None: roc_auc_score(y_true, y_proba, multi_class="ovr") if y_proba is not None else None,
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
        self._results: dict[str, Any] = {}
        self._confusion_matrix: Optional[np.ndarray] = None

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
            y_proba: 预测概率 (分类任务可选)
            metrics: 指标列表，None 则使用默认指标

        Returns:
            指标名称到值的映射
        """
        results = {}

        if self.task == "classification":
            metric_funcs = CLASSIFICATION_METRICS
            default_metrics = ["accuracy", "precision", "recall", "f1"]
        else:
            metric_funcs = REGRESSION_METRICS
            default_metrics = ["mse", "rmse", "mae", "r2"]

        metrics_to_compute = metrics or default_metrics

        for metric_name in metrics_to_compute:
            if metric_name not in metric_funcs:
                logger.warning(f"Unknown metric: {metric_name}")
                continue

            func = metric_funcs[metric_name]
            try:
                if metric_name == "roc_auc":
                    result = func(y_true, y_pred, y_proba=y_proba)
                else:
                    result = func(y_true, y_pred)
                if result is not None:
                    results[metric_name] = float(result)
            except Exception as e:
                logger.warning(f"Failed to compute {metric_name}: {e}")

        if self.task == "classification":
            self._confusion_matrix = confusion_matrix(y_true, y_pred)

        self._results = results
        return results

    def get_confusion_matrix(self) -> Optional[np.ndarray]:
        """获取混淆矩阵"""
        return self._confusion_matrix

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
            "task": self.task,
            "metrics": self._results,
        }

        if self._confusion_matrix is not None:
            report_data["confusion_matrix"] = self._confusion_matrix.tolist()

        with open(report_file, "w") as f:
            json.dump(report_data, f, indent=2)

        logger.info(f"Report saved to {report_file}")
        return report_file
