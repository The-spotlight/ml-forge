"""
评估指标子模块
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
    """模型评估器，支持分类和回归任务"""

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
        """评估模型性能"""
        if self.task == "classification":
            return self._evaluate_classification(y_true, y_pred, y_proba, metrics)
        else:
            return self._evaluate_regression(y_true, y_pred, metrics)

    def _evaluate_classification(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None,
        metrics: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        """评估分类任务"""
        if metrics is None:
            metrics = ["accuracy", "precision", "recall", "f1"]

        results = {}

        if "accuracy" in metrics:
            results["accuracy"] = accuracy_score(y_true, y_pred)

        if "precision" in metrics:
            results["precision"] = precision_score(
                y_true, y_pred, average="weighted", zero_division=0
            )

        if "recall" in metrics:
            results["recall"] = recall_score(
                y_true, y_pred, average="weighted", zero_division=0
            )

        if "f1" in metrics:
            results["f1"] = f1_score(
                y_true, y_pred, average="weighted", zero_division=0
            )

        if "roc_auc" in metrics and y_proba is not None:
            try:
                if len(np.unique(y_true)) == 2:
                    results["roc_auc"] = roc_auc_score(y_true, y_proba[:, 1])
                else:
                    results["roc_auc"] = roc_auc_score(
                        y_true, y_proba, multi_class="ovr", average="weighted"
                    )
            except ValueError as e:
                logger.warning(f"Could not compute ROC AUC: {e}")

        if "confusion_matrix" in metrics:
            results["confusion_matrix"] = confusion_matrix(y_true, y_pred).tolist()

        self.results = results
        
        # 打印结果
        logger.info("Evaluation results:")
        for metric, value in results.items():
            if isinstance(value, float):
                logger.info(f"  {metric}: {value:.4f}")
            elif metric != "confusion_matrix":
                logger.info(f"  {metric}: {value}")

        return results

    def _evaluate_regression(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        metrics: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        """评估回归任务"""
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
                results["mape"] = float('inf')

        self.results = results
        
        # 打印结果
        logger.info("Evaluation results:")
        for metric, value in results.items():
            if isinstance(value, float):
                logger.info(f"  {metric}: {value:.4f}")
            else:
                logger.info(f"  {metric}: {value}")

        return results

    def save_report(self, report_path: str | Path, experiment_name: str) -> str:
        """保存评估报告"""
        report_path = Path(report_path)
        report_path.mkdir(parents=True, exist_ok=True)
        
        report_file = report_path / f"{experiment_name}_report.json"
        
        with open(report_file, "w") as f:
            json.dump(self.results, f, indent=2)
        
        logger.info(f"Report saved to {report_file}")
        return str(report_file)
