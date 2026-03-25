"""
评估指标 — 分类/回归指标计算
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
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """模型评估封装"""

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
        """计算评估指标"""
        if self.task == "classification":
            self.results = self._classification_metrics(
                y_true, y_pred, y_proba, metrics
            )
        else:
            self.results = self._regression_metrics(y_true, y_pred, metrics)

        logger.info(f"Evaluation results: {self.results}")
        return self.results

    def _classification_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None,
        metrics: Optional[list[str]] = None,
    ) -> dict[str, float]:
        """分类指标"""
        default_metrics = ["accuracy", "precision", "recall", "f1"]
        metric_list = metrics or default_metrics

        results: dict[str, float] = {}

        if "accuracy" in metric_list:
            results["accuracy"] = float(accuracy_score(y_true, y_pred))
        if "precision" in metric_list:
            results["precision"] = float(
                precision_score(y_true, y_pred, average="weighted", zero_division=0)
            )
        if "recall" in metric_list:
            results["recall"] = float(
                recall_score(y_true, y_pred, average="weighted", zero_division=0)
            )
        if "f1" in metric_list:
            results["f1"] = float(
                f1_score(y_true, y_pred, average="weighted", zero_division=0)
            )

        if y_proba is not None and "roc_auc" in metric_list:
            try:
                if y_proba.shape[1] == 2:
                    results["roc_auc"] = float(roc_auc_score(y_true, y_proba[:, 1]))
                else:
                    results["roc_auc"] = float(
                        roc_auc_score(y_true, y_proba, multi_class="ovr")
                    )
            except (ValueError, IndexError) as e:
                logger.warning(f"Could not compute ROC-AUC: {e}")

        return results

    def _regression_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        metrics: Optional[list[str]] = None,
    ) -> dict[str, float]:
        """回归指标"""
        default_metrics = ["mse", "rmse", "mae", "r2"]
        metric_list = metrics or default_metrics

        results: dict[str, float] = {}

        if "mse" in metric_list:
            results["mse"] = float(mean_squared_error(y_true, y_pred))
        if "rmse" in metric_list:
            results["rmse"] = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        if "mae" in metric_list:
            results["mae"] = float(mean_absolute_error(y_true, y_pred))
        if "r2" in metric_list:
            results["r2"] = float(r2_score(y_true, y_pred))

        return results

    def save_report(
        self,
        output_dir: str | Path,
        experiment_name: str,
    ) -> Path:
        """保存评估报告"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        report_path = output_dir / f"{experiment_name}_report.json"
        with open(report_path, "w") as f:
            json.dump(self.results, f, indent=2)

        logger.info(f"Report saved to {report_path}")
        return report_path


__all__ = ["ModelEvaluator"]
