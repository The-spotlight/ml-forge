"""
评估指标子模块
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    classification_report,
    confusion_matrix,
)

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """模型评估器"""

    def __init__(self, task: str = "classification"):
        self.task = task
        self.results: Optional[dict] = None

    def evaluate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None,
        metrics: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        """评估模型"""
        self.results = {}

        if self.task == "classification":
            default_metrics = ["accuracy", "precision", "recall", "f1"]
            metrics = metrics or default_metrics

            if "accuracy" in metrics:
                self.results["accuracy"] = float(accuracy_score(y_true, y_pred))
            if "precision" in metrics:
                self.results["precision"] = float(
                    precision_score(y_true, y_pred, average="weighted", zero_division=0)
                )
            if "recall" in metrics:
                self.results["recall"] = float(
                    recall_score(y_true, y_pred, average="weighted", zero_division=0)
                )
            if "f1" in metrics:
                self.results["f1"] = float(
                    f1_score(y_true, y_pred, average="weighted", zero_division=0)
                )
            if y_proba is not None:
                try:
                    if y_proba.ndim == 2 and y_proba.shape[1] == 2:
                        self.results["roc_auc"] = float(roc_auc_score(y_true, y_proba[:, 1]))
                    elif y_proba.ndim == 2:
                        self.results["roc_auc"] = float(roc_auc_score(y_true, y_proba, multi_class="ovr"))
                except Exception as e:
                    logger.warning(f"Could not compute ROC AUC: {e}")
            self.results["classification_report"] = classification_report(y_true, y_pred, output_dict=True)
            self.results["confusion_matrix"] = confusion_matrix(y_true, y_pred).tolist()
        else:
            default_metrics = ["mse", "mae", "r2"]
            metrics = metrics or default_metrics

            if "mse" in metrics:
                self.results["mse"] = float(mean_squared_error(y_true, y_pred))
            if "mae" in metrics:
                self.results["mae"] = float(mean_absolute_error(y_true, y_pred))
            if "r2" in metrics:
                self.results["r2"] = float(r2_score(y_true, y_pred))

        logger.info(f"Evaluation complete: {self.results}")
        return self.results

    def save_report(self, report_dir: str | Path, experiment_name: str) -> str:
        """保存评估报告"""
        if self.results is None:
            raise RuntimeError("No evaluation results to save. Call evaluate first.")

        report_dir = Path(report_dir)
        report_dir.mkdir(parents=True, exist_ok=True)

        report_path = report_dir / f"{experiment_name}_report.json"
        import json
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(self.results, f, ensure_ascii=False, indent=2)

        logger.info(f"Report saved to {report_path}")
        return str(report_path)


__all__ = ["ModelEvaluator"]
