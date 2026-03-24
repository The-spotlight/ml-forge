"""
模型评估器 — 支持分类/回归任务的评估指标
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    log_loss, mean_squared_error, mean_absolute_error, r2_score
)

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """模型评估器"""

    def __init__(self, task: str = "classification"):
        self.task = task
        self.y_true: Optional[np.ndarray] = None
        self.y_pred: Optional[np.ndarray] = None
        self.y_proba: Optional[np.ndarray] = None
        self.metrics: Dict[str, float] = {}

    def evaluate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None,
        metrics: Optional[List[str]] = None,
    ) -> Dict[str, float]:
        """评估模型性能"""
        self.y_true = y_true
        self.y_pred = y_pred
        self.y_proba = y_proba

        if self.task == "classification":
            return self._evaluate_classification(metrics)
        else:
            return self._evaluate_regression(metrics)

    def _evaluate_classification(self, metrics: Optional[List[str]] = None) -> Dict[str, float]:
        """评估分类任务"""
        default_metrics = ["accuracy", "precision", "recall", "f1"]
        metrics = metrics or default_metrics

        for metric in metrics:
            if metric == "accuracy":
                self.metrics["accuracy"] = accuracy_score(self.y_true, self.y_pred)
            elif metric == "precision":
                self.metrics["precision"] = precision_score(self.y_true, self.y_pred, average="weighted")
            elif metric == "recall":
                self.metrics["recall"] = recall_score(self.y_true, self.y_pred, average="weighted")
            elif metric == "f1":
                self.metrics["f1"] = f1_score(self.y_true, self.y_pred, average="weighted")
            elif metric == "roc_auc" and self.y_proba is not None:
                try:
                    self.metrics["roc_auc"] = roc_auc_score(self.y_true, self.y_proba[:, 1])
                except:
                    pass
            elif metric == "log_loss" and self.y_proba is not None:
                try:
                    self.metrics["log_loss"] = log_loss(self.y_true, self.y_proba)
                except:
                    pass

        logger.info(f"Classification metrics: {self.metrics}")
        return self.metrics

    def _evaluate_regression(self, metrics: Optional[List[str]] = None) -> Dict[str, float]:
        """评估回归任务"""
        default_metrics = ["mse", "mae", "r2"]
        metrics = metrics or default_metrics

        for metric in metrics:
            if metric == "mse":
                self.metrics["mse"] = mean_squared_error(self.y_true, self.y_pred)
            elif metric == "mae":
                self.metrics["mae"] = mean_absolute_error(self.y_true, self.y_pred)
            elif metric == "r2":
                self.metrics["r2"] = r2_score(self.y_true, self.y_pred)

        logger.info(f"Regression metrics: {self.metrics}")
        return self.metrics

    def save_report(self, report_path: str, experiment_name: str) -> str:
        """保存评估报告"""
        report_dir = Path(report_path)
        report_dir.mkdir(parents=True, exist_ok=True)

        report_file = report_dir / f"{experiment_name}_evaluation_report.csv"
        df = pd.DataFrame([self.metrics])
        df.to_csv(report_file, index=False)

        logger.info(f"Evaluation report saved to {report_file}")
        return str(report_file)

    def get_confusion_matrix(self) -> Optional[np.ndarray]:
        """获取混淆矩阵"""
        if self.task == "classification" and self.y_true is not None and self.y_pred is not None:
            return confusion_matrix(self.y_true, self.y_pred)
        return None

    def get_classification_report(self) -> Optional[str]:
        """获取分类报告"""
        if self.task == "classification" and self.y_true is not None and self.y_pred is not None:
            return classification_report(self.y_true, self.y_pred)
        return None
