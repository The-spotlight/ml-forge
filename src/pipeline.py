"""
BBT ML Pipeline — 编排完整 ML 流程
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data import DataLoader, DataPreprocessor
from src.features import FeatureEngineer
from src.models import ModelTrainer
from src.models.predictor import Predictor
from src.evaluation import ModelEvaluator
from src.utils.io_utils import load_config, setup_logging, set_seed

logger = logging.getLogger(__name__)


class MLPipeline:
    """
    端到端机器学习 Pipeline

    流程: 数据加载 → 预处理 → 特征工程 → 训练 → 评估 → 保存
    """

    def __init__(self, config_path: str | Path = "config/default.yaml"):
        self.config = load_config(config_path)
        self.seed = self.config.get("project", {}).get("seed", 42)

        # 组件
        self.loader: Optional[DataLoader] = None
        self.preprocessor: Optional[DataPreprocessor] = None
        self.feature_engineer: Optional[FeatureEngineer] = None
        self.trainer: Optional[ModelTrainer] = None
        self.evaluator: Optional[ModelEvaluator] = None
        self.predictor: Optional[Predictor] = None

        # 中间数据
        self.X_train: Optional[np.ndarray] = None
        self.y_train: Optional[np.ndarray] = None
        self.X_test: Optional[np.ndarray] = None
        self.y_test: Optional[np.ndarray] = None
        self.feature_names: list[str] = []

    def setup(self) -> "MLPipeline":
        """初始化所有组件"""
        set_seed(self.seed)

        data_cfg = self.config.get("data", {})
        feat_cfg = self.config.get("features", {})
        model_cfg = self.config.get("model", {})
        eval_cfg = self.config.get("evaluation", {})

        self.loader = DataLoader(data_cfg.get("raw_path", "data/raw"))

        self.preprocessor = DataPreprocessor(
            numeric_strategy=feat_cfg.get("numeric", {}).get("strategy", "standard"),
            numeric_missing=feat_cfg.get("numeric", {}).get("handle_missing", "median"),
            categorical_strategy=feat_cfg.get("categorical", {}).get("strategy", "onehot"),
            max_categories=feat_cfg.get("categorical", {}).get("max_categories", 50),
        )

        sel_cfg = feat_cfg.get("selection", {})
        self.feature_engineer = FeatureEngineer(
            selection_method=sel_cfg.get("method", "mutual_info"),
            top_k=sel_cfg.get("top_k", 20),
            task=eval_cfg.get("task", "classification"),
        )

        model_type = model_cfg.get("type", "random_forest")
        model_params = model_cfg.get("params", {}).get(model_type, {})
        train_cfg = self.config.get("training", {})

        self.trainer = ModelTrainer(
            model_type=model_type,
            task=eval_cfg.get("task", "classification"),
            model_params=model_params,
            cv_folds=train_cfg.get("cv_folds", 5),
            scoring=train_cfg.get("scoring", "f1_weighted"),
            seed=self.seed,
        )

        self.evaluator = ModelEvaluator(task=eval_cfg.get("task", "classification"))

        logger.info("Pipeline components initialized")
        return self

    def run(
        self,
        df: pd.DataFrame,
        target_col: str,
        experiment_name: str = "experiment",
    ) -> dict[str, Any]:
        """
        运行完整 Pipeline。

        Args:
            df: 原始数据
            target_col: 目标列名
            experiment_name: 实验名称

        Returns:
            {"cv_results": {...}, "eval_results": {...}, "model_path": str}
        """
        if self.preprocessor is None or self.trainer is None or self.evaluator is None:
            logger.info("Components not initialized. Calling setup() automatically...")
            self.setup()

        logger.info("=" * 60)
        logger.info(f"Starting Pipeline: {experiment_name}")
        logger.info("=" * 60)

        # 1. 数据分离
        X = df.drop(columns=[target_col])
        y = df[target_col]
        logger.info(f"Data: {X.shape[0]} samples, {X.shape[1]} features")

        # 2. 训练/测试分割
        test_size = self.config.get("data", {}).get("test_size", 0.2)
        stratify = y if self.evaluator.task == "classification" else None
        try:
            X_train_raw, X_test_raw, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=self.seed,
                stratify=stratify,
            )
        except ValueError as e:
            if "least populated class" in str(e).lower() and stratify is not None:
                logger.warning(
                    f"Stratified split failed due to insufficient class samples: {e}. "
                    "Falling back to non-stratified split."
                )
                X_train_raw, X_test_raw, y_train, y_test = train_test_split(
                    X, y, test_size=test_size, random_state=self.seed,
                    stratify=None,
                )
            else:
                raise

        # 2.5. 目标变量编码（分类任务中字符串标签需要编码）
        self._target_encoded = False
        if self.evaluator.task == "classification":
            if y_train.dtype == object or pd.api.types.is_string_dtype(y_train):
                logger.info("Encoding string target labels...")
                y_train = self.preprocessor.encode_target(y_train)
                y_test = self.preprocessor._label_encoder.transform(y_test)
                self._target_encoded = True
                logger.info(f"  Target labels encoded: {self.preprocessor._label_encoder.classes_.tolist()}")

        # 3. 预处理
        logger.info("Step 1/4: Preprocessing...")
        X_train = self.preprocessor.fit_transform(X_train_raw)
        X_test = self.preprocessor.transform(X_test_raw)
        self.feature_names = self.preprocessor.get_feature_names_out()
        logger.info(f"  Preprocessed shape: {X_train.shape}")

        # 4. 特征工程 (可选: 特征选择)
        feat_cfg = self.config.get("features", {}).get("selection", {})
        if feat_cfg.get("method"):
            logger.info("Step 2/4: Feature selection...")
            X_train, selected_idx = self.feature_engineer.select_features(
                X_train, y_train, self.feature_names,
            )
            X_test = self.feature_engineer.transform_selection(X_test)
            self.feature_names = [self.feature_names[i] for i in selected_idx]
            logger.info(f"  Selected {X_train.shape[1]} features")

        # 5. 交叉验证
        logger.info("Step 3/4: Cross-validation...")
        cv_results = self.trainer.cross_validate(X_train, y_train)

        # 6. 训练最终模型
        logger.info("Step 3/4: Training final model...")
        self.trainer.train(X_train, y_train)

        # 7. 评估
        logger.info("Step 4/4: Evaluation on test set...")
        y_pred = self.trainer.model.predict(X_test)
        y_proba = None
        if hasattr(self.trainer.model, "predict_proba"):
            y_proba = self.trainer.model.predict_proba(X_test)

        eval_cfg = self.config.get("evaluation", {})
        task = eval_cfg.get("task", "classification")
        eval_metrics = eval_cfg.get("metrics", {}).get(task, None)
        eval_outputs = eval_cfg.get("outputs", {}).get(task, None)
        eval_results = self.evaluator.evaluate(y_test, y_pred, y_proba, eval_metrics, eval_outputs)

        # 8. 保存
        model_path = Path("models") / f"{experiment_name}_best_model.joblib"
        self.trainer.save(model_path)

        report_path = self.evaluator.save_report(
            self.config.get("evaluation", {}).get("report_path", "reports/"),
            experiment_name,
        )

        # 输出特征重要性
        importance = self.trainer.get_feature_importance()
        if importance is not None:
            top_features = sorted(
                zip(self.feature_names, importance),
                key=lambda x: x[1], reverse=True,
            )[:10]
            logger.info("Top 10 features:")
            for name, score in top_features:
                logger.info(f"  {name}: {score:.4f}")

        logger.info("=" * 60)
        logger.info("Pipeline complete!")
        logger.info("=" * 60)

        return {
            "cv_results": cv_results,
            "eval_results": eval_results,
            "model_path": str(model_path),
            "report_path": str(report_path),
            "feature_names": self.feature_names,
        }

    def inference(
        self,
        X_new: pd.DataFrame,
        model_path: Optional[str] = None,
        decode_labels: bool = True,
    ) -> np.ndarray:
        """
        推理预测

        Args:
            X_new: 新数据
            model_path: 模型路径
            decode_labels: 是否将编码后的标签解码为原始字符串标签

        Returns:
            预测结果（如果 decode_labels=True 且目标曾被编码，则返回原始标签）
        """
        if self.preprocessor is None:
            logger.info("Components not initialized. Calling setup() automatically...")
            self.setup()

        path = model_path or self.config.get("inference", {}).get("model_path", "models/best_model.joblib")
        predictor = Predictor(path)
        X_processed = self.preprocessor.transform(X_new)
        if hasattr(self.feature_engineer, "_selector") and self.feature_engineer._selector:
            X_processed = self.feature_engineer.transform_selection(X_processed)

        y_pred = predictor.predict(X_processed)

        if decode_labels and self._target_encoded and self.preprocessor._label_encoder is not None:
            y_pred = self.preprocessor.decode_target(y_pred)

        return y_pred


def main():
    """CLI 入口"""
    import argparse

    parser = argparse.ArgumentParser(description="Seed 2.0 ML Pipeline")
    parser.add_argument("--config", default="config/default.yaml", help="Config file path")
    parser.add_argument("--data", required=True, help="Data file (CSV/Parquet)")
    parser.add_argument("--target", required=True, help="Target column name")
    parser.add_argument("--name", default="experiment", help="Experiment name")
    args = parser.parse_args()

    setup_logging()

    fmt = Path(args.data).suffix.lower()
    reader = {".csv": pd.read_csv, ".parquet": pd.read_parquet}.get(fmt, pd.read_csv)
    df = reader(args.data)

    pipeline = MLPipeline(args.config)
    pipeline.setup()
    results = pipeline.run(df, args.target, args.name)

    print(f"\n✅ Experiment '{args.name}' complete!")
    print(f"   CV Score: {results['cv_results']['mean_score']:.4f} ± {results['cv_results']['std_score']:.4f}")
    print(f"   Model:    {results['model_path']}")
    print(f"   Report:   {results['report_path']}")


if __name__ == "__main__":
    main()
