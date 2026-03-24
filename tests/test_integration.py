"""
集成测试 — 端到端 Pipeline 验证
"""
import logging
import numpy as np
import pandas as pd
import pytest
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data import DataPreprocessor
from src.features import FeatureEngineer
from src.models import ModelTrainer
from src.evaluation import ModelEvaluator


class TestEndToEndPipeline:
    """端到端 Pipeline 集成测试"""

    def test_full_classification_pipeline(self, tmp_path):
        """完整分类 Pipeline"""
        # 1. 创建模拟数据
        np.random.seed(42)
        n_samples = 200
        df = pd.DataFrame({
            "num1": np.random.randn(n_samples),
            "num2": np.random.randn(n_samples),
            "num3": np.random.randn(n_samples),
            "cat1": np.random.choice(["A", "B", "C"], n_samples),
            "cat2": np.random.choice(["X", "Y"], n_samples),
            "target": np.random.randint(0, 2, n_samples),
        })

        # 2. 数据分割
        from sklearn.model_selection import train_test_split
        train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

        X_train_raw = train_df.drop(columns=["target"])
        y_train = train_df["target"].values
        X_test_raw = test_df.drop(columns=["target"])
        y_test = test_df["target"].values

        # 3. 预处理
        preprocessor = DataPreprocessor(max_categories=50)
        X_train = preprocessor.fit_transform(X_train_raw)
        X_test = preprocessor.transform(X_test_raw)
        feature_names = preprocessor.get_feature_names_out()

        assert X_train.shape[0] == len(y_train)
        assert X_test.shape[0] == len(y_test)

        # 4. 特征选择
        feature_engineer = FeatureEngineer(top_k=10)
        X_train_sel, selected_idx = feature_engineer.select_features(
            X_train, y_train, feature_names
        )
        X_test_sel = feature_engineer.transform_selection(X_test)
        selected_names = [feature_names[i] for i in selected_idx]

        assert X_train_sel.shape[1] <= 10
        assert X_train_sel.shape[1] == len(selected_names)

        # 5. 训练模型
        trainer = ModelTrainer(task="classification", cv_folds=3)
        cv_results = trainer.cross_validate(X_train_sel, y_train)
        model = trainer.train(X_train_sel, y_train)

        assert "mean_score" in cv_results
        assert model is not None

        # 6. 评估
        y_pred = model.predict(X_test_sel)
        evaluator = ModelEvaluator(task="classification")
        eval_results = evaluator.evaluate(y_test, y_pred)

        assert "accuracy" in eval_results
        assert "f1" in eval_results

        # 7. 保存报告
        report_path = evaluator.save_report(tmp_path, "test_classification")
        assert Path(report_path).exists()

    def test_full_regression_pipeline(self, tmp_path):
        """完整回归 Pipeline"""
        # 1. 创建模拟数据
        np.random.seed(42)
        n_samples = 200
        df = pd.DataFrame({
            "num1": np.random.randn(n_samples),
            "num2": np.random.randn(n_samples),
            "cat": np.random.choice(["A", "B", "C"], n_samples),
            "target": np.random.randn(n_samples),
        })

        # 2. 数据分割
        from sklearn.model_selection import train_test_split
        train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

        X_train_raw = train_df.drop(columns=["target"])
        y_train = train_df["target"].values
        X_test_raw = test_df.drop(columns=["target"])
        y_test = test_df["target"].values

        # 3. 预处理
        preprocessor = DataPreprocessor()
        X_train = preprocessor.fit_transform(X_train_raw)
        X_test = preprocessor.transform(X_test_raw)

        # 4. 训练模型
        trainer = ModelTrainer(
            task="regression",
            model_type="random_forest",
            cv_folds=3
        )
        cv_results = trainer.cross_validate(X_train, y_train)
        model = trainer.train(X_train, y_train)

        assert "mean_score" in cv_results

        # 5. 评估
        y_pred = model.predict(X_test)
        evaluator = ModelEvaluator(task="regression")
        eval_results = evaluator.evaluate(y_test, y_pred)

        assert "mse" in eval_results
        assert "r2" in eval_results

    def test_pipeline_with_high_cardinality(self, caplog):
        """包含高基数类别列的 Pipeline"""
        caplog.set_level(logging.WARNING)

        np.random.seed(42)
        n_samples = 100
        df = pd.DataFrame({
            "num": np.random.randn(n_samples),
            "low_card": np.random.choice(["A", "B"], n_samples),
            "high_card": [f"unique_{i}" for i in range(n_samples)],  # 100 unique
            "target": np.random.randint(0, 2, n_samples),
        })

        preprocessor = DataPreprocessor(max_categories=50)

        with caplog.at_level(logging.WARNING):
            X = preprocessor.fit_transform(df.drop(columns=["target"]))

        # 验证警告
        assert "Dropped" in caplog.text
        assert "high_card" in caplog.text

        # 验证高基数列被丢弃
        assert "high_card" in preprocessor.get_dropped_columns()

        # 验证剩余列被正确处理
        assert X.shape[0] == n_samples

    def test_pipeline_with_feature_selection_k_larger_than_features(self, caplog):
        """特征选择 k 值大于实际特征数的 Pipeline"""
        caplog.set_level(logging.INFO)

        np.random.seed(42)
        n_samples = 100
        df = pd.DataFrame({
            "num1": np.random.randn(n_samples),
            "num2": np.random.randn(n_samples),
            "target": np.random.randint(0, 2, n_samples),
        })

        # 预处理
        preprocessor = DataPreprocessor()
        X = preprocessor.fit_transform(df.drop(columns=["target"]))
        feature_names = preprocessor.get_feature_names_out()

        # 特征选择，k=100 但只有 2 个特征
        feature_engineer = FeatureEngineer(top_k=100)

        with caplog.at_level(logging.INFO):
            X_sel, indices = feature_engineer.select_features(
                X, df["target"].values, feature_names
            )

        # 验证日志显示实际选择的数量
        assert "Selected 2 features" in caplog.text
        assert "requested 100" in caplog.text

        # 验证实际选择了所有可用特征
        assert X_sel.shape[1] == 2

    def test_pipeline_with_small_dataset_cv(self, caplog):
        """小数据集 Pipeline 自动降级 CV"""
        caplog.set_level(logging.WARNING)

        np.random.seed(42)
        # 30 条样本，类别不平衡
        n_samples = 30
        df = pd.DataFrame({
            "num1": np.random.randn(n_samples),
            "num2": np.random.randn(n_samples),
            "target": [0] * 20 + [1] * 8 + [2] * 2,
        })

        X = df.drop(columns=["target"]).values
        y = df["target"].values

        trainer = ModelTrainer(task="classification", cv_folds=5)

        with caplog.at_level(logging.WARNING):
            cv_results = trainer.cross_validate(X, y)

        # 验证降级
        assert "Adjusting" in caplog.text or "LeaveOneOut" in caplog.text
        assert cv_results["folds"] <= 2

    def test_pipeline_with_missing_values(self):
        """包含缺失值的 Pipeline"""
        np.random.seed(42)
        n_samples = 100
        df = pd.DataFrame({
            "num": [1.0, 2.0, None, 4.0, 5.0] * 20,
            "cat": ["A", "B", None, "A", "B"] * 20,
            "target": np.random.randint(0, 2, n_samples),
        })

        preprocessor = DataPreprocessor()
        X = preprocessor.fit_transform(df.drop(columns=["target"]))

        # 验证缺失值被填充
        assert not np.isnan(X).any()

    def test_pipeline_feature_importance_alignment(self):
        """特征重要性与特征名对齐"""
        np.random.seed(42)
        n_samples = 100
        df = pd.DataFrame({
            "num1": np.random.randn(n_samples),
            "num2": np.random.randn(n_samples),
            "num3": np.random.randn(n_samples),
            "target": np.random.randint(0, 2, n_samples),
        })

        # 预处理
        preprocessor = DataPreprocessor()
        X = preprocessor.fit_transform(df.drop(columns=["target"]))
        feature_names = preprocessor.get_feature_names_out()

        # 特征选择
        feature_engineer = FeatureEngineer(top_k=2)
        X_sel, indices = feature_engineer.select_features(X, df["target"].values, feature_names)
        selected_names = [feature_names[i] for i in indices]

        # 训练
        trainer = ModelTrainer(task="classification")
        trainer.train(X_sel, df["target"].values)

        # 获取特征重要性
        importance = trainer.get_feature_importance()

        # 验证对齐
        assert len(importance) == len(selected_names)
        assert len(importance) == X_sel.shape[1]


class TestPipelineWithInteractionFeatures:
    """交互特征 Pipeline 测试"""

    def test_pipeline_with_polynomial_features(self):
        """多项式特征 Pipeline"""
        np.random.seed(42)
        df = pd.DataFrame({
            "num1": [1.0, 2.0, 3.0, 4.0, 5.0],
            "num2": [10.0, 20.0, 30.0, 40.0, 50.0],
            "target": [0, 1, 0, 1, 0],
        })

        # 创建多项式特征
        df_with_poly = FeatureEngineer.create_polynomial_features(
            df.drop(columns=["target"]), ["num1", "num2"], degree=2
        )

        assert "num1^2" in df_with_poly.columns
        assert "num2^2" in df_with_poly.columns

        # 继续 Pipeline
        preprocessor = DataPreprocessor()
        X = preprocessor.fit_transform(df_with_poly)

        assert X.shape[1] == 4  # 2 original + 2 polynomial

    def test_pipeline_with_interaction_features(self):
        """交互特征 Pipeline"""
        df = pd.DataFrame({
            "num1": [1.0, 2.0, 3.0],
            "num2": [4.0, 5.0, 6.0],
            "num3": [7.0, 8.0, 9.0],
            "target": [0, 1, 0],
        })

        # 创建交互特征
        df_with_interact = FeatureEngineer.create_interaction_features(
            df.drop(columns=["target"]), ["num1", "num2", "num3"]
        )

        assert "num1_x_num2" in df_with_interact.columns
        assert "num1_x_num3" in df_with_interact.columns
        assert "num2_x_num3" in df_with_interact.columns


class TestPipelinePersistence:
    """Pipeline 持久化测试"""

    def test_model_save_and_load(self, tmp_path):
        """模型保存和加载"""
        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)

        # 训练并保存
        trainer = ModelTrainer(task="classification")
        trainer.train(X, y)

        model_path = tmp_path / "model.joblib"
        trainer.save(model_path)

        assert model_path.exists()

        # 加载并预测
        from src.models.predictor import Predictor
        predictor = Predictor(model_path)
        preds = predictor.predict(X)

        assert len(preds) == len(y)


class TestPipelineEdgeCases:
    """Pipeline 边界条件测试"""

    def test_pipeline_single_sample(self):
        """单样本 Pipeline"""
        df = pd.DataFrame({
            "num": [1.0],
            "cat": ["A"],
            "target": [0],
        })

        preprocessor = DataPreprocessor()
        X = preprocessor.fit_transform(df.drop(columns=["target"]))

        assert X.shape[0] == 1

    def test_pipeline_all_same_target(self):
        """所有目标值相同"""
        np.random.seed(42)
        n_samples = 50
        df = pd.DataFrame({
            "num": np.random.randn(n_samples),
            "target": [0] * n_samples,
        })

        preprocessor = DataPreprocessor()
        X = preprocessor.fit_transform(df.drop(columns=["target"]))
        y = df["target"].values

        trainer = ModelTrainer(task="classification")
        model = trainer.train(X, y)

        assert model is not None

    def test_pipeline_very_high_dimensional(self):
        """高维特征 Pipeline"""
        np.random.seed(42)
        n_samples = 100
        n_features = 500

        df = pd.DataFrame(
            np.random.randn(n_samples, n_features),
            columns=[f"feat_{i}" for i in range(n_features)]
        )
        df["target"] = np.random.randint(0, 2, n_samples)

        preprocessor = DataPreprocessor()
        X = preprocessor.fit_transform(df.drop(columns=["target"]))

        assert X.shape == (n_samples, n_features)

    def test_pipeline_with_aggregation_features(self):
        """聚合特征 Pipeline"""
        df = pd.DataFrame({
            "group": ["A", "A", "A", "B", "B", "B"],
            "value": [1, 2, 3, 4, 5, 6],
            "target": [0, 1, 0, 1, 0, 1],
        })

        # 创建聚合特征
        df_with_agg = FeatureEngineer.create_aggregation_features(
            df.drop(columns=["target"]),
            group_col="group",
            value_cols=["value"]
        )

        assert "value_group_mean" in df_with_agg.columns
        assert "value_group_std" in df_with_agg.columns


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
