"""Tests for server failure prediction system."""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.generator import ServerDataGenerator
from src.data.loader import DataLoader
from src.data.preprocessor import DataPreprocessor
from src.evaluation.metrics import DowntimeEvaluator
from src.features.pipeline import FeaturePipeline
from src.models.predictor import FailurePredictor
from src.pipeline import ServerFailurePipeline


@pytest.fixture
def sample_data():
    """Generate small dataset for testing."""
    gen = ServerDataGenerator(
        num_clients=2,
        datacenters_range=(2, 3),
        servers_per_datacenter=10,
        lookback_hours=12,
        missing_rate=0.25,
        seed=42,
    )
    return gen.generate()


class TestDataGenerator:
    def test_generates_all_keys(self, sample_data):
        assert set(sample_data.keys()) == DataLoader.REQUIRED_KEYS

    def test_missing_rate(self, sample_data):
        metrics = sample_data["metrics"]
        missing = metrics[["memory_usage_pct", "disk_io_mbps", "network_latency_ms"]].isna().mean().mean()
        assert 0.15 <= missing <= 0.35

    def test_has_failures(self, sample_data):
        assert sample_data["labels"]["will_fail"].sum() > 0


class TestFeaturePipeline:
    def test_fit_transform(self, sample_data):
        pipeline = FeaturePipeline(rolling_windows=[1, 6], text_max_features=50)
        features = pipeline.fit_transform(sample_data)
        assert len(features) == len(sample_data["labels"])
        assert len(FeaturePipeline.get_feature_columns(features)) > 10

    def test_handles_missing_data(self, sample_data):
        pipeline = FeaturePipeline()
        features = pipeline.fit_transform(sample_data)
        assert not features.isna().any().any()


class TestFailurePredictor:
    def test_train_and_predict(self, sample_data):
        fp = FeaturePipeline(text_max_features=50)
        features = fp.fit_transform(sample_data)
        cols = FeaturePipeline.get_feature_columns(features)

        predictor = FailurePredictor({"n_estimators": 50, "max_depth": 4})
        metrics = predictor.train(features, sample_data["labels"], cols)
        assert "f1" in metrics
        assert metrics["f1"] >= 0

        preds = predictor.predict_proba(features)
        assert "failure_probability" in preds.columns
        assert len(preds) == len(features)

    def test_single_server_latency(self, sample_data):
        fp = FeaturePipeline(text_max_features=50)
        features = fp.fit_transform(sample_data)
        cols = FeaturePipeline.get_feature_columns(features)

        predictor = FailurePredictor({"n_estimators": 50})
        predictor.train(features, sample_data["labels"], cols)

        single = features.iloc[[0]]
        start = time.perf_counter()
        result = predictor.predict_single_server(single, max_seconds=5.0)
        elapsed = time.perf_counter() - start

        assert elapsed < 5.0
        assert "failure_probability" in result


class TestDowntimeEvaluator:
    def test_evaluate(self, sample_data):
        fp = FeaturePipeline(text_max_features=50)
        features = fp.fit_transform(sample_data)
        cols = FeaturePipeline.get_feature_columns(features)

        predictor = FailurePredictor({"n_estimators": 50})
        predictor.train(features, sample_data["labels"], cols)
        preds = predictor.predict_proba(features)

        evaluator = DowntimeEvaluator(target_reduction=0.40)
        metrics = evaluator.evaluate(preds, sample_data["labels"])
        assert metrics.total_servers > 0
        assert 0 <= metrics.downtime_reduction_pct <= 1.0


class TestFullPipeline:
    def test_end_to_end(self, sample_data):
        pipeline = ServerFailurePipeline()
        result = pipeline.train(sample_data)
        assert result["num_features"] > 0

        predictions = pipeline.predict(sample_data)
        assert len(predictions) == len(sample_data["labels"])

        eval_result = pipeline.evaluate(sample_data)
        assert "downtime_report" in eval_result
        assert eval_result["latency_report"]["all_under_limit"]

    def test_save_and_load(self, sample_data, tmp_path):
        pipeline = ServerFailurePipeline()
        pipeline.train(sample_data)

        save_path = tmp_path / "model"
        pipeline.save(save_path)

        loaded = ServerFailurePipeline()
        loaded.load(save_path)
        preds = loaded.predict(sample_data)
        assert len(preds) == len(sample_data["labels"])

    def test_client_adaptation(self, sample_data):
        pipeline = ServerFailurePipeline()
        pipeline.train(sample_data)
        results = pipeline.adapt_to_clients(sample_data)
        assert len(results) == sample_data["labels"]["client_id"].nunique()
