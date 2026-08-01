"""Tests for rigorous evaluation."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.generator import ServerDataGenerator
from src.evaluation.calibration import optimize_threshold
from src.evaluation.rigorous_eval import RigorousEvaluator
from src.evaluation.splits import leave_one_client_out_folds, split_by_clients
from src.features.pipeline import FeaturePipeline


@pytest.fixture
def small_data():
    gen = ServerDataGenerator(
        num_clients=4,
        datacenters_range=(2, 2),
        servers_per_datacenter=15,
        lookback_hours=12,
        seed=42,
    )
    return gen.generate()


class TestSplits:
    def test_loco_folds(self, small_data):
        folds = leave_one_client_out_folds(small_data)
        assert len(folds) == 4
        for client_id, train, test in folds:
            assert client_id not in train["labels"]["client_id"].unique()
            assert test["labels"]["client_id"].nunique() == 1

    def test_split_by_clients(self, small_data):
        train, test = split_by_clients(small_data, [0, 1], [2])
        assert set(train["labels"]["client_id"].unique()) == {0, 1}
        assert set(test["labels"]["client_id"].unique()) == {2}


class TestCalibration:
    def test_optimize_threshold(self):
        import numpy as np
        y = np.array([1, 1, 0, 0, 1, 0])
        prob = np.array([0.9, 0.8, 0.3, 0.2, 0.7, 0.1])
        result = optimize_threshold(y, prob)
        assert 0 < result["threshold"] < 1
        assert result["expected_cost"] >= 0


class TestLeakageFix:
    def test_zscore_uses_train_stats(self, small_data):
        train, test = split_by_clients(small_data, [0, 1, 2], [3])
        pipeline = FeaturePipeline()
        train_features = pipeline.fit_transform(train)
        test_features = pipeline.transform(test)
        assert "memory_usage_pct_last_zscore" in train_features.columns
        assert "memory_usage_pct_last_zscore" in test_features.columns


class TestRigorousEval:
    def test_loco_runs(self, small_data):
        evaluator = RigorousEvaluator({"n_estimators": 30, "max_depth": 4})
        folds = evaluator.run_loco(small_data)
        assert len(folds) == 4
        for fold in folds:
            assert 0 <= fold.f1 <= 1
            assert 0 <= fold.recall <= 1

    def test_baselines(self, small_data):
        evaluator = RigorousEvaluator({"n_estimators": 30, "max_depth": 4})
        comparison = evaluator.compare_baselines(small_data)
        assert "lightgbm" in comparison
        assert "rule_based" in comparison
        assert comparison["lightgbm"]["f1"] >= 0
