"""End-to-end training and inference pipeline."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.config import load_config
from src.data.generator import ServerDataGenerator
from src.data.loader import DataLoader
from src.evaluation.metrics import DowntimeEvaluator
from src.features.pipeline import FeaturePipeline
from src.models.adapter import EnvironmentAdapter
from src.models.predictor import FailurePredictor


class ServerFailurePipeline:
    """Complete pipeline for training, adaptation, and inference."""

    def __init__(self, config_path: str | Path | None = None):
        self.config = load_config(config_path)
        self.feature_pipeline = FeaturePipeline(
            rolling_windows=self.config["features"]["rolling_windows"],
            text_max_features=self.config["features"]["text_max_features"],
            include_missing_indicators=self.config["features"]["include_missing_indicators"],
        )
        self.predictor = FailurePredictor(self.config["model"])
        self.adapter: EnvironmentAdapter | None = None
        self._trained = False

    def generate_data(self, **kwargs) -> dict[str, pd.DataFrame]:
        """Generate synthetic training data."""
        cfg = self.config["data"]
        generator = ServerDataGenerator(
            num_clients=kwargs.get("num_clients", cfg["num_clients"]),
            datacenters_range=tuple(cfg["datacenters_per_client"]),
            servers_per_datacenter=kwargs.get("servers_per_datacenter", 50),
            lookback_hours=cfg["lookback_hours"],
            missing_rate=cfg["missing_log_rate"],
        )
        return generator.generate()

    def train(self, data: dict[str, pd.DataFrame]) -> dict[str, Any]:
        """Train the full pipeline on provided data."""
        features = self.feature_pipeline.fit_transform(data)
        feature_cols = FeaturePipeline.get_feature_columns(features)

        metrics = self.predictor.train(features, data["labels"], feature_cols)
        self._trained = True

        if self.config["adaptation"]["enabled"]:
            self.adapter = EnvironmentAdapter(
                self.predictor,
                min_samples=self.config["adaptation"]["min_samples_for_adaptation"],
                adaptation_weight=self.config["adaptation"]["adaptation_weight"],
            )

        return {"training_metrics": metrics, "num_features": len(feature_cols)}

    def adapt_to_clients(self, data: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
        """Adapt model to each client environment."""
        if self.adapter is None:
            raise RuntimeError("Adaptation is not enabled or model not trained.")

        features = self.feature_pipeline.transform(data)
        results = []
        for client_id in data["labels"]["client_id"].unique():
            client_data = DataLoader.filter_by_client(data, int(client_id))
            client_features = self.feature_pipeline.transform(client_data)
            result = self.adapter.adapt(int(client_id), client_features, client_data["labels"])
            results.append(result)
        return results

    def predict(self, data: dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Run inference on server data."""
        if not self._trained:
            raise RuntimeError("Pipeline must be trained before prediction.")

        features = self.feature_pipeline.transform(data)
        if self.adapter is not None and self.adapter.client_models:
            return self.adapter.predict_proba(features)
        return self.predictor.predict_proba(features)

    def predict_server(
        self,
        data: dict[str, pd.DataFrame],
        client_id: int,
        datacenter_id: int,
        server_id: int,
    ) -> dict[str, Any]:
        """Predict failure for a single server."""
        server_data = {
            key: df[
                (df["client_id"] == client_id)
                & (df["datacenter_id"] == datacenter_id)
                & (df["server_id"] == server_id)
            ]
            for key, df in data.items()
            if "client_id" in df.columns
        }
        server_data["labels"] = data["labels"][
            (data["labels"]["client_id"] == client_id)
            & (data["labels"]["datacenter_id"] == datacenter_id)
            & (data["labels"]["server_id"] == server_id)
        ]

        features = self.feature_pipeline.transform(server_data)
        max_seconds = self.config["inference"]["max_prediction_seconds"]
        return self.predictor.predict_single_server(features, max_seconds)

    def evaluate(self, data: dict[str, pd.DataFrame]) -> dict[str, Any]:
        """Full evaluation including downtime reduction and latency."""
        predictions = self.predict(data)
        threshold = self.config["inference"]["risk_threshold"]

        model_metrics = FailurePredictor.evaluate_predictions(
            predictions, data["labels"], threshold
        )

        evaluator = DowntimeEvaluator(
            target_reduction=self.config["evaluation"]["target_downtime_reduction"],
            lead_time_hours=self.config["evaluation"]["lead_time_hours"],
        )
        downtime_metrics = evaluator.evaluate(predictions, data["labels"], threshold)

        # Measure inference latency on sample servers
        latencies = []
        sample = data["labels"].head(20)
        for _, row in sample.iterrows():
            start = time.perf_counter()
            self.predict_server(
                data,
                int(row["client_id"]),
                int(row["datacenter_id"]),
                int(row["server_id"]),
            )
            latencies.append(time.perf_counter() - start)

        latency_report = DowntimeEvaluator.inference_latency_report(
            latencies,
            self.config["inference"]["max_prediction_seconds"],
        )

        return {
            "model_metrics": model_metrics,
            "downtime_metrics": downtime_metrics,
            "downtime_report": DowntimeEvaluator.format_report(downtime_metrics),
            "latency_report": latency_report,
            "feature_importance": self.predictor.get_feature_importance().to_dict(),
        }

    def save(self, path: str | Path) -> None:
        """Save complete pipeline state."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.predictor.save(path / "model")
        joblib.dump(self.feature_pipeline, path / "feature_pipeline.joblib")
        if self.adapter is not None:
            joblib.dump(self.adapter, path / "adapter.joblib")

    def load(self, path: str | Path) -> ServerFailurePipeline:
        """Load pipeline from disk."""
        path = Path(path)
        self.predictor.load(path / "model")
        self.feature_pipeline = joblib.load(path / "feature_pipeline.joblib")
        adapter_path = path / "adapter.joblib"
        if adapter_path.exists():
            self.adapter = joblib.load(adapter_path)
        self._trained = True
        return self
