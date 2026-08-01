"""LightGBM-based failure prediction model."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


class FailurePredictor:
    """Predict server failures using gradient boosted trees."""

    GROUP_COLS = ["client_id", "datacenter_id", "server_id"]

    def __init__(self, model_params: dict[str, Any] | None = None):
        default_params = {
            "n_estimators": 200,
            "max_depth": 8,
            "learning_rate": 0.05,
            "num_leaves": 64,
            "min_child_samples": 20,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "class_weight": "balanced",
            "random_state": 42,
            "verbose": -1,
        }
        self.model_params = {**default_params, **(model_params or {})}
        self.model: lgb.LGBMClassifier | None = None
        self.feature_columns: list[str] = []
        self.training_metrics: dict[str, float] = {}

    def train(
        self,
        features: pd.DataFrame,
        labels: pd.DataFrame,
        feature_columns: list[str],
    ) -> dict[str, float]:
        """Train the failure prediction model."""
        self.feature_columns = feature_columns

        merged = features.merge(
            labels[self.GROUP_COLS + ["will_fail"]],
            on=self.GROUP_COLS,
            how="inner",
        )
        X = merged[feature_columns]
        y = merged["will_fail"].values

        self.model = lgb.LGBMClassifier(**self.model_params)
        self.model.fit(X, y)

        y_pred = self.model.predict(X)
        y_prob = self.model.predict_proba(X)[:, 1]

        self.training_metrics = {
            "f1": f1_score(y, y_pred, zero_division=0),
            "precision": precision_score(y, y_pred, zero_division=0),
            "recall": recall_score(y, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y, y_prob) if len(np.unique(y)) > 1 else 0.0,
        }
        return self.training_metrics

    def predict_proba(self, features: pd.DataFrame) -> pd.DataFrame:
        """Return failure probability for each server."""
        if self.model is None:
            raise RuntimeError("Model must be trained before prediction.")

        aligned = features.copy()
        for col in self.feature_columns:
            if col not in aligned.columns:
                aligned[col] = 0.0
        X = aligned[self.feature_columns]
        probas = self.model.predict_proba(X)[:, 1]

        result = features[self.GROUP_COLS].copy()
        result["failure_probability"] = probas
        result["risk_level"] = pd.cut(
            probas,
            bins=[-0.01, 0.25, 0.5, 0.75, 1.01],
            labels=["low", "medium", "high", "critical"],
        )
        return result

    def predict_single_server(
        self,
        features: pd.DataFrame,
        max_seconds: float = 5.0,
    ) -> dict[str, Any]:
        """Predict for a single server with latency constraint."""
        start = time.perf_counter()
        result = self.predict_proba(features)
        elapsed = time.perf_counter() - start

        if elapsed > max_seconds:
            raise TimeoutError(
                f"Prediction took {elapsed:.2f}s, exceeds {max_seconds}s limit."
            )

        row = result.iloc[0]
        return {
            "client_id": int(row["client_id"]),
            "datacenter_id": int(row["datacenter_id"]),
            "server_id": int(row["server_id"]),
            "failure_probability": float(row["failure_probability"]),
            "risk_level": str(row["risk_level"]),
            "prediction_time_seconds": elapsed,
        }

    def get_feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """Return top feature importances."""
        if self.model is None:
            raise RuntimeError("Model must be trained first.")
        importance = self.model.feature_importances_
        df = pd.DataFrame(
            {"feature": self.feature_columns, "importance": importance}
        ).sort_values("importance", ascending=False)
        return df.head(top_n)

    def save(self, path: str | Path) -> None:
        """Save model and metadata."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, path / "model.joblib")
        joblib.dump(
            {"feature_columns": self.feature_columns, "params": self.model_params},
            path / "metadata.joblib",
        )

    def load(self, path: str | Path) -> FailurePredictor:
        """Load model and metadata."""
        path = Path(path)
        self.model = joblib.load(path / "model.joblib")
        metadata = joblib.load(path / "metadata.joblib")
        self.feature_columns = metadata["feature_columns"]
        self.model_params = metadata["params"]
        return self

    @staticmethod
    def evaluate_predictions(
        predictions: pd.DataFrame,
        labels: pd.DataFrame,
        threshold: float = 0.5,
    ) -> dict[str, Any]:
        """Evaluate model predictions against ground truth."""
        merged = predictions.merge(
            labels[FailurePredictor.GROUP_COLS + ["will_fail"]],
            on=FailurePredictor.GROUP_COLS,
        )
        y_true = merged["will_fail"].values
        y_pred = (merged["failure_probability"] >= threshold).astype(int)
        y_prob = merged["failure_probability"].values

        metrics = {
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.0,
        }
        metrics["report"] = classification_report(y_true, y_pred, zero_division=0)
        return metrics
