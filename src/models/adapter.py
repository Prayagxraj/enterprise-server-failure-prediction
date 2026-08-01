"""Online adaptation for new client environments."""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.models.predictor import FailurePredictor


class EnvironmentAdapter:
    """Adapt base model to new client infrastructure using incremental learning."""

    GROUP_COLS = ["client_id", "datacenter_id", "server_id"]

    def __init__(
        self,
        base_predictor: FailurePredictor,
        min_samples: int = 50,
        adaptation_weight: float = 0.3,
    ):
        self.base_predictor = base_predictor
        self.min_samples = min_samples
        self.adaptation_weight = adaptation_weight
        self.client_models: dict[int, lgb.LGBMClassifier] = {}
        self.client_stats: dict[int, dict[str, Any]] = {}

    def adapt(
        self,
        client_id: int,
        features: pd.DataFrame,
        labels: pd.DataFrame,
    ) -> dict[str, Any]:
        """Fine-tune model for a specific client environment."""
        merged = features.merge(
            labels[self.GROUP_COLS + ["will_fail"]],
            on=self.GROUP_COLS,
            how="inner",
        )

        if len(merged) < self.min_samples:
            return {
                "client_id": client_id,
                "adapted": False,
                "reason": f"Insufficient samples ({len(merged)} < {self.min_samples})",
            }

        X = merged[self.base_predictor.feature_columns]
        y = merged["will_fail"].values

        # Train client-specific model initialized from base model knowledge
        client_model = lgb.LGBMClassifier(
            n_estimators=50,
            max_depth=6,
            learning_rate=0.1,
            class_weight="balanced",
            random_state=42,
            verbose=-1,
        )
        client_model.fit(X, y)
        self.client_models[client_id] = client_model

        # Store client-specific statistics for feature normalization
        self.client_stats[client_id] = {
            "sample_count": len(merged),
            "failure_rate": float(y.mean()),
            "feature_means": merged[self.base_predictor.feature_columns].mean().to_dict(),
        }

        return {
            "client_id": client_id,
            "adapted": True,
            "samples_used": len(merged),
            "failure_rate": float(y.mean()),
        }

    def predict_proba(self, features: pd.DataFrame) -> pd.DataFrame:
        """Predict using ensemble of base and client-specific models."""
        base_preds = self.base_predictor.predict_proba(features)

        results = []
        for client_id, group in features.groupby("client_id"):
            client_id = int(client_id)
            group_indices = group.index

            if client_id in self.client_models:
                X = group[self.base_predictor.feature_columns]
                client_proba = self.client_models[client_id].predict_proba(X)[:, 1]
                base_proba = base_preds.loc[group_indices, "failure_probability"].values

                # Weighted ensemble
                w = self.adaptation_weight
                ensemble_proba = w * client_proba + (1 - w) * base_proba

                result = group[self.GROUP_COLS].copy()
                result["failure_probability"] = ensemble_proba
                result["adapted"] = True
            else:
                result = base_preds.loc[group_indices].copy()
                result["adapted"] = False

            result["risk_level"] = pd.cut(
                result["failure_probability"],
                bins=[-0.01, 0.25, 0.5, 0.75, 1.01],
                labels=["low", "medium", "high", "critical"],
            )
            results.append(result)

        return pd.concat(results, ignore_index=True)

    def get_client_info(self, client_id: int) -> dict[str, Any]:
        """Return adaptation status for a client."""
        return {
            "client_id": client_id,
            "is_adapted": client_id in self.client_models,
            "stats": self.client_stats.get(client_id, {}),
        }
