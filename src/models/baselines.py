"""Baseline models for rigorous comparison."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class BaselineModel:
    """Common interface for baseline predictors."""

    name: str = "baseline"

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> BaselineModel:
        raise NotImplementedError

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    def evaluate(self, X: pd.DataFrame, y: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
        prob = self.predict_proba(X)
        pred = (prob >= threshold).astype(int)
        return {
            "f1": f1_score(y, pred, zero_division=0),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "roc_auc": roc_auc_score(y, prob) if len(np.unique(y)) > 1 else 0.0,
        }


class RuleBasedBaseline(BaselineModel):
    """Simple ops rule: alert on high memory + elevated stress."""

    name = "rule_based"

    def __init__(self):
        self._fitted = False

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> RuleBasedBaseline:
        self._fitted = True
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        mem = X.get("memory_usage_pct_last", pd.Series(0, index=X.index)).fillna(0)
        stress = X.get("resource_stress_score", pd.Series(0, index=X.index)).fillna(0)
        errors = X.get("error_log_count", pd.Series(0, index=X.index)).fillna(0)
        score = (
            (mem > 85).astype(float) * 0.4
            + (stress > 0.7).astype(float) * 0.3
            + (errors > 10).astype(float) * 0.3
        )
        return score.values.clip(0, 1)


class SklearnBaseline(BaselineModel):
    """Scikit-learn baseline with optional scaling."""

    def __init__(self, estimator: Any, name: str, scale: bool = True):
        self.name = name
        self.scale = scale
        self.model = (
            Pipeline([("scaler", StandardScaler()), ("clf", estimator)])
            if scale
            else estimator
        )
        self._feature_columns: list[str] = []

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> SklearnBaseline:
        self._feature_columns = list(X.columns)
        self.model.fit(X.values, y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        aligned = X.reindex(columns=self._feature_columns, fill_value=0.0)
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(aligned.values)[:, 1]
        if hasattr(self.model, "named_steps"):
            return self.model.predict_proba(aligned.values)[:, 1]
        raise RuntimeError("Model does not support predict_proba")


def get_default_baselines() -> list[BaselineModel]:
    """Return standard baseline model zoo."""
    return [
        RuleBasedBaseline(),
        SklearnBaseline(
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
            name="logistic_regression",
        ),
        SklearnBaseline(
            RandomForestClassifier(
                n_estimators=100,
                max_depth=8,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
            name="random_forest",
            scale=False,
        ),
    ]
