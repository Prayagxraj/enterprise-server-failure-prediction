"""Calibration and cost-sensitive threshold optimization."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import brier_score_loss, f1_score


def expected_cost(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    cost_fn: float = 4.0,
    cost_fp: float = 0.5,
) -> float:
    """Compute expected operational cost for a threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    fn = ((y_pred == 0) & (y_true == 1)).sum()
    fp = ((y_pred == 1) & (y_true == 0)).sum()
    return float(fn * cost_fn + fp * cost_fp)


def optimize_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cost_fn: float = 4.0,
    cost_fp: float = 0.5,
    grid_size: int = 101,
) -> dict[str, float]:
    """Find threshold minimizing expected downtime cost on validation set."""
    thresholds = np.linspace(0.01, 0.99, grid_size)
    best = {"threshold": 0.5, "expected_cost": float("inf"), "f1": 0.0}

    for t in thresholds:
        cost = expected_cost(y_true, y_prob, t, cost_fn, cost_fp)
        f1 = f1_score(y_true, (y_prob >= t).astype(int), zero_division=0)
        if cost < best["expected_cost"]:
            best = {"threshold": float(t), "expected_cost": cost, "f1": float(f1)}

    return best


def calibration_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Return calibration diagnostics."""
    if len(np.unique(y_true)) < 2:
        return {"brier_score": 0.0, "mean_predicted_prob": float(y_prob.mean())}

    bins = np.linspace(0, 1, 11)
    bin_ids = np.digitize(y_prob, bins) - 1
    ece = 0.0
    for b in range(len(bins) - 1):
        mask = bin_ids == b
        if mask.sum() == 0:
            continue
        ece += abs(y_prob[mask].mean() - y_true[mask].mean()) * (mask.sum() / len(y_true))

    return {
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "expected_calibration_error": float(ece),
        "mean_predicted_prob": float(y_prob.mean()),
        "actual_failure_rate": float(y_true.mean()),
    }
