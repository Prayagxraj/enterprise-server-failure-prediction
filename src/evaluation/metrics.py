"""Evaluation metrics for downtime reduction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class DowntimeMetrics:
    """Metrics for evaluating downtime reduction."""

    total_servers: int
    predicted_failures: int
    actual_failures: int
    true_positives: int
    false_positives: int
    false_negatives: int
    downtime_reduction_pct: float
    mean_lead_time_hours: float
    meets_target: bool


class DowntimeEvaluator:
    """Evaluate how well predictions reduce server downtime."""

    GROUP_COLS = ["client_id", "datacenter_id", "server_id"]

    def __init__(
        self,
        target_reduction: float = 0.40,
        lead_time_hours: float = 6.0,
        avg_downtime_hours: float = 4.0,
    ):
        self.target_reduction = target_reduction
        self.lead_time_hours = lead_time_hours
        self.avg_downtime_hours = avg_downtime_hours

    def evaluate(
        self,
        predictions: pd.DataFrame,
        labels: pd.DataFrame,
        threshold: float = 0.5,
    ) -> DowntimeMetrics:
        """Compute downtime reduction metrics."""
        merged = predictions.merge(
            labels[self.GROUP_COLS + ["will_fail"]],
            on=self.GROUP_COLS,
        )

        y_true = merged["will_fail"].values
        y_pred = (merged["failure_probability"] >= threshold).astype(int)

        tp = int(((y_pred == 1) & (y_true == 1)).sum())
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        fn = int(((y_pred == 0) & (y_true == 1)).sum())

        total_failures = int(y_true.sum())
        predicted_failures = int(y_pred.sum())

        # Downtime reduction: failures caught early save avg_downtime - preventive_action_time
        preventive_action_hours = 0.5  # time to migrate/restart before failure
        saved_per_tp = self.avg_downtime_hours - preventive_action_hours
        unnecessary_preventive = fp * preventive_action_hours

        total_possible_downtime = total_failures * self.avg_downtime_hours
        if total_possible_downtime > 0:
            downtime_saved = tp * saved_per_tp - unnecessary_preventive
            reduction_pct = max(0, downtime_saved / total_possible_downtime)
        else:
            reduction_pct = 0.0

        return DowntimeMetrics(
            total_servers=len(merged),
            predicted_failures=predicted_failures,
            actual_failures=total_failures,
            true_positives=tp,
            false_positives=fp,
            false_negatives=fn,
            downtime_reduction_pct=reduction_pct,
            mean_lead_time_hours=self.lead_time_hours,
            meets_target=reduction_pct >= self.target_reduction,
        )

    def evaluate_by_client(
        self,
        predictions: pd.DataFrame,
        labels: pd.DataFrame,
        threshold: float = 0.5,
    ) -> dict[int, DowntimeMetrics]:
        """Evaluate downtime reduction per client."""
        results = {}
        for client_id in predictions["client_id"].unique():
            client_preds = predictions[predictions["client_id"] == client_id]
            client_labels = labels[labels["client_id"] == client_id]
            results[int(client_id)] = self.evaluate(client_preds, client_labels, threshold)
        return results

    @staticmethod
    def format_report(metrics: DowntimeMetrics) -> str:
        """Format metrics as human-readable report."""
        lines = [
            "=" * 60,
            "DOWNTIME REDUCTION EVALUATION",
            "=" * 60,
            f"Total servers evaluated:     {metrics.total_servers}",
            f"Actual failures:             {metrics.actual_failures}",
            f"Predicted at-risk servers:   {metrics.predicted_failures}",
            "",
            "Confusion Matrix:",
            f"  True Positives:  {metrics.true_positives}",
            f"  False Positives: {metrics.false_positives}",
            f"  False Negatives: {metrics.false_negatives}",
            "",
            f"Downtime reduction:          {metrics.downtime_reduction_pct:.1%}",
            f"Target reduction:            40.0%",
            f"Meets target:                {'YES' if metrics.meets_target else 'NO'}",
            f"Mean lead time:              {metrics.mean_lead_time_hours:.1f} hours",
            "=" * 60,
        ]
        return "\n".join(lines)

    @staticmethod
    def inference_latency_report(
        latencies: list[float],
        max_seconds: float = 5.0,
    ) -> dict[str, Any]:
        """Report inference latency statistics."""
        arr = np.array(latencies)
        return {
            "count": len(arr),
            "mean_seconds": float(arr.mean()),
            "max_seconds": float(arr.max()),
            "p95_seconds": float(np.percentile(arr, 95)),
            "p99_seconds": float(np.percentile(arr, 99)),
            "all_under_limit": bool(arr.max() < max_seconds),
            "limit_seconds": max_seconds,
        }
