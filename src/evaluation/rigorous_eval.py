"""Rigorous evaluation: LOCO, baselines, ablations, calibration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.calibration import calibration_metrics, optimize_threshold
from src.evaluation.metrics import DowntimeEvaluator
from src.evaluation.splits import leave_one_client_out_folds, train_val_split_by_client
from src.features.pipeline import FeaturePipeline
from src.models.baselines import BaselineModel, get_default_baselines
from src.models.predictor import FailurePredictor


@dataclass
class FoldResult:
    """Metrics for one LOCO fold."""

    held_out_client: int
    f1: float
    precision: float
    recall: float
    roc_auc: float
    downtime_reduction_pct: float
    threshold: float
    brier_score: float


@dataclass
class RigorousEvalReport:
    """Complete rigorous evaluation report."""

    loco_folds: list[FoldResult] = field(default_factory=list)
    baseline_comparison: dict[str, dict[str, float]] = field(default_factory=dict)
    ablation_results: dict[str, dict[str, float]] = field(default_factory=dict)
    optimal_threshold: float = 0.5
    summary: dict[str, float] = field(default_factory=dict)


class RigorousEvaluator:
    """Senior-level evaluation protocol with LOCO and baselines."""

    GROUP_COLS = ["client_id", "datacenter_id", "server_id"]

    def __init__(self, model_params: dict[str, Any] | None = None):
        self.model_params = model_params or {}
        self.downtime_eval = DowntimeEvaluator()

    def _prepare_xy(
        self,
        features: pd.DataFrame,
        labels: pd.DataFrame,
        feature_columns: list[str],
    ) -> tuple[pd.DataFrame, np.ndarray]:
        merged = features.merge(
            labels[self.GROUP_COLS + ["will_fail"]],
            on=self.GROUP_COLS,
        )
        return merged[feature_columns], merged["will_fail"].values

    def _evaluate_fold(
        self,
        predictor: FailurePredictor,
        features: pd.DataFrame,
        labels: pd.DataFrame,
        feature_columns: list[str],
        threshold: float,
        client_id: int,
    ) -> FoldResult:
        preds = predictor.predict_proba(features)
        metrics = FailurePredictor.evaluate_predictions(preds, labels, threshold)
        downtime = self.downtime_eval.evaluate(preds, labels, threshold)

        merged = preds.merge(labels[self.GROUP_COLS + ["will_fail"]], on=self.GROUP_COLS)
        cal = calibration_metrics(
            merged["will_fail"].values,
            merged["failure_probability"].values,
        )

        return FoldResult(
            held_out_client=client_id,
            f1=metrics["f1"],
            precision=metrics["precision"],
            recall=metrics["recall"],
            roc_auc=metrics["roc_auc"],
            downtime_reduction_pct=downtime.downtime_reduction_pct,
            threshold=threshold,
            brier_score=cal["brier_score"],
        )

    def run_loco(
        self,
        data: dict[str, pd.DataFrame],
        ablation: str | None = None,
    ) -> list[FoldResult]:
        """Leave-one-client-out cross-validation."""
        folds = leave_one_client_out_folds(data)
        results = []

        for client_id, train_data, test_data in folds:
            train_data = self._apply_ablation(train_data, ablation)
            test_data = self._apply_ablation(test_data, ablation)

            pipeline = FeaturePipeline()
            train_features = pipeline.fit_transform(train_data)
            feature_cols = FeaturePipeline.get_feature_columns(train_features)

            train_sub, val_sub = train_val_split_by_client(train_data, val_fraction=0.2)
            val_features = pipeline.transform(val_sub)

            predictor = FailurePredictor(self.model_params)
            predictor.train(train_features, train_data["labels"], feature_cols)

            X_val, y_val = self._prepare_xy(val_features, val_sub["labels"], feature_cols)
            val_preds = predictor.predict_proba(val_features)
            val_prob = val_preds["failure_probability"].values
            threshold_info = optimize_threshold(y_val, val_prob)

            test_features = pipeline.transform(test_data)
            results.append(
                self._evaluate_fold(
                    predictor,
                    test_features,
                    test_data["labels"],
                    feature_cols,
                    threshold_info["threshold"],
                    client_id,
                )
            )

        return results

    def compare_baselines(
        self,
        data: dict[str, pd.DataFrame],
    ) -> dict[str, dict[str, float]]:
        """Compare LightGBM vs baselines on LOCO-averaged test performance."""
        folds = leave_one_client_out_folds(data)
        scores: dict[str, list[dict[str, float]]] = {"lightgbm": []}

        for baseline in get_default_baselines():
            scores[baseline.name] = []

        for _, train_data, test_data in folds:
            pipeline = FeaturePipeline()
            train_features = pipeline.fit_transform(train_data)
            test_features = pipeline.transform(test_data)
            feature_cols = FeaturePipeline.get_feature_columns(train_features)

            X_train, y_train = self._prepare_xy(
                train_features, train_data["labels"], feature_cols
            )
            X_test, y_test = self._prepare_xy(
                test_features, test_data["labels"], feature_cols
            )

            lgbm = FailurePredictor(self.model_params)
            lgbm.train(train_features, train_data["labels"], feature_cols)
            lgbm_scores = lgbm.evaluate_predictions(
                lgbm.predict_proba(test_features), test_data["labels"]
            )
            scores["lightgbm"].append({k: lgbm_scores[k] for k in ["f1", "precision", "recall", "roc_auc"]})

            for baseline in get_default_baselines():
                model = baseline.fit(X_train, y_train)
                scores[baseline.name].append(model.evaluate(X_test, y_test))

        return {
            name: {
                metric: float(np.mean([s[metric] for s in fold_scores]))
                for metric in ["f1", "precision", "recall", "roc_auc"]
            }
            for name, fold_scores in scores.items()
        }

    def run_ablations(self, data: dict[str, pd.DataFrame]) -> dict[str, dict[str, float]]:
        """Measure impact of removing feature groups."""
        ablations = {
            "full_model": None,
            "no_text_logs": "no_text",
            "no_maintenance": "no_maint",
            "metrics_only": "metrics_only",
        }
        results = {}
        for name, ablation in ablations.items():
            folds = self.run_loco(data, ablation=ablation)
            results[name] = {
                "f1_mean": float(np.mean([f.f1 for f in folds])),
                "f1_std": float(np.std([f.f1 for f in folds])),
                "recall_mean": float(np.mean([f.recall for f in folds])),
                "roc_auc_mean": float(np.mean([f.roc_auc for f in folds])),
            }
        return results

    @staticmethod
    def _apply_ablation(
        data: dict[str, pd.DataFrame],
        ablation: str | None,
    ) -> dict[str, pd.DataFrame]:
        """Remove feature sources for ablation study."""
        result = {k: v.copy() for k, v in data.items()}
        if ablation == "no_text":
            result["error_logs"] = result["error_logs"].iloc[0:0].copy()
            result["crash_logs"] = result["crash_logs"].iloc[0:0].copy()
        elif ablation == "no_maint":
            result["maintenance"] = result["maintenance"].iloc[0:0].copy()
        elif ablation == "metrics_only":
            result["error_logs"] = result["error_logs"].iloc[0:0].copy()
            result["crash_logs"] = result["crash_logs"].iloc[0:0].copy()
            result["maintenance"] = result["maintenance"].iloc[0:0].copy()
        return result

    def full_report(self, data: dict[str, pd.DataFrame]) -> RigorousEvalReport:
        """Run complete rigorous evaluation suite."""
        loco_folds = self.run_loco(data)
        baselines = self.compare_baselines(data)
        ablations = self.run_ablations(data)

        summary = {
            "loco_f1_mean": float(np.mean([f.f1 for f in loco_folds])),
            "loco_f1_std": float(np.std([f.f1 for f in loco_folds])),
            "loco_recall_mean": float(np.mean([f.recall for f in loco_folds])),
            "loco_roc_auc_mean": float(np.mean([f.roc_auc for f in loco_folds])),
            "loco_downtime_reduction_mean": float(
                np.mean([f.downtime_reduction_pct for f in loco_folds])
            ),
            "loco_brier_mean": float(np.mean([f.brier_score for f in loco_folds])),
            "optimal_threshold_mean": float(np.mean([f.threshold for f in loco_folds])),
        }

        return RigorousEvalReport(
            loco_folds=loco_folds,
            baseline_comparison=baselines,
            ablation_results=ablations,
            optimal_threshold=summary["optimal_threshold_mean"],
            summary=summary,
        )

    @staticmethod
    def format_report(report: RigorousEvalReport) -> str:
        """Format report for CLI / documentation."""
        lines = [
            "=" * 70,
            "RIGOROUS EVALUATION REPORT (Leave-One-Client-Out)",
            "=" * 70,
            "",
            "Summary (held-out clients):",
            f"  F1:                 {report.summary['loco_f1_mean']:.3f} ± {report.summary['loco_f1_std']:.3f}",
            f"  Recall:             {report.summary['loco_recall_mean']:.3f}",
            f"  ROC-AUC:            {report.summary['loco_roc_auc_mean']:.3f}",
            f"  Downtime reduction: {report.summary['loco_downtime_reduction_mean']:.1%}",
            f"  Brier score:        {report.summary['loco_brier_mean']:.4f}",
            f"  Avg threshold:      {report.summary['optimal_threshold_mean']:.3f}",
            "",
            "Per-client LOCO results:",
        ]
        for fold in report.loco_folds:
            lines.append(
                f"  Client {fold.held_out_client}: F1={fold.f1:.3f} "
                f"Recall={fold.recall:.3f} AUC={fold.roc_auc:.3f} "
                f"Downtime↓={fold.downtime_reduction_pct:.1%}"
            )

        lines.extend(["", "Baseline comparison (LOCO mean):", ""])
        for name, metrics in report.baseline_comparison.items():
            lines.append(
                f"  {name:22s} F1={metrics['f1']:.3f}  "
                f"Recall={metrics['recall']:.3f}  AUC={metrics['roc_auc']:.3f}"
            )

        lines.extend(["", "Ablation study (LOCO F1 mean):", ""])
        full_f1 = report.ablation_results.get("full_model", {}).get("f1_mean", 0)
        for name, metrics in report.ablation_results.items():
            delta = metrics["f1_mean"] - full_f1 if name != "full_model" else 0
            delta_str = f" ({delta:+.3f})" if name != "full_model" else " (baseline)"
            lines.append(
                f"  {name:22s} F1={metrics['f1_mean']:.3f} ± {metrics['f1_std']:.3f}{delta_str}"
            )

        lines.append("=" * 70)
        return "\n".join(lines)
