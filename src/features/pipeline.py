"""Unified feature pipeline combining all feature extractors."""

from __future__ import annotations

import pandas as pd

from src.data.preprocessor import DataPreprocessor
from src.features.maintenance import MaintenanceFeatureExtractor
from src.features.text_logs import TextLogFeatureExtractor
from src.features.timeseries import TimeSeriesFeatureExtractor


class FeaturePipeline:
    """End-to-end feature engineering pipeline."""

    GROUP_COLS = ["client_id", "datacenter_id", "server_id"]

    def __init__(
        self,
        rolling_windows: list[int] | None = None,
        text_max_features: int = 500,
        include_missing_indicators: bool = True,
    ):
        self.preprocessor = DataPreprocessor(include_missing_indicators)
        self.ts_extractor = TimeSeriesFeatureExtractor(rolling_windows)
        self.text_extractor = TextLogFeatureExtractor(text_max_features)
        self.maint_extractor = MaintenanceFeatureExtractor()
        self._fitted = False
        self._output_columns: list[str] = []
        self._zscore_stats: dict[str, dict[str, float]] = {}
        self._reference_time: pd.Timestamp | None = None

    def fit(self, data: dict[str, pd.DataFrame]) -> FeaturePipeline:
        """Fit all feature extractors on training data."""
        metrics = self.preprocessor.fit_transform(data["metrics"])
        self.text_extractor.fit(data["error_logs"], data["crash_logs"])
        if not data["labels"].empty:
            self._reference_time = pd.Timestamp(data["labels"]["timestamp"].max())
        elif not data["metrics"].empty:
            self._reference_time = pd.Timestamp(data["metrics"]["timestamp"].max())
        self._fitted = True
        return self

    def _apply_zscore(self, result: pd.DataFrame, fit_stats: bool = False) -> pd.DataFrame:
        """Apply train-fitted z-score normalization to avoid leakage."""
        zscore_cols = [
            "memory_usage_pct_last",
            "disk_io_mbps_last",
            "network_latency_ms_last",
        ]
        for col in zscore_cols:
            if col not in result.columns:
                continue
            if fit_stats:
                self._zscore_stats[col] = {
                    "mean": float(result[col].mean()),
                    "std": float(result[col].std() + 1e-6),
                }
            stats = self._zscore_stats.get(col)
            if stats:
                result[f"{col}_zscore"] = (result[col] - stats["mean"]) / stats["std"]
        return result

    def _finalize_features(self, result: pd.DataFrame, fit_columns: bool = False) -> pd.DataFrame:
        """Ensure consistent feature columns across train and inference."""
        id_cols = result[self.GROUP_COLS].copy()
        numeric_cols = [c for c in result.columns if c not in self.GROUP_COLS]
        numeric = result[numeric_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        result = pd.concat([id_cols, numeric], axis=1)
        if fit_columns:
            self._output_columns = numeric_cols
        elif self._output_columns:
            missing = {
                col: 0.0
                for col in self._output_columns
                if col not in result.columns
            }
            if missing:
                result = pd.concat(
                    [result, pd.DataFrame(missing, index=result.index)],
                    axis=1,
                )
            result = result[self.GROUP_COLS + self._output_columns]
        return result

    def transform(self, data: dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Transform raw data into feature matrix."""
        if not self._fitted:
            raise RuntimeError("FeaturePipeline must be fitted before transform.")

        metrics = self.preprocessor.transform_metrics(data["metrics"])
        ts_features = self.ts_extractor.extract(metrics)
        text_features = self.text_extractor.transform(
            data["error_logs"], data["crash_logs"]
        )
        maint_features = self.maint_extractor.extract(
            data["maintenance"], reference_time=self._reference_time
        )

        result = ts_features.merge(text_features, on=self.GROUP_COLS, how="left")
        result = result.merge(maint_features, on=self.GROUP_COLS, how="left")
        result = self._apply_zscore(result)

        return self._finalize_features(result)

    def fit_transform(self, data: dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Fit and transform in one step."""
        self.fit(data)
        metrics = self.preprocessor.transform_metrics(data["metrics"])
        ts_features = self.ts_extractor.extract(metrics)
        text_features = self.text_extractor.transform(
            data["error_logs"], data["crash_logs"]
        )
        maint_features = self.maint_extractor.extract(
            data["maintenance"], reference_time=self._reference_time
        )
        result = ts_features.merge(text_features, on=self.GROUP_COLS, how="left")
        result = result.merge(maint_features, on=self.GROUP_COLS, how="left")
        result = self._apply_zscore(result, fit_stats=True)
        return self._finalize_features(result, fit_columns=True)

    @staticmethod
    def get_feature_columns(features: pd.DataFrame) -> list[str]:
        """Return model input columns (exclude identifiers)."""
        exclude = {"client_id", "datacenter_id", "server_id", "server_key", "timestamp"}
        return [c for c in features.columns if c not in exclude]
