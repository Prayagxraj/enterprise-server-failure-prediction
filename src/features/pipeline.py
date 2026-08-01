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

    def fit(self, data: dict[str, pd.DataFrame]) -> FeaturePipeline:
        """Fit all feature extractors on training data."""
        metrics = self.preprocessor.fit_transform(data["metrics"])
        self.text_extractor.fit(data["error_logs"], data["crash_logs"])
        self._fitted = True
        return self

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
        maint_features = self.maint_extractor.extract(data["maintenance"])

        result = ts_features.merge(text_features, on=self.GROUP_COLS, how="left")
        result = result.merge(maint_features, on=self.GROUP_COLS, how="left")

        # Add client-agnostic normalized features for cross-environment generalization
        for col in ["memory_usage_pct_last", "disk_io_mbps_last", "network_latency_ms_last"]:
            if col in result.columns:
                mean = result[col].mean()
                std = result[col].std() + 1e-6
                result[f"{col}_zscore"] = (result[col] - mean) / std

        return self._finalize_features(result)

    def fit_transform(self, data: dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Fit and transform in one step."""
        self.fit(data)
        result = self.transform(data)
        return self._finalize_features(result, fit_columns=True)

    @staticmethod
    def get_feature_columns(features: pd.DataFrame) -> list[str]:
        """Return model input columns (exclude identifiers)."""
        exclude = {"client_id", "datacenter_id", "server_id", "server_key", "timestamp"}
        return [c for c in features.columns if c not in exclude]
