"""Data preprocessing with missing-value robustness."""

from __future__ import annotations

import pandas as pd


class DataPreprocessor:
    """Handle missing logs (up to 25%) and normalize inputs."""

    METRIC_COLS = ["memory_usage_pct", "disk_io_mbps", "network_latency_ms"]

    def __init__(self, include_missing_indicators: bool = True):
        self.include_missing_indicators = include_missing_indicators
        self._metric_medians: dict[str, float] = {}

    def fit(self, metrics: pd.DataFrame) -> DataPreprocessor:
        """Compute imputation statistics from training data."""
        for col in self.METRIC_COLS:
            if col in metrics.columns:
                self._metric_medians[col] = metrics[col].median()
        return self

    def transform_metrics(self, metrics: pd.DataFrame) -> pd.DataFrame:
        """Impute missing values and add missingness indicators."""
        df = metrics.copy()
        for col in self.METRIC_COLS:
            if col not in df.columns:
                continue
            if self.include_missing_indicators:
                df[f"{col}_missing"] = df[col].isna().astype(int)
            median = self._metric_medians.get(col, df[col].median())
            df[col] = df[col].fillna(median)
        return df

    def fit_transform(self, metrics: pd.DataFrame) -> pd.DataFrame:
        """Fit and transform in one step."""
        return self.fit(metrics).transform_metrics(metrics)

    @staticmethod
    def aggregate_logs(
        logs: pd.DataFrame,
        group_cols: list[str],
        count_col: str = "log_count",
    ) -> pd.DataFrame:
        """Aggregate log entries per server."""
        if logs.empty:
            return pd.DataFrame(columns=group_cols + [count_col])
        return (
            logs.groupby(group_cols)
            .size()
            .reset_index(name=count_col)
        )

    @staticmethod
    def merge_log_text(logs: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
        """Concatenate log messages per server for text feature extraction."""
        if logs.empty:
            return pd.DataFrame(columns=group_cols + ["combined_text"])
        return (
            logs.groupby(group_cols)["message"]
            .apply(lambda x: " ".join(x.astype(str)))
            .reset_index(name="combined_text")
        )
