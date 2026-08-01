"""Time-series feature extraction from server metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd


class TimeSeriesFeatureExtractor:
    """Extract rolling statistics and trend features from metrics."""

    METRIC_COLS = ["memory_usage_pct", "disk_io_mbps", "network_latency_ms"]
    GROUP_COLS = ["client_id", "datacenter_id", "server_id"]

    def __init__(self, rolling_windows: list[int] | None = None):
        self.rolling_windows = rolling_windows or [1, 6, 12, 24]

    def extract(self, metrics: pd.DataFrame) -> pd.DataFrame:
        """Compute per-server aggregated time-series features."""
        features_list = []

        for _, group in metrics.groupby(self.GROUP_COLS):
            group = group.sort_values("timestamp")
            row = {col: group[col].iloc[0] for col in self.GROUP_COLS}

            for metric in self.METRIC_COLS:
                if metric not in group.columns:
                    continue
                values = group[metric].values.astype(float)
                valid = values[~np.isnan(values)]

                row[f"{metric}_last"] = values[-1] if len(values) > 0 else 0.0
                row[f"{metric}_mean"] = np.nanmean(values) if len(values) > 0 else 0.0
                row[f"{metric}_std"] = np.nanstd(values) if len(valid) > 1 else 0.0
                row[f"{metric}_max"] = np.nanmax(values) if len(valid) > 0 else 0.0
                row[f"{metric}_min"] = np.nanmin(values) if len(valid) > 0 else 0.0
                row[f"{metric}_missing_pct"] = (
                    np.isnan(values).sum() / len(values) if len(values) > 0 else 0.0
                )

                if len(valid) >= 2:
                    row[f"{metric}_trend"] = valid[-1] - valid[0]
                    row[f"{metric}_slope"] = np.polyfit(
                        range(len(valid)), valid, 1
                    )[0]
                else:
                    row[f"{metric}_trend"] = 0.0
                    row[f"{metric}_slope"] = 0.0

                for window in self.rolling_windows:
                    w = min(window, len(values))
                    if w > 0:
                        tail = values[-w:]
                        row[f"{metric}_roll{window}_mean"] = np.nanmean(tail)
                        row[f"{metric}_roll{window}_max"] = np.nanmax(tail)
                    else:
                        row[f"{metric}_roll{window}_mean"] = 0.0
                        row[f"{metric}_roll{window}_max"] = 0.0

            # Cross-metric derived features
            mem = row.get("memory_usage_pct_last", 0)
            disk = row.get("disk_io_mbps_last", 0)
            lat = row.get("network_latency_ms_last", 0)
            row["resource_stress_score"] = (mem / 100) * 0.4 + min(disk / 1000, 1) * 0.3 + min(lat / 100, 1) * 0.3
            row["mem_disk_ratio"] = mem / (disk + 1e-6)

            features_list.append(row)

        return pd.DataFrame(features_list)
