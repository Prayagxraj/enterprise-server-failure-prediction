"""Maintenance record feature extraction."""

from __future__ import annotations

import pandas as pd


class MaintenanceFeatureExtractor:
    """Extract features from historical maintenance records."""

    GROUP_COLS = ["client_id", "datacenter_id", "server_id"]
    MAINTENANCE_TYPES = [
        "scheduled_patch",
        "hardware_replacement",
        "emergency_repair",
        "firmware_update",
        "capacity_upgrade",
        "network_maintenance",
    ]

    def extract(
        self,
        maintenance: pd.DataFrame,
        reference_time: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """Compute maintenance-based features per server."""
        if maintenance.empty:
            return pd.DataFrame(
                columns=self.GROUP_COLS
                + ["maintenance_count", "total_maintenance_hours", "days_since_last_maintenance"]
                + [f"maint_type_{t}" for t in self.MAINTENANCE_TYPES]
            )

        agg = (
            maintenance.groupby(self.GROUP_COLS)
            .agg(
                maintenance_count=("maintenance_type", "count"),
                total_maintenance_hours=("duration_hours", "sum"),
                last_maintenance=("timestamp", "max"),
            )
            .reset_index()
        )

        ref = reference_time or maintenance["timestamp"].max()
        agg["days_since_last_maintenance"] = (
            (ref - agg["last_maintenance"]).dt.total_seconds() / 86400
        )
        agg = agg.drop(columns=["last_maintenance"])

        # One-hot encode maintenance types
        type_counts = (
            maintenance.groupby(self.GROUP_COLS + ["maintenance_type"])
            .size()
            .unstack(fill_value=0)
            .reset_index()
        )
        for t in self.MAINTENANCE_TYPES:
            col = f"maint_type_{t}"
            if t in type_counts.columns:
                type_counts = type_counts.rename(columns={t: col})
            else:
                type_counts[col] = 0

        type_cols = [f"maint_type_{t}" for t in self.MAINTENANCE_TYPES]
        result = agg.merge(
            type_counts[self.GROUP_COLS + type_cols],
            on=self.GROUP_COLS,
            how="left",
        )
        return result.fillna(0)
