"""Data loading utilities."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


class DataLoader:
    """Load monitoring data from CSV files or in-memory dict."""

    REQUIRED_KEYS = {"metrics", "error_logs", "crash_logs", "maintenance", "labels"}

    @staticmethod
    def from_dict(data: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
        """Validate and return data dictionary."""
        missing = DataLoader.REQUIRED_KEYS - set(data.keys())
        if missing:
            raise ValueError(f"Missing required data keys: {missing}")
        return data

    @staticmethod
    def from_directory(data_dir: str | Path) -> dict[str, pd.DataFrame]:
        """Load all data files from a directory."""
        data_dir = Path(data_dir)
        return {
            "metrics": pd.read_csv(data_dir / "metrics.csv", parse_dates=["timestamp"]),
            "error_logs": pd.read_csv(
                data_dir / "error_logs.csv", parse_dates=["timestamp"]
            ),
            "crash_logs": pd.read_csv(
                data_dir / "crash_logs.csv", parse_dates=["timestamp"]
            ),
            "maintenance": pd.read_csv(
                data_dir / "maintenance.csv", parse_dates=["timestamp"]
            ),
            "labels": pd.read_csv(data_dir / "labels.csv", parse_dates=["timestamp"]),
        }

    @staticmethod
    def save(data: dict[str, pd.DataFrame], output_dir: str | Path) -> None:
        """Save data dictionary to CSV files."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        for name, df in data.items():
            df.to_csv(output_dir / f"{name}.csv", index=False)

    @staticmethod
    def get_server_keys(data: dict[str, pd.DataFrame]) -> list[str]:
        """Return unique server identifiers."""
        labels = data["labels"]
        return labels["server_key"].unique().tolist()

    @staticmethod
    def filter_by_client(
        data: dict[str, pd.DataFrame], client_id: int
    ) -> dict[str, pd.DataFrame]:
        """Filter all dataframes to a specific client."""
        filtered = {}
        for key, df in data.items():
            if "client_id" in df.columns:
                filtered[key] = df[df["client_id"] == client_id].copy()
            else:
                filtered[key] = df.copy()
        return filtered

    @staticmethod
    def filter_by_servers(
        data: dict[str, pd.DataFrame], server_keys: list[str]
    ) -> dict[str, pd.DataFrame]:
        """Filter data to specific servers using labels mapping."""
        labels = data["labels"]
        mask = labels["server_key"].isin(server_keys)
        server_ids = labels[mask][
            ["client_id", "datacenter_id", "server_id"]
        ].drop_duplicates()

        filtered = {"labels": labels[mask].copy()}
        for key in ["metrics", "error_logs", "crash_logs", "maintenance"]:
            df = data[key]
            merged = df.merge(server_ids, on=["client_id", "datacenter_id", "server_id"])
            filtered[key] = merged
        return filtered
