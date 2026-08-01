"""Synthetic data generator for demo and testing."""

from __future__ import annotations

import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


class ServerDataGenerator:
    """Generate realistic synthetic monitoring data across multiple clients."""

    ERROR_TEMPLATES = [
        "Connection timeout to {service}",
        "Memory allocation failed for process {pid}",
        "Disk write error on /dev/sda",
        "Network packet loss detected on interface eth0",
        "Service {service} unresponsive after {n}s",
        "Kernel panic - not syncing",
        "OutOfMemoryError in JVM heap",
        "Database connection pool exhausted",
        "SSL handshake failed with remote host",
        "File descriptor limit reached",
    ]

    CRASH_TEMPLATES = [
        "Segmentation fault in {process}",
        "Application {app} terminated unexpectedly",
        "Stack overflow in thread {thread}",
        "Fatal error: core dumped",
        "Process {pid} killed by signal 9 (SIGKILL)",
        "Unhandled exception in {module}",
        "Watchdog timeout - process restart required",
    ]

    MAINTENANCE_TYPES = [
        "scheduled_patch",
        "hardware_replacement",
        "emergency_repair",
        "firmware_update",
        "capacity_upgrade",
        "network_maintenance",
    ]

    def __init__(
        self,
        num_clients: int = 10,
        datacenters_range: tuple[int, int] = (5, 20),
        servers_per_datacenter: int = 50,
        lookback_hours: int = 24,
        missing_rate: float = 0.25,
        seed: int = 42,
    ):
        self.num_clients = num_clients
        self.datacenters_range = datacenters_range
        self.servers_per_datacenter = servers_per_datacenter
        self.lookback_hours = lookback_hours
        self.missing_rate = missing_rate
        self.rng = np.random.default_rng(seed)
        random.seed(seed)

    def generate(self, end_time: datetime | None = None) -> dict[str, pd.DataFrame]:
        """Generate complete dataset for all clients."""
        if end_time is None:
            end_time = datetime(2026, 8, 1, 12, 0, 0)

        metrics_list: list[pd.DataFrame] = []
        error_logs_list: list[pd.DataFrame] = []
        crash_logs_list: list[pd.DataFrame] = []
        maintenance_list: list[pd.DataFrame] = []
        labels_list: list[pd.DataFrame] = []

        client_profiles = {
            cid: {
                "mem_offset": float(self.rng.uniform(-10, 10)),
                "disk_offset": float(self.rng.uniform(-80, 80)),
                "latency_offset": float(self.rng.uniform(-5, 15)),
            }
            for cid in range(self.num_clients)
        }

        for client_id in range(self.num_clients):
            profile = client_profiles[client_id]
            n_dcs = self.rng.integers(
                self.datacenters_range[0], self.datacenters_range[1] + 1
            )
            for dc_id in range(n_dcs):
                for server_id in range(self.servers_per_datacenter):
                    server_key = f"client{client_id}_dc{dc_id}_srv{server_id}"
                    failure_prob = self.rng.uniform(0.03, 0.07)
                    will_fail = self.rng.random() < failure_prob
                    false_precursor = (not will_fail) and (self.rng.random() < 0.12)
                    weak_signal = will_fail and (self.rng.random() < 0.25)

                    metrics = self._generate_metrics(
                        client_id, dc_id, server_id, end_time, will_fail,
                        profile, false_precursor, weak_signal,
                    )
                    errors = self._generate_error_logs(
                        client_id, dc_id, server_id, end_time, will_fail,
                        false_precursor, weak_signal,
                    )
                    crashes = self._generate_crash_logs(
                        client_id, dc_id, server_id, end_time, will_fail, weak_signal,
                    )
                    maintenance = self._generate_maintenance(
                        client_id, dc_id, server_id, end_time
                    )
                    label = self._generate_label(
                        client_id, dc_id, server_id, server_key, will_fail, end_time
                    )

                    metrics_list.append(metrics)
                    error_logs_list.append(errors)
                    crash_logs_list.append(crashes)
                    maintenance_list.append(maintenance)
                    labels_list.append(label)

        return {
            "metrics": pd.concat(metrics_list, ignore_index=True),
            "error_logs": self._safe_concat(error_logs_list, [
                "timestamp", "client_id", "datacenter_id", "server_id", "message"
            ]),
            "crash_logs": self._safe_concat(crash_logs_list, [
                "timestamp", "client_id", "datacenter_id", "server_id", "message"
            ]),
            "maintenance": self._safe_concat(maintenance_list, [
                "timestamp", "client_id", "datacenter_id", "server_id",
                "maintenance_type", "duration_hours",
            ]),
            "labels": pd.concat(labels_list, ignore_index=True),
        }

    @staticmethod
    def _safe_concat(parts: list[pd.DataFrame], columns: list[str]) -> pd.DataFrame:
        """Concatenate dataframes while preserving dtypes for empty frames."""
        non_empty = [df for df in parts if not df.empty]
        if not non_empty:
            return pd.DataFrame(columns=columns)
        return pd.concat(non_empty, ignore_index=True)

    def _generate_metrics(
        self,
        client_id: int,
        dc_id: int,
        server_id: int,
        end_time: datetime,
        will_fail: bool,
        profile: dict[str, float] | None = None,
        false_precursor: bool = False,
        weak_signal: bool = False,
    ) -> pd.DataFrame:
        """Generate time-series metrics with optional failure precursors."""
        profile = profile or {"mem_offset": 0, "disk_offset": 0, "latency_offset": 0}
        timestamps = pd.date_range(
            end=end_time,
            periods=self.lookback_hours,
            freq="h",
        )
        n = len(timestamps)
        base_mem = self.rng.uniform(40, 70) + profile["mem_offset"]
        base_disk = self.rng.uniform(100, 500) + profile["disk_offset"]
        base_latency = self.rng.uniform(5, 30) + profile["latency_offset"]

        memory = base_mem + self.rng.normal(0, 8, n)
        disk_io = base_disk + self.rng.normal(0, 60, n)
        latency = base_latency + self.rng.normal(0, 5, n)

        if will_fail or false_precursor:
            decay = np.linspace(0, 1, n)
            strength = self.rng.uniform(0.35, 0.7) if weak_signal else self.rng.uniform(0.85, 1.0)
            if false_precursor:
                strength *= 0.55
            memory = memory + decay * self.rng.uniform(10, 25) * strength
            disk_io = disk_io + decay * self.rng.uniform(120, 300) * strength
            latency = latency + decay * self.rng.uniform(10, 50) * strength

        memory = np.clip(memory, 0, 100)
        disk_io = np.clip(disk_io, 0, None)
        latency = np.clip(latency, 0, None)

        df = pd.DataFrame(
            {
                "timestamp": timestamps,
                "client_id": client_id,
                "datacenter_id": dc_id,
                "server_id": server_id,
                "memory_usage_pct": memory,
                "disk_io_mbps": disk_io,
                "network_latency_ms": latency,
            }
        )

        # Inject missing values up to 25%
        for col in ["memory_usage_pct", "disk_io_mbps", "network_latency_ms"]:
            mask = self.rng.random(n) < self.missing_rate
            df.loc[mask, col] = np.nan

        return df

    def _generate_error_logs(
        self,
        client_id: int,
        dc_id: int,
        server_id: int,
        end_time: datetime,
        will_fail: bool,
        false_precursor: bool = False,
        weak_signal: bool = False,
    ) -> pd.DataFrame:
        """Generate error log entries."""
        if will_fail:
            n_logs = self.rng.integers(5, 35) if weak_signal else self.rng.integers(10, 50)
        elif false_precursor:
            n_logs = self.rng.integers(5, 20)
        else:
            n_logs = self.rng.integers(0, 20)
        if n_logs == 0:
            return pd.DataFrame(
                columns=["timestamp", "client_id", "datacenter_id", "server_id", "message"]
            )

        timestamps = [
            end_time - timedelta(hours=float(self.rng.uniform(0, self.lookback_hours)))
            for _ in range(n_logs)
        ]
        messages = []
        for _ in range(n_logs):
            template = random.choice(self.ERROR_TEMPLATES)
            messages.append(
                template.format(
                    service=random.choice(["nginx", "postgres", "redis", "api"]),
                    pid=self.rng.integers(1000, 99999),
                    n=self.rng.integers(5, 120),
                )
            )

        return pd.DataFrame(
            {
                "timestamp": sorted(timestamps),
                "client_id": client_id,
                "datacenter_id": dc_id,
                "server_id": server_id,
                "message": messages,
            }
        )

    def _generate_crash_logs(
        self,
        client_id: int,
        dc_id: int,
        server_id: int,
        end_time: datetime,
        will_fail: bool,
        weak_signal: bool = False,
    ) -> pd.DataFrame:
        """Generate crash log entries."""
        if not will_fail:
            n_logs = 0
        elif weak_signal:
            n_logs = self.rng.integers(0, 3)
        else:
            n_logs = self.rng.integers(1, 8)
        if n_logs == 0:
            return pd.DataFrame(
                columns=["timestamp", "client_id", "datacenter_id", "server_id", "message"]
            )

        timestamps = [
            end_time - timedelta(hours=float(self.rng.uniform(0, 6)))
            for _ in range(n_logs)
        ]
        messages = []
        for _ in range(n_logs):
            template = random.choice(self.CRASH_TEMPLATES)
            messages.append(
                template.format(
                    process=random.choice(["worker", "daemon", "scheduler"]),
                    app=random.choice(["webapp", "database", "cache"]),
                    thread=self.rng.integers(1, 32),
                    pid=self.rng.integers(1000, 99999),
                    module=random.choice(["auth", "billing", "inventory"]),
                )
            )

        return pd.DataFrame(
            {
                "timestamp": sorted(timestamps),
                "client_id": client_id,
                "datacenter_id": dc_id,
                "server_id": server_id,
                "message": messages,
            }
        )

    def _generate_maintenance(
        self,
        client_id: int,
        dc_id: int,
        server_id: int,
        end_time: datetime,
    ) -> pd.DataFrame:
        """Generate maintenance history records."""
        n_records = self.rng.integers(0, 5)
        if n_records == 0:
            return pd.DataFrame(
                columns=[
                    "timestamp",
                    "client_id",
                    "datacenter_id",
                    "server_id",
                    "maintenance_type",
                    "duration_hours",
                ]
            )

        records = []
        for _ in range(n_records):
            records.append(
                {
                    "timestamp": end_time
                    - timedelta(days=float(self.rng.integers(1, 90))),
                    "client_id": client_id,
                    "datacenter_id": dc_id,
                    "server_id": server_id,
                    "maintenance_type": random.choice(self.MAINTENANCE_TYPES),
                    "duration_hours": float(self.rng.integers(1, 8)),
                }
            )
        return pd.DataFrame(records)

    def _generate_label(
        self,
        client_id: int,
        dc_id: int,
        server_id: int,
        server_key: str,
        will_fail: bool,
        end_time: datetime,
    ) -> pd.DataFrame:
        """Generate failure label for prediction horizon."""
        return pd.DataFrame(
            [
                {
                    "client_id": client_id,
                    "datacenter_id": dc_id,
                    "server_id": server_id,
                    "server_key": server_key,
                    "timestamp": end_time,
                    "will_fail": int(will_fail),
                }
            ]
        )
