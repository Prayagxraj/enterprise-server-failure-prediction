"""Train/test splitting utilities."""

from __future__ import annotations

import pandas as pd

from src.data.loader import DataLoader


def split_by_clients(
    data: dict[str, pd.DataFrame],
    train_clients: list[int],
    test_clients: list[int],
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Split dataset by client ID for leave-one-client-out evaluation."""
    train = {}
    test = {}
    for key, df in data.items():
        if "client_id" not in df.columns:
            train[key] = df.copy()
            test[key] = df.copy()
            continue
        train[key] = df[df["client_id"].isin(train_clients)].copy()
        test[key] = df[df["client_id"].isin(test_clients)].copy()
    return train, test


def leave_one_client_out_folds(
    data: dict[str, pd.DataFrame],
) -> list[tuple[int, dict[str, pd.DataFrame], dict[str, pd.DataFrame]]]:
    """Generate LOCO folds: one client held out per fold."""
    clients = sorted(data["labels"]["client_id"].unique())
    folds = []
    for held_out in clients:
        train_clients = [c for c in clients if c != held_out]
        train, test = split_by_clients(data, train_clients, [held_out])
        folds.append((int(held_out), train, test))
    return folds


def train_val_split_by_client(
    data: dict[str, pd.DataFrame],
    val_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Hold out a fraction of clients for validation threshold tuning."""
    clients = sorted(data["labels"]["client_id"].unique())
    n_val = max(1, int(len(clients) * val_fraction))
    rng = pd.Series(clients).sample(frac=1, random_state=seed)
    val_clients = rng.head(n_val).tolist()
    train_clients = [c for c in clients if c not in val_clients]
    return split_by_clients(data, train_clients, val_clients)
