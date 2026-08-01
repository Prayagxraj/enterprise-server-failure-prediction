#!/usr/bin/env python3
"""End-to-end demo of the server failure prediction system."""

import sys
import warnings
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

warnings.filterwarnings("ignore", category=FutureWarning)

from src.pipeline import ServerFailurePipeline


def main():
    print("=" * 60)
    print("Enterprise Server Failure Prediction System")
    print("=" * 60)

    pipeline = ServerFailurePipeline()

    # Step 1: Generate synthetic data
    print("\n[1/5] Generating synthetic monitoring data...")
    data = pipeline.generate_data(
        num_clients=10,
        servers_per_datacenter=50,
    )
    n_servers = len(data["labels"])
    n_metrics = len(data["metrics"])
    missing_pct = data["metrics"][["memory_usage_pct", "disk_io_mbps", "network_latency_ms"]].isna().mean().mean()
    print(f"  Clients: 10")
    print(f"  Servers: {n_servers:,}")
    print(f"  Metric records: {n_metrics:,}")
    print(f"  Missing data rate: {missing_pct:.1%}")
    print(f"  Failure rate: {data['labels']['will_fail'].mean():.1%}")

    # Step 2: Train model
    print("\n[2/5] Training failure prediction model...")
    train_result = pipeline.train(data)
    print(f"  Features engineered: {train_result['num_features']}")
    print(f"  Training F1: {train_result['training_metrics']['f1']:.3f}")
    print(f"  Training ROC-AUC: {train_result['training_metrics']['roc_auc']:.3f}")

    # Step 3: Adapt to client environments
    print("\n[3/5] Adapting to client environments...")
    adapt_results = pipeline.adapt_to_clients(data)
    adapted = sum(1 for r in adapt_results if r["adapted"])
    print(f"  Clients adapted: {adapted}/{len(adapt_results)}")

    # Step 4: Evaluate
    print("\n[4/5] Evaluating performance...")
    eval_result = pipeline.evaluate(data)
    print(eval_result["downtime_report"])

    latency = eval_result["latency_report"]
    print(f"\nInference Latency:")
    print(f"  Mean: {latency['mean_seconds']:.4f}s")
    print(f"  P95:  {latency['p95_seconds']:.4f}s")
    print(f"  Max:  {latency['max_seconds']:.4f}s")
    print(f"  Under 5s limit: {'YES' if latency['all_under_limit'] else 'NO'}")

    print(f"\nModel Metrics (threshold=0.5):")
    mm = eval_result["model_metrics"]
    print(f"  F1:        {mm['f1']:.3f}")
    print(f"  Precision: {mm['precision']:.3f}")
    print(f"  Recall:    {mm['recall']:.3f}")
    print(f"  ROC-AUC:   {mm['roc_auc']:.3f}")

    # Step 5: Single server prediction demo
    print("\n[5/5] Single server prediction demo...")
    sample = data["labels"].iloc[0]
    result = pipeline.predict_server(
        data,
        int(sample["client_id"]),
        int(sample["datacenter_id"]),
        int(sample["server_id"]),
    )
    print(f"  Server: client{result['client_id']}_dc{result['datacenter_id']}_srv{result['server_id']}")
    print(f"  Failure probability: {result['failure_probability']:.3f}")
    print(f"  Risk level: {result['risk_level']}")
    print(f"  Prediction time: {result['prediction_time_seconds']:.4f}s")

    # Save model
    model_dir = Path(__file__).parent.parent / "models" / "saved"
    pipeline.save(model_dir)
    print(f"\nModel saved to: {model_dir}")

    print("\n" + "=" * 60)
    print("Demo complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
