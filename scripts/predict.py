#!/usr/bin/env python3
"""Run inference on server monitoring data."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.generator import ServerDataGenerator
from src.data.loader import DataLoader
from src.pipeline import ServerFailurePipeline


def main():
    parser = argparse.ArgumentParser(description="Predict server failures")
    parser.add_argument("--model-dir", type=str, default="models/saved", help="Saved model directory")
    parser.add_argument("--data-dir", type=str, help="Directory with CSV data files")
    parser.add_argument("--client-id", type=int, help="Predict for specific client")
    parser.add_argument("--server-id", type=int, help="Predict for specific server (requires --datacenter-id)")
    parser.add_argument("--datacenter-id", type=int, help="Datacenter ID for single server prediction")
    parser.add_argument("--output", type=str, help="Output JSON file for predictions")
    args = parser.parse_args()

    pipeline = ServerFailurePipeline()
    pipeline.load(args.model_dir)

    if args.data_dir:
        data = DataLoader.from_directory(args.data_dir)
    else:
        gen = ServerDataGenerator(num_clients=2, servers_per_datacenter=10)
        data = gen.generate()

    if args.server_id is not None and args.datacenter_id is not None and args.client_id is not None:
        result = pipeline.predict_server(data, args.client_id, args.datacenter_id, args.server_id)
        print(json.dumps(result, indent=2))
    else:
        if args.client_id is not None:
            data = DataLoader.filter_by_client(data, args.client_id)

        predictions = pipeline.predict(data)
        high_risk = predictions[predictions["failure_probability"] >= 0.5]
        print(f"Total servers: {len(predictions)}")
        print(f"High-risk servers: {len(high_risk)}")
        print(f"\nTop 10 highest risk servers:")
        top = predictions.nlargest(10, "failure_probability")
        for _, row in top.iterrows():
            print(
                f"  client{int(row['client_id'])}_dc{int(row['datacenter_id'])}_srv{int(row['server_id'])}: "
                f"{row['failure_probability']:.3f} ({row['risk_level']})"
            )

        if args.output:
            predictions.to_json(args.output, orient="records", indent=2)
            print(f"\nPredictions saved to {args.output}")


if __name__ == "__main__":
    main()
