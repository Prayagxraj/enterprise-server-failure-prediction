#!/usr/bin/env python3
"""Train the server failure prediction model."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.generator import ServerDataGenerator
from src.data.loader import DataLoader
from src.pipeline import ServerFailurePipeline


def main():
    parser = argparse.ArgumentParser(description="Train server failure prediction model")
    parser.add_argument("--data-dir", type=str, help="Directory with CSV data files")
    parser.add_argument("--output", type=str, default="models/saved", help="Model output directory")
    parser.add_argument("--clients", type=int, default=10, help="Number of clients for synthetic data")
    parser.add_argument("--servers-per-dc", type=int, default=50, help="Servers per datacenter")
    args = parser.parse_args()

    pipeline = ServerFailurePipeline()

    if args.data_dir:
        print(f"Loading data from {args.data_dir}...")
        data = DataLoader.from_directory(args.data_dir)
    else:
        print("Generating synthetic data...")
        data = pipeline.generate_data(
            num_clients=args.clients,
            servers_per_datacenter=args.servers_per_dc,
        )

    print(f"Training on {len(data['labels'])} servers...")
    result = pipeline.train(data)
    print(f"Training complete: F1={result['training_metrics']['f1']:.3f}")

    if pipeline.adapter:
        print("Adapting to client environments...")
        adapt_results = pipeline.adapt_to_clients(data)
        print(f"Adapted {sum(1 for r in adapt_results if r['adapted'])} clients")

    output_path = Path(args.output)
    pipeline.save(output_path)
    print(f"Model saved to {output_path}")


if __name__ == "__main__":
    main()
