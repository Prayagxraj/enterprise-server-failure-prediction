#!/usr/bin/env python3
"""Run rigorous LOCO evaluation with baselines and ablations."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import load_config
from src.data.generator import ServerDataGenerator
from src.evaluation.rigorous_eval import RigorousEvaluator
from src.pipeline import ServerFailurePipeline


def main():
    parser = argparse.ArgumentParser(description="Rigorous LOCO evaluation")
    parser.add_argument("--clients", type=int, default=6, help="Number of clients")
    parser.add_argument("--servers-per-dc", type=int, default=40, help="Servers per DC")
    parser.add_argument("--output", type=str, help="Save JSON report")
    args = parser.parse_args()

    config = load_config()
    print("Generating evaluation dataset...")
    pipeline = ServerFailurePipeline()
    data = pipeline.generate_data(
        num_clients=args.clients,
        servers_per_datacenter=args.servers_per_dc,
    )

    print(f"Running LOCO evaluation on {args.clients} clients...")
    evaluator = RigorousEvaluator(config.get("model", {}))
    report = evaluator.full_report(data)
    print(RigorousEvaluator.format_report(report))

    if args.output:
        out = {
            "summary": report.summary,
            "loco_folds": [f.__dict__ for f in report.loco_folds],
            "baseline_comparison": report.baseline_comparison,
            "ablation_results": report.ablation_results,
        }
        Path(args.output).write_text(json.dumps(out, indent=2))
        print(f"\nReport saved to {args.output}")


if __name__ == "__main__":
    main()
