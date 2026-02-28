"""
Entry point: Run the ZenML monitoring pipeline.

Usage (inside container):
    python scripts/run_monitoring.py                        # one-shot monitoring
    python scripts/run_monitoring.py --drift                # simulate drift
    python scripts/run_monitoring.py --drift --auto-retrain # monitor + retrain on drift
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pipelines.monitoring_pipeline import monitoring_pipeline
from src.pipelines.training_pipeline   import training_pipeline


def _latest_decision(monitoring_dir: str) -> dict:
    path = os.path.join(monitoring_dir, "retrain_decisions.json")
    if os.path.exists(path):
        with open(path) as f:
            decisions = json.load(f)
        if decisions:
            return decisions[-1]
    return {}


def main():
    parser = argparse.ArgumentParser(description="Run CIFAR-10 monitoring pipeline")
    parser.add_argument(
        "--drift", action="store_true",
        help="Simulate data drift for testing purposes",
    )
    parser.add_argument(
        "--auto-retrain", action="store_true",
        help="Automatically trigger retraining when drift decision says so",
    )
    parser.add_argument(
        "--epochs", type=int, default=10,
        help="Epochs to use when auto-retraining (default 10)",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  CIFAR-10 Monitoring Pipeline")
    print(f"  Simulate drift: {args.drift}")
    print(f"  Auto-retrain:   {args.auto_retrain}")
    print("=" * 60)

    # ── Run monitoring pipeline ───────────────────────────────────────────────
    monitoring_pipeline(simulate_drift=args.drift)
    print("\n✅ Monitoring pipeline completed!")

    # ── Auto-retrain check ────────────────────────────────────────────────────
    if args.auto_retrain:
        monitoring_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "monitoring",
        )
        decision = _latest_decision(monitoring_dir)
        alert    = decision.get("alert_level", "OK")
        reason   = decision.get("reason", "(no reason recorded)")

        print()
        print("─" * 60)
        print(f"  Alert level : {alert}")
        print(f"  Reason      : {reason}")
        print("─" * 60)

        if decision.get("should_retrain", False):
            print("\n🚨  RETRAIN TRIGGERED – starting training pipeline ...")
            print("=" * 60)
            training_pipeline(
                epochs=args.epochs,
                batch_size=64,
                learning_rate=0.001,
            )
            print("\n✅ Retraining completed successfully!")
        elif alert == "WARNING":
            print("\n⚠️  WARNING level – monitoring closely, no retrain yet.")
        else:
            print("\n✅ Model is stable – no retraining needed.")


if __name__ == "__main__":
    main()
