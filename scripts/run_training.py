"""
Entry point: Run the ZenML training pipeline.

Usage (inside container):
    python -m scripts.run_training [--epochs 20] [--batch-size 64] [--lr 0.001]
"""
import argparse
import sys
import os

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pipelines.training_pipeline import training_pipeline
from src.utils.config import DEFAULT_EPOCHS, DEFAULT_BATCH_SIZE, DEFAULT_LEARNING_RATE


def main():
    parser = argparse.ArgumentParser(description="Run CIFAR-10 training pipeline")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Batch size")
    parser.add_argument("--lr", type=float, default=DEFAULT_LEARNING_RATE, help="Learning rate")
    parser.add_argument("--val-split", type=float, default=0.1, help="Validation split ratio")
    parser.add_argument("--fast", action="store_true", help="Demo mode: 5k samples, 1 epoch, batch 256")
    parser.add_argument("--subset", type=int, default=0, help="Limit training samples (0=all)")
    args = parser.parse_args()

    if args.fast:
        args.epochs = 1
        args.batch_size = 256
        if args.subset == 0:
            args.subset = 5000

    print("=" * 60)
    print("  CIFAR-10 CNN Training Pipeline")
    print(f"  Epochs: {args.epochs}  Batch: {args.batch_size}  LR: {args.lr}")
    if args.subset:
        print(f"  ** FAST MODE: {args.subset} samples **")
    print("=" * 60)

    training_pipeline(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        max_samples=args.subset,
    )

    print("\n✅ Training pipeline completed successfully!")


if __name__ == "__main__":
    main()
