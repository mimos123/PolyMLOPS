"""
Helper utilities for the MLOps project.
"""
import os
import logging
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


def get_logger(name: str) -> logging.Logger:
    """Get a project logger."""
    return logging.getLogger(name)


def ensure_dir(path: str) -> str:
    """Create directory if it does not exist and return path."""
    os.makedirs(path, exist_ok=True)
    return path


def set_seeds(seed: int = 42):
    """Set random seeds for reproducibility."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass
