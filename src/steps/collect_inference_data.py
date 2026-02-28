"""
Step: collect_inference_data
Load reference + current (possibly drifted) inference data.
"""

import datetime
import os
from typing import Tuple, Annotated

import numpy as np
import pandas as pd
from zenml import step
from zenml.logger import get_logger

from src.utils.config import CIFAR10_DIR, INFERENCE_LOG_PATH, MONITORING_DIR
from src.utils.helpers import ensure_dir

logger = get_logger(__name__)


def _synthetic_inference(
    x_reference: np.ndarray, n_samples: int = 500, drift: bool = False
) -> np.ndarray:
    indices = np.random.choice(len(x_reference), n_samples, replace=False)
    data = x_reference[indices].copy().astype("float32")
    if drift:
        logger.info("Simulating drift (brightness shift + noise) ...")
        data = np.clip(data + 0.3, 0.0, 1.0)
        data = np.clip(data + np.random.normal(0, 0.15, data.shape).astype("float32"), 0.0, 1.0)
        swap = np.random.choice(n_samples, int(n_samples * 0.3), replace=False)
        data[swap] = data[swap][:, :, :, ::-1]
    return data


@step
def collect_inference_data(
    simulate_drift: bool = False,
) -> Tuple[
    Annotated[np.ndarray, "reference_data"],
    Annotated[np.ndarray, "current_data"],
]:
    """Collect reference + current inference data (optionally inject drift)."""
    logger.info("Collecting inference data (simulate_drift=%s) ...", simulate_drift)

    x_test_path = os.path.join(CIFAR10_DIR, "x_test.npy")
    if os.path.exists(x_test_path):
        x_test = np.load(x_test_path).astype("float32") / 255.0
    else:
        import tensorflow as tf
        logger.info("Downloading CIFAR-10 test set via Keras fallback ...")
        (_, _), (x_test, _) = tf.keras.datasets.cifar10.load_data()
        x_test = x_test.astype("float32") / 255.0

    reference_data = x_test[:1000]
    current_data   = _synthetic_inference(x_test, n_samples=500, drift=simulate_drift)

    # Append to inference log CSV
    ensure_dir(MONITORING_DIR)
    log_df = pd.DataFrame([{
        "timestamp":       datetime.datetime.now().isoformat(),
        "n_reference":     len(reference_data),
        "n_current":       len(current_data),
        "drift_simulated": simulate_drift,
    }])
    if os.path.exists(INFERENCE_LOG_PATH) and os.path.getsize(INFERENCE_LOG_PATH) > 0:
        try:
            existing = pd.read_csv(INFERENCE_LOG_PATH)
            log_df = pd.concat([existing, log_df], ignore_index=True)
        except Exception:
            pass  # corrupt/empty file — start fresh
    log_df.to_csv(INFERENCE_LOG_PATH, index=False)

    logger.info(
        "Inference data collected – ref: %s  cur: %s",
        reference_data.shape, current_data.shape,
    )
    return reference_data, current_data
