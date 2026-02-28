"""Step: ingest_data – download CIFAR-10 and return a RawDataset."""
import os
import numpy as np
import tensorflow as tf
from zenml import step
from zenml.logger import get_logger
from src.utils.config import CIFAR10_DIR
from src.utils.helpers import ensure_dir
from src.utils.data_bundle import RawDataset, RawDatasetMaterializer

logger = get_logger(__name__)


@step(output_materializers=RawDatasetMaterializer)
def ingest_data(max_samples: int = 0) -> RawDataset:
    """Load CIFAR-10 from DVC cache or download via Keras; return RawDataset."""
    logger.info("Ingesting CIFAR-10 ...")
    cache = os.path.join(CIFAR10_DIR, "x_train.npy")
    if os.path.exists(cache):
        logger.info("Loading from DVC cache at %s", CIFAR10_DIR)
        x_train = np.load(os.path.join(CIFAR10_DIR, "x_train.npy"))
        y_train = np.load(os.path.join(CIFAR10_DIR, "y_train.npy"))
        x_test  = np.load(os.path.join(CIFAR10_DIR, "x_test.npy"))
        y_test  = np.load(os.path.join(CIFAR10_DIR, "y_test.npy"))
    else:
        logger.info("Downloading via Keras ...")
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
        ensure_dir(CIFAR10_DIR)
        np.save(os.path.join(CIFAR10_DIR, "x_train.npy"), x_train)
        np.save(os.path.join(CIFAR10_DIR, "y_train.npy"), y_train)
        np.save(os.path.join(CIFAR10_DIR, "x_test.npy"),  x_test)
        np.save(os.path.join(CIFAR10_DIR, "y_test.npy"),  y_test)
        try:
            os.system("cd /app && dvc add data/cifar10 && dvc push")
        except Exception as e:
            logger.warning("DVC push skipped: %s", e)

    if max_samples and max_samples > 0:
        x_train = x_train[:max_samples]
        y_train = y_train[:max_samples]
        x_test  = x_test[:max_samples // 5]
        y_test  = y_test[:max_samples // 5]
        logger.info("FAST MODE: capped to %d train / %d test samples", len(x_train), len(x_test))

    logger.info("Ingested – train: %s  test: %s", x_train.shape, x_test.shape)
    return RawDataset(x_train=x_train, y_train=y_train, x_test=x_test, y_test=y_test)
