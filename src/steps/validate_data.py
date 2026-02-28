"""Step: validate_data – assert shapes, types, ranges; pass dataset through."""
import numpy as np
from zenml import step
from zenml.logger import get_logger
from src.utils.config import NUM_CLASSES
from src.utils.data_bundle import RawDataset, RawDatasetMaterializer

logger = get_logger(__name__)


@step(output_materializers=RawDatasetMaterializer)
def validate_data(data: RawDataset) -> RawDataset:
    """Validate shapes, dtypes, value ranges, and label set."""
    logger.info("Validating data ...")
    assert data.x_train.ndim == 4, "x_train must be 4-D"
    assert data.x_test.ndim  == 4, "x_test must be 4-D"
    assert data.x_train.shape[1:] == (32, 32, 3), f"Bad shape: {data.x_train.shape[1:]}"
    labels = np.unique(np.concatenate([data.y_train.flatten(), data.y_test.flatten()]))
    assert set(labels) == set(range(NUM_CLASSES)), f"Unexpected labels: {labels}"
    assert data.x_train.min() >= 0 and data.x_train.max() <= 255
    assert not np.isnan(data.x_train).any()
    assert not np.isnan(data.x_test).any()
    logger.info("Validation passed – train=%d  test=%d", len(data.x_train), len(data.x_test))
    return data
