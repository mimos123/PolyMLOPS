"""Step: split_data – extract train DataBundle and test DataBundle from RawDataset."""
from typing import Tuple, Annotated
import numpy as np
from zenml import step
from zenml.logger import get_logger
from src.utils.data_bundle import DataBundle, DataBundleMaterializer, RawDataset

logger = get_logger(__name__)


@step(output_materializers={"train_data": DataBundleMaterializer, "test_data": DataBundleMaterializer})
def split_data(data: RawDataset) -> Tuple[
    Annotated[DataBundle, "train_data"],
    Annotated[DataBundle, "test_data"],
]:
    """Return (train DataBundle, test DataBundle) from the raw dataset."""
    logger.info("Splitting – train: %d  test: %d", len(data.x_train), len(data.x_test))
    return (
        DataBundle(x=data.x_train, y=data.y_train),
        DataBundle(x=data.x_test,  y=data.y_test),
    )
