"""Step: preprocess – normalize to [0,1] and one-hot encode labels."""
from typing import Tuple, Annotated
import numpy as np
import tensorflow as tf
from zenml import step
from zenml.logger import get_logger
from src.utils.config import NUM_CLASSES
from src.utils.data_bundle import DataBundle, DataBundleMaterializer

logger = get_logger(__name__)


@step(output_materializers={"train_p": DataBundleMaterializer, "test_p": DataBundleMaterializer})
def preprocess(
    train_data: DataBundle,
    test_data: DataBundle,
) -> Tuple[
    Annotated[DataBundle, "train_p"],
    Annotated[DataBundle, "test_p"],
]:
    """Normalize images and one-hot encode labels."""
    logger.info("Preprocessing ...")
    x_tr = train_data.x.astype("float32") / 255.0
    x_te = test_data.x.astype("float32")  / 255.0
    y_tr = tf.keras.utils.to_categorical(train_data.y, NUM_CLASSES)
    y_te = tf.keras.utils.to_categorical(test_data.y,  NUM_CLASSES)
    logger.info("Done – x range [%.2f, %.2f]", x_tr.min(), x_tr.max())
    return DataBundle(x=x_tr, y=y_tr), DataBundle(x=x_te, y=y_te)
