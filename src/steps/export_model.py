"""Step: export_model – save in TF SavedModel + .keras format."""
import json, os
import tensorflow as tf
from zenml import step
from zenml.logger import get_logger
from src.utils.config import MODEL_EXPORT_DIR
from src.utils.helpers import ensure_dir

logger = get_logger(__name__)


@step
def export_model(model: tf.keras.Model) -> str:
    """Export model as TF SavedModel and .keras archive; return SavedModel path."""
    export_dir       = ensure_dir(MODEL_EXPORT_DIR)
    saved_model_path = os.path.join(export_dir, "saved_model")
    keras_path       = os.path.join(export_dir, "model.keras")

    logger.info("Exporting to %s ...", saved_model_path)
    model.save(saved_model_path)
    model.save(keras_path)

    with open(os.path.join(export_dir, "export_metadata.json"), "w") as f:
        json.dump({"saved_model_path": saved_model_path, "keras_path": keras_path}, f, indent=2)

    logger.info("Model exported successfully.")
    return saved_model_path
