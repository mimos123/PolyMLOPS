"""Step: register_model – register in MLflow Model Registry."""
import os, warnings, logging
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*distutils.*")
warnings.filterwarnings("ignore", message=".*HeaderParsingError.*")
logging.getLogger("urllib3.connection").setLevel(logging.ERROR)
logging.getLogger("urllib3.connectionpool").setLevel(logging.ERROR)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
from typing import Dict
import tensorflow as tf
from zenml import step
from zenml.logger import get_logger
from src.utils.config import (
    MLFLOW_TRACKING_URI, MLFLOW_EXPERIMENT_NAME, MLFLOW_MODEL_NAME,
    MLFLOW_S3_ENDPOINT_URL, AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY,
)

logger = get_logger(__name__)


@step
def register_model(model: tf.keras.Model, metrics: Dict[str, float]) -> str:
    """Log and register model in MLflow Model Registry; return model URI."""
    import mlflow, mlflow.tensorflow
    os.environ.update({
        "AWS_ACCESS_KEY_ID": AWS_ACCESS_KEY_ID,
        "AWS_SECRET_ACCESS_KEY": AWS_SECRET_ACCESS_KEY,
        "MLFLOW_S3_ENDPOINT_URL": MLFLOW_S3_ENDPOINT_URL,
    })
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    accuracy = metrics.get("test_accuracy", 0.0)
    logger.info("Registering model (accuracy=%.4f) ...", accuracy)

    # Free unreferenced memory before serializing/uploading the model
    import gc; gc.collect()

    with mlflow.start_run(run_name="model_registration"):
        mlflow.log_metrics(metrics)
        result = mlflow.tensorflow.log_model(
            model=model, artifact_path="model",
            registered_model_name=MLFLOW_MODEL_NAME,
        )
        logger.info("Model registered: %s", result.model_uri)
    return result.model_uri
