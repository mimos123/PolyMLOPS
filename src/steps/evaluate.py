"""Step: evaluate – test metrics + confusion matrix + classification report to MLflow."""
import json, os, tempfile, warnings
from typing import Dict
import numpy as np
import tensorflow as tf
from zenml import step
from zenml.logger import get_logger
from src.utils.config import (
    CIFAR10_CLASSES, MLFLOW_TRACKING_URI, MLFLOW_EXPERIMENT_NAME,
    MLFLOW_S3_ENDPOINT_URL, AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY,
)
from src.utils.data_bundle import DataBundle

logger = get_logger(__name__)

# Suppress noisy-but-harmless warnings
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
warnings.filterwarnings("ignore", message=".*HeaderParsingError.*")
warnings.filterwarnings("ignore", message=".*MissingHeaderBodySeparatorDefect.*")

import logging
logging.getLogger("urllib3.connection").setLevel(logging.ERROR)
logging.getLogger("urllib3.connectionpool").setLevel(logging.ERROR)


@step
def evaluate(model: tf.keras.Model, test_p: DataBundle) -> Dict[str, float]:
    """Evaluate model; log metrics + artifacts to MLflow; return metrics dict."""
    import mlflow
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

    os.environ.update({
        "AWS_ACCESS_KEY_ID": AWS_ACCESS_KEY_ID,
        "AWS_SECRET_ACCESS_KEY": AWS_SECRET_ACCESS_KEY,
        "MLFLOW_S3_ENDPOINT_URL": MLFLOW_S3_ENDPOINT_URL,
    })
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    loss, accuracy = model.evaluate(test_p.x, test_p.y, verbose=0)
    logger.info("Test loss=%.4f  accuracy=%.4f", loss, accuracy)

    y_pred = np.argmax(model.predict(test_p.x, verbose=0), axis=1)
    y_true = np.argmax(test_p.y, axis=1)

    with mlflow.start_run(run_name="cnn_evaluation"):
        mlflow.log_metrics({"test_accuracy": accuracy, "test_loss": loss})

        report = classification_report(y_true, y_pred, target_names=CIFAR10_CLASSES, output_dict=True, zero_division=0)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(report, f, indent=2); mlflow.log_artifact(f.name, "evaluation")

        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(10, 8))
        ConfusionMatrixDisplay(cm, display_labels=CIFAR10_CLASSES).plot(ax=ax, cmap="Blues", xticks_rotation=45)
        plt.title(f"Confusion Matrix  (acc={accuracy:.4f})"); plt.tight_layout()
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            fig.savefig(f.name, dpi=150); mlflow.log_artifact(f.name, "evaluation")
        plt.close(fig)

    return {"test_accuracy": accuracy, "test_loss": loss}
