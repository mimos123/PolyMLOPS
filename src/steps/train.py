"""Step: train – train CNN on train_p DataBundle with MLflow tracking."""
import os, warnings, logging
warnings.filterwarnings("ignore", category=UserWarning)
logging.getLogger("urllib3").setLevel(logging.ERROR)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
import numpy as np
import tensorflow as tf
from zenml import step
from zenml.logger import get_logger
from src.utils.config import (
    DEFAULT_EPOCHS, DEFAULT_BATCH_SIZE, DEFAULT_LEARNING_RATE,
    MLFLOW_TRACKING_URI, MLFLOW_EXPERIMENT_NAME,
    MLFLOW_S3_ENDPOINT_URL, AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY,
)
from src.utils.helpers import set_seeds
from src.utils.data_bundle import DataBundle

logger = get_logger(__name__)

VAL_SPLIT = 0.1


@step
def train(
    train_p: DataBundle,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    subset: int = 0,
) -> tf.keras.Model:
    """Train CNN on preprocessed data; log params + metrics to MLflow."""
    import mlflow
    set_seeds(42)
    os.environ.update({
        "AWS_ACCESS_KEY_ID": AWS_ACCESS_KEY_ID,
        "AWS_SECRET_ACCESS_KEY": AWS_SECRET_ACCESS_KEY,
        "MLFLOW_S3_ENDPOINT_URL": MLFLOW_S3_ENDPOINT_URL,
    })
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    # Optional subset for fast demo
    if subset and subset > 0:
        idx = np.random.choice(len(train_p.x), min(subset, len(train_p.x)), replace=False)
        train_p = DataBundle(x=train_p.x[idx], y=train_p.y[idx])
        logger.info("FAST MODE: using %d samples", len(train_p.x))

    # Internal validation split
    n = len(train_p.x)
    val_n = int(n * VAL_SPLIT)
    x_val, y_val = train_p.x[:val_n], train_p.y[:val_n]
    x_tr,  y_tr  = train_p.x[val_n:], train_p.y[val_n:]

    from src.model.cnn import build_cnn
    model = build_cnn(learning_rate=learning_rate)

    datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        rotation_range=15, width_shift_range=0.1,
        height_shift_range=0.1, horizontal_flip=True,
    )
    datagen.fit(x_tr)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6),
    ]

    with mlflow.start_run(run_name="cnn_training") as run:
        mlflow.log_params({
            "epochs": epochs, "batch_size": batch_size,
            "learning_rate": learning_rate, "optimizer": "adam",
            "architecture": "3-block-cnn", "val_split": VAL_SPLIT,
        })
        history = model.fit(
            datagen.flow(x_tr, y_tr, batch_size=batch_size),
            epochs=epochs, validation_data=(x_val, y_val),
            callbacks=callbacks, verbose=1,
        )
        mlflow.log_metrics({
            "final_train_accuracy": history.history["accuracy"][-1],
            "final_val_accuracy":   history.history["val_accuracy"][-1],
            "final_train_loss":     history.history["loss"][-1],
            "final_val_loss":       history.history["val_loss"][-1],
            "actual_epochs":        len(history.history["loss"]),
        })
        logger.info("Training done – val_acc=%.4f  (run_id=%s)",
                    history.history["val_accuracy"][-1], run.info.run_id)
    return model
