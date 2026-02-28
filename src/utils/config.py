"""
Central configuration for the MLOps CIFAR-10 project.
"""
import os

# ── CIFAR-10 class names ──
CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

# ── Paths ──
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
CIFAR10_DIR = os.path.join(DATA_DIR, "cifar10")
MONITORING_DIR = os.path.join(PROJECT_ROOT, "monitoring")
INFERENCE_LOG_PATH = os.path.join(MONITORING_DIR, "inference_log.csv")
EVIDENTLY_REPORT_DIR = os.path.join(MONITORING_DIR, "reports")

# ── Model ──
IMG_HEIGHT = 32
IMG_WIDTH = 32
IMG_CHANNELS = 3
NUM_CLASSES = 10
MODEL_EXPORT_DIR = os.path.join(PROJECT_ROOT, "model_export")

# ── Training defaults ──
DEFAULT_EPOCHS = 20
DEFAULT_BATCH_SIZE = 64
DEFAULT_LEARNING_RATE = 0.001
DEFAULT_VALIDATION_SPLIT = 0.1

# ── MLflow ──
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_EXPERIMENT_NAME = "cifar10-cnn"
MLFLOW_MODEL_NAME = "cifar10-cnn-model"

# ── MinIO / S3 ──
AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID", "minioadmin")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY", "minioadmin")
MLFLOW_S3_ENDPOINT_URL = os.getenv("MLFLOW_S3_ENDPOINT_URL", "http://localhost:9000")

# ── Drift detection thresholds ──
DRIFT_SHARE_THRESHOLD = 0.5        # CRITICAL: >50% of features drifted → retrain
DRIFT_SHARE_WARNING   = 0.2        # WARNING:  >20% of features drifted → alert only
DATASET_DRIFT_THRESHOLD = 0.05     # p-value threshold for per-column drift test

# ── Data quality thresholds ──
DATA_QUALITY_MISSING_THRESHOLD = 0.05   # >5% missing values in any column → alert
DATA_QUALITY_CONSTANT_THRESHOLD = 0.95  # >95% same value in any column → alert
DATA_QUALITY_RANGE_SIGMA = 4.0          # values beyond ±4σ of reference → alert

# ── Retrain trigger logic ──
DRIFT_CONSECUTIVE_RUNS = 2      # require drift in N consecutive runs before retraining
RETRAIN_COOLDOWN_HOURS = 1.0    # minimum hours between two consecutive retrains
