"""
Step: store_monitoring_artifacts
Log the full monitoring run to MLflow:
  – Evidently HTML report
  – Per-column drift CSV
  – Drift trend history
  – Retrain decisions log
  – Data quality checks report
  – All scalar metrics as MLflow metrics
"""

import csv
import json
import os
import tempfile
from typing import Annotated

from zenml import step
from zenml.logger import get_logger

from src.utils.config import (
    MONITORING_DIR,
    INFERENCE_LOG_PATH,
    MLFLOW_TRACKING_URI,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_S3_ENDPOINT_URL,
    AWS_ACCESS_KEY_ID,
    AWS_SECRET_ACCESS_KEY,
    DRIFT_SHARE_THRESHOLD,
    DRIFT_SHARE_WARNING,
    DRIFT_CONSECUTIVE_RUNS,
    RETRAIN_COOLDOWN_HOURS,
)

logger = get_logger(__name__)


@step
def store_monitoring_artifacts(
    drift_detected: bool,
    drift_score: float,
    quality_score: float,
    report_path: str,
    drift_details: str,
    quality_ok: bool,
    quality_report: str,
    should_retrain: bool,
    decision_reason: str,
    alert_level: str,
) -> Annotated[str, "artifacts_summary"]:
    """
    Upload all monitoring artifacts + metrics to MLflow.

    Artifacts logged
    ----------------
    evidently_reports/   – HTML drift report
    per_column_drift.csv – per-column drift breakdown
    drift_trend.json     – rolling window of past runs
    retrain_decisions.json
    inference_log.csv
    quality_report.json
    """
    import mlflow

    os.environ["AWS_ACCESS_KEY_ID"]      = AWS_ACCESS_KEY_ID
    os.environ["AWS_SECRET_ACCESS_KEY"]  = AWS_SECRET_ACCESS_KEY
    os.environ["MLFLOW_S3_ENDPOINT_URL"] = MLFLOW_S3_ENDPOINT_URL

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(f"{MLFLOW_EXPERIMENT_NAME}-monitoring")

    logger.info("Storing monitoring artifacts to MLflow ...")

    # Parse rich drift detail
    drift_summary = json.loads(drift_details)
    per_column_drift: dict = drift_summary.get("per_column_drift", {})

    # Parse quality report
    quality_data = json.loads(quality_report)

    with mlflow.start_run(run_name=f"monitoring_{alert_level.lower()}"):

        # ── Scalar metrics ────────────────────────────────────────────────────
        mlflow.log_metrics({
            "drift_detected":       float(drift_detected),
            "drift_score":          round(drift_score, 4),
            "quality_score":        round(quality_score, 4),
            "quality_ok":           float(quality_ok),
            "should_retrain":       float(should_retrain),
            "n_drifted_columns":    drift_summary.get("n_drifted_columns", 0),
            "n_quality_issues":     drift_summary.get("n_quality_issues", 0),
            "n_features_analyzed":  drift_summary.get("n_features_analyzed", 0),
        })

        # ── Parameters ────────────────────────────────────────────────────────
        mlflow.log_params({
            "alert_level":          alert_level,
            "threshold_critical":   DRIFT_SHARE_THRESHOLD,
            "threshold_warning":    DRIFT_SHARE_WARNING,
            "consecutive_required": DRIFT_CONSECUTIVE_RUNS,
            "cooldown_hours":       RETRAIN_COOLDOWN_HOURS,
        })

        # ── Tag the run ───────────────────────────────────────────────────────
        mlflow.set_tags({
            "alert_level":    alert_level,
            "should_retrain": str(should_retrain),
            "quality_ok":     str(quality_ok),
            "decision":       decision_reason[:250],
        })

        # ── HTML drift report ──────────────────────────────────────────────────
        if os.path.exists(report_path):
            mlflow.log_artifact(report_path, "evidently_reports")

        # ── Per-column drift CSV ───────────────────────────────────────────────
        if per_column_drift:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".csv", delete=False, newline=""
            ) as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=["column", "drift_detected", "drift_score", "stattest", "threshold"],
                )
                writer.writeheader()
                for col, info in per_column_drift.items():
                    writer.writerow({
                        "column":         col,
                        "drift_detected":  info.get("drift_detected", False),
                        "drift_score":    info.get("drift_score", 0),
                        "stattest":       info.get("stattest", ""),
                        "threshold":      info.get("threshold", ""),
                    })
                drift_csv_path = f.name
            mlflow.log_artifact(drift_csv_path, "drift_details")
            os.unlink(drift_csv_path)

        # ── Quality report JSON ────────────────────────────────────────────────
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            json.dump(quality_data, f, indent=2)
            quality_tmp = f.name
        mlflow.log_artifact(quality_tmp, "quality")
        os.unlink(quality_tmp)

        # ── Static monitoring files ────────────────────────────────────────────
        for fname, folder in [
            ("retrain_decisions.json", "decisions"),
            ("drift_trend.json",       "drift_trend"),
        ]:
            fpath = os.path.join(MONITORING_DIR, fname)
            if os.path.exists(fpath):
                mlflow.log_artifact(fpath, folder)

        if os.path.exists(INFERENCE_LOG_PATH):
            mlflow.log_artifact(INFERENCE_LOG_PATH, "inference_logs")

    summary = (
        f"alert={alert_level}  drift={drift_score:.4f}  quality_ok={quality_ok}  "
        f"retrain={should_retrain}  reason={decision_reason[:120]}"
    )
    logger.info("MLflow artifacts stored. %s", summary)
    return summary
