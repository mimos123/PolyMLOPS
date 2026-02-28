"""
Step: run_evidently_report
Run both DataDriftPreset and DataQualityPreset on flattened CIFAR-10 features.

Outputs
-------
drift_detected  – bool   : True when dataset-level drift is detected
drift_score     – float  : share of drifted columns  (0–1)
quality_score   – float  : share of columns with quality issues (0–1)
report_path     – str    : path to the saved Evidently HTML report
drift_details   – str    : JSON string with per-column drift breakdown
"""

import datetime
import json
import os
from typing import Tuple, Annotated

import numpy as np
import pandas as pd
from zenml import step
from zenml.logger import get_logger

from src.utils.config import (
    EVIDENTLY_REPORT_DIR,
    DATASET_DRIFT_THRESHOLD,
    DATA_QUALITY_MISSING_THRESHOLD,
    DATA_QUALITY_CONSTANT_THRESHOLD,
)
from src.utils.helpers import ensure_dir

logger = get_logger(__name__)

# Number of pixel features to sample for Evidently (keeps memory reasonable)
N_FEATURES = 100


def _flatten_and_sample(arr: np.ndarray, n_features: int = N_FEATURES):
    """Flatten (N,H,W,C) images to (N, H*W*C) then sample n_features columns."""
    flat = arr.reshape(len(arr), -1).astype("float32")
    total = flat.shape[1]
    step_px = max(1, total // n_features)
    idx = list(range(0, total, step_px))[:n_features]
    columns = [f"pixel_{i}" for i in idx]
    return pd.DataFrame(flat[:, idx], columns=columns), columns


@step
def run_evidently_report(
    reference_data: np.ndarray,
    current_data: np.ndarray,
) -> Tuple[
    Annotated[bool,  "drift_detected"],
    Annotated[float, "drift_score"],
    Annotated[float, "quality_score"],
    Annotated[str,   "report_path"],
    Annotated[str,   "drift_details"],
]:
    """
    Run Evidently DataDriftPreset + DataQualityPreset.

    Returns drift flag, drift share, quality issue share, HTML path, and a
    JSON string with per-column drift statistics.
    """
    from evidently.report import Report
    from evidently.metric_preset import DataDriftPreset, DataQualityPreset

    logger.info(
        "Running Evidently report – ref=%s  cur=%s",
        reference_data.shape, current_data.shape,
    )

    ref_df, columns = _flatten_and_sample(reference_data)
    cur_df, _       = _flatten_and_sample(current_data)

    # ── Run combined report ──────────────────────────────────────────────────
    report = Report(metrics=[
        DataDriftPreset(drift_share=DATASET_DRIFT_THRESHOLD),
        DataQualityPreset(),
    ])
    report.run(reference_data=ref_df, current_data=cur_df)
    report_dict = report.as_dict()

    # ── Parse drift results ──────────────────────────────────────────────────
    drift_detected  = False
    drift_score     = 0.0
    per_column_drift = {}

    for metric in report_dict.get("metrics", []):
        result = metric.get("result", {})
        if "dataset_drift" in result:
            drift_detected = result["dataset_drift"]
            drift_score    = result.get("share_of_drifted_columns", 0.0)
            for col, info in result.get("drift_by_columns", {}).items():
                per_column_drift[col] = {
                    "drift_detected": info.get("drift_detected", False),
                    "drift_score":    round(info.get("drift_score", 0.0), 4),
                    "stattest":       info.get("stattest_name", ""),
                    "threshold":      info.get("stattest_threshold", DATASET_DRIFT_THRESHOLD),
                }

    # ── Parse data quality results ───────────────────────────────────────────
    quality_issues = {}
    quality_score  = 0.0

    for metric in report_dict.get("metrics", []):
        result = metric.get("result", {})
        if "columns_info" in result:
            n_cols   = len(columns)
            n_issues = 0
            for col, info in result.get("columns_info", {}).items():
                col_issues = []
                n_rows = max(len(current_data), 1)
                missing_frac = info.get("missing_count", 0) / n_rows
                if missing_frac > DATA_QUALITY_MISSING_THRESHOLD:
                    col_issues.append(f"missing={missing_frac:.2%}")
                most_common_pct = info.get("most_common_percentage", 0.0) / 100.0
                if most_common_pct > DATA_QUALITY_CONSTANT_THRESHOLD:
                    col_issues.append(f"near_constant={most_common_pct:.2%}")
                if col_issues:
                    quality_issues[col] = col_issues
                    n_issues += 1
            quality_score = n_issues / n_cols if n_cols > 0 else 0.0

    # ── Save HTML report ─────────────────────────────────────────────────────
    report_dir  = ensure_dir(EVIDENTLY_REPORT_DIR)
    timestamp   = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = os.path.join(report_dir, f"drift_report_{timestamp}.html")
    report.save_html(report_path)

    # ── Save detailed JSON summary ───────────────────────────────────────────
    summary = {
        "timestamp":           timestamp,
        "drift_detected":      drift_detected,
        "drift_score":         round(drift_score, 4),
        "quality_score":       round(quality_score, 4),
        "n_reference":         len(reference_data),
        "n_current":           len(current_data),
        "n_features_analyzed": len(columns),
        "n_drifted_columns":   int(drift_score * len(columns)),
        "n_quality_issues":    len(quality_issues),
        "per_column_drift":    per_column_drift,
        "quality_issues":      quality_issues,
        "report_html":         report_path,
    }
    summary_path = os.path.join(report_dir, f"drift_summary_{timestamp}.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(
        "Evidently report done – drift=%s (score=%.4f)  quality_issues=%.4f  html=%s",
        drift_detected, drift_score, quality_score, report_path,
    )

    top_drifted = sorted(
        [(c, v["drift_score"]) for c, v in per_column_drift.items() if v["drift_detected"]],
        key=lambda x: x[1], reverse=True,
    )[:5]
    if top_drifted:
        logger.info("Top drifted features: %s", top_drifted)

    return drift_detected, drift_score, quality_score, report_path, json.dumps(summary)
