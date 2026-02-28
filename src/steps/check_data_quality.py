"""
Step: check_data_quality
Standalone data-quality gate: inspects current inference data for anomalies
(out-of-range pixel values, extreme brightness, near-zero variance batches)
before drift analysis so issues can be flagged early.

Outputs
-------
quality_ok    – bool  : True when data passes all quality checks
quality_report – str  : JSON string with detailed quality metrics
"""

import json
import numpy as np
from typing import Tuple, Annotated
from zenml import step
from zenml.logger import get_logger
from src.utils.config import DATA_QUALITY_RANGE_SIGMA

logger = get_logger(__name__)


@step
def check_data_quality(
    reference_data: np.ndarray,
    current_data: np.ndarray,
) -> Tuple[
    Annotated[bool, "quality_ok"],
    Annotated[str,  "quality_report"],
]:
    """
    Run lightweight data quality checks on the current inference batch.

    Checks performed
    ----------------
    1. Value range  – all pixels must be in [0, 1] after normalisation
    2. Brightness   – mean pixel value within reference mean ± DATA_QUALITY_RANGE_SIGMA * std
    3. Variance     – batch std must be ≥ 1% of reference std (detects blank / constant batches)
    4. NaN / Inf    – no non-finite values allowed
    5. Shape        – current data must have same spatial dimensions as reference
    """
    issues = []
    metrics = {}

    # ── 1. Shape check ────────────────────────────────────────────────────────
    if reference_data.shape[1:] != current_data.shape[1:]:
        issues.append(
            f"shape_mismatch: ref={reference_data.shape[1:]} cur={current_data.shape[1:]}"
        )
    metrics["ref_shape"]  = list(reference_data.shape)
    metrics["cur_shape"]  = list(current_data.shape)

    # ── 2. NaN / Inf check ───────────────────────────────────────────────────
    n_nan = int(np.sum(~np.isfinite(current_data)))
    if n_nan > 0:
        issues.append(f"non_finite_values: count={n_nan}")
    metrics["n_non_finite"] = n_nan

    # ── 3. Value range [0, 1] ────────────────────────────────────────────────
    cur_min = float(np.min(current_data))
    cur_max = float(np.max(current_data))
    metrics["cur_min"] = round(cur_min, 4)
    metrics["cur_max"] = round(cur_max, 4)
    if cur_min < -0.01 or cur_max > 1.01:
        issues.append(f"out_of_range: min={cur_min:.4f}  max={cur_max:.4f}")

    # ── 4. Brightness anomaly ────────────────────────────────────────────────
    ref_mean = float(np.mean(reference_data))
    cur_mean = float(np.mean(current_data))
    ref_std  = float(np.std(reference_data))
    metrics["ref_mean_brightness"] = round(ref_mean, 4)
    metrics["cur_mean_brightness"] = round(cur_mean, 4)
    metrics["ref_std"]             = round(ref_std, 4)
    brightness_z = abs(cur_mean - ref_mean) / (ref_std + 1e-8)
    metrics["brightness_z_score"]  = round(brightness_z, 4)
    if brightness_z > DATA_QUALITY_RANGE_SIGMA:
        issues.append(
            f"brightness_anomaly: z={brightness_z:.2f} (threshold={DATA_QUALITY_RANGE_SIGMA})"
        )

    # ── 5. Variance collapse ─────────────────────────────────────────────────
    cur_std = float(np.std(current_data))
    metrics["cur_std"] = round(cur_std, 4)
    variance_ratio = cur_std / (ref_std + 1e-8)
    metrics["variance_ratio"] = round(variance_ratio, 4)
    if variance_ratio < 0.01:
        issues.append(
            f"variance_collapse: cur_std={cur_std:.6f}  ref_std={ref_std:.6f}  ratio={variance_ratio:.4f}"
        )

    quality_ok = len(issues) == 0

    report = {
        "quality_ok":    quality_ok,
        "n_issues":      len(issues),
        "issues":        issues,
        "metrics":       metrics,
    }

    if quality_ok:
        logger.info("Data quality check PASSED – all %d checks OK", 5)
    else:
        logger.warning(
            "Data quality check FAILED – %d issue(s) found: %s",
            len(issues), issues,
        )

    return quality_ok, json.dumps(report, indent=2)
