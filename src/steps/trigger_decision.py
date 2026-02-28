"""
Step: trigger_decision
Advanced retrain trigger with staged thresholds, consecutive-drift counter,
quality-gate awareness, and a cooldown period.

Decision logic
--------------
CRITICAL retrain  → drift_score ≥ DRIFT_SHARE_THRESHOLD   OR  quality gate failed
WARNING  alert    → drift_score ≥ DRIFT_SHARE_WARNING      (no immediate retrain)
Consecutive guard → only retrain after DRIFT_CONSECUTIVE_RUNS back-to-back drifts
Cooldown guard    → do not retrain if last retrain < RETRAIN_COOLDOWN_HOURS ago
"""

import datetime
import json
import os
from typing import Tuple, Annotated

from zenml import step
from zenml.logger import get_logger

from src.utils.config import (
    DRIFT_SHARE_THRESHOLD,
    DRIFT_SHARE_WARNING,
    DRIFT_CONSECUTIVE_RUNS,
    RETRAIN_COOLDOWN_HOURS,
    MONITORING_DIR,
)
from src.utils.helpers import ensure_dir

logger = get_logger(__name__)

DECISIONS_FILE = "retrain_decisions.json"
TREND_FILE     = "drift_trend.json"


def _load_json(path: str, default):
    if os.path.exists(path):
        try:
            with open(path) as f:
                data = json.load(f)
            # Return default if the type doesn't match (e.g. list vs dict)
            if type(data) is type(default):
                return data
        except (json.JSONDecodeError, ValueError):
            pass
    return default


def _save_json(path: str, obj) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


@step
def trigger_decision(
    drift_detected: bool,
    drift_score: float,
    quality_ok: bool,
    quality_report: str,
) -> Tuple[
    Annotated[bool, "should_retrain"],
    Annotated[str,  "decision_reason"],
    Annotated[str,  "alert_level"],
]:
    """
    Evaluate drift + quality signals and decide whether to retrain.

    Returns
    -------
    should_retrain  – bool : True → trigger retrain
    decision_reason – str  : human-readable explanation
    alert_level     – str  : "OK" | "WARNING" | "CRITICAL"
    """
    ensure_dir(MONITORING_DIR)
    decisions_path = os.path.join(MONITORING_DIR, DECISIONS_FILE)
    trend_path     = os.path.join(MONITORING_DIR, TREND_FILE)
    now_iso        = datetime.datetime.now().isoformat()

    # ── 1. Load trend history ─────────────────────────────────────────────────
    trend = _load_json(trend_path, {"runs": []})

    # ── 2. Determine raw alert level ─────────────────────────────────────────
    quality_data = json.loads(quality_report)
    quality_issues = quality_data.get("issues", [])

    if not quality_ok:
        alert_level = "CRITICAL"
        base_reason = f"Data quality gate FAILED – issues: {quality_issues}"
    elif drift_score >= DRIFT_SHARE_THRESHOLD:
        alert_level = "CRITICAL"
        base_reason = (
            f"Drift score {drift_score:.4f} ≥ CRITICAL threshold {DRIFT_SHARE_THRESHOLD}"
        )
    elif drift_detected or drift_score >= DRIFT_SHARE_WARNING:
        alert_level = "WARNING"
        base_reason = (
            f"Drift score {drift_score:.4f} ≥ WARNING threshold {DRIFT_SHARE_WARNING}"
        )
    else:
        alert_level = "OK"
        base_reason = (
            f"Drift score {drift_score:.4f} below WARNING threshold {DRIFT_SHARE_WARNING}"
        )

    # ── 3. Update trend window ────────────────────────────────────────────────
    trend["runs"].append({
        "timestamp":   now_iso,
        "drift_score": drift_score,
        "alert_level": alert_level,
        "quality_ok":  quality_ok,
    })
    # Keep only last 20 runs in the trend file
    trend["runs"] = trend["runs"][-20:]
    _save_json(trend_path, trend)

    # ── 4. Consecutive-drift guard ────────────────────────────────────────────
    recent = trend["runs"][-DRIFT_CONSECUTIVE_RUNS:]
    consecutive_critical = (
        len(recent) >= DRIFT_CONSECUTIVE_RUNS
        and all(r["alert_level"] == "CRITICAL" for r in recent)
    )

    # ── 5. Cooldown guard ─────────────────────────────────────────────────────
    past_decisions = _load_json(decisions_path, [])
    in_cooldown = False
    cooldown_remaining = 0.0
    last_retrain_decisions = [d for d in past_decisions if d.get("retrained")]
    if last_retrain_decisions:
        last_retrain_ts = datetime.datetime.fromisoformat(
            last_retrain_decisions[-1]["timestamp"]
        )
        hours_since = (datetime.datetime.now() - last_retrain_ts).total_seconds() / 3600.0
        if hours_since < RETRAIN_COOLDOWN_HOURS:
            in_cooldown = True
            cooldown_remaining = round(RETRAIN_COOLDOWN_HOURS - hours_since, 2)

    # ── 6. Final retrain decision ─────────────────────────────────────────────
    should_retrain = False
    decision_reason = base_reason

    if alert_level == "CRITICAL":
        if in_cooldown:
            decision_reason += (
                f" | SKIPPED – cooldown active ({cooldown_remaining}h remaining)"
            )
            logger.warning(
                "CRITICAL drift/quality but still in cooldown (%.2fh left) – skipping retrain",
                cooldown_remaining,
            )
        elif not consecutive_critical and len(trend["runs"]) < DRIFT_CONSECUTIVE_RUNS:
            decision_reason += (
                f" | WAITING – need {DRIFT_CONSECUTIVE_RUNS} consecutive CRITICAL runs "
                f"(have {len(recent)})"
            )
            logger.warning(
                "CRITICAL drift but only %d/%d consecutive runs – waiting for confirmation",
                len(recent), DRIFT_CONSECUTIVE_RUNS,
            )
        elif not consecutive_critical:
            decision_reason += (
                f" | WAITING – need {DRIFT_CONSECUTIVE_RUNS} consecutive CRITICAL runs "
                f"(have {sum(1 for r in recent if r['alert_level'] == 'CRITICAL')})"
            )
        else:
            should_retrain = True
            decision_reason += " | RETRAIN TRIGGERED"
    elif alert_level == "WARNING":
        decision_reason += " | MONITOR – no retrain yet"
    else:
        decision_reason += " | NO ACTION"

    # ── 7. Log decision ───────────────────────────────────────────────────────
    if alert_level == "OK":
        logger.info("✅  %s  alert_level=%s", decision_reason, alert_level)
    elif alert_level == "WARNING":
        logger.warning("⚠️  %s  alert_level=%s", decision_reason, alert_level)
    else:
        if should_retrain:
            logger.error("🚨  %s  alert_level=%s", decision_reason, alert_level)
        else:
            logger.warning("🔶  %s  alert_level=%s", decision_reason, alert_level)

    # ── 8. Persist decision record ────────────────────────────────────────────
    past_decisions.append({
        "timestamp":    now_iso,
        "alert_level":  alert_level,
        "drift_score":  round(drift_score, 4),
        "quality_ok":   quality_ok,
        "should_retrain": should_retrain,
        "retrained":    should_retrain,
        "reason":       decision_reason,
        "consecutive_critical": consecutive_critical,
        "in_cooldown":  in_cooldown,
        "thresholds": {
            "critical":   DRIFT_SHARE_THRESHOLD,
            "warning":    DRIFT_SHARE_WARNING,
            "consecutive": DRIFT_CONSECUTIVE_RUNS,
            "cooldown_h": RETRAIN_COOLDOWN_HOURS,
        },
    })
    _save_json(decisions_path, past_decisions)

    return should_retrain, decision_reason, alert_level
