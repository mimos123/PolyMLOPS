"""
ZenML Monitoring Pipeline for CIFAR-10 drift detection.

Steps
-----
1. collect_inference_data  – load reference + current batch (optional drift sim)
2. check_data_quality      – shape / NaN / brightness / variance gate
3. run_evidently_report    – DataDriftPreset + DataQualityPreset → HTML + JSON
4. trigger_decision        – staged thresholds + consecutive guard + cooldown
5. store_monitoring_artifacts – upload everything to MLflow
"""
from zenml import pipeline

from src.steps.collect_inference_data     import collect_inference_data
from src.steps.check_data_quality         import check_data_quality
from src.steps.run_evidently_report       import run_evidently_report
from src.steps.trigger_decision           import trigger_decision
from src.steps.store_monitoring_artifacts import store_monitoring_artifacts


@pipeline(name="monitoring_pipeline", enable_cache=False)
def monitoring_pipeline(simulate_drift: bool = False):
    """
    Full monitoring pipeline:
      collect → quality gate → drift report → retrain decision → store artifacts
    """

    # 1. Collect reference + current inference data
    reference_data, current_data = collect_inference_data(
        simulate_drift=simulate_drift,
    )

    # 2. Lightweight data quality gate (runs before expensive Evidently report)
    quality_ok, quality_report = check_data_quality(
        reference_data=reference_data,
        current_data=current_data,
    )

    # 3. Full Evidently report: DataDriftPreset + DataQualityPreset
    drift_detected, drift_score, quality_score, report_path, drift_details = run_evidently_report(
        reference_data=reference_data,
        current_data=current_data,
    )

    # 4. Advanced trigger decision with staged thresholds + guards
    should_retrain, decision_reason, alert_level = trigger_decision(
        drift_detected=drift_detected,
        drift_score=drift_score,
        quality_ok=quality_ok,
        quality_report=quality_report,
    )

    # 5. Store all artifacts + metrics to MLflow
    summary = store_monitoring_artifacts(
        drift_detected=drift_detected,
        drift_score=drift_score,
        quality_score=quality_score,
        report_path=report_path,
        drift_details=drift_details,
        quality_ok=quality_ok,
        quality_report=quality_report,
        should_retrain=should_retrain,
        decision_reason=decision_reason,
        alert_level=alert_level,
    )

    return summary

