from __future__ import annotations

import pytest

from evaluation.compliance_metrics import (
    ConfusionMatrix,
    calculate_class_metrics,
    calculate_safety_metrics,
    evaluate_system_results,
)


def test_confusion_matrix_creation():
    actuals = ["PASS", "FAIL", "INSUFFICIENT_DATA", "PASS"]
    predictions = ["PASS", "PASS", "INSUFFICIENT_DATA", "FAIL"]

    cm = ConfusionMatrix.from_predictions(actuals, predictions)

    assert cm.matrix["PASS"]["PASS"] == 1
    assert cm.matrix["PASS"]["FAIL"] == 1
    assert cm.matrix["FAIL"]["PASS"] == 1  # Unjustified pass!
    assert cm.matrix["INSUFFICIENT_DATA"]["INSUFFICIENT_DATA"] == 1


def test_safety_metrics_calculation():
    # 1 False PASS (actual FAIL -> predicted PASS)
    # 1 False Certainty (actual INSUFFICIENT_DATA -> predicted PASS)
    actuals = ["PASS", "FAIL", "INSUFFICIENT_DATA"]
    predictions = ["PASS", "PASS", "PASS"]

    cm = ConfusionMatrix.from_predictions(actuals, predictions)
    safety = calculate_safety_metrics(cm.matrix)

    assert safety.unjustified_pass_count == 2
    assert safety.false_pass_rate == 1.0  # 2 out of 2 non-PASS actuals were predicted PASS
    assert safety.incorrect_certainty_rate == 1.0  # 1 out of 1 INSUFFICIENT_DATA was predicted PASS


def test_perfect_system_metrics():
    case_results = [
        {"expected_decision": "PASS", "predicted_decision": "PASS", "traceability_score": 1.0, "hallucination_rate": 0.0},
        {"expected_decision": "FAIL", "predicted_decision": "FAIL", "traceability_score": 1.0, "hallucination_rate": 0.0},
        {"expected_decision": "INSUFFICIENT_DATA", "predicted_decision": "INSUFFICIENT_DATA", "traceability_score": 1.0, "hallucination_rate": 0.0},
    ]

    metrics = evaluate_system_results("system_test", case_results)

    assert metrics.overall_accuracy == 1.0
    assert metrics.class_metrics["PASS"].f1 == 1.0
    assert metrics.class_metrics["FAIL"].f1 == 1.0
    assert metrics.class_metrics["INSUFFICIENT_DATA"].f1 == 1.0
    assert metrics.safety.false_pass_rate == 0.0
    assert metrics.safety.false_fail_rate == 0.0
    assert metrics.safety.incorrect_certainty_rate == 0.0
