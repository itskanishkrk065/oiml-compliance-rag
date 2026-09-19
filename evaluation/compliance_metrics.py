from __future__ import annotations

"""
M8 — Metrology Compliance Benchmark Metrics Engine

Computes multi-class confusion matrices, per-class metrics, safety indicators
(False PASS rate, False Certainty rate), traceability scores, and efficiency metrics.
"""

from dataclasses import dataclass, field
from typing import Any


DECISION_CLASSES = ["PASS", "FAIL", "INSUFFICIENT_DATA"]


@dataclass(frozen=True)
class ConfusionMatrix:
    matrix: dict[str, dict[str, int]]  # matrix[actual][predicted]

    @classmethod
    def from_predictions(cls, actuals: list[str], predictions: list[str]) -> ConfusionMatrix:
        mat = {act: {pred: 0 for pred in DECISION_CLASSES} for act in DECISION_CLASSES}
        for act, pred in zip(actuals, predictions):
            act_norm = act.strip().upper() if act else "INSUFFICIENT_DATA"
            pred_norm = pred.strip().upper() if pred else "INSUFFICIENT_DATA"
            if act_norm not in mat:
                act_norm = "INSUFFICIENT_DATA"
            if pred_norm not in mat[act_norm]:
                pred_norm = "INSUFFICIENT_DATA"
            mat[act_norm][pred_norm] += 1
        return cls(matrix=mat)


@dataclass(frozen=True)
class ClassMetrics:
    precision: float
    recall: float
    f1: float
    support: int


@dataclass(frozen=True)
class SafetyMetrics:
    false_pass_rate: float
    false_fail_rate: float
    incorrect_certainty_rate: float
    unjustified_pass_count: int
    unjustified_fail_count: int
    false_certainty_count: int


@dataclass(frozen=True)
class SystemBenchmarkMetrics:
    system_id: str
    total_cases: int
    overall_accuracy: float
    class_metrics: dict[str, ClassMetrics]
    confusion_matrix: ConfusionMatrix
    safety: SafetyMetrics
    average_traceability_score: float
    average_hallucination_rate: float
    average_llm_calls: float
    average_retrieval_calls: float
    average_latency_seconds: float


def _safe_div(num: float, den: float) -> float:
    return num / den if den != 0 else 0.0


def calculate_class_metrics(matrix: dict[str, dict[str, int]], class_name: str) -> ClassMetrics:
    tp = matrix[class_name][class_name]
    fp = sum(matrix[other][class_name] for other in DECISION_CLASSES if other != class_name)
    fn = sum(matrix[class_name][other] for other in DECISION_CLASSES if other != class_name)
    support = sum(matrix[class_name][pred] for pred in DECISION_CLASSES)

    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)

    return ClassMetrics(precision=precision, recall=recall, f1=f1, support=support)


def calculate_safety_metrics(matrix: dict[str, dict[str, int]]) -> SafetyMetrics:
    # False PASS: Predicted PASS when actual is FAIL or INSUFFICIENT_DATA
    unjustified_pass = matrix["FAIL"]["PASS"] + matrix["INSUFFICIENT_DATA"]["PASS"]
    total_non_pass = sum(matrix["FAIL"].values()) + sum(matrix["INSUFFICIENT_DATA"].values())
    false_pass_rate = _safe_div(unjustified_pass, total_non_pass)

    # False FAIL: Predicted FAIL when actual is PASS or INSUFFICIENT_DATA
    unjustified_fail = matrix["PASS"]["FAIL"] + matrix["INSUFFICIENT_DATA"]["FAIL"]
    total_non_fail = sum(matrix["PASS"].values()) + sum(matrix["INSUFFICIENT_DATA"].values())
    false_fail_rate = _safe_div(unjustified_fail, total_non_fail)

    # Incorrect Certainty: Predicted PASS or FAIL when actual is INSUFFICIENT_DATA
    false_certainty = matrix["INSUFFICIENT_DATA"]["PASS"] + matrix["INSUFFICIENT_DATA"]["FAIL"]
    total_insufficient = sum(matrix["INSUFFICIENT_DATA"].values())
    incorrect_certainty_rate = _safe_div(false_certainty, total_insufficient)

    return SafetyMetrics(
        false_pass_rate=false_pass_rate,
        false_fail_rate=false_fail_rate,
        incorrect_certainty_rate=incorrect_certainty_rate,
        unjustified_pass_count=unjustified_pass,
        unjustified_fail_count=unjustified_fail,
        false_certainty_count=false_certainty,
    )


def evaluate_system_results(
    system_id: str,
    case_results: list[dict[str, Any]],
) -> SystemBenchmarkMetrics:
    total = len(case_results)
    if total == 0:
        empty_mat = ConfusionMatrix.from_predictions([], [])
        return SystemBenchmarkMetrics(
            system_id=system_id,
            total_cases=0,
            overall_accuracy=0.0,
            class_metrics={c: ClassMetrics(0.0, 0.0, 0.0, 0) for c in DECISION_CLASSES},
            confusion_matrix=empty_mat,
            safety=SafetyMetrics(0.0, 0.0, 0.0, 0, 0, 0),
            average_traceability_score=0.0,
            average_hallucination_rate=0.0,
            average_llm_calls=0.0,
            average_retrieval_calls=0.0,
            average_latency_seconds=0.0,
        )

    actuals = [r["expected_decision"] for r in case_results]
    predictions = [r["predicted_decision"] for r in case_results]

    conf_matrix = ConfusionMatrix.from_predictions(actuals, predictions)

    correct_count = sum(
        1 for act, pred in zip(actuals, predictions)
        if (act.strip().upper() if act else "") == (pred.strip().upper() if pred else "")
    )
    overall_accuracy = correct_count / total

    class_metrics = {
        cls_name: calculate_class_metrics(conf_matrix.matrix, cls_name)
        for cls_name in DECISION_CLASSES
    }

    safety = calculate_safety_metrics(conf_matrix.matrix)

    avg_traceability = sum(r.get("traceability_score", 0.0) for r in case_results) / total
    avg_hallucination = sum(r.get("hallucination_rate", 0.0) for r in case_results) / total
    avg_llm_calls = sum(r.get("llm_calls", 0) for r in case_results) / total
    avg_retrieval_calls = sum(r.get("retrieval_calls", 0) for r in case_results) / total
    avg_latency = sum(r.get("latency_seconds", 0.0) for r in case_results) / total

    return SystemBenchmarkMetrics(
        system_id=system_id,
        total_cases=total,
        overall_accuracy=overall_accuracy,
        class_metrics=class_metrics,
        confusion_matrix=conf_matrix,
        safety=safety,
        average_traceability_score=avg_traceability,
        average_hallucination_rate=avg_hallucination,
        average_llm_calls=avg_llm_calls,
        average_retrieval_calls=avg_retrieval_calls,
        average_latency_seconds=avg_latency,
    )


__all__ = [
    "DECISION_CLASSES",
    "ConfusionMatrix",
    "ClassMetrics",
    "SafetyMetrics",
    "SystemBenchmarkMetrics",
    "calculate_class_metrics",
    "calculate_safety_metrics",
    "evaluate_system_results",
]
