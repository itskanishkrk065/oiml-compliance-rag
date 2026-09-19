from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from scripts.reasoning_schema import (
    ReasoningOutput,
    RequirementReasoning,
)


# ============================================================================
# BASIC SET METRICS
# ============================================================================


@dataclass(frozen=True)
class SetMetrics:
    """
    Precision / recall / F1 for a set prediction task.
    """

    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float
    recall: float
    f1: float


def _safe_divide(
    numerator: float,
    denominator: float,
) -> float:
    if denominator == 0:
        return 0.0

    return numerator / denominator


def calculate_set_metrics(
    predicted: Iterable[str],
    expected: Iterable[str],
) -> SetMetrics:
    predicted_set = set(predicted)
    expected_set = set(expected)

    true_positives = len(
        predicted_set & expected_set
    )

    false_positives = len(
        predicted_set - expected_set
    )

    false_negatives = len(
        expected_set - predicted_set
    )

    precision = _safe_divide(
        true_positives,
        true_positives + false_positives,
    )

    recall = _safe_divide(
        true_positives,
        true_positives + false_negatives,
    )

    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = (
            2 * precision * recall
            / (precision + recall)
        )

    return SetMetrics(
        true_positives=true_positives,
        false_positives=false_positives,
        false_negatives=false_negatives,
        precision=precision,
        recall=recall,
        f1=f1,
    )


# ============================================================================
# REQUIREMENT EXTRACTION
# ============================================================================


def predicted_clause_ids(
    reasoning_output: ReasoningOutput,
) -> set[str]:
    return {
        requirement.clause_id
        for requirement in reasoning_output.requirements
    }


def predicted_parameter_ids(
    reasoning_output: ReasoningOutput,
) -> set[str]:
    parameters: set[str] = set()

    for requirement in reasoning_output.requirements:
        for parameter in requirement.required_parameters:
            parameters.add(parameter.parameter_id)

    return parameters


def predicted_evidence_ids(
    reasoning_output: ReasoningOutput,
) -> set[str]:
    evidence: set[str] = set()

    for requirement in reasoning_output.requirements:
        for item in requirement.required_evidence:
            evidence.add(item.evidence_id)

    return evidence


def predicted_dependency_ids(
    reasoning_output: ReasoningOutput,
) -> set[str]:
    dependencies: set[str] = set()

    for requirement in reasoning_output.requirements:
        for dependency in requirement.dependencies:
            dependencies.add(dependency.clause_id)

    return dependencies


# ============================================================================
# GOLD RECORD EXTRACTION
# ============================================================================


def gold_clause_ids(
    gold_case: dict,
) -> set[str]:
    ground_truth = gold_case["ground_truth"]

    return set(
        ground_truth.get(
            "required_clauses",
            [],
        )
    )


def gold_parameter_ids(
    gold_case: dict,
) -> set[str]:
    ground_truth = gold_case["ground_truth"]

    return set(
        ground_truth.get(
            "required_parameters",
            [],
        )
    )


def gold_evidence_ids(
    gold_case: dict,
) -> set[str]:
    ground_truth = gold_case["ground_truth"]

    return set(
        ground_truth.get(
            "evidence_requirements",
            [],
        )
    )


def gold_dependency_ids(
    gold_case: dict,
) -> set[str]:
    ground_truth = gold_case["ground_truth"]

    return set(
        ground_truth.get(
            "dependencies",
            [],
        )
    )


# ============================================================================
# APPLICABILITY
# ============================================================================


def predicted_applicability(
    requirement: RequirementReasoning,
) -> str:
    return requirement.applicability.status


def gold_applicability(
    gold_case: dict,
) -> str | None:
    applicability = gold_case["ground_truth"].get(
        "applicability"
    )

    if applicability is None:
        return None

    if isinstance(applicability, dict):
        status = applicability.get("status")

        if status is not None:
            return status

    if isinstance(applicability, str):
        return applicability

    return None


def evaluate_applicability(
    reasoning_output: ReasoningOutput,
    gold_case: dict,
) -> tuple[int, int]:
    """
    Returns:

        correct_predictions
        applicable_gold_items
    """

    expected = gold_applicability(gold_case)

    if expected is None:
        return 0, 0

    requirements = reasoning_output.requirements

    if not requirements:
        return 0, 1

    correct = sum(
        predicted_applicability(requirement) == expected
        for requirement in requirements
    )

    return int(correct > 0), 1


# ============================================================================
# STATUS
# ============================================================================


def evaluate_status(
    reasoning_output: ReasoningOutput,
    gold_case: dict,
) -> bool:
    expected = gold_case["ground_truth"].get(
        "expected_status"
    )

    if expected is None:
        return True

    return reasoning_output.status.value == expected


# ============================================================================
# CASE METRICS
# ============================================================================


@dataclass(frozen=True)
class ReasoningCaseMetrics:
    case_id: str

    clause_metrics: SetMetrics
    parameter_metrics: SetMetrics
    evidence_metrics: SetMetrics
    dependency_metrics: SetMetrics

    applicability_correct: bool | None
    status_correct: bool

    predicted_status: str
    expected_status: str | None


def evaluate_reasoning_case(
    reasoning_output: ReasoningOutput,
    gold_case: dict,
) -> ReasoningCaseMetrics:
    clause_metrics = calculate_set_metrics(
        predicted_clause_ids(reasoning_output),
        gold_clause_ids(gold_case),
    )

    parameter_metrics = calculate_set_metrics(
        predicted_parameter_ids(reasoning_output),
        gold_parameter_ids(gold_case),
    )

    evidence_metrics = calculate_set_metrics(
        predicted_evidence_ids(reasoning_output),
        gold_evidence_ids(gold_case),
    )

    dependency_metrics = calculate_set_metrics(
        predicted_dependency_ids(reasoning_output),
        gold_dependency_ids(gold_case),
    )

    expected_applicability = gold_applicability(
        gold_case
    )

    if expected_applicability is None:
        applicability_correct = None
    else:
        correct, total = evaluate_applicability(
            reasoning_output,
            gold_case,
        )

        applicability_correct = (
            correct == total == 1
        )

    expected_status = gold_case["ground_truth"].get(
        "expected_status"
    )

    status_correct = evaluate_status(
        reasoning_output,
        gold_case,
    )

    return ReasoningCaseMetrics(
        case_id=gold_case["case_id"],
        clause_metrics=clause_metrics,
        parameter_metrics=parameter_metrics,
        evidence_metrics=evidence_metrics,
        dependency_metrics=dependency_metrics,
        applicability_correct=applicability_correct,
        status_correct=status_correct,
        predicted_status=reasoning_output.status.value,
        expected_status=expected_status,
    )


# ============================================================================
# AGGREGATION
# ============================================================================


@dataclass(frozen=True)
class AggregateReasoningMetrics:
    case_count: int

    clause_precision: float
    clause_recall: float
    clause_f1: float

    parameter_precision: float
    parameter_recall: float
    parameter_f1: float

    evidence_precision: float
    evidence_recall: float
    evidence_f1: float

    dependency_precision: float
    dependency_recall: float
    dependency_f1: float

    applicability_accuracy: float
    status_accuracy: float


def _macro_average(
    values: Sequence[float],
) -> float:
    if not values:
        return 0.0

    return sum(values) / len(values)


def aggregate_reasoning_metrics(
    case_metrics: Sequence[ReasoningCaseMetrics],
) -> AggregateReasoningMetrics:
    if not case_metrics:
        return AggregateReasoningMetrics(
            case_count=0,
            clause_precision=0.0,
            clause_recall=0.0,
            clause_f1=0.0,
            parameter_precision=0.0,
            parameter_recall=0.0,
            parameter_f1=0.0,
            evidence_precision=0.0,
            evidence_recall=0.0,
            evidence_f1=0.0,
            dependency_precision=0.0,
            dependency_recall=0.0,
            dependency_f1=0.0,
            applicability_accuracy=0.0,
            status_accuracy=0.0,
        )

    applicability_values = [
        float(metric.applicability_correct)
        for metric in case_metrics
        if metric.applicability_correct is not None
    ]

    return AggregateReasoningMetrics(
        case_count=len(case_metrics),

        clause_precision=_macro_average([
            metric.clause_metrics.precision
            for metric in case_metrics
        ]),
        clause_recall=_macro_average([
            metric.clause_metrics.recall
            for metric in case_metrics
        ]),
        clause_f1=_macro_average([
            metric.clause_metrics.f1
            for metric in case_metrics
        ]),

        parameter_precision=_macro_average([
            metric.parameter_metrics.precision
            for metric in case_metrics
        ]),
        parameter_recall=_macro_average([
            metric.parameter_metrics.recall
            for metric in case_metrics
        ]),
        parameter_f1=_macro_average([
            metric.parameter_metrics.f1
            for metric in case_metrics
        ]),

        evidence_precision=_macro_average([
            metric.evidence_metrics.precision
            for metric in case_metrics
        ]),
        evidence_recall=_macro_average([
            metric.evidence_metrics.recall
            for metric in case_metrics
        ]),
        evidence_f1=_macro_average([
            metric.evidence_metrics.f1
            for metric in case_metrics
        ]),

        dependency_precision=_macro_average([
            metric.dependency_metrics.precision
            for metric in case_metrics
        ]),
        dependency_recall=_macro_average([
            metric.dependency_metrics.recall
            for metric in case_metrics
        ]),
        dependency_f1=_macro_average([
            metric.dependency_metrics.f1
            for metric in case_metrics
        ]),

        applicability_accuracy=_macro_average(
            applicability_values
        ),

        status_accuracy=_macro_average([
            float(metric.status_correct)
            for metric in case_metrics
        ]),
    )


__all__ = [
    "SetMetrics",
    "ReasoningCaseMetrics",
    "AggregateReasoningMetrics",
    "calculate_set_metrics",
    "predicted_clause_ids",
    "predicted_parameter_ids",
    "predicted_evidence_ids",
    "predicted_dependency_ids",
    "gold_clause_ids",
    "gold_parameter_ids",
    "gold_evidence_ids",
    "gold_dependency_ids",
    "evaluate_applicability",
    "evaluate_status",
    "evaluate_reasoning_case",
    "aggregate_reasoning_metrics",
]