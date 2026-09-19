from __future__ import annotations

"""
M7 — Deterministic Evidence Verification Benchmark Metrics

Evaluates deterministic performance of EvidenceVerifier against gold benchmark cases.
"""

from dataclasses import dataclass
from typing import Any

from evidence.evidence_schema import EvidenceVerificationResult, EvidenceVerificationStatus


@dataclass(frozen=True)
class EvidenceCaseEvaluation:
    case_id: str
    status_match: bool
    expected_status: str
    actual_status: str
    parameters_match: bool
    missing_evidence_match: bool
    missing_parameters_match: bool
    conflict_match: bool
    passed: bool


@dataclass(frozen=True)
class EvidenceBenchmarkReport:
    total_cases: int
    passed_cases: int
    status_accuracy: float
    parameter_accuracy: float
    missing_evidence_accuracy: float
    missing_parameter_accuracy: float
    conflict_accuracy: float
    case_evaluations: list[EvidenceCaseEvaluation]

    @property
    def is_perfect(self) -> bool:
        return self.passed_cases == self.total_cases


def evaluate_evidence_case(
    actual: EvidenceVerificationResult,
    gold_case: dict[str, Any],
) -> EvidenceCaseEvaluation:
    case_id = gold_case["case_id"]
    ground_truth = gold_case["ground_truth"]

    expected_status = ground_truth["expected_status"]
    actual_status = actual.overall_status.value
    status_match = (actual_status == expected_status)

    expected_verified_params = ground_truth.get("expected_verified_parameters", {})
    params_match = (actual.verified_parameters == expected_verified_params)

    # Collect actual missing evidence and parameters across all requirement verifications
    actual_missing_evidence: set[str] = set()
    actual_missing_params: set[str] = set()
    actual_conflicts: set[str] = set()

    for req_verif in actual.requirement_verifications:
        actual_missing_evidence.update(req_verif.missing_evidence_ids)
        actual_missing_params.update(req_verif.missing_parameter_ids)
        actual_conflicts.update(req_verif.conflicting_parameter_ids)

    expected_missing_evidence = set(ground_truth.get("expected_missing_evidence", []))
    missing_evidence_match = (actual_missing_evidence == expected_missing_evidence)

    expected_missing_params = set(ground_truth.get("expected_missing_parameters", []))
    missing_params_match = (actual_missing_params == expected_missing_params)

    expected_conflicts = set(ground_truth.get("expected_conflicting_parameters", []))
    conflict_match = (actual_conflicts == expected_conflicts)

    passed = (
        status_match
        and params_match
        and missing_evidence_match
        and missing_params_match
        and conflict_match
    )

    return EvidenceCaseEvaluation(
        case_id=case_id,
        status_match=status_match,
        expected_status=expected_status,
        actual_status=actual_status,
        parameters_match=params_match,
        missing_evidence_match=missing_evidence_match,
        missing_parameters_match=missing_params_match,
        conflict_match=conflict_match,
        passed=passed,
    )


def evaluate_evidence_benchmark(
    evaluations: list[EvidenceCaseEvaluation],
) -> EvidenceBenchmarkReport:
    total = len(evaluations)
    if total == 0:
        return EvidenceBenchmarkReport(
            total_cases=0,
            passed_cases=0,
            status_accuracy=0.0,
            parameter_accuracy=0.0,
            missing_evidence_accuracy=0.0,
            missing_parameter_accuracy=0.0,
            conflict_accuracy=0.0,
            case_evaluations=[],
        )

    passed_count = sum(1 for e in evaluations if e.passed)
    status_matches = sum(1 for e in evaluations if e.status_match)
    param_matches = sum(1 for e in evaluations if e.parameters_match)
    missing_ev_matches = sum(1 for e in evaluations if e.missing_evidence_match)
    missing_param_matches = sum(1 for e in evaluations if e.missing_parameters_match)
    conflict_matches = sum(1 for e in evaluations if e.conflict_match)

    return EvidenceBenchmarkReport(
        total_cases=total,
        passed_cases=passed_count,
        status_accuracy=status_matches / total,
        parameter_accuracy=param_matches / total,
        missing_evidence_accuracy=missing_ev_matches / total,
        missing_parameter_accuracy=missing_param_matches / total,
        conflict_accuracy=conflict_matches / total,
        case_evaluations=evaluations,
    )


__all__ = [
    "EvidenceCaseEvaluation",
    "EvidenceBenchmarkReport",
    "evaluate_evidence_case",
    "evaluate_evidence_benchmark",
]
