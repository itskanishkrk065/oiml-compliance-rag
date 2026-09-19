from __future__ import annotations

"""
M9 — Deterministic Criterion Computability Gate.

Purpose
-------
Answer one question deterministically, BEFORE the agent is allowed to
retrieve anything else:

    Are the validated regulatory criteria already computable from the
    currently available parameter universe?

Semantics (enforced by System D before any further retrieval):

    any computable criterion FALSE
        -> FAIL (the LLM cannot override this by requesting more
           evidence, unless required evidence integrity checks failed)

    all computable criteria TRUE (+ required evidence supported)
        -> PASS

    any criterion UNRESOLVED (missing parameters)
        -> information acquisition may continue, but only for
           genuinely missing blocking parameters

Evidence validity is a SEPARATE axis from criterion computability and
is evaluated by M7. This module never decides evidence questions.

This module is fully deterministic (M3 only), contains no LLM calls,
and contains no case-specific logic.
"""

from dataclasses import dataclass, field
from typing import Any

from evaluation.evaluator import EvaluationResult, EvaluationState, evaluate
from evidence.parameter_necessity import (
    classify_requirement_necessity,
)


@dataclass(frozen=True)
class CriterionAssessment:
    """
    Computability assessment for one criterion.
    """

    clause_id: str
    criterion_id: str
    state: EvaluationState
    missing_parameters: tuple[str, ...] = ()


@dataclass(frozen=True)
class ComputabilityAssessment:
    """
    Aggregate computability assessment for one reasoning output.
    """

    has_criteria: bool

    criteria: tuple[CriterionAssessment, ...] = field(default_factory=tuple)

    # Records produced by the M3 pass (calculations + criteria).
    calculation_records: tuple[EvaluationResult, ...] = field(default_factory=tuple)
    criterion_records: tuple[EvaluationResult, ...] = field(default_factory=tuple)

    # Aggregates over criteria only.
    any_false: bool = False
    all_true: bool = False
    any_unresolved: bool = False

    # Parameters that are genuinely missing for unresolved criteria
    # (blocking inputs of requirements with unresolved criteria).
    missing_parameters: frozenset[str] = frozenset()

    # Decision mirroring System D's M3 aggregation semantics.
    decision: str = "INSUFFICIENT_DATA"


def _missing_inputs_for_requirement(
    requirement: Any,
    parameter_universe: dict[str, Any],
    necessity: Any,
) -> set[str]:
    """
    Determine which blocking input parameters of a requirement are
    absent from the universe (synonym-aware).
    """

    from evidence.parameter_necessity import parameter_is_available

    available = set(parameter_universe.keys())

    missing: set[str] = set()
    for pid in necessity.blocking_parameter_ids:
        if not parameter_is_available(pid, available):
            missing.add(pid)

    return missing


def run_deterministic_evaluation(
    canonical: Any,
    parameter_universe: dict[str, Any],
) -> tuple[list[EvaluationResult], list[EvaluationResult], list[CriterionAssessment]]:
    """
    Run the canonical M3 pass over a reasoning output.

    Mirrors the original System D evaluation semantics exactly:

        1. each requirement's calculations are evaluated in declaration
           order and TRUE-valued outputs are fed back as parameters;
        2. each requirement's criteria are then evaluated;
        3. per-criterion assessments are recorded with their missing
           blocking parameters.

    Returns (calculation_records, criterion_records, assessments).
    """

    params = dict(parameter_universe)
    calc_records: list[EvaluationResult] = []
    crit_records: list[EvaluationResult] = []
    assessments: list[CriterionAssessment] = []

    for requirement in getattr(canonical, "requirements", []) or []:
        necessity = classify_requirement_necessity(requirement)

        for calc_reasoning in getattr(requirement, "calculations", []) or []:
            calc = getattr(calc_reasoning, "calculation", calc_reasoning)
            expr = getattr(calc, "expression", None)
            if expr is None:
                continue
            result = evaluate(expr, params)
            calc_records.append(result)
            if result.state == EvaluationState.TRUE and result.value is not None:
                value = getattr(result.value, "value", result.value)
                params[str(calc.output_parameter_id)] = value

        missing_inputs = _missing_inputs_for_requirement(
            requirement, params, necessity
        )

        for crit_reasoning in getattr(requirement, "criteria", []) or []:
            crit = getattr(crit_reasoning, "criterion", crit_reasoning)
            expr = getattr(crit, "expression", None)
            if expr is None:
                continue
            result = evaluate(expr, params)
            crit_records.append(result)

            if result.state == EvaluationState.UNRESOLVED:
                missing = tuple(sorted(missing_inputs))
            else:
                missing = ()

            assessments.append(
                CriterionAssessment(
                    clause_id=str(requirement.clause_id),
                    criterion_id=str(getattr(crit, "criterion_id", "unknown")),
                    state=result.state,
                    missing_parameters=missing,
                )
            )

    return calc_records, crit_records, assessments


def aggregate_decision(criterion_records: list[EvaluationResult]) -> str:
    """
    System D's deterministic aggregation semantics over M3 records.
    """

    if not criterion_records:
        return "INSUFFICIENT_DATA"

    if any(r.state == EvaluationState.FALSE for r in criterion_records):
        return "FAIL"
    if any(r.state == EvaluationState.UNRESOLVED for r in criterion_records):
        return "INSUFFICIENT_DATA"
    if all(r.state == EvaluationState.TRUE for r in criterion_records):
        return "PASS"
    return "INSUFFICIENT_DATA"


def assess_criterion_computability(
    canonical: Any,
    parameter_universe: dict[str, Any],
) -> ComputabilityAssessment:
    """
    Classify the computability of every criterion in a canonical
    reasoning output against the available parameter universe.
    """

    calc_records, crit_records, assessments = run_deterministic_evaluation(
        canonical, parameter_universe
    )

    has_criteria = bool(crit_records)

    any_false = any(a.state == EvaluationState.FALSE for a in assessments)
    all_true = bool(assessments) and all(
        a.state == EvaluationState.TRUE for a in assessments
    )
    any_unresolved = any(a.state == EvaluationState.UNRESOLVED for a in assessments)

    missing: set[str] = set()
    for assessment in assessments:
        if assessment.state == EvaluationState.UNRESOLVED:
            missing.update(assessment.missing_parameters)

    return ComputabilityAssessment(
        has_criteria=has_criteria,
        criteria=tuple(assessments),
        calculation_records=tuple(calc_records),
        criterion_records=tuple(crit_records),
        any_false=any_false,
        all_true=all_true,
        any_unresolved=any_unresolved,
        missing_parameters=frozenset(missing),
        decision=aggregate_decision(crit_records),
    )


__all__ = [
    "CriterionAssessment",
    "ComputabilityAssessment",
    "run_deterministic_evaluation",
    "aggregate_decision",
    "assess_criterion_computability",
]
