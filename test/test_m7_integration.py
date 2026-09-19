from __future__ import annotations

"""
M7 Integration Tests

Verifies the integration boundary:
    M5 Reasoning -> Canonicalization -> M5.7 Validation -> M7 Evidence Verification -> M3 Evaluation
"""

import pytest

from evaluation.evaluator import EvaluationResult, EvaluationState, evaluate
from scripts.reasoning_schema import (
    ApplicabilityReasoning,
    CalculationReasoning,
    CriterionReasoning,
    EvidenceInput,
    EvidenceRequirement,
    EvidenceType,
    ParameterRequirement,
    ReasoningOutput,
    ReasoningProvenance,
    ReasoningStatus,
    RequirementReasoning,
    SourceType,
    TestCase,
)
from scripts.schema_v1 import (
    ArithmeticExpression,
    Calculation,
    ComparisonExpression,
    Criterion,
    CriterionType,
    LiteralExpression,
    ParameterReferenceExpression,
)
from evidence.evidence_schema import (
    EvidenceVerificationResult,
    EvidenceVerificationStatus,
)
from evidence.evidence_verifier import EvidenceVerifier


def run_integrated_pipeline(
    reasoning_output: ReasoningOutput,
    test_case: TestCase,
) -> tuple[EvidenceVerificationResult, str, list[EvaluationResult]]:
    """
    Executes M7 Evidence Verification -> M3 Deterministic Evaluation.
    """
    verifier = EvidenceVerifier()
    evidence_result = verifier.verify(reasoning_output, test_case)

    # If evidence is not fully supported or has conflicts/missing data, M3 must not guess
    if not evidence_result.is_supported:
        return evidence_result, "INSUFFICIENT_DATA", []

    # M3 evaluates criteria using only the verified parameter surface
    parameters = dict(evidence_result.verified_parameters)
    evaluation_results: list[EvaluationResult] = []

    for req in reasoning_output.requirements:
        # Run calculations first
        for calc in req.calculations:
            expr = calc.calculation.expression
            res = evaluate(expr, parameters)
            evaluation_results.append(res)
            if res.state == EvaluationState.TRUE and res.value is not None:
                parameters[calc.calculation.output_parameter_id] = res.value

        # Run criteria
        for crit in req.criteria:
            expr = crit.criterion.expression
            res = evaluate(expr, parameters)
            evaluation_results.append(res)

    if any(r.state == EvaluationState.FALSE for r in evaluation_results):
        decision = "FAIL"
    elif all(r.state == EvaluationState.TRUE for r in evaluation_results if r.state != EvaluationState.UNRESOLVED) and evaluation_results:
        decision = "PASS"
    else:
        decision = "INSUFFICIENT_DATA"

    return evidence_result, decision, evaluation_results


def test_integration_complete_evidence_passes():
    test_case = TestCase(
        case_id="INT-001",
        instrument={"Max": 30.0, "n": 6},
        test_data={},
        evidence=[
            EvidenceInput(
                evidence_id="support_load_test_record",
                evidence_type=EvidenceType.TEST_RECORD,
                description="Support test record",
                data={"applied_load_per_support": 8.0},
            )
        ],
    )

    calc_expr = ArithmeticExpression(
        operator="divide",
        operands=[
            ParameterReferenceExpression(parameter_id="Max"),
            ParameterReferenceExpression(parameter_id="n"),
        ],
    )
    crit_expr = ComparisonExpression(
        operator="gte",
        left=ParameterReferenceExpression(parameter_id="applied_load_per_support"),
        right=ParameterReferenceExpression(parameter_id="req_load"),
    )

    reasoning_output = ReasoningOutput(
        reasoning_id="INT-REASON-001",
        status=ReasoningStatus.READY,
        requirements=[
            RequirementReasoning(
                clause_id="3.6.2.2",
                interpretation="Eccentricity test on support points",
                applicability=ApplicabilityReasoning(status="true", explanation="Applies"),
                obligations=[],
                required_parameters=[
                    ParameterRequirement(parameter_id="Max", description="Max", required=True, source="test_case"),
                    ParameterRequirement(parameter_id="n", description="n", required=True, source="test_case"),
                    ParameterRequirement(parameter_id="applied_load_per_support", description="Load", required=True, source="test_case"),
                ],
                calculations=[
                    CalculationReasoning(
                        calculation=Calculation(
                            calculation_id="calc_req_load",
                            name="Calculate required load",
                            output_parameter_id="req_load",
                            expression=calc_expr,
                        ),
                        explanation="Calculates req_load",
                    )
                ],
                criteria=[
                    CriterionReasoning(
                        criterion=Criterion(
                            criterion_id="crit_support",
                            criterion_type=CriterionType.NUMERIC,
                            expression=crit_expr,
                        ),
                        explanation="Applied load >= required load",
                    )
                ],
                required_evidence=[
                    EvidenceRequirement(
                        evidence_id="support_load_test_record",
                        description="Support record",
                        evidence_type=EvidenceType.TEST_RECORD,
                        required=True,
                        supports=["3.6.2.2"],
                    )
                ],
                dependencies=[],
                provenance=[],
            )
        ],
        unresolved_items=[],
        overall_interpretation="Complete reasoning",
        provenance=[],
    )

    evidence_result, decision, eval_results = run_integrated_pipeline(reasoning_output, test_case)

    assert evidence_result.overall_status == EvidenceVerificationStatus.SUPPORTED
    assert decision == "PASS"
    assert len(eval_results) == 2  # 1 calculation + 1 criterion
    assert all(r.state == EvaluationState.TRUE for r in eval_results)


def test_integration_missing_parameter_results_in_insufficient_data():
    test_case = TestCase(
        case_id="INT-002",
        instrument={"Max": 30.0},  # 'n' is missing
        test_data={},
        evidence=[
            EvidenceInput(
                evidence_id="support_load_test_record",
                evidence_type=EvidenceType.TEST_RECORD,
                description="Support test record",
                data={"applied_load_per_support": 8.0},
            )
        ],
    )

    reasoning_output = ReasoningOutput(
        reasoning_id="INT-REASON-002",
        status=ReasoningStatus.READY,
        requirements=[
            RequirementReasoning(
                clause_id="3.6.2.2",
                interpretation="Eccentricity test",
                applicability=ApplicabilityReasoning(status="true", explanation="Applies"),
                obligations=[],
                required_parameters=[
                    ParameterRequirement(parameter_id="Max", description="Max", required=True, source="test_case"),
                    ParameterRequirement(parameter_id="n", description="n", required=True, source="test_case"),
                ],
                calculations=[],
                criteria=[],
                required_evidence=[
                    EvidenceRequirement(
                        evidence_id="support_load_test_record",
                        description="Support record",
                        evidence_type=EvidenceType.TEST_RECORD,
                        required=True,
                        supports=["3.6.2.2"],
                    )
                ],
                dependencies=[],
                provenance=[],
            )
        ],
        unresolved_items=[],
        overall_interpretation="Missing param reasoning",
        provenance=[],
    )

    evidence_result, decision, eval_results = run_integrated_pipeline(reasoning_output, test_case)

    assert evidence_result.overall_status == EvidenceVerificationStatus.PARTIALLY_SUPPORTED
    assert decision == "INSUFFICIENT_DATA"
    assert eval_results == []


def test_integration_conflicting_evidence_results_in_insufficient_data():
    test_case = TestCase(
        case_id="INT-003",
        instrument={"Max": 30.0},
        test_data={"Max": 35.0},  # Conflict!
        evidence=[],
    )

    reasoning_output = ReasoningOutput(
        reasoning_id="INT-REASON-003",
        status=ReasoningStatus.READY,
        requirements=[
            RequirementReasoning(
                clause_id="3.6.2.2",
                interpretation="Eccentricity test",
                applicability=ApplicabilityReasoning(status="true", explanation="Applies"),
                obligations=[],
                required_parameters=[
                    ParameterRequirement(parameter_id="Max", description="Max", required=True, source="test_case"),
                ],
                calculations=[],
                criteria=[],
                required_evidence=[],
                dependencies=[],
                provenance=[],
            )
        ],
        unresolved_items=[],
        overall_interpretation="Conflicting reasoning",
        provenance=[],
    )

    evidence_result, decision, eval_results = run_integrated_pipeline(reasoning_output, test_case)

    assert evidence_result.overall_status == EvidenceVerificationStatus.CONFLICTING
    assert decision == "INSUFFICIENT_DATA"
    assert eval_results == []
