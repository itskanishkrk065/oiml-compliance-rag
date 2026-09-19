"""
M9 — Criterion Computability Gate Tests.

Covers evaluation.criterion_computability:

- fully computable TRUE criterion reaches deterministic M3 evaluation;
- fully computable FALSE criterion reaches deterministic M3 evaluation;
- unresolved criteria expose their genuinely missing parameters;
- aggregation semantics mirror System D's decision mapping.

Generic: expressions and parameters only, no benchmark case IDs.
"""

from scripts.reasoning_schema import (
    ApplicabilityReasoning,
    CalculationReasoning,
    CriterionReasoning,
    ParameterRequirement,
    RequirementReasoning,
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
from evaluation.criterion_computability import (
    assess_criterion_computability,
    aggregate_decision,
    run_deterministic_evaluation,
)
from evaluation.evaluator import EvaluationState
from evaluation.system_d_agentic_rag import SystemDAgenticRAG


def _requirement(clause_id, *, calculations=(), criteria=(), parameters=()):
    return RequirementReasoning(
        clause_id=clause_id,
        interpretation="Test",
        applicability=ApplicabilityReasoning(status="true", explanation="applies"),
        required_parameters=list(parameters),
        calculations=list(calculations),
        criteria=list(criteria),
    )


def _comparison(criterion_id, left_pid, right_pid, operator="gte"):
    return CriterionReasoning(
        criterion=Criterion(
            criterion_id=criterion_id,
            criterion_type=CriterionType.NUMERIC,
            expression=ComparisonExpression(
                operator=operator,
                left=ParameterReferenceExpression(parameter_id=left_pid),
                right=ParameterReferenceExpression(parameter_id=right_pid),
            ),
        ),
        explanation="criterion",
    )


def _division(out_pid, left_pid, right_pid):
    return CalculationReasoning(
        calculation=Calculation(
            calculation_id=f"calc_{out_pid}",
            name=f"calc_{out_pid}",
            output_parameter_id=out_pid,
            expression=ArithmeticExpression(
                operator="divide",
                operands=[
                    ParameterReferenceExpression(parameter_id=left_pid),
                    ParameterReferenceExpression(parameter_id=right_pid),
                ],
            ),
        ),
        explanation="calculation",
    )


def _output(requirements):
    from scripts.reasoning_schema import ReasoningOutput, ReasoningStatus

    return ReasoningOutput(
        reasoning_id="cc-test",
        status=ReasoningStatus.READY,
        requirements=list(requirements),
        unresolved_items=[],
        overall_interpretation="test",
    )


# ---------------------------------------------------------------------------
# Test E: fully computable TRUE criterion reaches M3
# ---------------------------------------------------------------------------


def test_computable_true_criterion_reaches_m3():
    req = _requirement(
        "3.6.2.2",
        criteria=[_comparison("c1", "applied_load", "required_load", "gte")],
    )
    universe = {"applied_load": 10.0, "required_load": 10.0}

    assessment = assess_criterion_computability(_output([req]), universe)

    assert assessment.has_criteria is True
    assert assessment.all_true is True
    assert assessment.any_false is False
    assert assessment.decision == "PASS"
    assert all(
        r.state == EvaluationState.TRUE for r in assessment.criterion_records
    )


# ---------------------------------------------------------------------------
# Test F: fully computable FALSE criterion reaches M3
# ---------------------------------------------------------------------------


def test_computable_false_criterion_reaches_m3():
    req = _requirement(
        "3.6.2.2",
        criteria=[_comparison("c1", "applied_load", "required_load", "gte")],
    )
    universe = {"applied_load": 8.0, "required_load": 10.0}

    assessment = assess_criterion_computability(_output([req]), universe)

    assert assessment.any_false is True
    assert assessment.all_true is False
    assert assessment.decision == "FAIL"
    assert any(
        r.state == EvaluationState.FALSE for r in assessment.criterion_records
    )


# ---------------------------------------------------------------------------
# Calculation feeding + unresolved criteria
# ---------------------------------------------------------------------------


def test_calculation_outputs_feed_criteria():
    # required_load = (Max + additive_tare) / (n - 1); applied 6.0 vs
    # required (30+0)/5 = 6.0 -> TRUE.
    req = _requirement(
        "3.6.2.2",
        calculations=[_division("required_load", "sum_load", "support_denominator")],
        criteria=[_comparison("c1", "applied_load", "required_load", "gte")],
    )
    # NOTE: the division inputs here are themselves supplied directly.
    req2 = _requirement(
        "3.6.2.2",
        calculations=[_division("required_load", "Max", "denominator")],
        criteria=[_comparison("c1", "applied_load", "required_load", "gte")],
    )
    universe = {"Max": 30.0, "denominator": 5.0, "applied_load": 6.0}

    assessment = assess_criterion_computability(_output([req2]), universe)

    assert assessment.all_true is True
    assert assessment.decision == "PASS"


def test_unresolved_criterion_reports_missing_parameters():
    req = _requirement(
        "3.5.1",
        criteria=[_comparison("c1", "observed_error", "mpe", "lte")],
    )
    universe = {"observed_error": 0.01}  # mpe missing

    assessment = assess_criterion_computability(_output([req]), universe)

    assert assessment.any_unresolved is True
    assert assessment.any_false is False
    assert assessment.all_true is False
    assert "mpe" in assessment.missing_parameters
    assert assessment.decision == "INSUFFICIENT_DATA"


def test_mixed_true_and_false_criteria_aggregate_to_fail():
    req = _requirement(
        "3.5.1",
        criteria=[
            _comparison("c1", "error_1", "mpe_1", "lte"),
            _comparison("c2", "error_2", "mpe_2", "lte"),
        ],
    )
    universe = {"error_1": 0.5, "mpe_1": 1.0, "error_2": 2.5, "mpe_2": 1.0}

    assessment = assess_criterion_computability(_output([req]), universe)

    assert assessment.any_false is True
    assert assessment.decision == "FAIL"


def test_no_criteria_is_not_computable():
    req = _requirement("3.6.2.2")
    assessment = assess_criterion_computability(_output([req]), {})

    assert assessment.has_criteria is False
    assert assessment.decision == "INSUFFICIENT_DATA"


def test_evaluate_m3_contract_preserved():
    # The System D wrapper keeps its historical signature/semantics.
    req = _requirement(
        "3.6.2.2",
        criteria=[_comparison("c1", "applied_load", "required_load", "gte")],
    )
    decision, records = SystemDAgenticRAG._evaluate_m3(
        _output([req]), {"applied_load": 8.0, "required_load": 10.0}
    )

    assert decision == "FAIL"
    assert any(r.state == EvaluationState.FALSE for r in records)


def test_aggregate_decision_mapping():
    from evaluation.evaluator import EvaluationResult

    def _record(state):
        return EvaluationResult(
            expression=None,
            state=state,
            value=None,
            trace=[],
            unresolved_parameters=[],
        )

    assert aggregate_decision([]) == "INSUFFICIENT_DATA"
    assert aggregate_decision([_record(EvaluationState.TRUE)]) == "PASS"
    assert aggregate_decision([_record(EvaluationState.FALSE)]) == "FAIL"
    assert aggregate_decision([_record(EvaluationState.UNRESOLVED)]) == "INSUFFICIENT_DATA"
    assert (
        aggregate_decision(
            [_record(EvaluationState.TRUE), _record(EvaluationState.FALSE)]
        )
        == "FAIL"
    )
    assert (
        aggregate_decision(
            [_record(EvaluationState.TRUE), _record(EvaluationState.UNRESOLVED)]
        )
        == "INSUFFICIENT_DATA"
    )
