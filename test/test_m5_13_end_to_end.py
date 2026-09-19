from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from evaluation.evaluator import (
    EvaluationState,
    evaluate,
)
from evaluation.reasoning_validator import (
    ValidationStatus,
    validate_reasoning,
)
from llm.llm_reasoning_schema import (
    LLMApplicability,
    LLMCalculation,
    LLMCriterion,
    LLMDependency,
    LLMParameter,
    LLMReasoningOutput,
    LLMReasoningStatus,
    LLMRequirement,
)
from llm.reasoning_canonicalizer import (
    ReasoningCanonicalizer,
)


# ============================================================
# TEST FIXTURES
# ============================================================

@dataclass
class TestEvidence:
    evidence_id: str
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class TestCase:
    case_id: str
    instrument: dict[str, Any]
    test_data: dict[str, Any]
    evidence: list[TestEvidence] = field(
        default_factory=list
    )


@dataclass
class RetrievedContext:
    clause_id: str
    text: str
    section_context: str | None = None
    section_ancestors: list[str] = field(
        default_factory=list
    )


def build_context() -> list[RetrievedContext]:
    return [
        RetrievedContext(
            clause_id="3.5.1",
            text="Applicable maximum permissible error.",
        ),
        RetrievedContext(
            clause_id="3.1.1",
            text="Accuracy class requirements.",
        ),
        RetrievedContext(
            clause_id="3.1.2",
            text="Verification scale interval requirements.",
        ),
    ]


def build_llm_output() -> LLMReasoningOutput:
    return LLMReasoningOutput(
        reasoning_id="M5-013-test",
        status=LLMReasoningStatus.READY,
        requirements=[
            LLMRequirement(
                clause_id="3.5.1",
                interpretation=(
                    "Measured error must be within the applicable MPE."
                ),
                applicability=LLMApplicability(
                    status="true",
                    condition=None,
                    explanation="Controlled applicability.",
                ),
                obligations=[],
                required_parameters=[
                    LLMParameter(
                        parameter_id="load",
                        description="Applied load.",
                        required=True,
                        source="test_case",
                    ),
                    LLMParameter(
                        parameter_id="e",
                        description="Verification scale interval.",
                        required=True,
                        source="test_case",
                    ),
                    LLMParameter(
                        parameter_id="observed_error",
                        description="Observed error.",
                        required=True,
                        source="test_case",
                    ),
                    LLMParameter(
                        parameter_id="MPE",
                        description="Applicable MPE.",
                        required=True,
                        source="test_case",
                    ),
                ],
                calculations=[
                    LLMCalculation(
                        calculation_id="calculate_m",
                        output_parameter_id="m",
                        operation="divide",
                        arguments=["load", "e"],
                        explanation="Calculate m = load / e.",
                    )
                ],
                criteria=[
                    LLMCriterion(
                        criterion_id="mpe_error_check",
                        criterion_type="numeric_comparison",
                        operator="lte",
                        left="abs(observed_error)",
                        right="MPE",
                        explanation=(
                            "Absolute error must not exceed MPE."
                        ),
                    )
                ],
                required_evidence=[],
                dependencies=[
                    LLMDependency(
                        clause_id="3.1.1",
                        reason="Accuracy class dependency.",
                        required=True,
                    ),
                    LLMDependency(
                        clause_id="3.1.2",
                        reason="Verification interval dependency.",
                        required=True,
                    ),
                ],
            )
        ],
        unresolved_items=[],
        overall_interpretation=(
            "Controlled M5 reasoning output."
        ),
    )


def build_pipeline(
    *,
    observed_error: float,
    mpe: float | None,
):
    test_case = TestCase(
        case_id="M5-013",
        instrument={
            "accuracy_class": "III",
            "Max": 30.0,
            "e": 0.01,
        },
        test_data={
            "load": 5.0,
            "e": 0.01,
            "observed_error": observed_error,
        },
    )

    if mpe is not None:
        test_case.test_data["MPE"] = mpe

    llm_output = build_llm_output()

    canonical = ReasoningCanonicalizer().canonicalize(
        llm_output
    )

    validation = validate_reasoning(
        reasoning_output=canonical,
        retrieved_context=build_context(),
        test_case=test_case,
    )

    return canonical, validation, test_case


# ============================================================
# END-TO-END TESTS
# ============================================================

def test_m5_13_reasoning_passes_validation():
    _, validation, _ = build_pipeline(
        observed_error=0.02,
        mpe=0.03,
    )

    assert validation.status == ValidationStatus.VALID
    assert validation.issues == []


def test_m5_13_calculation_flows_into_m3():
    canonical, validation, test_case = build_pipeline(
        observed_error=0.02,
        mpe=0.03,
    )

    assert validation.status == ValidationStatus.VALID

    requirement = canonical.requirements[0]

    calculation = (
        requirement.calculations[0]
        .calculation
    )

    result = evaluate(
        calculation.expression,
        parameters=test_case.test_data,
    )

    assert result.state == EvaluationState.TRUE
    assert result.value == 500.0


def test_m5_13_passing_criterion_produces_pass():
    canonical, validation, test_case = build_pipeline(
        observed_error=0.02,
        mpe=0.03,
    )

    assert validation.status == ValidationStatus.VALID

    requirement = canonical.requirements[0]

    calculation = (
        requirement.calculations[0]
        .calculation
    )

    calculation_result = evaluate(
        calculation.expression,
        parameters=test_case.test_data,
    )

    parameters = dict(test_case.test_data)

    parameters[
        calculation.output_parameter_id
    ] = calculation_result.value

    criterion = (
        requirement.criteria[0]
        .criterion
    )

    result = evaluate(
        criterion.expression,
        parameters=parameters,
    )

    assert result.state == EvaluationState.TRUE
    assert result.value is True


def test_m5_13_failing_criterion_produces_fail():
    canonical, validation, test_case = build_pipeline(
        observed_error=0.04,
        mpe=0.03,
    )

    assert validation.status == ValidationStatus.VALID

    requirement = canonical.requirements[0]

    criterion = (
        requirement.criteria[0]
        .criterion
    )

    result = evaluate(
        criterion.expression,
        parameters=test_case.test_data,
    )

    assert result.state == EvaluationState.FALSE
    assert result.value is False


def test_m5_13_missing_mpe_produces_insufficient_data():
    canonical, validation, test_case = build_pipeline(
        observed_error=0.02,
        mpe=None,
    )

    assert validation.status == ValidationStatus.INSUFFICIENT_DATA

    assert any(
        issue.parameter_id == "MPE"
        for issue in validation.issues
    )


def test_m5_13_missing_mpe_is_unresolved_in_m3():
    canonical, validation, test_case = build_pipeline(
        observed_error=0.02,
        mpe=None,
    )

    assert validation.status == ValidationStatus.INSUFFICIENT_DATA

    requirement = canonical.requirements[0]

    criterion = (
        requirement.criteria[0]
        .criterion
    )

    result = evaluate(
        criterion.expression,
        parameters=test_case.test_data,
    )

    assert result.state == EvaluationState.UNRESOLVED
    assert "MPE" in result.unresolved_parameters


def test_m5_13_retrieved_context_is_required():
    canonical, _, test_case = build_pipeline(
        observed_error=0.02,
        mpe=0.03,
    )

    incomplete_context = [
        RetrievedContext(
            clause_id="3.5.1",
            text="Only primary clause.",
        )
    ]

    validation = validate_reasoning(
        reasoning_output=canonical,
        retrieved_context=incomplete_context,
        test_case=test_case,
    )

    assert (
        validation.status
        == ValidationStatus.INSUFFICIENT_CONTEXT
    )

    assert any(
        issue.category.value == "dependency"
        for issue in validation.issues
    )


def test_m5_13_full_pipeline_preserves_layer_boundaries():
    canonical, validation, test_case = build_pipeline(
        observed_error=0.02,
        mpe=0.03,
    )

    assert canonical.status.value == "ready"

    assert validation.status == ValidationStatus.VALID

    requirement = canonical.requirements[0]

    # M5 created the calculation.
    calculation = (
        requirement.calculations[0]
        .calculation
    )

    # M5 created the criterion.
    criterion = (
        requirement.criteria[0]
        .criterion
    )

    # M3 evaluates the calculation.
    calculation_result = evaluate(
        calculation.expression,
        parameters=test_case.test_data,
    )

    assert calculation_result.state == EvaluationState.TRUE

    # M3 evaluates the criterion.
    criterion_result = evaluate(
        criterion.expression,
        parameters=test_case.test_data,
    )

    assert criterion_result.state == EvaluationState.TRUE

    # The LLM/canonicalizer never supplied the compliance decision.
    # The final PASS follows exclusively from deterministic M3 output.
    final_decision = (
        "PASS"
        if criterion_result.state == EvaluationState.TRUE
        else "FAIL"
        if criterion_result.state == EvaluationState.FALSE
        else "INSUFFICIENT_DATA"
    )

    assert final_decision == "PASS"