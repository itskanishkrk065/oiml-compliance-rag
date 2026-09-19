from __future__ import annotations

from llm.llm_reasoning_schema import (
    LLMApplicability,
    LLMCalculation,
    LLMCriterion,
    LLMDependency,
    LLMEvidenceRequirement,
    LLMEvidenceType,
    LLMObligation,
    LLMObligationType,
    LLMParameter,
    LLMReasoningOutput,
    LLMReasoningStatus,
    LLMRequirement,
)


def test_minimal_reasoning_output():
    output = LLMReasoningOutput(
        reasoning_id="test-001",
        status=LLMReasoningStatus.READY,
        requirements=[],
        unresolved_items=[],
        overall_interpretation="Test reasoning.",
    )

    assert output.reasoning_id == "test-001"
    assert output.status == LLMReasoningStatus.READY


def test_numerical_reasoning_structure():
    requirement = LLMRequirement(
        clause_id="3.5.1",
        interpretation="Determine applicable MPE.",
        applicability=LLMApplicability(
            status="true",
            explanation="The requirement applies.",
        ),
        required_parameters=[
            LLMParameter(
                parameter_id="load",
                description="Load under consideration.",
                source="test_case",
            ),
            LLMParameter(
                parameter_id="e",
                description="Verification scale interval.",
                source="test_case",
            ),
        ],
        calculations=[
            LLMCalculation(
                calculation_id="calculate_m",
                output_parameter_id="m",
                operation="divide",
                arguments=["load", "e"],
                explanation="Calculate the number of verification scale intervals.",
            )
        ],
        criteria=[
            LLMCriterion(
                criterion_id="mpe_error_check",
                criterion_type="numeric_comparison",
                operator="lte",
                left="abs(observed_error)",
                right="MPE",
                explanation="The absolute observed error must not exceed the MPE.",
            )
        ],
        required_evidence=[
            LLMEvidenceRequirement(
                evidence_id="observed_error",
                description="Measured error.",
                evidence_type=LLMEvidenceType.TEST_RECORD,
            )
        ],
        dependencies=[
            LLMDependency(
                clause_id="3.1.1",
                reason="Accuracy class determines applicable MPE rules.",
            )
        ],
    )

    output = LLMReasoningOutput(
        reasoning_id="test-002",
        status=LLMReasoningStatus.READY,
        requirements=[requirement],
        overall_interpretation="Numerical MPE reasoning.",
    )

    assert output.requirements[0].clause_id == "3.5.1"
    assert (
        output.requirements[0]
        .calculations[0]
        .arguments
        == ["load", "e"]
    )


def test_behavioral_requirement():
    requirement = LLMRequirement(
        clause_id="5.1.1",
        interpretation="The instrument must handle significant faults.",
        applicability=LLMApplicability(
            status="true",
            explanation="The requirement applies to the instrument.",
        ),
        obligations=[
            LLMObligation(
                obligation_id="fault_response",
                description="Detect and act on a significant fault.",
                obligation_type=LLMObligationType.BEHAVIORAL,
                subject="instrument",
            )
        ],
    )

    output = LLMReasoningOutput(
        reasoning_id="test-003",
        status=LLMReasoningStatus.READY,
        requirements=[requirement],
        overall_interpretation="Fault handling.",
    )

    assert (
        output.requirements[0]
        .obligations[0]
        .obligation_type
        == LLMObligationType.BEHAVIORAL
    )


def test_extra_fields_are_rejected():
    data = {
        "reasoning_id": "test-004",
        "status": "ready",
        "requirements": [],
        "unresolved_items": [],
        "overall_interpretation": "Test.",
        "unexpected": "not allowed",
    }

    try:
        LLMReasoningOutput.model_validate(data)
    except Exception:
        return

    raise AssertionError(
        "Unexpected fields must be rejected."
    )


def test_schema_is_available():
    schema = LLMReasoningOutput.json_schema_for_llm()

    assert schema["type"] == "object"
    assert "properties" in schema
    assert "requirements" in schema["properties"]
    assert "status" in schema["properties"]