from __future__ import annotations

"""
M5.13 — End-to-End Reasoning Pipeline

Pipeline:

    LLMReasoningOutput
            ↓
    ReasoningCanonicalizer
            ↓
    ReasoningOutput
            ↓
    ReasoningValidator
            ↓
    M3 deterministic evaluator
            ↓
    TRUE / FALSE / UNRESOLVED
            ↓
    PASS / FAIL / INSUFFICIENT_DATA

This script intentionally uses controlled reasoning output rather
than calling an LLM. The purpose is to verify the integration boundary
between M5 reasoning, canonicalization, validation, and M3.

The regulatory interpretation itself remains an M5 responsibility.
The numerical/logical result remains an M3 responsibility.
"""

from dataclasses import dataclass, field
from typing import Any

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
from llm.reasoning_canonicalizer import ReasoningCanonicalizer
from evaluation.reasoning_validator import (
    ValidationStatus,
    validate_reasoning,
)
from evaluation.evaluator import (
    EvaluationState,
    evaluate,
)


# ============================================================
# CONTROLLED TEST DATA
# ============================================================

@dataclass
class ControlledEvidence:
    evidence_id: str
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class ControlledTestCase:
    case_id: str
    instrument: dict[str, Any]
    test_data: dict[str, Any]
    evidence: list[ControlledEvidence] = field(
        default_factory=list
    )


@dataclass
class RetrievedClause:
    clause_id: str
    text: str
    section_context: str | None = None
    section_ancestors: list[str] = field(
        default_factory=list
    )


# ============================================================
# CONTROLLED REGULATORY CONTEXT
# ============================================================

def build_retrieved_context() -> list[RetrievedClause]:
    """
    Minimal controlled context.

    The M5.13 integration test only needs to establish that the
    reasoning refers to clauses that are actually present.

    The actual M4 retrieval system will replace this controlled
    context in a later integration stage.
    """

    return [
        RetrievedClause(
            clause_id="3.5.1",
            text=(
                "Maximum permissible errors apply according to "
                "the applicable accuracy class and load range."
            ),
        ),
        RetrievedClause(
            clause_id="3.1.1",
            text=(
                "The accuracy classes of non-automatic weighing "
                "instruments are specified in Table 1."
            ),
        ),
        RetrievedClause(
            clause_id="3.1.2",
            text=(
                "The verification scale interval and related "
                "classification parameters are specified."
            ),
        ),
    ]


# ============================================================
# CONTROLLED LLM REASONING
# ============================================================

def build_reasoning_output() -> LLMReasoningOutput:
    """
    Build a correct, controlled LLM-facing reasoning result.

    The LLM identifies:

        load
        e
        observed_error
        MPE

    and proposes:

        m = load / e

        abs(observed_error) <= MPE

    M3 will perform the actual evaluation.
    """

    return LLMReasoningOutput(
        reasoning_id="M5-001-controlled-reasoning",
        status=LLMReasoningStatus.READY,
        requirements=[
            LLMRequirement(
                clause_id="3.5.1",
                interpretation=(
                    "The measured error must be within the "
                    "applicable maximum permissible error."
                ),
                applicability=LLMApplicability(
                    status="true",
                    condition=None,
                    explanation=(
                        "The controlled case supplies the "
                        "parameters required for this check."
                    ),
                ),
                obligations=[],
                required_parameters=[
                    LLMParameter(
                        parameter_id="load",
                        description="Applied test load.",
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
                        description="Observed weighing error.",
                        required=True,
                        source="test_case",
                    ),
                    LLMParameter(
                        parameter_id="MPE",
                        description=(
                            "Applicable maximum permissible error "
                            "supplied by the controlled regulatory context."
                        ),
                        required=True,
                        source="test_case",
                    ),
                ],
                calculations=[
                    LLMCalculation(
                        calculation_id="calculate_m",
                        output_parameter_id="m",
                        operation="divide",
                        arguments=[
                            "load",
                            "e",
                        ],
                        explanation=(
                            "Calculate the load expressed in "
                            "verification scale intervals."
                        ),
                    ),
                ],
                criteria=[
                    LLMCriterion(
                        criterion_id="mpe_error_check",
                        criterion_type="numeric_comparison",
                        operator="lte",
                        left="abs(observed_error)",
                        right="MPE",
                        explanation=(
                            "The absolute observed error must not "
                            "exceed the applicable MPE."
                        ),
                    ),
                ],
                required_evidence=[],
                dependencies=[
                    LLMDependency(
                        clause_id="3.1.1",
                        reason=(
                            "Accuracy class is required to establish "
                            "the applicable MPE."
                        ),
                        required=True,
                    ),
                    LLMDependency(
                        clause_id="3.1.2",
                        reason=(
                            "Verification scale interval is required "
                            "for the load-range calculation."
                        ),
                        required=True,
                    ),
                ],
            ),
        ],
        unresolved_items=[],
        overall_interpretation=(
            "The controlled reasoning identifies the applicable "
            "requirement, required parameters, calculation, criterion, "
            "and regulatory dependencies. Numerical evaluation is "
            "delegated to M3."
        ),
    )


# ============================================================
# PIPELINE
# ============================================================

def run_case(
    *,
    case_name: str,
    observed_error: float,
    mpe: float | None,
) -> str:
    """
    Execute one controlled M5.13 case.

    Returns:
        PASS
        FAIL
        INSUFFICIENT_DATA
        INVALID
    """

    print()
    print("=" * 70)
    print(f"M5.13 CASE: {case_name}")
    print("=" * 70)

    test_case = ControlledTestCase(
        case_id=case_name,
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

    retrieved_context = build_retrieved_context()

    # --------------------------------------------------------
    # 1. LLM reasoning
    # --------------------------------------------------------

    llm_output = build_reasoning_output()

    print()
    print("1. LLM REASONING")
    print(f"   status       : {llm_output.status.value}")
    print(
        f"   requirements : "
        f"{len(llm_output.requirements)}"
    )

    # --------------------------------------------------------
    # 2. Canonicalization
    # --------------------------------------------------------

    canonicalizer = ReasoningCanonicalizer()

    reasoning_output = canonicalizer.canonicalize(
        llm_output
    )

    print()
    print("2. CANONICALIZATION")
    print(f"   status       : {reasoning_output.status.value}")
    print(
        f"   requirements : "
        f"{len(reasoning_output.requirements)}"
    )

    # --------------------------------------------------------
    # 3. M5.7 validation
    # --------------------------------------------------------

    validation = validate_reasoning(
        reasoning_output=reasoning_output,
        retrieved_context=retrieved_context,
        test_case=test_case,
    )

    print()
    print("3. REASONING VALIDATION")
    print(f"   status       : {validation.status.value}")
    print(f"   issues       : {len(validation.issues)}")

    for issue in validation.issues:
        print(
            f"   - [{issue.category.value}] "
            f"{issue.message}"
        )

    if validation.status != ValidationStatus.VALID:
        if validation.status == ValidationStatus.INSUFFICIENT_DATA:
            decision = "INSUFFICIENT_DATA"
        elif (
            validation.status
            == ValidationStatus.INSUFFICIENT_CONTEXT
        ):
            decision = "INSUFFICIENT_DATA"
        else:
            decision = "INVALID"

        print()
        print(f"FINAL DECISION: {decision}")
        return decision

    # --------------------------------------------------------
    # 4. M3 calculation
    # --------------------------------------------------------

    requirement = reasoning_output.requirements[0]

    calculation = (
        requirement.calculations[0]
        .calculation
    )

    print()
    print("4. M3 DETERMINISTIC CALCULATION")
    print(
        f"   calculation  : "
        f"{calculation.calculation_id}"
    )

    calculation_result = evaluate(
        calculation.expression,
        parameters=test_case.test_data,
    )

    print(
        f"   state        : "
        f"{calculation_result.state}"
    )
    print(
        f"   value        : "
        f"{calculation_result.value}"
    )

    if calculation_result.state == EvaluationState.UNRESOLVED:
        print(
            f"   unresolved   : "
            f"{calculation_result.unresolved_parameters}"
        )

        print()
        print("FINAL DECISION: INSUFFICIENT_DATA")
        return "INSUFFICIENT_DATA"

    # Feed the deterministic calculation back into the
    # parameter environment for downstream criteria.

    evaluation_parameters = dict(
        test_case.test_data
    )

    evaluation_parameters[
        calculation.output_parameter_id
    ] = calculation_result.value

    # --------------------------------------------------------
    # 5. M3 criterion evaluation
    # --------------------------------------------------------

    criterion = (
        requirement.criteria[0]
        .criterion
    )

    print()
    print("5. M3 DETERMINISTIC CRITERION")
    print(
        f"   criterion    : "
        f"{criterion.criterion_id}"
    )

    criterion_result = evaluate(
        criterion.expression,
        parameters=evaluation_parameters,
    )

    print(
        f"   state        : "
        f"{criterion_result.state}"
    )
    print(
        f"   value        : "
        f"{criterion_result.value}"
    )

    if criterion_result.unresolved_parameters:
        print(
            f"   unresolved   : "
            f"{criterion_result.unresolved_parameters}"
        )

    # --------------------------------------------------------
    # 6. Final decision mapping
    # --------------------------------------------------------

    if criterion_result.state == EvaluationState.TRUE:
        decision = "PASS"

    elif criterion_result.state == EvaluationState.FALSE:
        decision = "FAIL"

    else:
        decision = "INSUFFICIENT_DATA"

    print()
    print(f"FINAL DECISION: {decision}")

    return decision


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    """
    Run three integration scenarios:

        1. Passing criterion
        2. Failing criterion
        3. Missing MPE

    These demonstrate all three downstream decision states.
    """

    results = {}

    results["pass"] = run_case(
        case_name="M5-013-PASS",
        observed_error=0.02,
        mpe=0.03,
    )

    results["fail"] = run_case(
        case_name="M5-013-FAIL",
        observed_error=0.04,
        mpe=0.03,
    )

    results["insufficient_data"] = run_case(
        case_name="M5-013-INSUFFICIENT-DATA",
        observed_error=0.02,
        mpe=None,
    )

    print()
    print("=" * 70)
    print("M5.13 SUMMARY")
    print("=" * 70)

    for name, result in results.items():
        print(f"{name:20s}: {result}")

    assert results["pass"] == "PASS"
    assert results["fail"] == "FAIL"
    assert (
        results["insufficient_data"]
        == "INSUFFICIENT_DATA"
    )

    print()
    print("M5.13 END-TO-END PIPELINE: PASS")


if __name__ == "__main__":
    main()