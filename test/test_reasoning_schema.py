from __future__ import annotations

from scripts.reasoning_schema import (
    ApplicabilityReasoning,
    CalculationReasoning,
    Dependency,
    EvidenceInput,
    EvidenceRequirement,
    EvidenceType,
    ObligationReasoning,
    ObligationType,
    ParameterRequirement,
    ReasoningInput,
    ReasoningOutput,
    ReasoningProvenance,
    ReasoningStatus,
    RequirementReasoning,
    RetrievedContext,
    SourceType,
    TestCase,
    UnresolvedCategory,
    UnresolvedItem,
)

from scripts.schema_v1 import (
    Calculation,
    LiteralExpression,
    ParameterReferenceExpression,
    Provenance,
)


def make_provenance(
    clause_id: str = "3.5.1",
) -> Provenance:
    return Provenance(
        clause_id=clause_id,
    )


def make_reasoning_provenance(
    clause_id: str = "3.5.1",
) -> ReasoningProvenance:
    return ReasoningProvenance(
        source_type=SourceType.REGULATORY,
        clause_id=clause_id,
        retrieval_id="r76_context_item_000001",
        explanation="Supported by retrieved OIML context.",
    )


def make_parameter_reference(
    parameter_id: str,
) -> ParameterReferenceExpression:
    return ParameterReferenceExpression(
        parameter_id=parameter_id
    )


def make_literal(
    value: int | float,
) -> LiteralExpression:
    return LiteralExpression(
        value=value
    )


def test_reasoning_input_accepts_complete_test_case():
    test_case = TestCase(
        case_id="M5-001",
        instrument={
            "accuracy_class": "III",
            "Max": {
                "value": 30,
                "unit": "kg",
            },
        },
        test_data={
            "load": {
                "value": 5,
                "unit": "kg",
            },
        },
        evidence=[
            EvidenceInput(
                evidence_id="EV-001",
                evidence_type=EvidenceType.TEST_RECORD,
                description="Recorded test result.",
                data={
                    "observed_error": {
                        "value": 0.02,
                        "unit": "kg",
                    }
                },
            )
        ],
    )

    context = RetrievedContext(
        retrieval_id="r76_requirement_3_5_1",
        clause_id="3.5.1",
        text="MPE requirement context.",
        unit_type="requirement",
        section_context="3.5",
        section_ancestors=["3.5.1", "3.5", "3"],
        provenance=make_provenance(),
    )

    reasoning_input = ReasoningInput(
        query="Determine whether the measured error is within MPE.",
        test_case=test_case,
        retrieved_context=[context],
    )

    assert reasoning_input.query.startswith("Determine")
    assert reasoning_input.test_case.case_id == "M5-001"
    assert len(reasoning_input.retrieved_context) == 1


def test_empty_query_is_rejected():
    test_case = TestCase(case_id="M5-X")

    try:
        ReasoningInput(
            query="   ",
            test_case=test_case,
        )
    except ValueError:
        return

    raise AssertionError("Empty query should be rejected.")


def test_applicability_can_use_m2_expression():
    condition = ParameterReferenceExpression(
        parameter_id="n"
    )

    applicability = ApplicabilityReasoning(
        status="unresolved",
        condition=condition,
        explanation="Applicability depends on n.",
        provenance=[
            make_reasoning_provenance("3.6.2.2")
        ],
    )

    assert applicability.status == "unresolved"
    assert applicability.condition is not None
    assert applicability.condition.parameter_id == "n"


def test_parameter_requirement_preserves_source():
    parameter = ParameterRequirement(
        parameter_id="e",
        description="Verification scale interval.",
        required=True,
        source="test_case",
        provenance=[
            ReasoningProvenance(
                source_type=SourceType.TEST_DATA,
                explanation="Provided by instrument test data.",
            )
        ],
    )

    assert parameter.parameter_id == "e"
    assert parameter.required is True
    assert parameter.source == "test_case"


def test_behavioral_obligation_is_supported():
    obligation = ObligationReasoning(
        obligation_id="fault_response",
        description="Detect and act on a significant fault.",
        obligation_type=ObligationType.BEHAVIORAL,
        subject="fault_indication",
        provenance=[
            make_reasoning_provenance("5.1.1")
        ],
    )

    assert obligation.obligation_type == ObligationType.BEHAVIORAL
    assert obligation.subject == "fault_indication"


def test_evidence_requirement_is_separate_from_test_data():
    evidence = EvidenceRequirement(
        evidence_id="EV-001",
        description="Fault-response test record.",
        evidence_type=EvidenceType.TEST_RECORD,
        required=True,
        supports=["fault_response"],
        provenance=[
            make_reasoning_provenance("5.1.1")
        ],
    )

    assert evidence.evidence_type == EvidenceType.TEST_RECORD
    assert evidence.supports == ["fault_response"]


def test_dependency_can_identify_additional_regulatory_context():
    dependency = Dependency(
        clause_id="3.1.1",
        reason="Accuracy class determines the applicable MPE.",
        required=True,
        provenance=[
            make_reasoning_provenance("3.5.1")
        ],
    )

    assert dependency.clause_id == "3.1.1"
    assert dependency.required is True


def test_missing_data_item_is_structured():
    unresolved = UnresolvedItem(
        item_id="U-001",
        category=UnresolvedCategory.MISSING_DATA,
        description="Verification scale interval e is missing.",
        parameter_id="e",
        required_for=[
            "calculate_m",
            "mpe_error_check",
        ],
    )

    assert unresolved.category == UnresolvedCategory.MISSING_DATA
    assert unresolved.parameter_id == "e"
    assert "calculate_m" in unresolved.required_for


def test_calculation_reasoning_reuses_m2_calculation():
    calculation = Calculation(
        calculation_id="calculate_m",
        output_parameter_id="m",
        name="Calculate number of verification intervals",
        expression=make_parameter_reference("load"),
    )

    reasoning_calculation = CalculationReasoning(
        calculation=calculation,
        explanation="Determine m from the test load.",
        provenance=[
            make_reasoning_provenance("3.5.1")
        ],
    )

    assert (
        reasoning_calculation.calculation.calculation_id
        == "calculate_m"
    )
    assert (
        reasoning_calculation.calculation.output_parameter_id
        == "m"
    )


def test_requirement_reasoning_supports_numerical_case():
    requirement = RequirementReasoning(
        clause_id="3.5.1",
        interpretation="MPE is determined using the applicable load region.",
        applicability=ApplicabilityReasoning(
            status="true",
            condition=None,
            explanation="The requirement applies to the supplied case.",
            provenance=[
                make_reasoning_provenance("3.5.1")
            ],
        ),
        obligations=[
            ObligationReasoning(
                obligation_id="mpe_compliance",
                description="Measured error must remain within applicable MPE.",
                obligation_type=ObligationType.NUMERICAL,
                subject="observed_error",
            )
        ],
        required_parameters=[
            ParameterRequirement(
                parameter_id="e",
                description="Verification scale interval.",
                source="test_case",
            ),
            ParameterRequirement(
                parameter_id="load",
                description="Test load.",
                source="test_case",
            ),
        ],
        dependencies=[
            Dependency(
                clause_id="3.1.1",
                reason="Accuracy class is required to determine MPE.",
            )
        ],
        provenance=[
            make_reasoning_provenance("3.5.1")
        ],
    )

    assert requirement.clause_id == "3.5.1"
    assert len(requirement.obligations) == 1
    assert len(requirement.required_parameters) == 2
    assert requirement.dependencies[0].clause_id == "3.1.1"


def test_insufficient_data_reasoning_output():
    output = ReasoningOutput(
        reasoning_id="M5-006",
        status=ReasoningStatus.INSUFFICIENT_DATA,
        requirements=[],
        unresolved_items=[
            UnresolvedItem(
                item_id="U-001",
                category=UnresolvedCategory.MISSING_DATA,
                description="e is missing.",
                parameter_id="e",
                required_for=["mpe_error_check"],
            )
        ],
        overall_interpretation=(
            "The MPE requirement cannot be evaluated because e is missing."
        ),
    )

    assert output.status == ReasoningStatus.INSUFFICIENT_DATA
    assert len(output.unresolved_items) == 1
    assert output.unresolved_items[0].parameter_id == "e"


def test_insufficient_context_reasoning_output():
    output = ReasoningOutput(
        reasoning_id="M5-007",
        status=ReasoningStatus.INSUFFICIENT_CONTEXT,
        requirements=[],
        unresolved_items=[
            UnresolvedItem(
                item_id="U-001",
                category=UnresolvedCategory.MISSING_CONTEXT,
                description="Clause 3.1.1 is required.",
                clause_id="3.1.1",
            )
        ],
        overall_interpretation=(
            "The supplied regulatory context is insufficient."
        ),
    )

    assert output.status == ReasoningStatus.INSUFFICIENT_CONTEXT
    assert output.unresolved_items[0].clause_id == "3.1.1"


def test_full_ready_reasoning_output():
    output = ReasoningOutput(
        reasoning_id="M5-001",
        status=ReasoningStatus.READY,
        requirements=[
            RequirementReasoning(
                clause_id="3.5.1",
                interpretation=(
                    "Determine the applicable MPE and compare "
                    "the observed error against it."
                ),
                applicability=ApplicabilityReasoning(
                    status="true",
                    explanation="The MPE requirement applies.",
                    provenance=[
                        make_reasoning_provenance("3.5.1")
                    ],
                ),
                required_parameters=[
                    ParameterRequirement(
                        parameter_id="observed_error",
                        description="Measured error.",
                        source="test_case",
                    )
                ],
                required_evidence=[
                    EvidenceRequirement(
                        evidence_id="EV-001",
                        description="Measured test result.",
                        evidence_type=EvidenceType.TEST_RECORD,
                        supports=["mpe_error_check"],
                    )
                ],
                provenance=[
                    make_reasoning_provenance("3.5.1")
                ],
            )
        ],
        overall_interpretation=(
            "The case contains sufficient information "
            "to construct a verification plan."
        ),
    )

    assert output.status == ReasoningStatus.READY
    assert len(output.requirements) == 1
    assert output.requirements[0].clause_id == "3.5.1"


def test_extra_fields_are_rejected():
    try:
        TestCase(
            case_id="M5-X",
            unexpected_field="should fail",
        )
    except ValueError:
        return

    raise AssertionError(
        "Unexpected fields should be rejected."
    )