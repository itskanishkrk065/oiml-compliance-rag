from __future__ import annotations

from scripts.reasoning_schema import (
    ApplicabilityReasoning,
    Dependency,
    EvidenceInput,
    EvidenceRequirement,
    EvidenceType,
    ObligationReasoning,
    ObligationType,
    ParameterRequirement,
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

from scripts.schema_v1 import Provenance

from evaluation.reasoning_validator import (
    ValidationCategory,
    ValidationStatus,
    validate_reasoning,
)


def make_provenance(
    clause_id: str = "3.5.1",
) -> Provenance:
    return Provenance(
        clause_id=clause_id,
    )


def make_context(
    clause_id: str = "3.5.1",
) -> RetrievedContext:
    return RetrievedContext(
        retrieval_id=f"r76_requirement_{clause_id.replace('.', '_')}",
        clause_id=clause_id,
        text=f"OIML context for {clause_id}.",
        unit_type="requirement",
        section_context=clause_id.rsplit(".", 1)[0],
        section_ancestors=[
            clause_id,
            clause_id.rsplit(".", 1)[0],
        ],
        provenance=make_provenance(clause_id),
    )


def make_test_case(
    parameters: dict | None = None,
    evidence: list[EvidenceInput] | None = None,
) -> TestCase:
    return TestCase(
        case_id="M5-TEST",
        instrument={},
        test_data=parameters or {},
        evidence=evidence or [],
    )


def make_requirement(
    clause_id: str = "3.5.1",
    parameters: list[ParameterRequirement] | None = None,
    evidence: list[EvidenceRequirement] | None = None,
    dependencies: list[Dependency] | None = None,
) -> RequirementReasoning:
    return RequirementReasoning(
        clause_id=clause_id,
        interpretation="Test interpretation.",
        applicability=ApplicabilityReasoning(
            status="true",
            explanation="Requirement applies.",
            provenance=[
                ReasoningProvenance(
                    source_type=SourceType.REGULATORY,
                    clause_id=clause_id,
                )
            ],
        ),
        obligations=[
            ObligationReasoning(
                obligation_id="obligation",
                description="Test obligation.",
                obligation_type=ObligationType.NUMERICAL,
                subject="test_value",
            )
        ],
        required_parameters=parameters or [],
        required_evidence=evidence or [],
        dependencies=dependencies or [],
        provenance=[
            ReasoningProvenance(
                source_type=SourceType.REGULATORY,
                clause_id=clause_id,
            )
        ],
    )


def make_output(
    requirement: RequirementReasoning,
    status: ReasoningStatus = ReasoningStatus.READY,
    unresolved_items: list[UnresolvedItem] | None = None,
) -> ReasoningOutput:
    return ReasoningOutput(
        reasoning_id="M5-VALIDATOR-TEST",
        status=status,
        requirements=[requirement],
        unresolved_items=unresolved_items or [],
        overall_interpretation="Test reasoning.",
    )


def test_valid_reasoning_passes_validation():
    context = make_context("3.5.1")

    requirement = make_requirement(
        clause_id="3.5.1",
        parameters=[
            ParameterRequirement(
                parameter_id="load",
                description="Test load.",
                source="test_case",
            )
        ],
    )

    output = make_output(requirement)

    test_case = make_test_case(
        parameters={"load": 5}
    )

    result = validate_reasoning(
        reasoning_output=output,
        retrieved_context=[context],
        test_case=test_case,
    )

    assert result.status == ValidationStatus.VALID
    assert result.is_valid
    assert result.issues == []


def test_unretrieved_requirement_is_insufficient_context():
    context = make_context("3.6.1")

    requirement = make_requirement(
        clause_id="3.5.1"
    )

    output = make_output(requirement)

    result = validate_reasoning(
        reasoning_output=output,
        retrieved_context=[context],
        test_case=make_test_case(),
    )

    assert result.status == ValidationStatus.INSUFFICIENT_CONTEXT

    assert any(
        issue.category == ValidationCategory.GROUNDING
        for issue in result.issues
    )


def test_unretrieved_dependency_is_insufficient_context():
    context = make_context("3.5.1")

    requirement = make_requirement(
        clause_id="3.5.1",
        dependencies=[
            Dependency(
                clause_id="3.1.1",
                reason="Accuracy class is required.",
            )
        ],
    )

    output = make_output(requirement)

    result = validate_reasoning(
        reasoning_output=output,
        retrieved_context=[context],
        test_case=make_test_case(),
    )

    assert result.status == ValidationStatus.INSUFFICIENT_CONTEXT

    assert any(
        issue.category == ValidationCategory.DEPENDENCY
        for issue in result.issues
    )


def test_missing_required_parameter_becomes_insufficient_data():
    context = make_context("3.5.1")

    requirement = make_requirement(
        clause_id="3.5.1",
        parameters=[
            ParameterRequirement(
                parameter_id="e",
                description="Verification scale interval.",
                source="test_case",
                required=True,
            )
        ],
    )

    output = make_output(requirement)

    test_case = make_test_case(
        parameters={
            "load": 5,
        }
    )

    result = validate_reasoning(
        reasoning_output=output,
        retrieved_context=[context],
        test_case=test_case,
    )

    assert result.status == ValidationStatus.INSUFFICIENT_DATA

    assert any(
        issue.parameter_id == "e"
        for issue in result.issues
    )


def test_optional_missing_parameter_does_not_fail():
    context = make_context("3.5.1")

    requirement = make_requirement(
        clause_id="3.5.1",
        parameters=[
            ParameterRequirement(
                parameter_id="optional_value",
                description="Optional information.",
                source="test_case",
                required=False,
            )
        ],
    )

    output = make_output(requirement)

    result = validate_reasoning(
        reasoning_output=output,
        retrieved_context=[context],
        test_case=make_test_case(),
    )

    assert result.status == ValidationStatus.VALID


def test_required_evidence_missing_becomes_insufficient_data():
    context = make_context("5.1.1")

    requirement = make_requirement(
        clause_id="5.1.1",
        evidence=[
            EvidenceRequirement(
                evidence_id="EV-FAULT-001",
                description="Fault-response test record.",
                evidence_type=EvidenceType.TEST_RECORD,
                required=True,
            )
        ],
    )

    output = make_output(requirement)

    result = validate_reasoning(
        reasoning_output=output,
        retrieved_context=[context],
        test_case=make_test_case(),
    )

    assert result.status == ValidationStatus.INSUFFICIENT_DATA

    assert any(
        "EV-FAULT-001" in issue.message
        for issue in result.issues
    )


def test_available_evidence_satisfies_requirement():
    context = make_context("5.1.1")

    requirement = make_requirement(
        clause_id="5.1.1",
        evidence=[
            EvidenceRequirement(
                evidence_id="EV-FAULT-001",
                description="Fault-response test record.",
                evidence_type=EvidenceType.TEST_RECORD,
                required=True,
            )
        ],
    )

    output = make_output(requirement)

    evidence = EvidenceInput(
        evidence_id="EV-FAULT-001",
        evidence_type=EvidenceType.TEST_RECORD,
        description="Fault-response test record.",
    )

    result = validate_reasoning(
        reasoning_output=output,
        retrieved_context=[context],
        test_case=make_test_case(
            evidence=[evidence]
        ),
    )

    assert result.status == ValidationStatus.VALID


def test_ready_with_unresolved_items_is_invalid():
    context = make_context("3.5.1")

    requirement = make_requirement(
        clause_id="3.5.1"
    )

    unresolved = UnresolvedItem(
        item_id="U-001",
        category=UnresolvedCategory.MISSING_DATA,
        description="e is missing.",
        parameter_id="e",
    )

    output = make_output(
        requirement,
        status=ReasoningStatus.READY,
        unresolved_items=[unresolved],
    )

    result = validate_reasoning(
        reasoning_output=output,
        retrieved_context=[context],
        test_case=make_test_case(),
    )

    assert result.status == ValidationStatus.INSUFFICIENT_DATA

    assert any(
        issue.category == ValidationCategory.CONSISTENCY
        for issue in result.issues
    )


def test_insufficient_data_without_data_issue_is_invalid():
    context = make_context("3.5.1")

    requirement = make_requirement(
        clause_id="3.5.1"
    )

    output = make_output(
        requirement,
        status=ReasoningStatus.INSUFFICIENT_DATA,
    )

    result = validate_reasoning(
        reasoning_output=output,
        retrieved_context=[context],
        test_case=make_test_case(),
    )

    assert result.status == ValidationStatus.INVALID

    assert any(
        issue.category == ValidationCategory.CONSISTENCY
        for issue in result.issues
    )


def test_instrument_parameters_are_available():
    context = make_context("3.5.1")

    requirement = make_requirement(
        clause_id="3.5.1",
        parameters=[
            ParameterRequirement(
                parameter_id="accuracy_class",
                description="Accuracy class.",
                source="test_case",
            )
        ],
    )

    output = make_output(requirement)

    test_case = TestCase(
        case_id="M5-INSTRUMENT",
        instrument={
            "accuracy_class": "III",
        },
        test_data={},
        evidence=[],
    )

    result = validate_reasoning(
        reasoning_output=output,
        retrieved_context=[context],
        test_case=test_case,
    )

    assert result.status == ValidationStatus.VALID


def test_evidence_data_parameters_are_available():
    context = make_context("3.5.1")

    requirement = make_requirement(
        clause_id="3.5.1",
        parameters=[
            ParameterRequirement(
                parameter_id="observed_error",
                description="Observed error.",
                source="test_case",
            )
        ],
    )

    output = make_output(requirement)

    evidence = EvidenceInput(
        evidence_id="EV-001",
        evidence_type=EvidenceType.TEST_RECORD,
        description="Measurement record.",
        data={
            "observed_error": 0.02,
        },
    )

    result = validate_reasoning(
        reasoning_output=output,
        retrieved_context=[context],
        test_case=make_test_case(
            evidence=[evidence]
        ),
    )

    assert result.status == ValidationStatus.VALID


def test_multiple_validation_issues_are_preserved():
    context = make_context("3.5.1")

    requirement = make_requirement(
        clause_id="3.5.1",
        parameters=[
            ParameterRequirement(
                parameter_id="e",
                description="Scale interval.",
                source="test_case",
            )
        ],
        evidence=[
            EvidenceRequirement(
                evidence_id="EV-001",
                description="Test record.",
                evidence_type=EvidenceType.TEST_RECORD,
            )
        ],
        dependencies=[
            Dependency(
                clause_id="3.1.1",
                reason="Accuracy class dependency.",
            )
        ],
    )

    output = make_output(requirement)

    result = validate_reasoning(
        reasoning_output=output,
        retrieved_context=[context],
        test_case=make_test_case(),
    )

    assert result.status == ValidationStatus.INSUFFICIENT_CONTEXT

    categories = {
        issue.category
        for issue in result.issues
    }

    assert ValidationCategory.DATA in categories
    assert ValidationCategory.DEPENDENCY in categories


def test_validation_result_helpers():
    context = make_context("3.5.1")

    requirement = make_requirement("3.5.1")

    output = make_output(requirement)

    result = validate_reasoning(
        reasoning_output=output,
        retrieved_context=[context],
        test_case=make_test_case(),
    )

    assert result.is_valid
    assert not result.has_errors