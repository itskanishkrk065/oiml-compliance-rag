from __future__ import annotations

from scripts.reasoning_schema import (
    ApplicabilityReasoning,
    ObligationReasoning,
    ObligationType,
    ParameterRequirement,
    ReasoningOutput,
    ReasoningStatus,
    RequirementReasoning,
)

from evaluation.reasoning_metrics import (
    aggregate_reasoning_metrics,
    calculate_set_metrics,
    evaluate_reasoning_case,
    predicted_clause_ids,
    predicted_dependency_ids,
    predicted_evidence_ids,
    predicted_parameter_ids,
)


def make_requirement(
    clause_id: str,
    parameters: list[str] | None = None,
    evidence: list[str] | None = None,
    dependencies: list[str] | None = None,
    applicability: str = "true",
) -> RequirementReasoning:
    from scripts.reasoning_schema import (
        Dependency,
        EvidenceRequirement,
        EvidenceType,
    )

    return RequirementReasoning(
        clause_id=clause_id,
        interpretation="Test interpretation.",
        applicability=ApplicabilityReasoning(
            status=applicability,
            explanation="Test applicability.",
        ),
        obligations=[
            ObligationReasoning(
                obligation_id=f"obligation_{clause_id}",
                description="Test obligation.",
                obligation_type=ObligationType.NUMERICAL,
                subject="test_value",
            )
        ],
        required_parameters=[
            ParameterRequirement(
                parameter_id=parameter,
                description="Test parameter.",
                source="test_case",
            )
            for parameter in (parameters or [])
        ],
        required_evidence=[
            EvidenceRequirement(
                evidence_id=item,
                description="Test evidence.",
                evidence_type=EvidenceType.TEST_RECORD,
            )
            for item in (evidence or [])
        ],
        dependencies=[
            Dependency(
                clause_id=dependency,
                reason="Test dependency.",
            )
            for dependency in (dependencies or [])
        ],
    )


def make_output(
    requirements: list[RequirementReasoning],
    status: ReasoningStatus = ReasoningStatus.READY,
) -> ReasoningOutput:
    return ReasoningOutput(
        reasoning_id="M5-METRIC-TEST",
        status=status,
        requirements=requirements,
        overall_interpretation="Test output.",
    )


def make_gold(
    case_id: str = "M5-METRIC-001",
    clauses: list[str] | None = None,
    parameters: list[str] | None = None,
    evidence: list[str] | None = None,
    dependencies: list[str] | None = None,
    applicability: str | None = None,
    status: str = "ready",
) -> dict:
    ground_truth = {
        "required_clauses": clauses or [],
        "required_parameters": parameters or [],
        "evidence_requirements": evidence or [],
        "dependencies": dependencies or [],
        "expected_status": status,
    }

    if applicability is not None:
        ground_truth["applicability"] = applicability

    return {
        "case_id": case_id,
        "ground_truth": ground_truth,
    }


def test_set_metrics_exact_match():
    metrics = calculate_set_metrics(
        ["3.5.1", "3.6.1"],
        ["3.5.1", "3.6.1"],
    )

    assert metrics.true_positives == 2
    assert metrics.false_positives == 0
    assert metrics.false_negatives == 0
    assert metrics.precision == 1.0
    assert metrics.recall == 1.0
    assert metrics.f1 == 1.0


def test_set_metrics_partial_match():
    metrics = calculate_set_metrics(
        ["3.5.1", "3.6.1"],
        ["3.5.1", "3.8.2.2"],
    )

    assert metrics.true_positives == 1
    assert metrics.false_positives == 1
    assert metrics.false_negatives == 1
    assert metrics.precision == 0.5
    assert metrics.recall == 0.5
    assert metrics.f1 == 0.5


def test_set_metrics_empty_prediction():
    metrics = calculate_set_metrics(
        [],
        ["3.5.1"],
    )

    assert metrics.true_positives == 0
    assert metrics.false_positives == 0
    assert metrics.false_negatives == 1
    assert metrics.precision == 0.0
    assert metrics.recall == 0.0
    assert metrics.f1 == 0.0


def test_set_metrics_empty_expected():
    metrics = calculate_set_metrics(
        ["3.5.1"],
        [],
    )

    assert metrics.true_positives == 0
    assert metrics.false_positives == 1
    assert metrics.false_negatives == 0
    assert metrics.precision == 0.0
    assert metrics.recall == 0.0
    assert metrics.f1 == 0.0


def test_clause_ids_are_extracted():
    output = make_output([
        make_requirement("3.5.1"),
        make_requirement("3.6.1"),
    ])

    assert predicted_clause_ids(output) == {
        "3.5.1",
        "3.6.1",
    }


def test_parameter_ids_are_extracted():
    output = make_output([
        make_requirement(
            "3.5.1",
            parameters=["e", "load"],
        ),
        make_requirement(
            "3.6.1",
            parameters=["load", "repeatability"],
        ),
    ])

    assert predicted_parameter_ids(output) == {
        "e",
        "load",
        "repeatability",
    }


def test_evidence_ids_are_extracted():
    output = make_output([
        make_requirement(
            "3.5.1",
            evidence=["EV-001"],
        ),
        make_requirement(
            "3.6.1",
            evidence=["EV-002"],
        ),
    ])

    assert predicted_evidence_ids(output) == {
        "EV-001",
        "EV-002",
    }


def test_dependency_ids_are_extracted():
    output = make_output([
        make_requirement(
            "3.5.1",
            dependencies=["3.1.1"],
        ),
        make_requirement(
            "3.6.1",
            dependencies=["3.5.1"],
        ),
    ])

    assert predicted_dependency_ids(output) == {
        "3.1.1",
        "3.5.1",
    }


def test_reasoning_case_metrics():
    output = make_output([
        make_requirement(
            "3.5.1",
            parameters=["e", "load"],
            evidence=["EV-001"],
            dependencies=["3.1.1"],
        )
    ])

    gold = make_gold(
        clauses=["3.5.1"],
        parameters=["e", "load"],
        evidence=["EV-001"],
        dependencies=["3.1.1"],
        applicability="true",
        status="ready",
    )

    metrics = evaluate_reasoning_case(
        output,
        gold,
    )

    assert metrics.case_id == "M5-METRIC-001"
    assert metrics.clause_metrics.f1 == 1.0
    assert metrics.parameter_metrics.f1 == 1.0
    assert metrics.evidence_metrics.f1 == 1.0
    assert metrics.dependency_metrics.f1 == 1.0
    assert metrics.applicability_correct is True
    assert metrics.status_correct is True


def test_reasoning_case_detects_wrong_clause():
    output = make_output([
        make_requirement("3.6.1")
    ])

    gold = make_gold(
        clauses=["3.5.1"],
        status="ready",
    )

    metrics = evaluate_reasoning_case(
        output,
        gold,
    )

    assert metrics.clause_metrics.precision == 0.0
    assert metrics.clause_metrics.recall == 0.0
    assert metrics.clause_metrics.f1 == 0.0


def test_reasoning_case_detects_wrong_status():
    output = make_output(
        [
            make_requirement("3.5.1")
        ],
        status=ReasoningStatus.INSUFFICIENT_DATA,
    )

    gold = make_gold(
        clauses=["3.5.1"],
        status="ready",
    )

    metrics = evaluate_reasoning_case(
        output,
        gold,
    )

    assert metrics.status_correct is False
    assert metrics.predicted_status == "insufficient_data"
    assert metrics.expected_status == "ready"


def test_aggregate_metrics():
    output_1 = make_output([
        make_requirement(
            "3.5.1",
            parameters=["e"],
        )
    ])

    output_2 = make_output([
        make_requirement(
            "3.6.1",
            parameters=["load"],
        )
    ])

    gold_1 = make_gold(
        case_id="M5-001",
        clauses=["3.5.1"],
        parameters=["e"],
    )

    gold_2 = make_gold(
        case_id="M5-002",
        clauses=["3.6.1"],
        parameters=["load"],
    )

    metrics = aggregate_reasoning_metrics([
        evaluate_reasoning_case(output_1, gold_1),
        evaluate_reasoning_case(output_2, gold_2),
    ])

    assert metrics.case_count == 2
    assert metrics.clause_precision == 1.0
    assert metrics.clause_recall == 1.0
    assert metrics.clause_f1 == 1.0
    assert metrics.parameter_f1 == 1.0
    assert metrics.status_accuracy == 1.0


def test_empty_aggregate_is_safe():
    metrics = aggregate_reasoning_metrics([])

    assert metrics.case_count == 0
    assert metrics.clause_f1 == 0.0
    assert metrics.parameter_f1 == 0.0
    assert metrics.status_accuracy == 0.0