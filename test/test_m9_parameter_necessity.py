"""
M9 — Parameter-Necessity Classification Tests (Minimal Evidence Principle).

Covers the generic necessity triad enforced by
evidence.parameter_necessity and consumed by M5.7 and M7:

    base_regulatory_required  -> blocking
    supporting_evidence       -> never blocking
    optional_diagnostic       -> never blocking

These tests are generic: they operate on clauses, expressions,
parameters, and evidence structures only, with no reference to any
benchmark case IDs.
"""

from scripts.reasoning_schema import (
    ApplicabilityReasoning,
    CalculationReasoning,
    CriterionReasoning,
    EvidenceInput,
    EvidenceRequirement,
    EvidenceType,
    ParameterRequirement,
    RequirementReasoning,
    UnresolvedCategory,
    UnresolvedItem,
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
from evidence.parameter_necessity import (
    ParameterNecessity,
    available_parameter_ids,
    classify_requirement_necessity,
    filter_actionable_unresolved_items,
    is_spurious_unresolved_item,
)
from evidence.evidence_verifier import EvidenceVerifier
from evaluation.reasoning_validator import (
    ReasoningValidator,
    ValidationStatus,
)
from scripts.reasoning_schema import ReasoningOutput, ReasoningStatus, TestCase


def _requirement(
    *,
    clause_id="3.6.2.2",
    parameters=(),
    calculations=(),
    criteria=(),
    evidence=(),
):
    return RequirementReasoning(
        clause_id=clause_id,
        interpretation="Test requirement",
        applicability=ApplicabilityReasoning(
            status="true", explanation="applies"
        ),
        required_parameters=list(parameters),
        calculations=list(calculations),
        criteria=list(criteria),
        required_evidence=list(evidence),
    )


def _param(pid, required=True, source="test_case", necessity=None):
    return ParameterRequirement(
        parameter_id=pid,
        description=f"Parameter {pid}",
        required=required,
        source=source,
        necessity=necessity,
    )


def _crit(criterion_id, left_pid, right_pid, operator="gte"):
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


def _calc(out_pid, left_pid, right_pid):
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


# ---------------------------------------------------------------------------
# Unit: classification of the three necessity classes
# ---------------------------------------------------------------------------


def test_criterion_parameters_are_base_regulatory_required():
    req = _requirement(
        parameters=[_param("applied_load"), _param("required_load")],
        criteria=[_crit("c1", "applied_load", "required_load")],
    )
    necessity = classify_requirement_necessity(req)

    assert necessity.parameter_class("applied_load") == ParameterNecessity.BASE_REGULATORY_REQUIRED
    assert necessity.parameter_class("required_load") == ParameterNecessity.BASE_REGULATORY_REQUIRED
    assert necessity.is_blocking_parameter("applied_load")
    assert necessity.is_blocking_parameter("required_load")


def test_transitive_calculation_inputs_are_base_regulatory_required():
    # required_load is DERIVED by a calculation from Max and n; the
    # closure must classify Max and n (calculation inputs) as blocking.
    req = _requirement(
        parameters=[
            _param("Max"),
            _param("n"),
            _param("applied_load"),
            _param("required_load", source="derived"),
        ],
        calculations=[_calc("required_load", "Max", "n")],
        criteria=[_crit("c1", "applied_load", "required_load")],
    )
    necessity = classify_requirement_necessity(req)

    assert necessity.is_blocking_parameter("Max")
    assert necessity.is_blocking_parameter("n")
    assert necessity.is_blocking_parameter("applied_load")
    # The derived output is produced by the calculation, not supplied.
    assert "required_load" not in necessity.blocking_parameter_ids


def test_applicability_parameters_are_base_regulatory_required():
    req = RequirementReasoning(
        clause_id="3.6.2.2",
        interpretation="Conditional requirement",
        applicability=ApplicabilityReasoning(
            status="true",
            condition=ComparisonExpression(
                operator="gt",
                left=ParameterReferenceExpression(parameter_id="n"),
                right=LiteralExpression(value=4),
            ),
            explanation="n > 4",
        ),
        required_parameters=[_param("n")],
        criteria=[_crit("c1", "applied_load", "required_load")],
    )
    necessity = classify_requirement_necessity(req)

    assert necessity.is_blocking_parameter("n")


def test_auxiliary_parameter_is_supporting_not_blocking():
    # support_point_errors is requested by the LLM but is not consumed
    # by the criterion or its calculations.
    req = _requirement(
        parameters=[
            _param("applied_load"),
            _param("required_load"),
            _param("support_point_errors"),
        ],
        criteria=[_crit("c1", "applied_load", "required_load")],
    )
    necessity = classify_requirement_necessity(req)

    assert necessity.parameter_class("support_point_errors") == ParameterNecessity.SUPPORTING_EVIDENCE
    assert not necessity.is_blocking_parameter("support_point_errors")


def test_unreferenced_diagnostic_parameter_is_optional_diagnostic():
    req = _requirement(
        parameters=[
            _param("applied_load"),
            _param("required_load"),
            # Declared as required by the model but consumed by no
            # criterion expression: model-requested auxiliary support —
            # non-blocking, class supporting_evidence.
            _param("ambient_temperature_log"),
            # Explicitly non-required: diagnostic only.
            _param("vibration_log", required=False),
        ],
        criteria=[_crit("c1", "applied_load", "required_load")],
    )
    necessity = classify_requirement_necessity(req)

    assert necessity.parameter_class("ambient_temperature_log") == ParameterNecessity.SUPPORTING_EVIDENCE
    assert not necessity.is_blocking_parameter("ambient_temperature_log")
    assert necessity.parameter_class("vibration_log") == ParameterNecessity.OPTIONAL_DIAGNOSTIC
    assert not necessity.is_blocking_parameter("vibration_log")


def test_no_criteria_requirement_keeps_declared_parameters_blocking():
    # Legacy conservative behavior: without executable criteria all
    # declared required parameters block.
    req = _requirement(parameters=[_param("Max"), _param("n")])
    necessity = classify_requirement_necessity(req)

    assert not necessity.has_criteria
    assert necessity.is_blocking_parameter("Max")
    assert necessity.is_blocking_parameter("n")


# ---------------------------------------------------------------------------
# Evidence classification
# ---------------------------------------------------------------------------


def _evidence(evidence_id, supports=(), required=True, necessity=None):
    return EvidenceRequirement(
        evidence_id=evidence_id,
        description=f"Evidence {evidence_id}",
        evidence_type=EvidenceType.TEST_RECORD,
        required=required,
        supports=list(supports),
        necessity=necessity,
    )


def test_evidence_supporting_criterion_parameter_is_blocking():
    req = _requirement(
        parameters=[_param("applied_load"), _param("required_load")],
        criteria=[_crit("c1", "applied_load", "required_load")],
        evidence=[_evidence("ev_load", supports=["applied_load"])],
    )
    necessity = classify_requirement_necessity(req)

    assert necessity.is_blocking_evidence("ev_load")


def test_evidence_supporting_only_auxiliary_parameters_is_not_blocking():
    req = _requirement(
        parameters=[
            _param("applied_load"),
            _param("required_load"),
            _param("support_point_errors"),
        ],
        criteria=[_crit("c1", "applied_load", "required_load")],
        evidence=[_evidence("ev_support_points", supports=["support_point_errors"])],
    )
    necessity = classify_requirement_necessity(req)

    assert not necessity.is_blocking_evidence("ev_support_points")


def test_explicitly_optional_evidence_is_never_blocking():
    req = _requirement(
        criteria=[_crit("c1", "applied_load", "required_load")],
        evidence=[_evidence("ev_optional", required=False)],
    )
    necessity = classify_requirement_necessity(req)

    assert not necessity.is_blocking_evidence("ev_optional")


# ---------------------------------------------------------------------------
# Deterministic override of LLM-proposed necessity
# ---------------------------------------------------------------------------


def test_llm_necessity_proposal_is_overridden_deterministically():
    # The LLM claims support_point_errors is base_regulatory_required;
    # the deterministic classifier demotes it and records the override.
    req = _requirement(
        parameters=[
            _param("applied_load"),
            _param("required_load"),
            _param("support_point_errors", necessity="base_regulatory_required"),
        ],
        criteria=[_crit("c1", "applied_load", "required_load")],
    )
    necessity = classify_requirement_necessity(req)

    assert necessity.parameter_class("support_point_errors") == ParameterNecessity.SUPPORTING_EVIDENCE
    assert any("support_point_errors" in o for o in necessity.overridden_proposals)


def test_valid_llm_necessity_proposal_is_not_flagged():
    req = _requirement(
        parameters=[
            _param("applied_load", necessity="base_regulatory_required"),
            _param("required_load"),
        ],
        criteria=[_crit("c1", "applied_load", "required_load")],
    )
    necessity = classify_requirement_necessity(req)

    assert necessity.parameter_class("applied_load") == ParameterNecessity.BASE_REGULATORY_REQUIRED
    assert necessity.overridden_proposals == ()


# ---------------------------------------------------------------------------
# Calculation graph: cross-calculation cycles
# ---------------------------------------------------------------------------


def test_cross_calculation_cycle_is_detected():
    from scripts.schema_v1 import ArithmeticExpression, Calculation
    from scripts.reasoning_schema import CalculationReasoning

    def cyc(out_pid, in_pid):
        return CalculationReasoning(
            calculation=Calculation(
                calculation_id=f"calc_{out_pid}",
                name=f"calc_{out_pid}",
                output_parameter_id=out_pid,
                expression=ArithmeticExpression(
                    operator="add",
                    operands=[
                        ParameterReferenceExpression(parameter_id=in_pid),
                        LiteralExpression(value=1.0),
                    ],
                ),
            ),
            explanation="cycle",
        )

    req = _requirement(
        calculations=[cyc("a", "b"), cyc("b", "a")],
        criteria=[_crit("c1", "a", "b")],
    )
    necessity = classify_requirement_necessity(req)

    assert necessity.has_calculation_cycle is True


def test_acyclic_calculation_graph_has_topological_order():
    req = _requirement(
        calculations=[_calc("required_load", "Max", "n")],
        criteria=[_crit("c1", "applied_load", "required_load")],
    )
    necessity = classify_requirement_necessity(req)

    assert necessity.has_calculation_cycle is False
    assert necessity.calculation_order == ("required_load",)


# ---------------------------------------------------------------------------
# Spurious unresolved items (claimed missing but available)
# ---------------------------------------------------------------------------


def _test_case(instrument=None, test_data=None, evidence=None):
    from scripts.reasoning_schema import EvidenceInput

    return TestCase(
        case_id="NEC-001",
        instrument=instrument or {"Max": 50.0, "n": 6},
        test_data=test_data or {},
        evidence=evidence or [],
    )


def _missing_data_item(item_id, parameter_id):
    return UnresolvedItem(
        item_id=item_id,
        category=UnresolvedCategory.MISSING_DATA,
        description=f"{parameter_id} is missing",
        parameter_id=parameter_id,
    )


def test_spurious_unresolved_item_detection():
    tc = _test_case(
        evidence=[
            EvidenceInput(
                evidence_id="ev_1",
                evidence_type=EvidenceType.TEST_RECORD,
                description="record",
                data={"applied_load_per_support": 8.0},
            )
        ]
    )
    available = available_parameter_ids(tc)

    assert is_spurious_unresolved_item(
        _missing_data_item("u1", "applied_load_per_support"), available
    )
    assert not is_spurious_unresolved_item(
        _missing_data_item("u2", "genuinely_absent"), available
    )


def test_synonym_parameters_are_recognized_as_available():
    tc = _test_case(test_data={"applied_load": 8.0})
    available = available_parameter_ids(tc)

    # applied_load_per_support is a known synonym of applied_load
    assert is_spurious_unresolved_item(
        _missing_data_item("u1", "applied_load_per_support"), available
    )


def test_filter_actionable_unresolved_items_splits_correctly():
    tc = _test_case()
    items = [
        _missing_data_item("u1", "Max"),       # available -> spurious
        _missing_data_item("u2", "absent_1"),  # genuinely missing
    ]

    actionable, spurious = filter_actionable_unresolved_items(items, tc)

    assert [i.item_id for i in actionable] == ["u2"]
    assert [i.item_id for i in spurious] == ["u1"]


def test_items_without_parameter_references_are_never_spurious():
    item = UnresolvedItem(
        item_id="u1",
        category=UnresolvedCategory.MISSING_DATA,
        description="some data is missing",
    )
    assert not is_spurious_unresolved_item(item, {"Max"})


# ---------------------------------------------------------------------------
# Integration: blocking semantics through M5.7 and M7
# (tests A-D from the M9 requirements)
# ---------------------------------------------------------------------------


def _reasoning_output(requirements, unresolved=(), status=ReasoningStatus.READY):
    return ReasoningOutput(
        reasoning_id="nec-test",
        status=status,
        requirements=list(requirements),
        unresolved_items=list(unresolved),
        overall_interpretation="test",
    )


def _validator_context(clause_id):
    return [type("Context", (), {"clause_id": clause_id})()]


def test_missing_base_parameter_blocks_in_validator():
    # Test B: base_regulatory_required parameters remain blocking.
    req = _requirement(
        parameters=[_param("applied_load"), _param("required_load")],
        criteria=[_crit("c1", "applied_load", "required_load")],
    )
    tc = _test_case(test_data={"applied_load": 8.0})  # required_load absent
    result = ReasoningValidator(
        reasoning_output=_reasoning_output([req]),
        retrieved_context=_validator_context("3.6.2.2"),
        test_case=tc,
    ).validate()

    assert result.status == ValidationStatus.INSUFFICIENT_DATA


def test_missing_auxiliary_parameter_does_not_block_in_validator():
    # Test A: unnecessary evidence does not become blocking.
    req = _requirement(
        parameters=[
            _param("applied_load"),
            _param("required_load"),
            _param("support_point_errors"),
        ],
        criteria=[_crit("c1", "applied_load", "required_load")],
    )
    tc = _test_case(test_data={"applied_load": 10.0, "required_load": 10.0})
    result = ReasoningValidator(
        reasoning_output=_reasoning_output([req]),
        retrieved_context=_validator_context("3.6.2.2"),
        test_case=tc,
    ).validate()

    assert result.status == ValidationStatus.VALID


def test_missing_transitive_calculation_input_blocks_in_validator():
    req = _requirement(
        parameters=[_param("Max"), _param("n"), _param("applied_load")],
        calculations=[_calc("required_load", "Max", "n")],
        criteria=[_crit("c1", "applied_load", "required_load")],
    )
    tc = _test_case(instrument={"Max": 50.0})  # n absent
    result = ReasoningValidator(
        reasoning_output=_reasoning_output([req]),
        retrieved_context=_validator_context("3.6.2.2"),
        test_case=tc,
    ).validate()

    assert result.status == ValidationStatus.INSUFFICIENT_DATA


def test_missing_auxiliary_evidence_does_not_block_in_m7():
    # Test C: supporting evidence does not block an otherwise
    # computable criterion.
    req = _requirement(
        parameters=[_param("applied_load"), _param("required_load")],
        criteria=[_crit("c1", "applied_load", "required_load")],
        evidence=[_evidence("ev_aux", supports=["support_point_errors"])],
    )
    tc = _test_case(test_data={"applied_load": 10.0, "required_load": 10.0})
    ev_result = EvidenceVerifier().verify(_reasoning_output([req]), tc)

    assert ev_result.is_supported is True
    assert "ev_aux" not in [
        e for rv in ev_result.requirement_verifications for e in rv.missing_evidence_ids
    ]


def test_missing_blocking_evidence_still_blocks_in_m7():
    # Evidence that demonstrably supplies a criterion parameter still
    # blocks when absent (M7 is not weakened).
    req = _requirement(
        parameters=[_param("applied_load"), _param("required_load")],
        criteria=[_crit("c1", "applied_load", "required_load")],
        evidence=[_evidence("ev_load", supports=["applied_load"])],
    )
    tc = _test_case(test_data={"required_load": 10.0})  # no applied_load, no evidence
    ev_result = EvidenceVerifier().verify(_reasoning_output([req]), tc)

    assert ev_result.is_supported is False


def test_missing_optional_diagnostic_evidence_does_not_block():
    # Test D: optional/diagnostic evidence does not block compliance.
    req = _requirement(
        parameters=[_param("applied_load"), _param("required_load")],
        criteria=[_crit("c1", "applied_load", "required_load")],
        evidence=[_evidence("ev_diag", supports=["ambient_temperature_log"])],
    )
    tc = _test_case(test_data={"applied_load": 10.0, "required_load": 10.0})
    ev_result = EvidenceVerifier().verify(_reasoning_output([req]), tc)

    assert ev_result.is_supported is True
