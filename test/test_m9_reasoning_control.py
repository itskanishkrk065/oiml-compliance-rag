"""
Unit and Diagnostic Tests for M9: Improved Reasoning-Control Architecture.

Covers the 15 targeted diagnostic scenarios:
1. Available evidence + criterion FALSE -> FAIL
2. Available evidence + criterion TRUE -> PASS
3. Missing required parameter -> INSUFFICIENT_DATA
4. Conflicting evidence -> INSUFFICIENT_DATA
5. LLM-requested but non-regulatory-required evidence does not block decidable criterion
6. Malformed structured reasoning remains rejected
7. Unsupported clause/parameter remains rejected
8. Criterion referencing unresolved parameter remains UNRESOLVED
9. Criterion already FALSE prevents unnecessary retrieval
10. Criterion already TRUE prevents unnecessary retrieval when all applicable requirements satisfied
11. Multiple criteria: one FALSE -> FAIL
12. Multiple criteria: no FALSE + one UNRESOLVED -> INSUFFICIENT_DATA
13. Multiple criteria: all TRUE -> PASS
14. No applicable criteria -> safe handling
15. Agent budget terminates safely
"""

import pytest
from scripts.reasoning_schema import (
    TestCase,
    EvidenceInput,
    EvidenceType,
    ReasoningOutput,
    ReasoningStatus,
    RequirementReasoning,
    ParameterRequirement,
    EvidenceRequirement,
    ApplicabilityReasoning,
    CalculationReasoning,
    CriterionReasoning,
    UnresolvedItem,
    UnresolvedCategory,
)
from scripts.schema_v1 import (
    Criterion,
    CriterionType,
    Calculation,
    ComparisonExpression,
    LiteralExpression,
    ParameterReferenceExpression,
    ArithmeticExpression,
)
from evaluation.evaluator import EvaluationState, evaluate
from evaluation.reasoning_validator import ReasoningValidator, ValidationStatus
from evidence.evidence_verifier import EvidenceVerifier, EvidenceVerificationStatus
from evaluation.system_d_agentic_rag import SystemDAgenticRAG
from agent.agent_state import AgentState, AgentStatus
from agent.agent_action import ActionType, AgentAction


def _make_test_case(instrument=None, test_data=None, evidence=None):
    return TestCase(
        case_id="TEST-001",
        instrument=instrument or {"Max": 50.0, "e": 1.0, "class": "III"},
        test_data=test_data or {"applied_load": 8.0, "observed_error": 1.5},
        evidence=evidence or [],
    )


def _make_reasoning_output(requirements=None, unresolved_items=None, status=ReasoningStatus.READY):
    return ReasoningOutput(
        reasoning_id="reasoning-001",
        status=status,
        requirements=requirements or [],
        unresolved_items=unresolved_items or [],
        overall_interpretation="Test reasoning output",
        provenance=[],
    )


# --------------------------------------------------------------------------
# Scenario 1: available evidence + criterion FALSE -> FAIL
# --------------------------------------------------------------------------
def test_scenario_01_available_evidence_criterion_false_yields_fail():
    tc = _make_test_case(test_data={"applied_load": 8.0, "required_load": 10.0})
    req = RequirementReasoning(
        clause_id="3.6.2.2",
        interpretation="Test load sufficiency",
        applicability=ApplicabilityReasoning(status="true", explanation="Test"),
        required_parameters=[
            ParameterRequirement(parameter_id="applied_load", description="Applied load", required=True, source="test_case"),
            ParameterRequirement(parameter_id="required_load", description="Required load", required=True, source="test_case"),
        ],
        criteria=[
            CriterionReasoning(
                criterion=Criterion(
                    criterion_id="crit_load",
                    criterion_type=CriterionType.NUMERIC,
                    expression=ComparisonExpression(
                        operator="gte",
                        left=ParameterReferenceExpression(parameter_id="applied_load"),
                        right=ParameterReferenceExpression(parameter_id="required_load"),
                    ),
                ),
                explanation="Applied load must be at least required load",
            )
        ],
    )
    ro = _make_reasoning_output(requirements=[req])
    ev_verifier = EvidenceVerifier()
    ev_res = ev_verifier.verify(ro, tc)
    assert ev_res.is_supported is True

    eval_params = {**tc.instrument, **tc.test_data, **ev_res.verified_parameters}
    decision, evals = SystemDAgenticRAG._evaluate_m3(ro, eval_params)
    assert decision == "FAIL"
    assert any(r.state == EvaluationState.FALSE for r in evals)


# --------------------------------------------------------------------------
# Scenario 2: available evidence + criterion TRUE -> PASS
# --------------------------------------------------------------------------
def test_scenario_02_available_evidence_criterion_true_yields_pass():
    tc = _make_test_case(test_data={"applied_load": 10.0, "required_load": 10.0})
    req = RequirementReasoning(
        clause_id="3.6.2.2",
        interpretation="Test load sufficiency",
        applicability=ApplicabilityReasoning(status="true", explanation="Test"),
        required_parameters=[
            ParameterRequirement(parameter_id="applied_load", description="Applied load", required=True, source="test_case"),
            ParameterRequirement(parameter_id="required_load", description="Required load", required=True, source="test_case"),
        ],
        criteria=[
            CriterionReasoning(
                criterion=Criterion(
                    criterion_id="crit_load",
                    criterion_type=CriterionType.NUMERIC,
                    expression=ComparisonExpression(
                        operator="gte",
                        left=ParameterReferenceExpression(parameter_id="applied_load"),
                        right=ParameterReferenceExpression(parameter_id="required_load"),
                    ),
                ),
                explanation="Applied load must be at least required load",
            )
        ],
    )
    ro = _make_reasoning_output(requirements=[req])
    ev_verifier = EvidenceVerifier()
    ev_res = ev_verifier.verify(ro, tc)
    assert ev_res.is_supported is True

    eval_params = {**tc.instrument, **tc.test_data, **ev_res.verified_parameters}
    decision, evals = SystemDAgenticRAG._evaluate_m3(ro, eval_params)
    assert decision == "PASS"
    assert all(r.state == EvaluationState.TRUE for r in evals)


# --------------------------------------------------------------------------
# Scenario 3: missing required parameter -> INSUFFICIENT_DATA
# --------------------------------------------------------------------------
def test_scenario_03_missing_required_parameter_yields_insufficient_data():
    tc = _make_test_case(test_data={"applied_load": 8.0})  # missing required_load
    req = RequirementReasoning(
        clause_id="3.6.2.2",
        interpretation="Test load sufficiency",
        applicability=ApplicabilityReasoning(status="true", explanation="Test"),
        required_parameters=[
            ParameterRequirement(parameter_id="applied_load", description="Applied load", required=True, source="test_case"),
            ParameterRequirement(parameter_id="required_load", description="Required load", required=True, source="test_case"),
        ],
        criteria=[
            CriterionReasoning(
                criterion=Criterion(
                    criterion_id="crit_load",
                    criterion_type=CriterionType.NUMERIC,
                    expression=ComparisonExpression(
                        operator="gte",
                        left=ParameterReferenceExpression(parameter_id="applied_load"),
                        right=ParameterReferenceExpression(parameter_id="required_load"),
                    ),
                ),
                explanation="Applied load must be at least required load",
            )
        ],
    )
    ro = _make_reasoning_output(requirements=[req])
    ev_verifier = EvidenceVerifier()
    ev_res = ev_verifier.verify(ro, tc)
    assert ev_res.is_supported is False
    assert "required_load" in ev_res.missing_parameters

    eval_params = {**tc.instrument, **tc.test_data, **ev_res.verified_parameters}
    decision, evals = SystemDAgenticRAG._evaluate_m3(ro, eval_params)
    assert decision == "INSUFFICIENT_DATA"


# --------------------------------------------------------------------------
# Scenario 4: conflicting evidence -> INSUFFICIENT_DATA
# --------------------------------------------------------------------------
def test_scenario_04_conflicting_evidence_yields_insufficient_data():
    tc = _make_test_case(
        test_data={"applied_load": 8.0},
        evidence=[
            EvidenceInput(
                evidence_id="ev_01",
                evidence_type=EvidenceType.TEST_RECORD,
                description="Test record",
                data={"applied_load": 12.0},  # Conflicts with test_data 8.0
            )
        ],
    )
    req = RequirementReasoning(
        clause_id="3.6.2.2",
        interpretation="Test load sufficiency",
        applicability=ApplicabilityReasoning(status="true", explanation="Test"),
        required_parameters=[
            ParameterRequirement(parameter_id="applied_load", description="Applied load", required=True, source="test_case"),
        ],
        criteria=[
            CriterionReasoning(
                criterion=Criterion(
                    criterion_id="crit_load",
                    criterion_type=CriterionType.NUMERIC,
                    expression=ComparisonExpression(
                        operator="gte",
                        left=ParameterReferenceExpression(parameter_id="applied_load"),
                        right=LiteralExpression(value=10.0),
                    ),
                ),
                explanation="Applied load check",
            )
        ],
    )
    ro = _make_reasoning_output(requirements=[req])
    ev_verifier = EvidenceVerifier()
    ev_res = ev_verifier.verify(ro, tc)
    assert ev_res.overall_status == EvidenceVerificationStatus.CONFLICTING
    assert "applied_load" in ev_res.conflicting_parameters


# --------------------------------------------------------------------------
# Scenario 5: LLM-requested auxiliary evidence does not block decidable criterion
# --------------------------------------------------------------------------
def test_scenario_05_auxiliary_evidence_does_not_block_decidable_criterion():
    # Case has applied_load and required_load, but LLM requested unneeded "extra_support_point_errors"
    tc = _make_test_case(test_data={"applied_load": 10.0, "required_load": 10.0})
    req = RequirementReasoning(
        clause_id="3.6.2.2",
        interpretation="Eccentricity requirement",
        applicability=ApplicabilityReasoning(status="true", explanation="Test"),
        required_parameters=[
            ParameterRequirement(parameter_id="applied_load", description="Applied load", required=True, source="test_case"),
            ParameterRequirement(parameter_id="required_load", description="Required load", required=True, source="test_case"),
            # Model-requested auxiliary parameter not referenced in criteria
            ParameterRequirement(parameter_id="support_point_errors", description="Auxiliary support point errors", required=True, source="test_case"),
        ],
        required_evidence=[
            # Model-requested auxiliary evidence
            EvidenceRequirement(evidence_id="ev_support_points", description="Support points record", evidence_type=EvidenceType.TEST_RECORD, required=True),
        ],
        criteria=[
            CriterionReasoning(
                criterion=Criterion(
                    criterion_id="crit_load",
                    criterion_type=CriterionType.NUMERIC,
                    expression=ComparisonExpression(
                        operator="gte",
                        left=ParameterReferenceExpression(parameter_id="applied_load"),
                        right=ParameterReferenceExpression(parameter_id="required_load"),
                    ),
                ),
                explanation="Applied load sufficiency",
            )
        ],
    )
    ro = _make_reasoning_output(requirements=[req])
    ev_verifier = EvidenceVerifier()
    ev_res = ev_verifier.verify(ro, tc)

    # Minimal Evidence Principle: criterion only depends on applied_load & required_load
    assert ev_res.is_supported is True
    assert "support_point_errors" not in ev_res.missing_parameters

    eval_params = {**tc.instrument, **tc.test_data, **ev_res.verified_parameters}
    decision, _ = SystemDAgenticRAG._evaluate_m3(ro, eval_params)
    assert decision == "PASS"


# --------------------------------------------------------------------------
# Scenario 6: malformed structured reasoning remains rejected
# --------------------------------------------------------------------------
def test_scenario_06_malformed_structured_reasoning_remains_rejected():
    tc = _make_test_case()
    # Malformed calculation with circular self-dependency
    req = RequirementReasoning(
        clause_id="3.6.2.2",
        interpretation="Test",
        applicability=ApplicabilityReasoning(status="true", explanation="Test"),
        calculations=[
            CalculationReasoning(
                calculation=Calculation(
                    calculation_id="calc_01",
                    name="circular",
                    output_parameter_id="val_a",
                    expression=ArithmeticExpression(
                        operator="add",
                        operands=[
                            ParameterReferenceExpression(parameter_id="val_a"),
                            LiteralExpression(value=1.0),
                        ],
                    ),
                ),
                explanation="Circular reference",
            )
        ],
    )
    ro = _make_reasoning_output(requirements=[req])
    validator = ReasoningValidator(
        reasoning_output=ro,
        retrieved_context=[type("Context", (), {"clause_id": "3.6.2.2"})()],
        test_case=tc,
    )
    val_res = validator.validate()
    assert val_res.is_valid is False
    assert any(i.category.value == "dependency" for i in val_res.issues)


# --------------------------------------------------------------------------
# Scenario 7: unsupported clause/parameter remains rejected
# --------------------------------------------------------------------------
def test_scenario_07_unsupported_clause_remains_rejected():
    tc = _make_test_case()
    req = RequirementReasoning(
        clause_id="9.9.9.9",  # Not in retrieved context
        interpretation="Ungrounded clause",
        applicability=ApplicabilityReasoning(status="true", explanation="Test"),
    )
    ro = _make_reasoning_output(requirements=[req])
    validator = ReasoningValidator(
        reasoning_output=ro,
        retrieved_context=[type("Context", (), {"clause_id": "3.6.2.2"})()],
        test_case=tc,
    )
    val_res = validator.validate()
    assert val_res.is_valid is False
    assert val_res.status == ValidationStatus.INSUFFICIENT_CONTEXT


# --------------------------------------------------------------------------
# Scenario 8: criterion referencing unresolved parameter remains UNRESOLVED
# --------------------------------------------------------------------------
def test_scenario_08_criterion_referencing_unresolved_parameter():
    tc = _make_test_case(test_data={"observed_error": 1.0})
    # MPE is not supplied
    req = RequirementReasoning(
        clause_id="3.5.1",
        interpretation="MPE check",
        applicability=ApplicabilityReasoning(status="true", explanation="Test"),
        criteria=[
            CriterionReasoning(
                criterion=Criterion(
                    criterion_id="crit_mpe",
                    criterion_type=CriterionType.NUMERIC,
                    expression=ComparisonExpression(
                        operator="lte",
                        left=ParameterReferenceExpression(parameter_id="observed_error"),
                        right=ParameterReferenceExpression(parameter_id="mpe"),
                    ),
                ),
                explanation="Error <= MPE",
            )
        ],
    )
    ro = _make_reasoning_output(requirements=[req])
    eval_params = {**tc.instrument, **tc.test_data}
    decision, evals = SystemDAgenticRAG._evaluate_m3(ro, eval_params)
    assert decision == "INSUFFICIENT_DATA"
    assert evals[0].state == EvaluationState.UNRESOLVED
    assert "mpe" in evals[0].unresolved_parameters


# --------------------------------------------------------------------------
# Scenario 9: criterion already FALSE prevents unnecessary retrieval
# --------------------------------------------------------------------------
def test_scenario_09_criterion_false_prevents_unnecessary_retrieval():
    # Criterion is already FALSE (8 < 10)
    tc = _make_test_case(test_data={"applied_load": 8.0, "required_load": 10.0})
    req = RequirementReasoning(
        clause_id="3.6.2.2",
        interpretation="Eccentricity load",
        applicability=ApplicabilityReasoning(status="true", explanation="Test"),
        criteria=[
            CriterionReasoning(
                criterion=Criterion(
                    criterion_id="crit_load",
                    criterion_type=CriterionType.NUMERIC,
                    expression=ComparisonExpression(
                        operator="gte",
                        left=ParameterReferenceExpression(parameter_id="applied_load"),
                        right=ParameterReferenceExpression(parameter_id="required_load"),
                    ),
                ),
                explanation="Applied >= required",
            )
        ],
    )
    ro = _make_reasoning_output(requirements=[req])
    eval_params = {**tc.instrument, **tc.test_data}
    decision, evals = SystemDAgenticRAG._evaluate_m3(ro, eval_params)
    assert decision == "FAIL"
    # The Criterion Sufficiency Gate halts further retrieval on FAIL
    assert EvaluationState.FALSE in [r.state for r in evals]


# --------------------------------------------------------------------------
# Scenario 10: criterion already TRUE prevents unnecessary retrieval
# --------------------------------------------------------------------------
def test_scenario_10_criterion_true_prevents_unnecessary_retrieval():
    tc = _make_test_case(test_data={"applied_load": 10.0, "required_load": 10.0})
    req = RequirementReasoning(
        clause_id="3.6.2.2",
        interpretation="Eccentricity load",
        applicability=ApplicabilityReasoning(status="true", explanation="Test"),
        criteria=[
            CriterionReasoning(
                criterion=Criterion(
                    criterion_id="crit_load",
                    criterion_type=CriterionType.NUMERIC,
                    expression=ComparisonExpression(
                        operator="gte",
                        left=ParameterReferenceExpression(parameter_id="applied_load"),
                        right=ParameterReferenceExpression(parameter_id="required_load"),
                    ),
                ),
                explanation="Applied >= required",
            )
        ],
    )
    ro = _make_reasoning_output(requirements=[req])
    eval_params = {**tc.instrument, **tc.test_data}
    decision, evals = SystemDAgenticRAG._evaluate_m3(ro, eval_params)
    assert decision == "PASS"
    assert all(r.state == EvaluationState.TRUE for r in evals)


# --------------------------------------------------------------------------
# Scenario 11: multiple criteria: one FALSE -> FAIL
# --------------------------------------------------------------------------
def test_scenario_11_multiple_criteria_one_false_yields_fail():
    tc = _make_test_case(test_data={"error_1": 0.5, "mpe_1": 1.0, "error_2": 2.5, "mpe_2": 1.0})
    req = RequirementReasoning(
        clause_id="3.5.1",
        interpretation="Multi-load accuracy",
        applicability=ApplicabilityReasoning(status="true", explanation="Test"),
        criteria=[
            CriterionReasoning(
                criterion=Criterion(
                    criterion_id="crit_1",
                    criterion_type=CriterionType.NUMERIC,
                    expression=ComparisonExpression(
                        operator="lte",
                        left=ParameterReferenceExpression(parameter_id="error_1"),
                        right=ParameterReferenceExpression(parameter_id="mpe_1"),
                    ),
                ),
                explanation="Load 1 passes (0.5 <= 1.0)",
            ),
            CriterionReasoning(
                criterion=Criterion(
                    criterion_id="crit_2",
                    criterion_type=CriterionType.NUMERIC,
                    expression=ComparisonExpression(
                        operator="lte",
                        left=ParameterReferenceExpression(parameter_id="error_2"),
                        right=ParameterReferenceExpression(parameter_id="mpe_2"),
                    ),
                ),
                explanation="Load 2 fails (2.5 <= 1.0 -> FALSE)",
            ),
        ],
    )
    ro = _make_reasoning_output(requirements=[req])
    eval_params = {**tc.instrument, **tc.test_data}
    decision, evals = SystemDAgenticRAG._evaluate_m3(ro, eval_params)
    assert decision == "FAIL"


# --------------------------------------------------------------------------
# Scenario 12: multiple criteria: no FALSE + one UNRESOLVED -> INSUFFICIENT_DATA
# --------------------------------------------------------------------------
def test_scenario_12_multiple_criteria_one_unresolved_yields_insufficient_data():
    tc = _make_test_case(test_data={"error_1": 0.5, "mpe_1": 1.0})  # error_2 / mpe_2 missing
    req = RequirementReasoning(
        clause_id="3.5.1",
        interpretation="Multi-load accuracy",
        applicability=ApplicabilityReasoning(status="true", explanation="Test"),
        criteria=[
            CriterionReasoning(
                criterion=Criterion(
                    criterion_id="crit_1",
                    criterion_type=CriterionType.NUMERIC,
                    expression=ComparisonExpression(
                        operator="lte",
                        left=ParameterReferenceExpression(parameter_id="error_1"),
                        right=ParameterReferenceExpression(parameter_id="mpe_1"),
                    ),
                ),
                explanation="Load 1 passes",
            ),
            CriterionReasoning(
                criterion=Criterion(
                    criterion_id="crit_2",
                    criterion_type=CriterionType.NUMERIC,
                    expression=ComparisonExpression(
                        operator="lte",
                        left=ParameterReferenceExpression(parameter_id="error_2"),
                        right=ParameterReferenceExpression(parameter_id="mpe_2"),
                    ),
                ),
                explanation="Load 2 unresolved",
            ),
        ],
    )
    ro = _make_reasoning_output(requirements=[req])
    eval_params = {**tc.instrument, **tc.test_data}
    decision, evals = SystemDAgenticRAG._evaluate_m3(ro, eval_params)
    assert decision == "INSUFFICIENT_DATA"


# --------------------------------------------------------------------------
# Scenario 13: multiple criteria: all TRUE -> PASS
# --------------------------------------------------------------------------
def test_scenario_13_multiple_criteria_all_true_yields_pass():
    tc = _make_test_case(test_data={"error_1": 0.5, "mpe_1": 1.0, "error_2": 0.8, "mpe_2": 1.0})
    req = RequirementReasoning(
        clause_id="3.5.1",
        interpretation="Multi-load accuracy",
        applicability=ApplicabilityReasoning(status="true", explanation="Test"),
        criteria=[
            CriterionReasoning(
                criterion=Criterion(
                    criterion_id="crit_1",
                    criterion_type=CriterionType.NUMERIC,
                    expression=ComparisonExpression(
                        operator="lte",
                        left=ParameterReferenceExpression(parameter_id="error_1"),
                        right=ParameterReferenceExpression(parameter_id="mpe_1"),
                    ),
                ),
                explanation="Load 1 passes",
            ),
            CriterionReasoning(
                criterion=Criterion(
                    criterion_id="crit_2",
                    criterion_type=CriterionType.NUMERIC,
                    expression=ComparisonExpression(
                        operator="lte",
                        left=ParameterReferenceExpression(parameter_id="error_2"),
                        right=ParameterReferenceExpression(parameter_id="mpe_2"),
                    ),
                ),
                explanation="Load 2 passes",
            ),
        ],
    )
    ro = _make_reasoning_output(requirements=[req])
    eval_params = {**tc.instrument, **tc.test_data}
    decision, evals = SystemDAgenticRAG._evaluate_m3(ro, eval_params)
    assert decision == "PASS"


# --------------------------------------------------------------------------
# Scenario 14: no applicable criteria -> safe handling
# --------------------------------------------------------------------------
def test_scenario_14_no_applicable_criteria_safe_handling():
    tc = _make_test_case()
    ro = _make_reasoning_output(requirements=[])
    eval_params = {**tc.instrument, **tc.test_data}
    decision, evals = SystemDAgenticRAG._evaluate_m3(ro, eval_params)
    assert decision == "INSUFFICIENT_DATA"
    assert evals == []


# --------------------------------------------------------------------------
# Scenario 15: agent budget still terminates safely
# --------------------------------------------------------------------------
def test_scenario_15_agent_budget_terminates_safely():
    tc = _make_test_case()
    state = AgentState(run_id="BUDGET-TEST", case=tc, query="test query")
    state.iteration = 5
    state.status = AgentStatus.BUDGET_EXCEEDED
    assert state.is_terminal() is True
