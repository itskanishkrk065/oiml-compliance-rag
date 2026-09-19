"""
M9 — Structured M5 Output Robustness Tests.

Covers Priority 3 (structured output) of the M9 implementation:

    J. malformed structured M5 output is rejected;
    K. valid structured M5 output is accepted;
    L. structured output does not bypass M5.7 validation;

plus the generic COMP-003 failure class: a schema-valid but
structurally empty output (reasoning confined to free-text fields)
triggers a bounded corrective re-ask, and — if the re-asks fail —
a safe rejection rather than silent acceptance.

Generic: synthetic outputs only, no benchmark case IDs.
"""

import json

import pytest

from agent.agent_action import ActionType, AgentAction
from evaluation.reasoning_validator import ReasoningValidator, ValidationStatus
from evaluation.system_d_agentic_rag import SystemDAgenticRAG
from llm.reasoning_adapter import (
    FunctionTransport,
    ReasoningAdapter,
    ReasoningJSONError,
    ReasoningSchemaError,
    is_structurally_empty,
)
from scripts.reasoning_schema import ReasoningInput, ReasoningStatus, TestCase


def make_input() -> ReasoningInput:
    return ReasoningInput(
        query="Determine whether the requirement applies.",
        test_case=TestCase(
            case_id="SO-001",
            instrument={"accuracy_class": "III"},
            test_data={"load": 5},
        ),
        retrieved_context=[],
    )


def complete_output() -> dict:
    return {
        "reasoning_id": "SO-001",
        "status": "ready",
        "requirements": [
            {
                "clause_id": "3.5.1",
                "interpretation": "Errors shall not exceed the MPE.",
                "applicability": {
                    "status": "true",
                    "explanation": "applies",
                },
                "obligations": [],
                "required_parameters": [
                    {
                        "parameter_id": "observed_error",
                        "description": "Observed error",
                        "required": True,
                        "source": "test_case",
                        "necessity": "base_regulatory_required",
                    }
                ],
                "calculations": [],
                "criteria": [],
                "required_evidence": [],
                "dependencies": [],
                "provenance": [],
            }
        ],
        "unresolved_items": [],
        "overall_interpretation": "structured",
        "provenance": [],
    }


def empty_output() -> dict:
    # Schema-valid but structurally empty: the exact failure shape in
    # which correct reasoning is confined to free-text fields.
    return {
        "reasoning_id": "SO-001",
        "status": "ready",
        "requirements": [],
        "unresolved_items": [],
        "overall_interpretation": (
            "The observed error equals the maximum permissible error, "
            "and the standard permits errors up to and including the "
            "MPE, therefore the requirement is satisfied."
        ),
        "provenance": [],
    }


# ---------------------------------------------------------------------------
# Structural emptiness detection
# ---------------------------------------------------------------------------


def test_structurally_empty_output_is_detected():
    from llm.llm_reasoning_schema import LLMReasoningOutput

    empty = LLMReasoningOutput.model_validate(empty_output())
    complete = LLMReasoningOutput.model_validate(complete_output())

    assert is_structurally_empty(empty) is True
    assert is_structurally_empty(complete) is False


def test_output_with_unresolved_items_is_not_structurally_empty():
    # Legitimate insufficient-data reports are NOT formatting failures.
    from llm.llm_reasoning_schema import LLMReasoningOutput

    output = empty_output()
    output["unresolved_items"] = [
        {
            "item_id": "u1",
            "category": "missing_data",
            "description": "observed_error is missing",
            "parameter_id": "observed_error",
        }
    ]
    assert is_structurally_empty(
        LLMReasoningOutput.model_validate(output)
    ) is False


# ---------------------------------------------------------------------------
# Test J: malformed structured output is rejected
# ---------------------------------------------------------------------------


def test_malformed_json_is_rejected():
    adapter = ReasoningAdapter(FunctionTransport(lambda prompt: "not json"))

    with pytest.raises(ReasoningSchemaError):
        adapter.generate(make_input())


def test_empty_response_is_rejected():
    adapter = ReasoningAdapter(FunctionTransport(lambda prompt: ""))

    with pytest.raises(ReasoningJSONError):
        adapter.generate(make_input())


def test_schema_invalid_output_is_rejected():
    invalid = {"reasoning_id": "SO-001", "status": "not_a_real_status"}

    adapter = ReasoningAdapter(
        FunctionTransport(lambda prompt: json.dumps(invalid))
    )

    with pytest.raises(ReasoningSchemaError):
        adapter.generate(make_input())


def test_incomplete_requirement_is_rejected():
    incomplete = complete_output()
    incomplete["requirements"][0].pop("applicability")  # mandatory field

    adapter = ReasoningAdapter(
        FunctionTransport(lambda prompt: json.dumps(incomplete))
    )

    with pytest.raises(ReasoningSchemaError):
        adapter.generate(make_input())


# ---------------------------------------------------------------------------
# Test K: valid structured output is accepted
# ---------------------------------------------------------------------------


def test_valid_structured_output_is_accepted_without_reask():
    calls = []

    def generate(prompt):
        calls.append(prompt)
        return json.dumps(complete_output())

    adapter = ReasoningAdapter(FunctionTransport(generate))
    result = adapter.generate(make_input())

    assert len(calls) == 1
    assert result.structure_reask_count == 0
    assert len(result.reasoning_output.requirements) == 1
    assert (
        result.reasoning_output.requirements[0]
        .required_parameters[0]
        .necessity
        == "base_regulatory_required"
    )


# ---------------------------------------------------------------------------
# Bounded corrective re-ask (COMP-003 failure class, adapter level)
# ---------------------------------------------------------------------------


def test_structurally_empty_output_triggers_bounded_reask():
    calls = []

    def generate(prompt):
        calls.append(prompt)
        if len(calls) == 1:
            return json.dumps(empty_output())
        return json.dumps(complete_output())

    adapter = ReasoningAdapter(FunctionTransport(generate))
    result = adapter.generate(make_input())

    assert result.structure_reask_count == 1
    assert len(calls) == 2
    # The corrective prompt carries generic guidance.
    assert "structurally empty" in calls[1]
    assert len(result.reasoning_output.requirements) == 1


def test_persistent_structural_emptiness_is_bounded():
    calls = []

    def generate(prompt):
        calls.append(prompt)
        return json.dumps(empty_output())

    adapter = ReasoningAdapter(FunctionTransport(generate))
    result = adapter.generate(make_input())

    # Initial attempt + at most 2 re-asks.
    assert len(calls) == 3
    assert result.structure_reask_count == 2
    # The (still empty) output is returned; M5.7 must reject it.
    assert is_structurally_empty(result.reasoning_output) is True


def test_reask_limit_is_configurable_and_bounded():
    adapter = ReasoningAdapter(
        FunctionTransport(lambda prompt: json.dumps(empty_output())),
        max_structure_reasks=0,
    )
    result = adapter.generate(make_input())

    assert result.structure_reask_count == 0


# ---------------------------------------------------------------------------
# Test L: structured output does not bypass M5.7
# ---------------------------------------------------------------------------


def _canonical(empty: bool):
    from llm.llm_reasoning_schema import LLMReasoningOutput
    from llm.reasoning_canonicalizer import ReasoningCanonicalizer

    raw = empty_output() if empty else complete_output()
    return ReasoningCanonicalizer().canonicalize(
        LLMReasoningOutput.model_validate(raw)
    )


def _test_case():
    return TestCase(
        case_id="SO-001",
        instrument={"accuracy_class": "III"},
        test_data={"load": 5},
    )


def _context(clause_id="3.5.1"):
    return [type("Context", (), {"clause_id": clause_id})()]


def test_ready_empty_requirements_is_invalid_after_reask():
    # Schema-valid, structurally empty, survived re-asks: M5.7 rejects
    # it instead of quietly accepting free-text reasoning.
    result = ReasoningValidator(
        reasoning_output=_canonical(empty=True),
        retrieved_context=_context(),
        test_case=_test_case(),
    ).validate()

    assert result.status == ValidationStatus.INVALID
    assert any("empty" in issue.message.lower() for issue in result.issues)


def test_valid_structured_output_still_requires_grounding():
    # Schema-valid complete output with an ungrounded clause: M5.7
    # still rejects. Structured generation does not bypass validation.
    canonical = _canonical(empty=False)
    result = ReasoningValidator(
        reasoning_output=canonical,
        retrieved_context=_context("9.9.9.9"),  # different clause
        test_case=_test_case(),
    ).validate()

    assert result.status == ValidationStatus.INSUFFICIENT_CONTEXT


# ---------------------------------------------------------------------------
# COMP-003 failure class at System D loop level: the correct reasoning
# survives into structured output and proceeds to deterministic
# evaluation after one bounded corrective re-ask.
# ---------------------------------------------------------------------------


class StubRetriever:
    def __init__(self, units):
        self.units = units
        self.calls = []

    def retrieve(self, query, top_k=10):
        self.calls.append(query)
        return self.units


class StubProposal:
    def __init__(self, action):
        self.action = action

    def to_agent_action(self):
        return self.action


class StubActionAdapter:
    def __init__(self, actions):
        self.actions = list(actions)

    def propose(self, **kwargs):
        return StubProposal(self.actions[0])


def test_loop_recovers_from_structurally_empty_first_response():
    # First M5 response: schema-valid but empty requirements (the
    # documented failure shape). Adapter re-asks once; the corrected
    # output formulates the criterion and deterministic evaluation
    # produces FAIL (8 < 10).
    from test_m9_reasoning_control_loop import (
        RETRIEVE_UNITS,
        llm_reasoning,
        make_case,
    )

    outputs = [empty_output(), llm_reasoning()]

    def generate(prompt):
        if len(outputs) > 1:
            return json.dumps(outputs.pop(0))
        return json.dumps(outputs[0])

    retriever = StubRetriever(RETRIEVE_UNITS)
    system = SystemDAgenticRAG(
        retriever=retriever,
        retrieval_units=[],
        max_iterations=3,
        run_id_prefix="M9-TEST-",
        action_adapter=StubActionAdapter(
            [
                AgentAction(
                    action_type=ActionType.RETRIEVE,
                    reason="Initial retrieval",
                    query="OIML support load requirement",
                )
            ]
        ),
        reasoning_adapter=ReasoningAdapter(FunctionTransport(generate)),
    )

    result = system.evaluate_case(make_case(evidence_data=8.0))

    assert result["predicted_decision"] == "FAIL"
    assert result["termination_reason"] == "computable_criterion_false"
    # 1 action proposal + 1 reasoning + 1 structural re-ask.
    assert result["llm_calls"] == 3
    assert result["iterations"] == 1


def test_loop_terminates_safely_on_persistent_structural_emptiness():
    from test_m9_reasoning_control_loop import (
        RETRIEVE_UNITS,
        make_case,
    )

    retriever = StubRetriever(RETRIEVE_UNITS)
    system = SystemDAgenticRAG(
        retriever=retriever,
        retrieval_units=[],
        max_iterations=3,
        run_id_prefix="M9-TEST-",
        action_adapter=StubActionAdapter(
            [
                AgentAction(
                    action_type=ActionType.RETRIEVE,
                    reason="Initial retrieval",
                    query="OIML support load requirement",
                )
            ]
        ),
        reasoning_adapter=ReasoningAdapter(
            FunctionTransport(lambda prompt: json.dumps(empty_output()))
        ),
    )

    result = system.evaluate_case(make_case(evidence_data=8.0))

    assert result["predicted_decision"] == "INSUFFICIENT_DATA"
    assert result["termination_reason"] == "structurally_empty_output"
