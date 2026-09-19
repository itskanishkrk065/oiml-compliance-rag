import pytest

from agent.agent_action import (
    ActionType,
    AgentAction,
)


def test_action_type_values():
    assert ActionType.RETRIEVE.value == "retrieve"
    assert ActionType.EXPAND.value == "expand"
    assert ActionType.INSPECT_DATA.value == "inspect_data"
    assert ActionType.REASON.value == "reason"
    assert ActionType.VERIFY.value == "verify"
    assert ActionType.STOP.value == "stop"
    assert ActionType.FAIL.value == "fail"


def test_create_retrieve_action():
    action = AgentAction(
        action_type=ActionType.RETRIEVE,
        reason="The applicable regulatory rule is missing.",
        query="maximum permissible error accuracy class III",
        confidence=0.9,
    )

    assert action.action_type == ActionType.RETRIEVE
    assert action.reason == (
        "The applicable regulatory rule is missing."
    )
    assert action.query == (
        "maximum permissible error accuracy class III"
    )
    assert action.confidence == 0.9


def test_create_expand_action():
    action = AgentAction(
        action_type=ActionType.EXPAND,
        reason="The requirement has unresolved dependencies.",
        clause_ids=("3.5.1", "3.1.2"),
    )

    assert action.clause_ids == (
        "3.5.1",
        "3.1.2",
    )
    assert action.is_retrieval_action


def test_create_inspect_data_action():
    action = AgentAction(
        action_type=ActionType.INSPECT_DATA,
        reason="Required test data is missing.",
        parameter_ids=("observed_error",),
        evidence_ids=("test_record_001",),
    )

    assert action.parameter_ids == (
        "observed_error",
    )
    assert action.evidence_ids == (
        "test_record_001",
    )
    assert not action.is_retrieval_action


def test_create_reason_action():
    action = AgentAction(
        action_type=ActionType.REASON,
        reason="New regulatory context was retrieved.",
    )

    assert action.action_type == ActionType.REASON
    assert action.query is None
    assert action.clause_ids == ()
    assert action.parameter_ids == ()
    assert action.evidence_ids == ()


def test_create_verify_action():
    action = AgentAction(
        action_type=ActionType.VERIFY,
        reason="All required information appears available.",
    )

    assert action.action_type == ActionType.VERIFY
    assert not action.is_terminal_request


def test_create_stop_action():
    action = AgentAction(
        action_type=ActionType.STOP,
        reason="No additional information is required.",
    )

    assert action.action_type == ActionType.STOP
    assert action.is_terminal_request


def test_create_fail_action():
    action = AgentAction(
        action_type=ActionType.FAIL,
        reason="The workflow encountered an unrecoverable error.",
    )

    assert action.action_type == ActionType.FAIL
    assert action.is_terminal_request


def test_list_inputs_are_normalized_to_tuples():
    action = AgentAction(
        action_type=ActionType.EXPAND,
        reason="Expand related clauses.",
        clause_ids=["3.5.1", "3.1.2"],
        parameter_ids=["e"],
        evidence_ids=["record_1"],
    )

    assert action.clause_ids == (
        "3.5.1",
        "3.1.2",
    )
    assert action.parameter_ids == ("e",)
    assert action.evidence_ids == ("record_1",)


def test_empty_reason_is_rejected():
    with pytest.raises(ValueError):
        AgentAction(
            action_type=ActionType.REASON,
            reason="   ",
        )


def test_non_string_reason_is_rejected():
    with pytest.raises(TypeError):
        AgentAction(
            action_type=ActionType.REASON,
            reason=123,
        )


def test_invalid_action_type_is_rejected():
    with pytest.raises(TypeError):
        AgentAction(
            action_type="retrieve",
            reason="Retrieve missing context.",
        )


def test_invalid_clause_identifier_is_rejected():
    with pytest.raises(TypeError):
        AgentAction(
            action_type=ActionType.EXPAND,
            reason="Expand clauses.",
            clause_ids=("3.5.1", 123),
        )


def test_empty_clause_identifier_is_rejected():
    with pytest.raises(ValueError):
        AgentAction(
            action_type=ActionType.EXPAND,
            reason="Expand clauses.",
            clause_ids=("3.5.1", ""),
        )


def test_invalid_confidence_type_is_rejected():
    with pytest.raises(TypeError):
        AgentAction(
            action_type=ActionType.REASON,
            reason="Reason again.",
            confidence="high",
        )


def test_confidence_below_zero_is_rejected():
    with pytest.raises(ValueError):
        AgentAction(
            action_type=ActionType.REASON,
            reason="Reason again.",
            confidence=-0.1,
        )


def test_confidence_above_one_is_rejected():
    with pytest.raises(ValueError):
        AgentAction(
            action_type=ActionType.REASON,
            reason="Reason again.",
            confidence=1.1,
        )


def test_confidence_boundary_values_are_valid():
    low = AgentAction(
        action_type=ActionType.REASON,
        reason="Reason again.",
        confidence=0.0,
    )

    high = AgentAction(
        action_type=ActionType.REASON,
        reason="Reason again.",
        confidence=1.0,
    )

    assert low.confidence == 0.0
    assert high.confidence == 1.0


def test_normalized_query():
    action = AgentAction(
        action_type=ActionType.RETRIEVE,
        reason="Retrieve context.",
        query="  Maximum   Permissible   Error  ",
    )

    assert action.normalized_query() == (
        "maximum permissible error"
    )


def test_empty_query_normalizes_to_none():
    action = AgentAction(
        action_type=ActionType.RETRIEVE,
        reason="Retrieve context.",
        query="   ",
    )

    assert action.normalized_query() is None


def test_clause_id_set():
    action = AgentAction(
        action_type=ActionType.EXPAND,
        reason="Expand clauses.",
        clause_ids=(" 3.5.1 ", "3.1.2", "3.5.1"),
    )

    assert action.clause_id_set() == frozenset({
        "3.5.1",
        "3.1.2",
    })


def test_parameter_id_set():
    action = AgentAction(
        action_type=ActionType.INSPECT_DATA,
        reason="Inspect data.",
        parameter_ids=(" e ", "load", "e"),
    )

    assert action.parameter_id_set() == frozenset({
        "e",
        "load",
    })


def test_evidence_id_set():
    action = AgentAction(
        action_type=ActionType.INSPECT_DATA,
        reason="Inspect evidence.",
        evidence_ids=(
            " record_1 ",
            "record_2",
            "record_1",
        ),
    )

    assert action.evidence_id_set() == frozenset({
        "record_1",
        "record_2",
    })


def test_action_is_frozen():
    action = AgentAction(
        action_type=ActionType.REASON,
        reason="Reason again.",
    )

    with pytest.raises(Exception):
        action.reason = "Changed."


def test_retrieve_is_terminal_request_false():
    action = AgentAction(
        action_type=ActionType.RETRIEVE,
        reason="Retrieve missing context.",
        query="OIML requirement",
    )

    assert not action.is_terminal_request


def test_stop_is_retrieval_action_false():
    action = AgentAction(
        action_type=ActionType.STOP,
        reason="Stop the workflow.",
    )

    assert not action.is_retrieval_action