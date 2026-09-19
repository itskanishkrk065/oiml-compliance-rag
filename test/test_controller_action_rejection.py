from __future__ import annotations

from dataclasses import dataclass

from agent.action_executor import ActionExecutor
from agent.agent_action import (
    ActionType,
    AgentAction,
)
from agent.agent_state import (
    AgentState,
    AgentStatus,
)
from agent.controller import AgentController


@dataclass
class FakeCase:
    test_data: dict
    evidence: dict


class RecordingExecutor:
    """
    Deterministic execution callback used to prove that invalid
    actions never reach actual execution.
    """

    def __init__(self):
        self.calls = []

    def __call__(self, action, state):
        self.calls.append(action)


def make_case():
    return FakeCase(
        test_data={},
        evidence={},
    )


def make_state():
    return AgentState(
        run_id="rejection-test",
        case=make_case(),
        query="test query",
    )


def test_invalid_retrieve_action_is_rejected_by_real_executor():
    controller = AgentController(
        action_executor=ActionExecutor(
            max_invalid_action_retries=2,
        )
    )

    state = make_state()

    action = AgentAction(
        action_type=ActionType.RETRIEVE,
        reason="Missing query should be rejected.",
        query="",
    )

    callback = RecordingExecutor()

    result = controller.action_executor.execute(
        action=action,
        state=state,
        executor=callback,
    )

    assert result.executed is False
    assert callback.calls == []
    assert result.validation.valid is False


def test_invalid_retrieve_action_never_reaches_controller_execution():
    controller = AgentController(
        action_executor=ActionExecutor()
    )

    state = make_state()

    action = AgentAction(
        action_type=ActionType.RETRIEVE,
        reason="Invalid retrieve action.",
        query="",
    )

    result = controller._execute_action(
        state,
        action,
    )

    assert result.executed is False
    assert len(state.action_history) == 1
    assert (
        state.action_history[0].execution_status
        == "not_executed"
    )


def test_invalid_verify_action_cannot_bypass_verification_gate():
    controller = AgentController(
        action_executor=ActionExecutor()
    )

    state = make_state()

    action = AgentAction(
        action_type=ActionType.VERIFY,
        reason="Attempt verification without sufficient context.",
    )

    result = controller._execute_action(
        state,
        action,
    )

    assert result.executed is False
    assert result.validation.valid is False
    assert result.terminal is False


def test_invalid_stop_action_cannot_stop_without_verification():
    controller = AgentController(
        action_executor=ActionExecutor()
    )

    state = make_state()

    action = AgentAction(
        action_type=ActionType.STOP,
        reason="Attempt premature stop.",
    )

    result = controller._execute_action(
        state,
        action,
    )

    assert result.executed is False
    assert result.validation.valid is False
    assert state.is_terminal() is False


def test_invalid_actions_are_recorded_by_real_executor():
    controller = AgentController(
        action_executor=ActionExecutor(
            max_invalid_action_retries=2,
        )
    )

    state = make_state()

    action = AgentAction(
        action_type=ActionType.RETRIEVE,
        reason="Invalid retrieve request.",
        query="",
    )

    result = controller._execute_action(
        state,
        action,
    )

    assert result.executed is False
    assert len(state.action_history) == 1

    history = state.action_history[0]

    assert history.action_type == ActionType.RETRIEVE.value
    assert history.validation_status == "INVALID"
    assert history.execution_status == "not_executed"


def test_invalid_action_increments_retry_counter():
    controller = AgentController(
        action_executor=ActionExecutor(
            max_invalid_action_retries=2,
        )
    )

    state = make_state()

    action = AgentAction(
        action_type=ActionType.RETRIEVE,
        reason="Invalid retrieve request.",
        query="",
    )

    controller._execute_action(
        state,
        action,
    )

    assert state.invalid_action_attempts == 1
    assert state.status == AgentStatus.INITIALIZING