from __future__ import annotations

from dataclasses import dataclass

from agent.action_executor import ActionExecutor
from agent.agent_action import ActionType, AgentAction
from agent.agent_state import AgentState, AgentStatus


@dataclass
class FakeCase:
    test_data: dict
    evidence: dict


def make_state() -> AgentState:
    return AgentState(
        run_id="retry-hardening-test",
        case=FakeCase(
            test_data={},
            evidence={},
        ),
        query="test query",
    )


def invalid_retrieve_action() -> AgentAction:
    return AgentAction(
        action_type=ActionType.RETRIEVE,
        reason="Invalid retrieval request.",
        query="",
    )


def valid_reason_action() -> AgentAction:
    return AgentAction(
        action_type=ActionType.REASON,
        reason="Perform reasoning with the available context.",
    )


def make_reasoning_state() -> AgentState:
    state = make_state()
    state.status = AgentStatus.REASONING
    return state


def test_first_invalid_action_is_rejected_but_retry_remains_possible():
    state = make_state()

    executor = ActionExecutor(
        max_invalid_action_retries=2,
    )

    result = executor.execute(
        invalid_retrieve_action(),
        state,
    )

    assert result.executed is False
    assert result.validation.valid is False
    assert result.terminal is False
    assert state.invalid_action_attempts == 1
    assert state.status == AgentStatus.INITIALIZING


def test_second_invalid_action_is_still_within_retry_budget():
    state = make_state()

    executor = ActionExecutor(
        max_invalid_action_retries=2,
    )

    executor.execute(
        invalid_retrieve_action(),
        state,
    )

    result = executor.execute(
        invalid_retrieve_action(),
        state,
    )

    assert result.executed is False
    assert result.validation.valid is False
    assert result.terminal is False
    assert state.invalid_action_attempts == 2
    assert state.status == AgentStatus.INITIALIZING


def test_third_invalid_action_exhausts_retry_budget():
    state = make_state()

    executor = ActionExecutor(
        max_invalid_action_retries=2,
    )

    executor.execute(
        invalid_retrieve_action(),
        state,
    )

    executor.execute(
        invalid_retrieve_action(),
        state,
    )

    result = executor.execute(
        invalid_retrieve_action(),
        state,
    )

    assert result.executed is False
    assert result.validation.valid is False
    assert result.terminal is True
    assert state.status == AgentStatus.INVALID
    assert state.invalid_action_attempts == 3


def test_invalid_then_valid_action_recovers():
    state = make_reasoning_state()

    executed_actions = []

    def callback(action, current_state):
        executed_actions.append(action)

    executor = ActionExecutor(
        max_invalid_action_retries=2,
    )

    invalid_result = executor.execute(
        invalid_retrieve_action(),
        state,
        executor=callback,
    )

    valid_result = executor.execute(
        valid_reason_action(),
        state,
        executor=callback,
    )

    assert invalid_result.executed is False
    assert invalid_result.validation.valid is False

    assert valid_result.executed is True
    assert valid_result.validation.valid is True

    assert executed_actions == [
        valid_reason_action()
    ]

    assert state.invalid_action_attempts == 1
    assert state.status == AgentStatus.REASONING


def test_terminal_invalid_state_blocks_later_valid_action():
    state = make_state()

    executed_actions = []

    def callback(action, current_state):
        executed_actions.append(action)

    executor = ActionExecutor(
        max_invalid_action_retries=0,
    )

    invalid_result = executor.execute(
        invalid_retrieve_action(),
        state,
        executor=callback,
    )

    assert invalid_result.executed is False
    assert invalid_result.terminal is True
    assert state.status == AgentStatus.INVALID

    valid_result = executor.execute(
        valid_reason_action(),
        state,
        executor=callback,
    )

    assert valid_result.executed is False
    assert valid_result.validation.valid is False
    assert executed_actions == []


def test_all_invalid_attempts_are_preserved_in_action_history():
    state = make_state()

    executor = ActionExecutor(
        max_invalid_action_retries=2,
    )

    for _ in range(3):
        executor.execute(
            invalid_retrieve_action(),
            state,
        )

    assert len(state.action_history) == 3

    assert all(
        entry.validation_status == "INVALID"
        for entry in state.action_history
    )

    assert all(
        entry.execution_status == "not_executed"
        for entry in state.action_history
    )


def test_execution_error_is_distinct_from_validation_error():
    state = make_reasoning_state()

    def failing_callback(action, current_state):
        raise RuntimeError("execution failed")

    executor = ActionExecutor(
        max_invalid_action_retries=2,
    )

    result = executor.execute(
        valid_reason_action(),
        state,
        executor=failing_callback,
    )

    assert result.executed is False
    assert result.validation.valid is True
    assert result.execution_error == "execution failed"

    assert state.invalid_action_attempts == 0
    assert state.status != AgentStatus.INVALID

    assert len(state.action_history) == 1

    history = state.action_history[0]

    assert history.validation_status == "VALID"
    assert history.execution_status == "failed"
    assert history.execution_error == "execution failed"


def test_invalid_action_does_not_consume_execution_budget():
    state = make_reasoning_state()

    executed_actions = []

    def callback(action, current_state):
        executed_actions.append(action)

    executor = ActionExecutor(
        max_invalid_action_retries=2,
    )

    executor.execute(
        invalid_retrieve_action(),
        state,
        executor=callback,
    )

    result = executor.execute(
        valid_reason_action(),
        state,
        executor=callback,
    )

    assert result.executed is True
    assert len(executed_actions) == 1
    assert executed_actions[0].action_type == ActionType.REASON
    assert state.invalid_action_attempts == 1