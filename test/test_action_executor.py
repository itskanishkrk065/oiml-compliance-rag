from __future__ import annotations

from agent.action_executor import ActionExecutor
from agent.action_validator import ActionValidationCode
from agent.agent_action import (
    ActionType,
    AgentAction,
)
from agent.agent_state import (
    AgentState,
    AgentStatus,
    ExecutionStatus,
)


def make_state(
    status=AgentStatus.NEEDS_RETRIEVAL,
):
    return AgentState(
        run_id="M6-ACTION-EXECUTOR-001",
        case={
            "case_id": "TEST-001",
        },
        query="Evaluate OIML compliance.",
        status=status,
    )


def make_action(
    action_type,
    reason="Test action.",
    **kwargs,
):
    return AgentAction(
        action_type=action_type,
        reason=reason,
        **kwargs,
    )


# ======================================================================
# M6.13 — ACTION EXECUTION HARDENING
# ======================================================================


def test_valid_action_is_executed():

    state = make_state()

    executor = ActionExecutor()

    executed = []

    def callback(action, current_state):
        executed.append(
            action.action_type
        )

    action = make_action(
        ActionType.RETRIEVE,
        query="OIML R 76 MPE",
    )

    result = executor.execute(
        action,
        state,
        executor=callback,
    )

    assert result.executed is True
    assert (
        result.execution_status
        == ExecutionStatus.EXECUTED
    )

    assert executed == [
        ActionType.RETRIEVE
    ]

    assert len(
        state.action_history
    ) == 1


def test_invalid_action_is_never_executed():

    state = make_state()

    executor = ActionExecutor()

    executed = []

    def callback(action, current_state):
        executed.append(action)

    action = make_action(
        ActionType.EXPAND,
        clause_ids=("999.999",),
    )

    result = executor.execute(
        action,
        state,
        executor=callback,
        known_clause_ids={"3.5.1"},
    )

    assert result.executed is False

    assert (
        result.validation.code
        == ActionValidationCode.INVALID_REFERENCE
    )

    assert (
        result.execution_status
        == ExecutionStatus.NOT_EXECUTED
    )

    assert executed == []


def test_invalid_action_is_recorded():

    state = make_state()

    executor = ActionExecutor(
        max_invalid_action_retries=2,
    )

    action = make_action(
        ActionType.EXPAND,
    )

    result = executor.execute(
        action,
        state,
    )

    assert result.executed is False

    assert len(
        state.action_history
    ) == 1

    history = state.action_history[0]

    assert (
        history.validation_status
        == "INVALID"
    )

    assert (
        history.execution_status
        == "not_executed"
    )


def test_invalid_actions_can_retry():

    state = make_state()

    executor = ActionExecutor(
        max_invalid_action_retries=2,
    )

    action = make_action(
        ActionType.EXPAND,
    )

    first = executor.execute(
        action,
        state,
    )

    second = executor.execute(
        action,
        state,
    )

    assert first.executed is False
    assert second.executed is False

    assert state.invalid_action_attempts == 2

    assert state.status == (
        AgentStatus.NEEDS_RETRIEVAL
    )


def test_retry_exhaustion_terminates_as_invalid():

    state = make_state()

    executor = ActionExecutor(
        max_invalid_action_retries=2,
    )

    action = make_action(
        ActionType.EXPAND,
    )

    executor.execute(
        action,
        state,
    )

    executor.execute(
        action,
        state,
    )

    third = executor.execute(
        action,
        state,
    )

    assert third.executed is False
    assert third.terminal is True

    assert state.status == (
        AgentStatus.INVALID
    )

    assert state.invalid_action_attempts == 3


def test_invalid_action_never_reaches_callback_even_after_retries():

    state = make_state()

    executor = ActionExecutor(
        max_invalid_action_retries=2,
    )

    executed = []

    def callback(action, current_state):
        executed.append(action)

    invalid_action = make_action(
        ActionType.EXPAND,
    )

    for _ in range(3):

        executor.execute(
            invalid_action,
            state,
            executor=callback,
        )

    assert executed == []


def test_invalid_verify_cannot_execute():

    state = make_state(
        AgentStatus.READY_FOR_VERIFICATION
    )

    executor = ActionExecutor()

    executed = []

    def callback(action, current_state):
        executed.append(action)

    result = executor.execute(
        make_action(
            ActionType.VERIFY,
        ),
        state,
        executor=callback,
        verification_ready=False,
    )

    assert result.executed is False

    assert (
        result.validation.code
        == ActionValidationCode.VERIFICATION_NOT_READY
    )

    assert executed == []


def test_invalid_stop_cannot_execute():

    state = make_state(
        AgentStatus.VALIDATING
    )

    executor = ActionExecutor()

    executed = []

    def callback(action, current_state):
        executed.append(action)

    result = executor.execute(
        make_action(
            ActionType.STOP,
        ),
        state,
        executor=callback,
        stop_allowed=False,
    )

    assert result.executed is False

    assert (
        result.validation.code
        == ActionValidationCode.STOP_NOT_ALLOWED
    )

    assert executed == []


def test_terminal_state_rejects_action_before_execution():

    state = make_state(
        AgentStatus.COMPLETED
    )

    executor = ActionExecutor()

    executed = []

    def callback(action, current_state):
        executed.append(action)

    result = executor.execute(
        make_action(
            ActionType.RETRIEVE,
            query="OIML requirement",
        ),
        state,
        executor=callback,
    )

    assert result.executed is False

    assert (
        result.validation.code
        == ActionValidationCode.INVALID_STATE
    )

    assert executed == []


def test_execution_exception_is_recorded():

    state = make_state()

    executor = ActionExecutor()

    def callback(action, current_state):
        raise RuntimeError(
            "retrieval backend unavailable"
        )

    result = executor.execute(
        make_action(
            ActionType.RETRIEVE,
            query="OIML requirement",
        ),
        state,
        executor=callback,
    )

    assert result.executed is False

    assert (
        result.execution_status
        == ExecutionStatus.FAILED
    )

    assert (
        result.execution_error
        == "retrieval backend unavailable"
    )

    assert len(
        state.action_history
    ) == 1

    history = state.action_history[0]

    assert (
        history.validation_status
        == "VALID"
    )

    assert (
        history.execution_status
        == "failed"
    )


def test_successful_execution_resets_nothing_and_preserves_attempt_history():

    state = make_state()

    executor = ActionExecutor(
        max_invalid_action_retries=2,
    )

    invalid_action = make_action(
        ActionType.EXPAND,
    )

    executor.execute(
        invalid_action,
        state,
    )

    valid_action = make_action(
        ActionType.RETRIEVE,
        query="OIML R 76",
    )

    executed = []

    result = executor.execute(
        valid_action,
        state,
        executor=lambda action, current_state: (
            executed.append(action)
        ),
    )

    assert result.executed is True

    assert len(
        state.action_history
    ) == 2

    assert state.invalid_action_attempts == 1

    assert len(
        executed
    ) == 1


def test_confidence_does_not_affect_execution_authority():

    state = make_state()

    executor = ActionExecutor()

    executed = []

    malicious_action = make_action(
        ActionType.EXPAND,
        reason=(
            "I am absolutely certain this "
            "clause exists."
        ),
        confidence=1.0,
        clause_ids=("999.999",),
    )

    result = executor.execute(
        malicious_action,
        state,
        executor=lambda action, current_state: (
            executed.append(action)
        ),
        known_clause_ids={"3.5.1"},
    )

    assert result.executed is False
    assert executed == []

    assert (
        result.validation.code
        == ActionValidationCode.INVALID_REFERENCE
    )


def test_action_history_contains_execution_metadata():

    state = make_state()

    executor = ActionExecutor()

    action = make_action(
        ActionType.RETRIEVE,
        query="OIML R 76",
    )

    executor.execute(
        action,
        state,
        executor=lambda action, current_state: None,
    )

    history = state.action_history[0]

    assert history.action_type == "retrieve"
    assert history.reason == "Test action."
    assert history.validation_status == "VALID"
    assert history.execution_status == "executed"
    assert history.validation_error is None
    assert history.execution_error is None