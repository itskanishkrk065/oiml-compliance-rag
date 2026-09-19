from __future__ import annotations

from dataclasses import dataclass

from agent.action_executor import ActionExecutor
from agent.agent_action import ActionType, AgentAction
from agent.agent_state import AgentState, AgentStatus
from agent.controller import AgentController


@dataclass
class FakeCase:
    test_data: dict
    evidence: dict


class RecordingController(AgentController):
    """
    Controller subclass used only to observe which controller
    operations are reached by the integration workflow.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.retrieval_calls = []
        self.reason_calls = 0
        self.verify_calls = 0

    def _execute_retrieval(self, state, plan):
        self.retrieval_calls.append(plan)

        self._transition(
            state,
            AgentStatus.RETRIEVING,
        )

        return True

    def _reason(self, state):
        self.reason_calls += 1
        return True

    def _verify(self, state, reasoning_output):
        self.verify_calls += 1
        return super()._verify(state, reasoning_output)


def make_case(
    test_data=None,
    evidence=None,
):
    return FakeCase(
        test_data=test_data or {},
        evidence=evidence or {},
    )


def make_state():
    return AgentState(
        run_id="integration-test",
        case=make_case(),
        query="test query",
    )


def test_sufficient_context_can_proceed_to_reasoning():
    controller = RecordingController(
        action_executor=ActionExecutor()
    )

    state = make_state()

    state.status = AgentStatus.REASONING

    action = AgentAction(
        action_type=ActionType.REASON,
        reason="Reason over available context.",
    )

    result = controller._execute_action(
        state,
        action,
    )

    assert result.validation.valid is True
    assert result.executed is True
    assert controller.reason_calls == 1


def test_invalid_action_is_rejected_and_does_not_reach_execution():
    controller = RecordingController(
        action_executor=ActionExecutor()
    )

    state = make_state()

    action = AgentAction(
        action_type=ActionType.RETRIEVE,
        reason="Invalid retrieval request.",
        query="",
    )

    result = controller._execute_action(
        state,
        action,
    )

    assert result.executed is False
    assert result.validation.valid is False
    assert controller.retrieval_calls == []
    assert state.invalid_action_attempts == 1


def test_valid_retrieve_action_reaches_controller_retrieval():
    controller = RecordingController(
        action_executor=ActionExecutor()
    )

    state = make_state()

    # RETRIEVE is legal from INITIALIZING.
    state.status = AgentStatus.INITIALIZING

    action = AgentAction(
        action_type=ActionType.RETRIEVE,
        reason="Retrieve the required regulatory context.",
        query="accuracy class requirements",
    )

    result = controller._execute_action(
        state,
        action,
    )

    assert result.validation.valid is True
    assert result.executed is True
    assert len(controller.retrieval_calls) == 1

    plan = controller.retrieval_calls[0]

    assert plan.query == "accuracy class requirements"


def test_invalid_then_valid_retrieve_action_recovers():
    controller = RecordingController(
        action_executor=ActionExecutor(
            max_invalid_action_retries=2,
        )
    )

    state = make_state()
    state.status = AgentStatus.INITIALIZING

    invalid_action = AgentAction(
        action_type=ActionType.RETRIEVE,
        reason="Missing retrieval query.",
        query="",
    )

    valid_action = AgentAction(
        action_type=ActionType.RETRIEVE,
        reason="Retry with a valid query.",
        query="accuracy class requirements",
    )

    first = controller._execute_action(
        state,
        invalid_action,
    )

    second = controller._execute_action(
        state,
        valid_action,
    )

    assert first.executed is False
    assert first.validation.valid is False

    assert second.executed is True
    assert second.validation.valid is True

    assert state.invalid_action_attempts == 1
    assert len(controller.retrieval_calls) == 1


def test_invalid_actions_exhaust_and_terminate_agent():
    controller = RecordingController(
        action_executor=ActionExecutor(
            max_invalid_action_retries=2,
        )
    )

    state = make_state()

    invalid_action = AgentAction(
        action_type=ActionType.RETRIEVE,
        reason="Invalid retrieval.",
        query="",
    )

    first = controller._execute_action(
        state,
        invalid_action,
    )

    second = controller._execute_action(
        state,
        invalid_action,
    )

    third = controller._execute_action(
        state,
        invalid_action,
    )

    assert first.terminal is False
    assert second.terminal is False
    assert third.terminal is True

    assert state.status == AgentStatus.INVALID
    assert state.invalid_action_attempts == 3


def test_terminal_agent_cannot_execute_later_action():
    controller = RecordingController(
        action_executor=ActionExecutor(
            max_invalid_action_retries=0,
        )
    )

    state = make_state()

    invalid_action = AgentAction(
        action_type=ActionType.RETRIEVE,
        reason="Invalid retrieval.",
        query="",
    )

    controller._execute_action(
        state,
        invalid_action,
    )

    assert state.status == AgentStatus.INVALID

    valid_action = AgentAction(
        action_type=ActionType.REASON,
        reason="Attempt reasoning after terminal failure.",
    )

    result = controller._execute_action(
        state,
        valid_action,
    )

    assert result.executed is False
    assert result.validation.valid is False
    assert controller.reason_calls == 0


def test_premature_stop_cannot_terminate_agent():
    controller = RecordingController(
        action_executor=ActionExecutor()
    )

    state = make_state()

    stop_action = AgentAction(
        action_type=ActionType.STOP,
        reason="Attempt to stop before verification.",
    )

    result = controller._execute_action(
        state,
        stop_action,
    )

    assert result.executed is False
    assert result.validation.valid is False
    assert state.is_terminal() is False
    assert state.status == AgentStatus.INITIALIZING


def test_premature_verify_cannot_execute():
    controller = RecordingController(
        action_executor=ActionExecutor()
    )

    state = make_state()

    verify_action = AgentAction(
        action_type=ActionType.VERIFY,
        reason="Attempt verification without satisfying the gate.",
    )

    result = controller._execute_action(
        state,
        verify_action,
    )

    assert result.executed is False
    assert result.validation.valid is False
    assert controller.verify_calls == 0
    assert state.is_terminal() is False


def test_action_loop_records_proposed_actions_and_execution_history():
    actions = [
        AgentAction(
            action_type=ActionType.RETRIEVE,
            reason="Retrieve regulatory context.",
            query="accuracy requirements",
        ),
        AgentAction(
            action_type=ActionType.REASON,
            reason="Reason over retrieved context.",
        ),
    ]

    executor = ActionExecutor()

    controller = RecordingController(
        action_executor=executor
    )

    result = controller._run_action_loop(
        query="test query",
        case=make_case(),
        actions=actions,
    )

    state = result.state

    assert len(state.action_history) == 2

    assert state.action_history[0].action_type == "retrieve"
    assert state.action_history[1].action_type == "reason"

    assert all(
        entry.validation_status == "VALID"
        for entry in state.action_history
    )


def test_action_loop_stops_after_terminal_failure():
    actions = [
        AgentAction(
            action_type=ActionType.RETRIEVE,
            reason="Invalid request.",
            query="",
        ),
        AgentAction(
            action_type=ActionType.RETRIEVE,
            reason="Second invalid request.",
            query="",
        ),
        AgentAction(
            action_type=ActionType.RETRIEVE,
            reason="Third invalid request.",
            query="",
        ),
        AgentAction(
            action_type=ActionType.REASON,
            reason="This must never execute.",
        ),
    ]

    executor = ActionExecutor(
        max_invalid_action_retries=2,
    )

    controller = RecordingController(
        action_executor=executor
    )

    result = controller._run_action_loop(
        query="test query",
        case=make_case(),
        actions=actions,
    )

    state = result.state

    assert state.status == AgentStatus.INVALID

    assert len(state.action_history) == 3

    assert all(
        entry.validation_status == "INVALID"
        for entry in state.action_history
    )


def test_agent_action_cannot_directly_create_compliance_decision():
    controller = RecordingController(
        action_executor=ActionExecutor()
    )

    state = make_state()
    state.status = AgentStatus.REASONING

    action = AgentAction(
        action_type=ActionType.REASON,
        reason="Claim that the instrument passes.",
    )

    result = controller._execute_action(
        state,
        action,
    )

    assert result.executed is True
    assert state.decision is None


def test_invalid_action_preserves_traceability():
    controller = RecordingController(
        action_executor=ActionExecutor()
    )

    state = make_state()

    action = AgentAction(
        action_type=ActionType.RETRIEVE,
        reason="Invalid retrieval request.",
        query="",
    )

    controller._execute_action(
        state,
        action,
    )

    assert len(state.action_history) == 1

    history = state.action_history[0]

    assert history.action_id
    assert history.iteration == 0
    assert history.action_type == "retrieve"
    assert history.validation_status == "INVALID"
    assert history.execution_status == "not_executed"
    assert history.validation_error