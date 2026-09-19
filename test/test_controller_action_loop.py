from __future__ import annotations

from dataclasses import dataclass

from agent.action_executor import ActionExecutor
from agent.agent_action import (
    ActionType,
    AgentAction,
)
from agent.agent_state import (
    AgentStatus,
)
from agent.controller import AgentController


@dataclass
class FakeCase:
    test_data: dict
    evidence: dict


class SequencedActionExecutor:
    """
    Test double used to prove that the controller delegates
    agent actions through the action-execution boundary.

    Action-history recording remains the responsibility of the
    real ActionExecutor and is therefore tested separately.
    """

    def __init__(self, actions):
        self.actions = list(actions)
        self.calls = []

    def execute(
        self,
        action,
        state,
        executor=None,
        **kwargs,
    ):
        self.calls.append(action)

        if executor is not None:
            executor(action, state)

        return type(
            "ExecutionResult",
            (),
            {
                "executed": True,
                "terminal": False,
                "execution_error": None,
            },
        )()


def make_case():
    return FakeCase(
        test_data={},
        evidence={},
    )


def make_retrieve_action() -> AgentAction:
    return AgentAction(
        action_type=ActionType.RETRIEVE,
        reason="Retrieve regulatory context.",
        query="weighing instrument requirements",
    )


def test_controller_exposes_action_loop_entrypoint():
    controller = AgentController()

    assert hasattr(
        controller,
        "_run_action_loop",
    )


def test_action_loop_consumes_agent_actions_in_order():
    actions = [
        AgentAction(
            action_type=ActionType.RETRIEVE,
            reason="Retrieve regulatory context.",
            query="weighing instrument requirements",
        ),
        AgentAction(
            action_type=ActionType.REASON,
            reason="Reason over retrieved context.",
        ),
    ]

    executor = SequencedActionExecutor(actions)

    controller = AgentController(
        action_executor=executor,
    )

    result = controller._run_action_loop(
        query="weighing instrument requirements",
        case=make_case(),
        actions=actions,
    )

    assert len(executor.calls) == 2

    assert (
        executor.calls[0].action_type
        == ActionType.RETRIEVE
    )

    assert (
        executor.calls[1].action_type
        == ActionType.REASON
    )

    assert result is not None


def test_action_loop_routes_every_action_through_executor():
    actions = [
        AgentAction(
            action_type=ActionType.REASON,
            reason="Reason over current context.",
        ),
        AgentAction(
            action_type=ActionType.REASON,
            reason="Perform another reasoning pass.",
        ),
    ]

    executor = SequencedActionExecutor(actions)

    controller = AgentController(
        action_executor=executor,
    )

    controller._run_action_loop(
        query="test query",
        case=make_case(),
        actions=actions,
    )

    assert len(executor.calls) == len(actions)


def test_action_loop_preserves_action_order():
    actions = [
        AgentAction(
            action_type=ActionType.REASON,
            reason="First reasoning pass.",
        ),
        AgentAction(
            action_type=ActionType.REASON,
            reason="Second reasoning pass.",
        ),
        AgentAction(
            action_type=ActionType.REASON,
            reason="Third reasoning pass.",
        ),
    ]

    executor = SequencedActionExecutor(actions)

    controller = AgentController(
        action_executor=executor,
    )

    controller._run_action_loop(
        query="test query",
        case=make_case(),
        actions=actions,
    )

    assert executor.calls == actions


def test_action_loop_stops_when_executor_marks_state_terminal():
    class TerminalExecutor:
        def __init__(self):
            self.calls = 0

        def execute(
            self,
            action,
            state,
            executor=None,
            **kwargs,
        ):
            self.calls += 1

            state.terminate(
                AgentStatus.INVALID,
                "Action execution terminated the run.",
            )

            return type(
                "ExecutionResult",
                (),
                {
                    "executed": False,
                    "terminal": True,
                    "execution_error": (
                        "Action execution terminated the run."
                    ),
                },
            )()

    actions = [
        AgentAction(
            action_type=ActionType.REASON,
            reason="This action terminates the run.",
        ),
        AgentAction(
            action_type=ActionType.REASON,
            reason="This action must never execute.",
        ),
    ]

    executor = TerminalExecutor()

    controller = AgentController(
        action_executor=executor,
    )

    result = controller._run_action_loop(
        query="test query",
        case=make_case(),
        actions=actions,
    )

    assert executor.calls == 1
    assert result.status == AgentStatus.INVALID
    assert result.state.is_terminal()


def test_action_loop_does_not_create_compliance_decision():
    actions = [
        AgentAction(
            action_type=ActionType.REASON,
            reason="Reason about compliance.",
        ),
    ]

    executor = SequencedActionExecutor(actions)

    controller = AgentController(
        action_executor=executor,
    )

    result = controller._run_action_loop(
        query="test query",
        case=make_case(),
        actions=actions,
    )

    assert result.decision is None


def test_real_action_executor_records_action_history():
    """
    Action history belongs to ActionExecutor, not the controller.

    Use the real executor here so the test verifies the actual
    production responsibility rather than a simplified test double.
    """

    actions = [
        AgentAction(
            action_type=ActionType.REASON,
            reason="Reason about the case.",
        ),
    ]

    executor = ActionExecutor()

    controller = AgentController(
        action_executor=executor,
    )

    result = controller._run_action_loop(
        query="test query",
        case=make_case(),
        actions=actions,
    )

    assert len(
        result.state.action_history
    ) == 1

    history = result.state.action_history[0]

    assert (
        history.action_type
        == ActionType.REASON.value
    )

    assert (
        history.reason
        == "Reason about the case."
    )