from __future__ import annotations

from dataclasses import dataclass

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


class FakeActionExecutor:
    """
    Test double used to prove that the controller delegates
    agent actions through the action-execution boundary.
    """

    def __init__(self) -> None:
        self.calls = []

    def execute(
        self,
        action,
        state,
        executor=None,
        **kwargs,
    ):
        self.calls.append(
            {
                "action": action,
                "state": state,
                "executor": executor,
                "kwargs": kwargs,
            }
        )

        return type(
            "FakeExecutionResult",
            (),
            {
                "executed": True,
                "terminal": False,
            },
        )()


def make_state() -> AgentState:
    return AgentState(
        run_id="boundary-test",
        case=FakeCase(
            test_data={},
            evidence={},
        ),
        query="test regulatory query",
    )


def make_retrieve_action() -> AgentAction:
    return AgentAction(
        action_type=ActionType.RETRIEVE,
        reason="Retrieve required regulatory context.",
        query="required regulatory requirement",
    )


def make_reason_action() -> AgentAction:
    return AgentAction(
        action_type=ActionType.REASON,
        reason="Reason over the currently available context.",
    )


def test_controller_has_action_executor_boundary():
    controller = AgentController()

    assert hasattr(
        controller,
        "action_executor",
    )


def test_controller_action_executor_uses_configured_instance():
    executor = FakeActionExecutor()

    controller = AgentController(
        action_executor=executor,
    )

    assert controller.action_executor is executor


def test_controller_can_delegate_action_to_executor():
    executor = FakeActionExecutor()

    controller = AgentController(
        action_executor=executor,
    )

    state = make_state()
    action = make_retrieve_action()

    result = controller._execute_action(
        state,
        action,
    )

    assert len(executor.calls) == 1

    call = executor.calls[0]

    assert call["action"] is action
    assert call["state"] is state

    assert result.executed is True


def test_controller_does_not_execute_action_directly():
    executor = FakeActionExecutor()

    controller = AgentController(
        action_executor=executor,
    )

    state = make_state()
    action = make_reason_action()

    controller._execute_action(
        state,
        action,
    )

    assert len(executor.calls) == 1


def test_action_executor_receives_controller_execution_callback():
    executor = FakeActionExecutor()

    controller = AgentController(
        action_executor=executor,
    )

    state = make_state()
    action = make_retrieve_action()

    controller._execute_action(
        state,
        action,
    )

    callback = executor.calls[0]["executor"]

    assert callback is not None
    assert callable(callback)


def test_controller_preserves_terminal_state_from_action_executor():
    class TerminalExecutor:
        def execute(
            self,
            action,
            state,
            executor=None,
            **kwargs,
        ):
            state.terminate(
                AgentStatus.INVALID,
                "Invalid action retry budget exceeded.",
            )

            return type(
                "FakeExecutionResult",
                (),
                {
                    "executed": False,
                    "terminal": True,
                },
            )()

    controller = AgentController(
        action_executor=TerminalExecutor(),
    )

    state = make_state()
    action = make_retrieve_action()

    result = controller._execute_action(
        state,
        action,
    )

    assert result.terminal is True
    assert state.is_terminal()
    assert state.status == AgentStatus.INVALID


def test_controller_action_boundary_does_not_grant_compliance_authority():
    executor = FakeActionExecutor()

    controller = AgentController(
        action_executor=executor,
    )

    state = make_state()
    action = AgentAction(
        action_type=ActionType.STOP,
        reason="Stop and declare compliance.",
    )

    controller._execute_action(
        state,
        action,
    )

    assert len(executor.calls) == 1

    # The action boundary itself must not create a compliance
    # decision. Compliance remains the responsibility of M3/M7.
    assert state.decision is None