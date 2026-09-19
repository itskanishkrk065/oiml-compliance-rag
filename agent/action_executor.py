"""
Action execution boundary for the agentic workflow.

This module is responsible for:

1. Validating an AgentAction against the current AgentState.
2. Executing only valid actions.
3. Recording execution outcomes in AgentState.
4. Applying bounded retry handling for invalid actions.

The executor deliberately does not decide whether an action is
regulatorily correct. That authority remains with the controller,
deterministic evaluator, evidence verification, and the regulatory
knowledge base.

Important invariant
-------------------
Validation is performed against the state that existed immediately
before execution. The executor callback may legitimately mutate the
state. Therefore, the original validation result is preserved and
returned rather than re-validating the action against the post-execution
state.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional
from uuid import uuid4

from agent.action_validator import (
    ActionValidationResult,
    ActionValidator,
)
from agent.agent_action import AgentAction
from agent.agent_state import (
    ActionHistoryEntry,
    AgentState,
    ExecutionStatus,
)


@dataclass(frozen=True)
class ActionExecutionResult:
    """
    Result of attempting to execute an AgentAction.
    """

    executed: bool
    validation: ActionValidationResult
    execution_status: ExecutionStatus
    execution_error: Optional[str] = None
    terminal: bool = False


class ActionExecutor:
    """
    Validated execution boundary for agent actions.

    The executor itself is deterministic. It does not generate actions,
    select retrieval strategies, interpret regulations, or make
    compliance decisions.
    """

    def __init__(
        self,
        validator: Optional[ActionValidator] = None,
        max_invalid_action_retries: int = 2,
    ) -> None:
        if max_invalid_action_retries < 0:
            raise ValueError(
                "max_invalid_action_retries must be non-negative."
            )

        self.validator = validator or ActionValidator()
        self.max_invalid_action_retries = (
            max_invalid_action_retries
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def execute(
        self,
        action: AgentAction,
        state: AgentState,
        executor: Optional[
            Callable[[AgentAction, AgentState], Any]
        ] = None,
        known_clause_ids: set[str] | frozenset[str] | None = None,
        known_parameter_ids: set[str] | frozenset[str] | None = None,
        known_evidence_ids: set[str] | frozenset[str] | None = None,
        verification_ready: bool | None = None,
        stop_allowed: bool | None = None,
    ) -> ActionExecutionResult:
        """
        Validate and, if valid, execute an action.

        Validation happens exactly once against the pre-execution state.
        """

        validation = self.validator.validate(
            action=action,
            state=state,
            known_clause_ids=known_clause_ids,
            known_parameter_ids=known_parameter_ids,
            known_evidence_ids=known_evidence_ids,
            verification_ready=verification_ready,
            stop_allowed=stop_allowed,
        )

        if not validation.valid:
            return self._handle_invalid_action(
                action=action,
                state=state,
                validation=validation,
            )

        return self._execute_valid_action(
            action=action,
            state=state,
            executor=executor,
            validation=validation,
        )

    # ------------------------------------------------------------------
    # Action-history identity
    # ------------------------------------------------------------------

    @staticmethod
    def _create_action_id() -> str:
        """
        Create a unique identifier for the action-history record.

        AgentAction intentionally has no action_id because it represents
        the action payload itself. The execution boundary assigns the
        trajectory-level identity.
        """

        return str(uuid4())

    # ------------------------------------------------------------------
    # Validation failure handling
    # ------------------------------------------------------------------

    def _handle_invalid_action(
        self,
        action: AgentAction,
        state: AgentState,
        validation: ActionValidationResult,
    ) -> ActionExecutionResult:
        """
        Record an invalid action and apply bounded retry handling.
        """

        state.invalid_action_attempts += 1

        error_message = (
            validation.reason
            or "Action validation failed."
        )

        execution_status = ExecutionStatus.NOT_EXECUTED
        terminal = False

        if (
            state.invalid_action_attempts
            > self.max_invalid_action_retries
        ):
            state.terminate(
                status=state.status.INVALID,
                reason=(
                    "Maximum invalid action retries exceeded: "
                    f"{self.max_invalid_action_retries}"
                ),
            )
            terminal = True

        state.add_action_history(
            ActionHistoryEntry(
                action_id=self._create_action_id(),
                iteration=state.iteration,
                action_type=action.action_type.value,
                reason=action.reason,
                validation_status="INVALID",
                execution_status=execution_status.value,
                validation_error=error_message,
                execution_error=None,
            )
        )

        return ActionExecutionResult(
            executed=False,
            validation=validation,
            execution_status=execution_status,
            execution_error=error_message,
            terminal=terminal,
        )

    # ------------------------------------------------------------------
    # Valid action execution
    # ------------------------------------------------------------------

    def _execute_valid_action(
        self,
        action: AgentAction,
        state: AgentState,
        executor: Optional[
            Callable[[AgentAction, AgentState], Any]
        ],
        validation: ActionValidationResult,
    ) -> ActionExecutionResult:
        """
        Execute an already validated action.

        The supplied validation result is intentionally preserved.

        A callback is allowed to mutate AgentState. Re-validating after
        that mutation would answer a different question:

            "Would this action be legal in the post-execution state?"

        That is not the validation that authorized execution.

        The correct trace is:

            pre-state
                ↓
            validation
                ↓
            execution
                ↓
            post-state

        The original validation result remains attached to the
        execution result and action-history record.
        """

        action_id = self._create_action_id()

        execution_status = ExecutionStatus.EXECUTED
        execution_error: Optional[str] = None
        executed = True

        if executor is not None:
            try:
                executor(action, state)
            except Exception as exc:
                execution_status = ExecutionStatus.FAILED
                execution_error = str(exc)
                executed = False

        terminal = state.is_terminal()

        state.add_action_history(
            ActionHistoryEntry(
                action_id=action_id,
                iteration=state.iteration,
                action_type=action.action_type.value,
                reason=action.reason,
                validation_status="VALID",
                execution_status=execution_status.value,
                validation_error=None,
                execution_error=execution_error,
            )
        )

        return ActionExecutionResult(
            executed=executed,
            validation=validation,
            execution_status=execution_status,
            execution_error=execution_error,
            terminal=terminal,
        )