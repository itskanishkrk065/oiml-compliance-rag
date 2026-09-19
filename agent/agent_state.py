from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class AgentStatus(str, Enum):
    """
    Workflow state of the M6 agent.
    """

    INITIALIZING = "initializing"
    RETRIEVING = "retrieving"
    REASONING = "reasoning"
    VALIDATING = "validating"
    NEEDS_RETRIEVAL = "needs_retrieval"
    READY_FOR_VERIFICATION = "ready_for_verification"
    VERIFYING = "verifying"

    COMPLETED = "completed"
    INSUFFICIENT_DATA = "insufficient_data"
    INSUFFICIENT_CONTEXT = "insufficient_context"
    INVALID = "invalid"
    FAILED = "failed"
    BUDGET_EXCEEDED = "budget_exceeded"


class DecisionStatus(str, Enum):
    """
    Final compliance decision.

    This is deliberately separate from AgentStatus.

    COMPLETED is a workflow state.
    PASS / FAIL / INSUFFICIENT_DATA are compliance outcomes.
    """

    PASS = "pass"
    FAIL = "fail"
    INSUFFICIENT_DATA = "insufficient_data"


class ActionValidationStatus(str, Enum):
    """
    Result of validating an agent action.
    """

    VALID = "valid"
    INVALID = "invalid"


class ExecutionStatus(str, Enum):
    """
    Result of executing an accepted action.
    """

    NOT_EXECUTED = "not_executed"
    EXECUTED = "executed"
    FAILED = "failed"


@dataclass(frozen=True)
class RetrievalHistoryEntry:
    """
    Immutable record of one retrieval attempt.
    """

    iteration: int
    strategy: str
    query: str = ""
    requested_clause_ids: tuple[str, ...] = ()
    returned_clause_ids: tuple[str, ...] = ()
    result_count: int = 0
    outcome: str = ""

    def fingerprint(self) -> str:
        """
        Produce a deterministic fingerprint for duplicate-request detection.

        The fingerprint intentionally ignores returned results because
        duplicate prevention concerns the request itself.
        """

        normalized_query = " ".join(self.query.lower().split())

        clauses = ",".join(
            sorted(
                clause_id.strip()
                for clause_id in self.requested_clause_ids
                if clause_id.strip()
            )
        )

        return f"{self.strategy.lower().strip()}|{normalized_query}|{clauses}"


@dataclass(frozen=True)
class ActionHistoryEntry:
    """
    Immutable record of one agent action and its controller handling.
    """

    action_id: str
    iteration: int
    action_type: str
    reason: str = ""
    validation_status: ActionValidationStatus = (
        ActionValidationStatus.VALID
    )
    execution_status: ExecutionStatus = (
        ExecutionStatus.NOT_EXECUTED
    )
    validation_error: Optional[str] = None
    execution_error: Optional[str] = None


@dataclass
class AgentState:
    """
    Complete mutable workflow state for one M6 agent run.

    Input information:
        run_id
        case
        query

    Evolving information:
        retrieved_context
        reasoning_outputs
        unresolved_items
        histories
        verification/evaluation results

    The controller is responsible for updating this object.
    """

    run_id: str
    case: Any
    query: str

    status: AgentStatus = AgentStatus.INITIALIZING
    decision: Optional[DecisionStatus] = None

    iteration: int = 0
    retrieval_calls: int = 0
    invalid_action_attempts: int = 0

    retrieved_context: list[Any] = field(default_factory=list)
    reasoning_outputs: list[Any] = field(default_factory=list)

    identified_requirements: list[str] = field(default_factory=list)
    identified_parameters: list[str] = field(default_factory=list)
    identified_evidence: list[str] = field(default_factory=list)

    unresolved_items: list[Any] = field(default_factory=list)

    retrieval_history: list[RetrievalHistoryEntry] = field(
        default_factory=list
    )
    action_history: list[ActionHistoryEntry] = field(
        default_factory=list
    )

    verification_results: list[Any] = field(default_factory=list)
    evaluation_results: list[Any] = field(default_factory=list)

    terminal_reason: Optional[str] = None
    errors: list[str] = field(default_factory=list)

    def is_terminal(self) -> bool:
        """
        Return True if the agent has reached a terminal workflow state.
        """

        return self.status in {
            AgentStatus.COMPLETED,
            AgentStatus.INSUFFICIENT_DATA,
            AgentStatus.INSUFFICIENT_CONTEXT,
            AgentStatus.INVALID,
            AgentStatus.FAILED,
            AgentStatus.BUDGET_EXCEEDED,
        }

    def has_retrieval_fingerprint(self, fingerprint: str) -> bool:
        """
        Check whether an equivalent retrieval request has already been made.
        """

        return any(
            entry.fingerprint() == fingerprint
            for entry in self.retrieval_history
        )

    def add_retrieval_history(
        self,
        entry: RetrievalHistoryEntry,
    ) -> None:
        """
        Append a retrieval event to the trajectory.
        """

        self.retrieval_history.append(entry)

    def add_action_history(
        self,
        entry: ActionHistoryEntry,
    ) -> None:
        """
        Append an action event to the trajectory.
        """

        self.action_history.append(entry)

    def add_error(self, message: str) -> None:
        """
        Record a controller/workflow error.
        """

        if message:
            self.errors.append(message)

    def terminate(
        self,
        status: AgentStatus,
        reason: str,
        decision: Optional[DecisionStatus] = None,
    ) -> None:
        """
        Transition the state into a terminal state.

        The controller should use this method rather than directly
        manipulating terminal fields.
        """

        if not status in {
            AgentStatus.COMPLETED,
            AgentStatus.INSUFFICIENT_DATA,
            AgentStatus.INSUFFICIENT_CONTEXT,
            AgentStatus.INVALID,
            AgentStatus.FAILED,
            AgentStatus.BUDGET_EXCEEDED,
        }:
            raise ValueError(
                f"Status {status.value!r} is not a terminal status."
            )

        self.status = status
        self.terminal_reason = reason
        self.decision = decision