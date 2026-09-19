"""
M6.14.4 - LLM Agent Action Proposal

Defines the boundary between an LLM's proposed next action and the
controller's executable AgentAction.

Architectural rule:

    LLM proposal
        ↓
    deterministic conversion
        ↓
    AgentAction
        ↓
    ActionValidator
        ↓
    ActionExecutor

The LLM never directly executes an action and never determines whether
an action is legal in the current AgentState.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from agent.agent_action import AgentAction, ActionType


class ActionProposalError(ValueError):
    """Base error for malformed LLM action proposals."""


class ActionProposalParseError(ActionProposalError):
    """Raised when an LLM response cannot be converted into a proposal."""


class ActionProposalValidationError(ActionProposalError):
    """Raised when a structurally invalid proposal is supplied."""


@dataclass(frozen=True)
class LLMActionProposal:
    """
    Provider-neutral representation of an LLM-proposed action.

    This object performs only structural validation.

    State-dependent legality belongs to ActionValidator.
    """

    action_type: ActionType
    reason: str

    query: Optional[str] = None

    clause_ids: tuple[str, ...] = ()
    parameter_ids: tuple[str, ...] = ()
    evidence_ids: tuple[str, ...] = ()

    confidence: Optional[float] = None

    def __post_init__(self) -> None:

        if not isinstance(self.action_type, ActionType):
            raise ActionProposalValidationError(
                "action_type must be a valid ActionType."
            )

        if not isinstance(self.reason, str):
            raise ActionProposalValidationError(
                "reason must be a string."
            )

        if not self.reason.strip():
            raise ActionProposalValidationError(
                "reason must not be empty."
            )

        if self.query is not None:
            if not isinstance(self.query, str):
                raise ActionProposalValidationError(
                    "query must be a string when supplied."
                )

            if not self.query.strip():
                raise ActionProposalValidationError(
                    "query must not be empty when supplied."
                )

        self._validate_ids(
            self.clause_ids,
            "clause_ids",
        )

        self._validate_ids(
            self.parameter_ids,
            "parameter_ids",
        )

        self._validate_ids(
            self.evidence_ids,
            "evidence_ids",
        )

        if self.confidence is not None:

            if not isinstance(
                self.confidence,
                (int, float),
            ):
                raise ActionProposalValidationError(
                    "confidence must be numeric when supplied."
                )

            if not 0.0 <= float(self.confidence) <= 1.0:
                raise ActionProposalValidationError(
                    "confidence must be between 0 and 1."
                )

    @staticmethod
    def _validate_ids(
        values: tuple[str, ...],
        field_name: str,
    ) -> None:

        if not isinstance(values, tuple):
            raise ActionProposalValidationError(
                f"{field_name} must be a tuple."
            )

        for value in values:

            if not isinstance(value, str):
                raise ActionProposalValidationError(
                    f"{field_name} must contain strings."
                )

            if not value.strip():
                raise ActionProposalValidationError(
                    f"{field_name} must not contain empty IDs."
                )

    @property
    def clause_id_set(self) -> set[str]:
        """Return normalized clause IDs."""
        return {
            value.strip()
            for value in self.clause_ids
        }

    @property
    def parameter_id_set(self) -> set[str]:
        """Return normalized parameter IDs."""
        return {
            value.strip()
            for value in self.parameter_ids
        }

    @property
    def evidence_id_set(self) -> set[str]:
        """Return normalized evidence IDs."""
        return {
            value.strip()
            for value in self.evidence_ids
        }

    def to_agent_action(self) -> AgentAction:
        """
        Convert the LLM proposal into the controller's executable
        AgentAction representation.

        No state-dependent validation happens here.

        The returned action MUST subsequently pass through
        ActionValidator before execution.
        """

        return AgentAction(
            action_type=self.action_type,
            reason=self.reason.strip(),
            query=(
                self.query.strip()
                if self.query is not None
                else None
            ),
            clause_ids=tuple(
                sorted(self.clause_id_set)
            ),
            parameter_ids=tuple(
                sorted(self.parameter_id_set)
            ),
            evidence_ids=tuple(
                sorted(self.evidence_id_set)
            ),
            confidence=(
                float(self.confidence)
                if self.confidence is not None
                else None
            ),
        )

    @classmethod
    def from_dict(
        cls,
        payload: dict[str, Any],
    ) -> "LLMActionProposal":
        """
        Construct a proposal from provider-neutral JSON data.

        This method intentionally performs strict structural parsing.
        Unknown fields are rejected rather than silently ignored.
        """

        if not isinstance(payload, dict):
            raise ActionProposalParseError(
                "Action proposal must be a JSON object."
            )

        allowed_fields = {
            "action_type",
            "reason",
            "query",
            "clause_ids",
            "parameter_ids",
            "evidence_ids",
            "confidence",
        }

        unknown_fields = (
            set(payload.keys()) - allowed_fields
        )

        if unknown_fields:
            raise ActionProposalParseError(
                "Unknown action proposal fields: "
                + ", ".join(
                    sorted(unknown_fields)
                )
            )

        if "action_type" not in payload:
            raise ActionProposalParseError(
                "Missing required field: action_type."
            )

        if "reason" not in payload:
            raise ActionProposalParseError(
                "Missing required field: reason."
            )

        try:
            action_type = ActionType(
                str(payload["action_type"]).strip().lower()
            )
        except (ValueError, TypeError) as exc:
            raise ActionProposalParseError(
                "Invalid action_type."
            ) from exc

        return cls(
            action_type=action_type,
            reason=payload["reason"],
            query=payload.get("query"),
            clause_ids=cls._tuple_field(
                payload.get("clause_ids", ()),
                "clause_ids",
            ),
            parameter_ids=cls._tuple_field(
                payload.get("parameter_ids", ()),
                "parameter_ids",
            ),
            evidence_ids=cls._tuple_field(
                payload.get("evidence_ids", ()),
                "evidence_ids",
            ),
            confidence=payload.get("confidence"),
        )

    @staticmethod
    def _tuple_field(
        value: Any,
        field_name: str,
    ) -> tuple[str, ...]:

        if value is None:
            return ()

        if not isinstance(value, (list, tuple)):
            raise ActionProposalParseError(
                f"{field_name} must be an array."
            )

        return tuple(value)