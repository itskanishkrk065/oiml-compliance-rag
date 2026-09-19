from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class ActionType(str, Enum):
    """
    Actions that the M6 agent can propose.

    The LLM proposes actions, but the M6 controller decides whether
    an action is legal and whether it can actually be executed.
    """

    RETRIEVE = "retrieve"
    EXPAND = "expand"
    INSPECT_DATA = "inspect_data"
    REASON = "reason"
    VERIFY = "verify"
    STOP = "stop"
    FAIL = "fail"


@dataclass(frozen=True)
class AgentAction:
    """
    Structured action proposed by the reasoning/agent layer.

    Action-specific fields are validated by ActionValidator.

    Examples:

        RETRIEVE
            query required

        EXPAND
            clause_ids required

        INSPECT_DATA
            parameter_ids and/or evidence_ids required

        REASON
            no target data required

        VERIFY
            controller validates verification gate

        STOP
            controller validates stopping conditions

        FAIL
            reason required
    """

    action_type: ActionType

    reason: str

    query: Optional[str] = None

    clause_ids: tuple[str, ...] = field(default_factory=tuple)

    parameter_ids: tuple[str, ...] = field(default_factory=tuple)

    evidence_ids: tuple[str, ...] = field(default_factory=tuple)

    confidence: Optional[float] = None

    def __post_init__(self) -> None:
        """
        Normalize collection fields and perform basic structural checks.

        State-dependent legality is intentionally NOT checked here.
        That belongs to ActionValidator.
        """

        if not isinstance(self.action_type, ActionType):
            raise TypeError(
                "action_type must be an ActionType."
            )

        if not isinstance(self.reason, str):
            raise TypeError(
                "reason must be a string."
            )

        if not self.reason.strip():
            raise ValueError(
                "reason must not be empty."
            )

        if self.query is not None and not isinstance(
            self.query, str
        ):
            raise TypeError(
                "query must be a string or None."
            )

        if not isinstance(self.clause_ids, tuple):
            object.__setattr__(
                self,
                "clause_ids",
                tuple(self.clause_ids),
            )

        if not isinstance(self.parameter_ids, tuple):
            object.__setattr__(
                self,
                "parameter_ids",
                tuple(self.parameter_ids),
            )

        if not isinstance(self.evidence_ids, tuple):
            object.__setattr__(
                self,
                "evidence_ids",
                tuple(self.evidence_ids),
            )

        self._validate_identifiers(
            self.clause_ids,
            "clause_ids",
        )

        self._validate_identifiers(
            self.parameter_ids,
            "parameter_ids",
        )

        self._validate_identifiers(
            self.evidence_ids,
            "evidence_ids",
        )

        if self.confidence is not None:
            if not isinstance(
                self.confidence,
                (int, float),
            ):
                raise TypeError(
                    "confidence must be a number or None."
                )

            if not 0.0 <= float(self.confidence) <= 1.0:
                raise ValueError(
                    "confidence must be between 0.0 and 1.0."
                )

    @staticmethod
    def _validate_identifiers(
        identifiers: tuple[str, ...],
        field_name: str,
    ) -> None:
        """
        Validate identifier collections.
        """

        for identifier in identifiers:
            if not isinstance(identifier, str):
                raise TypeError(
                    f"{field_name} must contain only strings."
                )

            if not identifier.strip():
                raise ValueError(
                    f"{field_name} cannot contain empty identifiers."
                )

    @property
    def is_retrieval_action(self) -> bool:
        """
        Return True for actions that acquire regulatory context.
        """

        return self.action_type in {
            ActionType.RETRIEVE,
            ActionType.EXPAND,
        }

    @property
    def is_terminal_request(self) -> bool:
        """
        Return True for actions that request workflow termination.
        """

        return self.action_type in {
            ActionType.STOP,
            ActionType.FAIL,
        }

    def normalized_query(self) -> Optional[str]:
        """
        Return a normalized query for deterministic comparison/fingerprinting.
        """

        if self.query is None:
            return None

        normalized = " ".join(
            self.query.lower().split()
        )

        return normalized or None

    def clause_id_set(self) -> frozenset[str]:
        """
        Return clause IDs as a normalized set.
        """

        return frozenset(
            clause_id.strip()
            for clause_id in self.clause_ids
            if clause_id.strip()
        )

    def parameter_id_set(self) -> frozenset[str]:
        """
        Return parameter IDs as a normalized set.
        """

        return frozenset(
            parameter_id.strip()
            for parameter_id in self.parameter_ids
            if parameter_id.strip()
        )

    def evidence_id_set(self) -> frozenset[str]:
        """
        Return evidence IDs as a normalized set.
        """

        return frozenset(
            evidence_id.strip()
            for evidence_id in self.evidence_ids
            if evidence_id.strip()
        )