from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from agent.agent_action import ActionType, AgentAction
from agent.agent_state import AgentState, AgentStatus


class ActionValidationCode(str, Enum):
    VALID = "valid"
    INVALID_STATE = "invalid_state"
    MISSING_FIELD = "missing_field"
    INVALID_REFERENCE = "invalid_reference"
    VERIFICATION_NOT_READY = "verification_not_ready"
    STOP_NOT_ALLOWED = "stop_not_allowed"
    DUPLICATE_REQUEST = "duplicate_request"


@dataclass(frozen=True)
class ActionValidationResult:
    """
    Deterministic result of validating an AgentAction against AgentState.
    """

    valid: bool
    code: ActionValidationCode
    reason: str = ""


class ActionValidator:
    """
    Deterministically validates actions proposed by the agent.

    The validator does NOT execute actions.

    Responsibilities:
        - validate action/state compatibility
        - validate required action fields
        - validate references to known clauses/parameters/evidence
        - enforce verification gate
        - enforce stopping gate
        - prevent duplicate retrieval requests
    """

    _allowed_actions: dict[AgentStatus, frozenset[ActionType]] = {
        AgentStatus.INITIALIZING: frozenset({
            ActionType.RETRIEVE,
            ActionType.FAIL,
        }),

        AgentStatus.RETRIEVING: frozenset({
            ActionType.REASON,
            ActionType.FAIL,
        }),

        AgentStatus.REASONING: frozenset({
            ActionType.REASON,
            ActionType.FAIL,
        }),

        AgentStatus.VALIDATING: frozenset({
            ActionType.RETRIEVE,
            ActionType.EXPAND,
            ActionType.INSPECT_DATA,
            ActionType.REASON,
            ActionType.VERIFY,
            ActionType.STOP,
            ActionType.FAIL,
        }),

        AgentStatus.NEEDS_RETRIEVAL: frozenset({
            ActionType.RETRIEVE,
            ActionType.EXPAND,
            ActionType.INSPECT_DATA,
            ActionType.FAIL,
        }),

        AgentStatus.READY_FOR_VERIFICATION: frozenset({
            ActionType.VERIFY,
        }),

        AgentStatus.VERIFYING: frozenset(),
        AgentStatus.COMPLETED: frozenset(),
        AgentStatus.INSUFFICIENT_DATA: frozenset(),
        AgentStatus.INSUFFICIENT_CONTEXT: frozenset(),
        AgentStatus.INVALID: frozenset(),
        AgentStatus.FAILED: frozenset(),
        AgentStatus.BUDGET_EXCEEDED: frozenset(),
    }

    def validate(
        self,
        action: AgentAction,
        state: AgentState,
        known_clause_ids: set[str] | frozenset[str] | None = None,
        known_parameter_ids: set[str] | frozenset[str] | None = None,
        known_evidence_ids: set[str] | frozenset[str] | None = None,
        verification_ready: bool | None = None,
        stop_allowed: bool | None = None,
    ) -> ActionValidationResult:
        """
        Validate one proposed action.

        known_* arguments allow the controller to provide the authoritative
        identifiers currently known to the workflow.

        verification_ready and stop_allowed are deterministic controller
        decisions. If omitted, conservative defaults are used.
        """

        if not isinstance(action, AgentAction):
            return self._invalid(
                ActionValidationCode.INVALID_REFERENCE,
                "Action must be an AgentAction instance.",
            )

        allowed = self._allowed_actions.get(
            state.status,
            frozenset(),
        )

        if action.action_type not in allowed:
            return self._invalid(
                ActionValidationCode.INVALID_STATE,
                (
                    f"Action {action.action_type.value!r} is not "
                    f"allowed while agent status is "
                    f"{state.status.value!r}."
                ),
            )

        if verification_ready is None:
            verification_ready = self._default_verification_gate(
                state
            )

        if stop_allowed is None:
            stop_allowed = self._default_stop_gate(
                state
            )

        field_result = self._validate_action_fields(action)

        if field_result is not None:
            return field_result

        reference_result = self._validate_references(
            action,
            known_clause_ids,
            known_parameter_ids,
            known_evidence_ids,
        )

        if reference_result is not None:
            return reference_result

        if action.action_type == ActionType.VERIFY:
            if not verification_ready:
                return self._invalid(
                    ActionValidationCode.VERIFICATION_NOT_READY,
                    (
                        "Verification is not permitted because "
                        "the deterministic verification gate is "
                        "not satisfied."
                    ),
                )

        if action.action_type == ActionType.STOP:
            if not stop_allowed:
                return self._invalid(
                    ActionValidationCode.STOP_NOT_ALLOWED,
                    (
                        "STOP is not permitted because the "
                        "deterministic stopping conditions are "
                        "not satisfied."
                    ),
                )

        if action.action_type in {
            ActionType.RETRIEVE,
            ActionType.EXPAND,
        }:
            duplicate = self._is_duplicate_retrieval(
                action,
                state,
            )

            if duplicate:
                return self._invalid(
                    ActionValidationCode.DUPLICATE_REQUEST,
                    (
                        "Equivalent retrieval request has "
                        "already been executed."
                    ),
                )

        return ActionValidationResult(
            valid=True,
            code=ActionValidationCode.VALID,
            reason="Action is valid for the current agent state.",
        )

    @staticmethod
    def _validate_action_fields(
        action: AgentAction,
    ) -> ActionValidationResult | None:
        if action.action_type == ActionType.RETRIEVE:
            if not action.normalized_query():
                return ActionValidator._invalid(
                    ActionValidationCode.MISSING_FIELD,
                    "RETRIEVE requires a non-empty query.",
                )

        elif action.action_type == ActionType.EXPAND:
            if not action.clause_id_set():
                return ActionValidator._invalid(
                    ActionValidationCode.MISSING_FIELD,
                    "EXPAND requires at least one clause ID.",
                )

        elif action.action_type == ActionType.INSPECT_DATA:
            if (
                not action.parameter_id_set()
                and not action.evidence_id_set()
            ):
                return ActionValidator._invalid(
                    ActionValidationCode.MISSING_FIELD,
                    (
                        "INSPECT_DATA requires at least one "
                        "parameter ID or evidence ID."
                    ),
                )

        return None

    @staticmethod
    def _validate_references(
        action: AgentAction,
        known_clause_ids: set[str] | frozenset[str] | None,
        known_parameter_ids: set[str] | frozenset[str] | None,
        known_evidence_ids: set[str] | frozenset[str] | None,
    ) -> ActionValidationResult | None:

        if action.clause_ids and known_clause_ids is not None:
            unknown = (
                action.clause_id_set()
                - set(known_clause_ids)
            )

            if unknown:
                return ActionValidator._invalid(
                    ActionValidationCode.INVALID_REFERENCE,
                    (
                        "Action references unknown clause IDs: "
                        + ", ".join(sorted(unknown))
                    ),
                )

        if action.parameter_ids and known_parameter_ids is not None:
            unknown = (
                action.parameter_id_set()
                - set(known_parameter_ids)
            )

            if unknown:
                return ActionValidator._invalid(
                    ActionValidationCode.INVALID_REFERENCE,
                    (
                        "Action references unknown parameter IDs: "
                        + ", ".join(sorted(unknown))
                    ),
                )

        if action.evidence_ids and known_evidence_ids is not None:
            unknown = (
                action.evidence_id_set()
                - set(known_evidence_ids)
            )

            if unknown:
                return ActionValidator._invalid(
                    ActionValidationCode.INVALID_REFERENCE,
                    (
                        "Action references unknown evidence IDs: "
                        + ", ".join(sorted(unknown))
                    ),
                )

        return None

    @staticmethod
    def _is_duplicate_retrieval(
        action: AgentAction,
        state: AgentState,
    ) -> bool:
        """
        Check whether an equivalent retrieval request already exists.

        RETRIEVE and EXPAND use different strategies, so their
        fingerprints remain distinct.
        """

        if action.action_type == ActionType.RETRIEVE:
            strategy = "direct_clause"
            query = action.normalized_query() or ""
            clause_ids: tuple[str, ...] = ()

        elif action.action_type == ActionType.EXPAND:
            strategy = "relationship_expansion"
            query = ""
            clause_ids = tuple(
                sorted(action.clause_id_set())
            )

        else:
            return False

        fingerprint = (
            f"{strategy}|{query}|"
            f"{','.join(clause_ids)}"
        )

        return state.has_retrieval_fingerprint(
            fingerprint
        )

    @staticmethod
    def _default_verification_gate(
        state: AgentState,
    ) -> bool:
        """
        Conservative default verification gate.

        The controller can provide an explicit gate once the complete
        M5/M7 verification information is available.
        """

        return (
            state.status
            == AgentStatus.READY_FOR_VERIFICATION
            and not state.unresolved_items
        )

    @staticmethod
    def _default_stop_gate(
        state: AgentState,
    ) -> bool:
        """
        Conservative default stopping gate.

        STOP is allowed only when the workflow has reached the
        verification-ready state.
        """

        return (
            state.status
            == AgentStatus.READY_FOR_VERIFICATION
            and not state.unresolved_items
        )

    @staticmethod
    def _invalid(
        code: ActionValidationCode,
        reason: str,
    ) -> ActionValidationResult:
        return ActionValidationResult(
            valid=False,
            code=code,
            reason=reason,
        )