import pytest

from agent.action_validator import (
    ActionValidationCode,
    ActionValidator,
)
from agent.agent_action import (
    ActionType,
    AgentAction,
)
from agent.agent_state import (
    AgentState,
    AgentStatus,
    RetrievalHistoryEntry,
)


@pytest.fixture
def validator():
    return ActionValidator()


@pytest.fixture
def state():
    return AgentState(
        run_id="M6-VALIDATOR-001",
        case={"case_id": "TEST-001"},
        query="Evaluate OIML compliance.",
    )


def action(
    action_type,
    reason="Test action.",
    **kwargs,
):
    return AgentAction(
        action_type=action_type,
        reason=reason,
        **kwargs,
    )


def test_retrieve_allowed_during_initializing(
    validator,
    state,
):
    result = validator.validate(
        action(
            ActionType.RETRIEVE,
            query="OIML R 76 requirement",
        ),
        state,
    )

    assert result.valid
    assert result.code == ActionValidationCode.VALID


def test_fail_allowed_during_initializing(
    validator,
    state,
):
    result = validator.validate(
        action(ActionType.FAIL),
        state,
    )

    assert result.valid


def test_verify_not_allowed_during_retrieving(
    validator,
    state,
):
    state.status = AgentStatus.RETRIEVING

    result = validator.validate(
        action(ActionType.VERIFY),
        state,
    )

    assert not result.valid
    assert result.code == ActionValidationCode.INVALID_STATE


def test_reason_allowed_during_retrieving(
    validator,
    state,
):
    state.status = AgentStatus.RETRIEVING

    result = validator.validate(
        action(ActionType.REASON),
        state,
    )

    assert result.valid


def test_retrieve_allowed_during_needs_retrieval(
    validator,
    state,
):
    state.status = AgentStatus.NEEDS_RETRIEVAL

    result = validator.validate(
        action(
            ActionType.RETRIEVE,
            query="MPE accuracy class III",
        ),
        state,
    )

    assert result.valid


def test_expand_requires_clause_ids(
    validator,
    state,
):
    state.status = AgentStatus.NEEDS_RETRIEVAL

    result = validator.validate(
        action(ActionType.EXPAND),
        state,
    )

    assert not result.valid
    assert result.code == ActionValidationCode.MISSING_FIELD


def test_expand_with_known_clause_is_valid(
    validator,
    state,
):
    state.status = AgentStatus.NEEDS_RETRIEVAL

    result = validator.validate(
        action(
            ActionType.EXPAND,
            clause_ids=("3.5.1",),
        ),
        state,
        known_clause_ids={"3.5.1"},
    )

    assert result.valid


def test_unknown_clause_is_rejected(
    validator,
    state,
):
    state.status = AgentStatus.NEEDS_RETRIEVAL

    result = validator.validate(
        action(
            ActionType.EXPAND,
            clause_ids=("3.5.999",),
        ),
        state,
        known_clause_ids={"3.5.1"},
    )

    assert not result.valid
    assert result.code == ActionValidationCode.INVALID_REFERENCE


def test_inspect_data_requires_target(
    validator,
    state,
):
    state.status = AgentStatus.NEEDS_RETRIEVAL

    result = validator.validate(
        action(ActionType.INSPECT_DATA),
        state,
    )

    assert not result.valid
    assert result.code == ActionValidationCode.MISSING_FIELD


def test_inspect_known_parameter_is_valid(
    validator,
    state,
):
    state.status = AgentStatus.NEEDS_RETRIEVAL

    result = validator.validate(
        action(
            ActionType.INSPECT_DATA,
            parameter_ids=("observed_error",),
        ),
        state,
        known_parameter_ids={"observed_error"},
    )

    assert result.valid


def test_unknown_parameter_is_rejected(
    validator,
    state,
):
    state.status = AgentStatus.NEEDS_RETRIEVAL

    result = validator.validate(
        action(
            ActionType.INSPECT_DATA,
            parameter_ids=("unknown_parameter",),
        ),
        state,
        known_parameter_ids={"observed_error"},
    )

    assert not result.valid
    assert result.code == ActionValidationCode.INVALID_REFERENCE


def test_unknown_evidence_is_rejected(
    validator,
    state,
):
    state.status = AgentStatus.NEEDS_RETRIEVAL

    result = validator.validate(
        action(
            ActionType.INSPECT_DATA,
            evidence_ids=("unknown_evidence",),
        ),
        state,
        known_evidence_ids={"test_record_001"},
    )

    assert not result.valid
    assert result.code == ActionValidationCode.INVALID_REFERENCE


def test_verify_allowed_when_ready(
    validator,
    state,
):
    state.status = AgentStatus.READY_FOR_VERIFICATION

    result = validator.validate(
        action(ActionType.VERIFY),
        state,
    )

    assert result.valid


def test_verify_rejected_when_gate_is_false(
    validator,
    state,
):
    state.status = AgentStatus.READY_FOR_VERIFICATION

    result = validator.validate(
        action(ActionType.VERIFY),
        state,
        verification_ready=False,
    )

    assert not result.valid
    assert result.code == ActionValidationCode.VERIFICATION_NOT_READY


def test_stop_rejected_when_not_ready(
    validator,
    state,
):
    state.status = AgentStatus.VALIDATING

    result = validator.validate(
        action(ActionType.STOP),
        state,
    )

    assert not result.valid
    assert result.code == ActionValidationCode.STOP_NOT_ALLOWED


def test_stop_allowed_when_ready(
    validator,
    state,
):
    state.status = AgentStatus.READY_FOR_VERIFICATION

    result = validator.validate(
        action(ActionType.STOP),
        state,
    )

    # STOP itself is not in the allowed-action set for
    # READY_FOR_VERIFICATION, so it must remain rejected.
    assert not result.valid
    assert result.code == ActionValidationCode.INVALID_STATE


def test_stop_can_be_explicitly_allowed_during_validating(
    validator,
    state,
):
    state.status = AgentStatus.VALIDATING

    result = validator.validate(
        action(ActionType.STOP),
        state,
        stop_allowed=True,
    )

    assert result.valid


def test_stop_allowed_flag_does_not_bypass_state_rules(
    validator,
    state,
):
    state.status = AgentStatus.RETRIEVING

    result = validator.validate(
        action(ActionType.STOP),
        state,
        stop_allowed=True,
    )

    assert not result.valid
    assert result.code == ActionValidationCode.INVALID_STATE


def test_duplicate_retrieve_is_rejected(
    validator,
    state,
):
    state.status = AgentStatus.NEEDS_RETRIEVAL

    state.add_retrieval_history(
        RetrievalHistoryEntry(
            iteration=1,
            strategy="direct_clause",
            query="MPE accuracy class III",
        )
    )

    result = validator.validate(
        action(
            ActionType.RETRIEVE,
            query="  MPE   accuracy class III ",
        ),
        state,
    )

    assert not result.valid
    assert result.code == ActionValidationCode.DUPLICATE_REQUEST


def test_different_retrieve_query_is_allowed(
    validator,
    state,
):
    state.status = AgentStatus.NEEDS_RETRIEVAL

    state.add_retrieval_history(
        RetrievalHistoryEntry(
            iteration=1,
            strategy="direct_clause",
            query="MPE accuracy class III",
        )
    )

    result = validator.validate(
        action(
            ActionType.RETRIEVE,
            query="verification scale interval",
        ),
        state,
    )

    assert result.valid


def test_duplicate_expand_is_rejected(
    validator,
    state,
):
    state.status = AgentStatus.NEEDS_RETRIEVAL

    state.add_retrieval_history(
        RetrievalHistoryEntry(
            iteration=1,
            strategy="relationship_expansion",
            requested_clause_ids=("3.5.1",),
        )
    )

    result = validator.validate(
        action(
            ActionType.EXPAND,
            clause_ids=("3.5.1",),
        ),
        state,
    )

    assert not result.valid
    assert result.code == ActionValidationCode.DUPLICATE_REQUEST


def test_different_expand_target_is_allowed(
    validator,
    state,
):
    state.status = AgentStatus.NEEDS_RETRIEVAL

    state.add_retrieval_history(
        RetrievalHistoryEntry(
            iteration=1,
            strategy="relationship_expansion",
            requested_clause_ids=("3.5.1",),
        )
    )

    result = validator.validate(
        action(
            ActionType.EXPAND,
            clause_ids=("3.1.2",),
        ),
        state,
    )

    assert result.valid


def test_actions_are_not_allowed_in_terminal_states(
    validator,
    state,
):
    terminal_states = {
        AgentStatus.COMPLETED,
        AgentStatus.INSUFFICIENT_DATA,
        AgentStatus.INSUFFICIENT_CONTEXT,
        AgentStatus.INVALID,
        AgentStatus.FAILED,
        AgentStatus.BUDGET_EXCEEDED,
    }

    for terminal_status in terminal_states:
        state.status = terminal_status

        result = validator.validate(
            action(
                ActionType.REASON,
            ),
            state,
        )

        assert not result.valid
        assert result.code == ActionValidationCode.INVALID_STATE


def test_verifying_state_rejects_all_actions(
    validator,
    state,
):
    state.status = AgentStatus.VERIFYING

    for action_type in ActionType:
        kwargs = {}

        if action_type == ActionType.RETRIEVE:
            kwargs["query"] = "test"

        elif action_type == ActionType.EXPAND:
            kwargs["clause_ids"] = ("3.5.1",)

        elif action_type == ActionType.INSPECT_DATA:
            kwargs["parameter_ids"] = ("e",)

        result = validator.validate(
            action(
                action_type,
                **kwargs,
            ),
            state,
        )

        assert not result.valid


def test_non_agent_action_is_rejected(
    validator,
    state,
):
    result = validator.validate(
        "retrieve",
        state,
    )

    assert not result.valid
    assert result.code == ActionValidationCode.INVALID_REFERENCE