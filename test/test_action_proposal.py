from __future__ import annotations

import pytest

from agent.agent_action import ActionType
from agent.action_proposal import (
    ActionProposalParseError,
    ActionProposalValidationError,
    LLMActionProposal,
)


def test_valid_retrieve_proposal_converts_to_agent_action():
    proposal = LLMActionProposal(
        action_type=ActionType.RETRIEVE,
        reason="Retrieve the regulatory requirement identified as unresolved.",
        query="requirements for accuracy class",
        clause_ids=("3.6.2.2",),
        confidence=0.9,
    )

    action = proposal.to_agent_action()

    assert action.action_type == ActionType.RETRIEVE
    assert action.reason.startswith("Retrieve")
    assert action.query == "requirements for accuracy class"
    assert action.clause_ids == ("3.6.2.2",)
    assert action.confidence == 0.9


def test_proposal_normalizes_ids():
    proposal = LLMActionProposal(
        action_type=ActionType.EXPAND,
        reason="Resolve dependency.",
        clause_ids=(
            " 3.6.2.2 ",
            "3.6.2.1",
            "3.6.2.2",
        ),
    )

    action = proposal.to_agent_action()

    assert action.clause_ids == (
        "3.6.2.1",
        "3.6.2.2",
    )


def test_empty_reason_rejected():
    with pytest.raises(ActionProposalValidationError):
        LLMActionProposal(
            action_type=ActionType.RETRIEVE,
            reason="   ",
        )


def test_invalid_confidence_rejected():
    with pytest.raises(ActionProposalValidationError):
        LLMActionProposal(
            action_type=ActionType.RETRIEVE,
            reason="Retrieve context.",
            confidence=1.5,
        )


def test_negative_confidence_rejected():
    with pytest.raises(ActionProposalValidationError):
        LLMActionProposal(
            action_type=ActionType.RETRIEVE,
            reason="Retrieve context.",
            confidence=-0.1,
        )


def test_empty_query_rejected():
    with pytest.raises(ActionProposalValidationError):
        LLMActionProposal(
            action_type=ActionType.RETRIEVE,
            reason="Retrieve context.",
            query="   ",
        )


def test_from_dict_accepts_valid_payload():
    proposal = LLMActionProposal.from_dict(
        {
            "action_type": "retrieve",
            "reason": "Retrieve the missing regulatory context.",
            "query": "accuracy requirements",
            "clause_ids": ["3.6.2.2"],
            "confidence": 0.8,
        }
    )

    assert proposal.action_type == ActionType.RETRIEVE
    assert proposal.clause_ids == ("3.6.2.2",)
    assert proposal.confidence == 0.8


def test_from_dict_normalizes_action_type():
    proposal = LLMActionProposal.from_dict(
        {
            "action_type": " RETRIEVE ",
            "reason": "Retrieve context.",
        }
    )

    assert proposal.action_type == ActionType.RETRIEVE


def test_missing_action_type_rejected():
    with pytest.raises(ActionProposalParseError):
        LLMActionProposal.from_dict(
            {
                "reason": "Retrieve context.",
            }
        )


def test_missing_reason_rejected():
    with pytest.raises(ActionProposalParseError):
        LLMActionProposal.from_dict(
            {
                "action_type": "retrieve",
            }
        )


def test_invalid_action_type_rejected():
    with pytest.raises(ActionProposalParseError):
        LLMActionProposal.from_dict(
            {
                "action_type": "delete_database",
                "reason": "Do something.",
            }
        )


def test_unknown_fields_rejected():
    with pytest.raises(ActionProposalParseError):
        LLMActionProposal.from_dict(
            {
                "action_type": "retrieve",
                "reason": "Retrieve context.",
                "execute": True,
            }
        )


def test_non_array_ids_rejected():
    with pytest.raises(ActionProposalParseError):
        LLMActionProposal.from_dict(
            {
                "action_type": "retrieve",
                "reason": "Retrieve context.",
                "clause_ids": "3.6.2.2",
            }
        )


def test_proposal_does_not_execute_action():
    proposal = LLMActionProposal(
        action_type=ActionType.RETRIEVE,
        reason="Retrieve context.",
        query="accuracy requirements",
    )

    action = proposal.to_agent_action()

    assert action.action_type == ActionType.RETRIEVE

    # Conversion creates only a data object.
    # Execution remains the controller/ActionExecutor responsibility.
    assert not hasattr(action, "execute")


def test_confidence_does_not_change_action_type():
    low = LLMActionProposal(
        action_type=ActionType.RETRIEVE,
        reason="Retrieve context.",
        confidence=0.01,
    )

    high = LLMActionProposal(
        action_type=ActionType.RETRIEVE,
        reason="Retrieve context.",
        confidence=0.99,
    )

    assert low.to_agent_action().action_type == ActionType.RETRIEVE
    assert high.to_agent_action().action_type == ActionType.RETRIEVE