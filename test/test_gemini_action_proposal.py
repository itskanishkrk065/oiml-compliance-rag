from __future__ import annotations

import pytest

from agent.agent_action import ActionType
from agent.action_proposal import LLMActionProposal
from llm.gemini_action_proposal import (
    GeminiActionProposalAdapter,
    GeminiActionProposalConnectionError,
    GeminiActionProposalResponseError,
    build_action_proposal_prompt,
    build_action_proposal_schema,
)


def test_schema_contains_all_action_types():
    schema = build_action_proposal_schema()

    assert schema["type"] == "object"

    action_types = schema[
        "properties"
    ]["action_type"]["enum"]

    assert set(action_types) == {
        "retrieve",
        "expand",
        "inspect_data",
        "reason",
        "verify",
        "stop",
        "fail",
    }


def test_prompt_contains_regulatory_boundaries():
    prompt = build_action_proposal_prompt(
        query="Check accuracy requirements.",
        unresolved_items=[
            {
                "category": "missing_context",
                "clause_id": "3.6.2.2",
            }
        ],
        current_context=[],
        current_status="needs_retrieval",
    )

    assert "You do NOT execute the action." in prompt
    assert "You do NOT determine compliance." in prompt
    assert "You do NOT invent regulatory requirements" in prompt
    assert "3.6.2.2" in prompt


def test_retrieve_proposal_from_mock_response():
    def requester(prompt: str):
        return {
            "action_type": "retrieve",
            "reason": "Retrieve the missing regulatory clause.",
            "query": "requirements for accuracy class",
            "clause_ids": ["3.6.2.2"],
            "confidence": 0.9,
        }

    adapter = GeminiActionProposalAdapter(
        requester=requester
    )

    proposal = adapter.propose(
        query="Check compliance.",
        unresolved_items=[
            {
                "category": "missing_context",
                "clause_id": "3.6.2.2",
            }
        ],
        current_context=[],
        current_status="needs_retrieval",
    )

    assert isinstance(
        proposal,
        LLMActionProposal,
    )

    assert proposal.action_type == ActionType.RETRIEVE
    assert proposal.clause_ids == ("3.6.2.2",)


def test_expand_proposal_from_mock_response():
    def requester(prompt: str):
        return {
            "action_type": "expand",
            "reason": "Resolve the dependency between clauses.",
            "clause_ids": [
                "3.6.2.2",
                "3.6.2.1",
            ],
        }

    adapter = GeminiActionProposalAdapter(
        requester=requester
    )

    proposal = adapter.propose(
        query="Resolve dependencies.",
        unresolved_items=[
            {
                "category": "dependency",
                "dependency_clause_ids": [
                    "3.6.2.1",
                    "3.6.2.2",
                ],
            }
        ],
        current_context=[],
        current_status="needs_retrieval",
    )

    assert proposal.action_type == ActionType.EXPAND
    assert proposal.clause_ids == (
        "3.6.2.2",
        "3.6.2.1",
    )


def test_inspect_data_proposal():
    def requester(prompt: str):
        return {
            "action_type": "inspect_data",
            "reason": "Inspect the missing measurement parameter.",
            "parameter_ids": ["observed_error"],
        }

    adapter = GeminiActionProposalAdapter(
        requester=requester
    )

    proposal = adapter.propose(
        query="Verify measurement error.",
        unresolved_items=[
            {
                "category": "missing_data",
                "parameter_ids": ["observed_error"],
            }
        ],
        current_context=[],
        current_status="needs_retrieval",
    )

    assert proposal.action_type == ActionType.INSPECT_DATA
    assert proposal.parameter_ids == (
        "observed_error",
    )


def test_reason_proposal():
    def requester(prompt: str):
        return {
            "action_type": "reason",
            "reason": "Re-evaluate the accumulated regulatory context.",
        }

    adapter = GeminiActionProposalAdapter(
        requester=requester
    )

    proposal = adapter.propose(
        query="Continue compliance reasoning.",
        unresolved_items=[],
        current_context=[
            {"clause_id": "3.6.2.2"}
        ],
        current_status="reasoning",
    )

    assert proposal.action_type == ActionType.REASON


def test_invalid_action_response_rejected():
    def requester(prompt: str):
        return {
            "action_type": "execute_shell",
            "reason": "Run an external command.",
        }

    adapter = GeminiActionProposalAdapter(
        requester=requester
    )

    with pytest.raises(
        GeminiActionProposalResponseError
    ):
        adapter.propose(
            query="Test.",
            unresolved_items=[],
            current_context=[],
            current_status="reasoning",
        )


def test_unknown_fields_rejected():
    def requester(prompt: str):
        return {
            "action_type": "retrieve",
            "reason": "Retrieve context.",
            "tool_call": {
                "name": "retrieve",
            },
        }

    adapter = GeminiActionProposalAdapter(
        requester=requester
    )

    with pytest.raises(
        GeminiActionProposalResponseError
    ):
        adapter.propose(
            query="Test.",
            unresolved_items=[],
            current_context=[],
            current_status="reasoning",
        )


def test_invalid_json_rejected():
    def requester(prompt: str):
        return "not valid json"

    adapter = GeminiActionProposalAdapter(
        requester=requester
    )

    with pytest.raises(
        GeminiActionProposalResponseError
    ):
        adapter.propose(
            query="Test.",
            unresolved_items=[],
            current_context=[],
            current_status="reasoning",
        )


def test_non_object_response_rejected():
    def requester(prompt: str):
        return ["retrieve"]

    adapter = GeminiActionProposalAdapter(
        requester=requester
    )

    with pytest.raises(
        GeminiActionProposalResponseError
    ):
        adapter.propose(
            query="Test.",
            unresolved_items=[],
            current_context=[],
            current_status="reasoning",
        )


def test_requester_failure_becomes_connection_error():
    def requester(prompt: str):
        raise RuntimeError("network failure")

    adapter = GeminiActionProposalAdapter(
        requester=requester
    )

    with pytest.raises(
        GeminiActionProposalConnectionError
    ):
        adapter.propose(
            query="Test.",
            unresolved_items=[],
            current_context=[],
            current_status="reasoning",
        )


def test_conversion_to_agent_action_remains_deterministic():
    def requester(prompt: str):
        return {
            "action_type": "retrieve",
            "reason": "Retrieve clause.",
            "query": "clause requirement",
            "clause_ids": ["3.6.2.2"],
        }

    adapter = GeminiActionProposalAdapter(
        requester=requester
    )

    proposal = adapter.propose(
        query="Test.",
        unresolved_items=[],
        current_context=[],
        current_status="needs_retrieval",
    )

    action = proposal.to_agent_action()

    assert action.action_type == ActionType.RETRIEVE
    assert action.query == "clause requirement"
    assert action.clause_ids == ("3.6.2.2",)


def test_confidence_has_no_execution_authority():
    def requester(prompt: str):
        return {
            "action_type": "retrieve",
            "reason": "Retrieve context.",
            "query": "requirements",
            "confidence": 1.0,
        }

    adapter = GeminiActionProposalAdapter(
        requester=requester
    )

    proposal = adapter.propose(
        query="Test.",
        unresolved_items=[],
        current_context=[],
        current_status="reasoning",
    )

    action = proposal.to_agent_action()

    assert action.confidence == 1.0
    assert action.action_type == ActionType.RETRIEVE

def test_adapter_reads_gemini_api_key_from_environment(
    monkeypatch,
):
    monkeypatch.setenv(
        "GEMINI_API_KEY",
        "test-key",
    )

    adapter = GeminiActionProposalAdapter()

    assert adapter.api_key == "test-key"