"""
Cerebras provider layer tests (fully hermetic — no network).

Covers:
- transport happy path (json_schema rung) and content extraction;
- reasoning-block (<think>) stripping;
- the response_format ladder (json_schema -> json_object -> plain);
- payment-required (402) as a permanent, non-retried error;
- empty-content rejection;
- provider opt-in wiring for Systems B and C;
- the Cerebras action-proposal adapter contract.
"""

import io
import json
import urllib.error

import pytest

from llm.api_retry import PermanentAPIError, RetryPolicy
from llm.cerebras_transport import (
    CerebrasResponseError,
    CerebrasTransport,
    strip_reasoning,
)
from llm.cerebras_action_proposal import (
    CerebrasActionProposalAdapter,
    CerebrasActionProposalResponseError,
)


FAST_POLICY = RetryPolicy(
    max_attempts=2, base_delay_seconds=0.001, max_delay_seconds=0.002
)


def _ok_response(text='{"answer": "READY"}'):
    return {
        "choices": [
            {"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
        ],
        "usage": {"total_tokens": 100},
    }


def make_transport(client, model="qwen-3.8-27b"):
    return CerebrasTransport(
        api_key="test-key",
        model=model,
        retry_policy=FAST_POLICY,
        client=client,
    )


# ---------------------------------------------------------------------------
# Happy path + content extraction
# ---------------------------------------------------------------------------


def test_json_schema_rung_success_and_modes_requested():
    requests = []

    def client(request):
        requests.append(request)
        return _ok_response()

    transport = make_transport(client)
    text = transport.generate("Return structured JSON.")

    assert json.loads(text) == {"answer": "READY"}
    # First rung: json_schema mode with the bounded provider schema.
    assert requests[0]["body"]["response_format"]["type"] == "json_schema"
    schema = requests[0]["body"]["response_format"]["json_schema"]["schema"]
    assert "LLMReasoningOutput" in json.dumps(schema) or "reasoning_id" in json.dumps(schema)


def test_think_blocks_are_stripped():
    def client(request):
        return _ok_response("<think>reasoning here</think>\n{\"answer\": \"READY\"}")

    transport = make_transport(client)
    text = transport.generate("Return structured JSON.")

    assert json.loads(text) == {"answer": "READY"}


def test_strip_reasoning_unit():
    assert strip_reasoning("<think>a</think>{\"x\": 1}") == '{"x": 1}'
    assert strip_reasoning('{"x": 1}') == '{"x": 1}'
    assert strip_reasoning("") == ""


# ---------------------------------------------------------------------------
# Response-format ladder
# ---------------------------------------------------------------------------


def _http_400(message: str) -> urllib.error.HTTPError:
    """A real 400 HTTPError so the transport's conversion path runs."""

    return urllib.error.HTTPError(
        url="https://api.cerebras.ai/v1/chat/completions",
        code=400,
        msg="Bad Request",
        hdrs=None,
        fp=io.BytesIO(json.dumps({"error": {"message": message}}).encode()),
    )


def test_ladder_steps_down_on_400():
    requests = []

    class Client:
        def __call__(self, request):
            requests.append(request)
            if len(requests) == 1:
                raise _http_400("response_format not supported")
            return _ok_response()

    transport = make_transport(Client())
    text = transport.generate("Return structured JSON.")

    assert json.loads(text) == {"answer": "READY"}
    assert requests[0]["body"]["response_format"]["type"] == "json_schema"
    assert requests[1]["body"]["response_format"]["type"] == "json_object"


def test_ladder_falls_through_to_plain():
    requests = []

    class Client:
        def __call__(self, request):
            requests.append(request)
            if len(requests) <= 2:
                raise _http_400("unsupported response_format")
            return _ok_response()

    transport = make_transport(Client())
    text = transport.generate("Return structured JSON.")

    assert json.loads(text) == {"answer": "READY"}
    assert "response_format" not in requests[2]["body"]


def test_all_modes_rejected_raises_api_error():
    from llm.cerebras_transport import CerebrasAPIError

    class Client:
        def __call__(self, request):
            raise _http_400("bad")

    transport = make_transport(Client())
    with pytest.raises(CerebrasAPIError):
        transport.generate("Return structured JSON.")

# ---------------------------------------------------------------------------
# Error classification (payment / transient / empty)
# ---------------------------------------------------------------------------


def test_payment_required_is_permanent_and_not_retried():
    attempts = []

    class Client:
        def __call__(self, request):
            attempts.append(1)
            raise RuntimeError(
                "402 payment_required: Payment required to access this "
                "resource. Visit your billing tab."
            )

    transport = make_transport(Client())
    with pytest.raises(PermanentAPIError, match="permanent API error"):
        transport.generate("Return structured JSON.")

    assert len(attempts) == 1


def test_transient_429_retried_then_recovers():
    attempts = []

    class Client:
        def __call__(self, request):
            attempts.append(1)
            if len(attempts) == 1:
                raise RuntimeError("429 rate limit exceeded. Please retry in 1s.")
            return _ok_response()

    transport = make_transport(Client())
    text = transport.generate("Return structured JSON.")

    assert json.loads(text) == {"answer": "READY"}
    assert len(attempts) == 2


def test_empty_content_is_rejected():
    class Client:
        def __call__(self, request):
            return {"choices": [{"message": {"content": ""}}]}

    transport = make_transport(Client())
    with pytest.raises(CerebrasResponseError):
        transport.generate("Return structured JSON.")


def test_missing_key_is_rejected_at_construction(monkeypatch):
    monkeypatch.delenv("CEREBRAS_API_KEY", raising=False)
    from llm.cerebras_transport import CerebrasConnectionError

    with pytest.raises(CerebrasConnectionError):
        CerebrasTransport(api_key=None)


# ---------------------------------------------------------------------------
# Provider opt-in wiring for Systems B and C
# ---------------------------------------------------------------------------


class StubTransport:
    """Provider-neutral transport stub returning a fixed decision JSON."""

    def __init__(self, decision="PASS"):
        self.decision = decision
        self.calls = []

    def generate(self, prompt):
        self.calls.append(prompt)
        return json.dumps(
            {
                "decision": self.decision,
                "applicable_clauses": ["3.6.2.2"],
                "required_parameters": ["Max"],
                "explanation": "stub",
            }
        )


def test_system_b_uses_injected_transport():
    from evaluation.system_b_standalone_llm import SystemBStandaloneLLM

    transport = StubTransport(decision="FAIL")
    system = SystemBStandaloneLLM(model="qwen-3.8-27b", transport=transport)

    result = system.evaluate_case(
        {
            "case_id": "CBR-B-001",
            "query": "Evaluate compliance.",
            "test_case": {
                "case_id": "CBR-B-001",
                "instrument": {"Max": 30.0},
                "test_data": {},
                "evidence": [],
            },
        }
    )

    assert result["predicted_decision"] == "FAIL"
    assert len(transport.calls) == 1
    assert result["llm_calls"] == 1


def test_system_c_uses_injected_transport():
    from evaluation.system_c_conventional_rag import SystemCConventionalRAG
    from test_m9_reasoning_control_loop import StubRetriever, RETRIEVE_UNITS

    transport = StubTransport(decision="PASS")
    system = SystemCConventionalRAG(
        retriever=StubRetriever(RETRIEVE_UNITS),
        model="qwen-3.8-27b",
        transport=transport,
    )

    result = system.evaluate_case(
        {
            "case_id": "CBR-C-001",
            "query": "Evaluate compliance.",
            "test_case": {
                "case_id": "CBR-C-001",
                "instrument": {"Max": 30.0},
                "test_data": {},
                "evidence": [],
            },
        }
    )

    assert result["predicted_decision"] == "PASS"
    assert len(transport.calls) == 1


# ---------------------------------------------------------------------------
# Action proposal adapter
# ---------------------------------------------------------------------------


class StubProposalTransport:
    def __init__(self, payload_text):
        self.payload_text = payload_text
        self.calls = []

    def generate(self, prompt, response_schema=None):
        self.calls.append((prompt, response_schema))
        return self.payload_text


def test_action_proposal_round_trip():
    transport = StubProposalTransport(
        json.dumps(
            {
                "action_type": "retrieve",
                "reason": "Initial regulatory context required",
                "query": "OIML support load requirement",
                "confidence": 0.8,
            }
        )
    )
    adapter = CerebrasActionProposalAdapter(
        api_key="test-key", transport=transport
    )

    proposal = adapter.propose(
        query="Evaluate support load",
        unresolved_items=[],
        current_context=[],
        current_status="reasoning",
    )

    action = proposal.to_agent_action()
    assert action.action_type.value == "retrieve"
    assert action.query == "OIML support load requirement"


def test_action_proposal_rejects_garbage():
    transport = StubProposalTransport("this is not json")
    adapter = CerebrasActionProposalAdapter(
        api_key="test-key", transport=transport
    )

    with pytest.raises(CerebrasActionProposalResponseError):
        adapter.propose(
            query="q",
            unresolved_items=[],
            current_context=[],
            current_status="reasoning",
        )


def test_action_proposal_tolerates_think_prefix_and_fence():
    transport = StubProposalTransport(
        "<think>planning...</think>\n```json\n"
        + json.dumps(
            {
                "action_type": "reason",
                "reason": "Context sufficient",
                "confidence": 0.9,
            }
        )
        + "\n```"
    )
    adapter = CerebrasActionProposalAdapter(
        api_key="test-key", transport=transport
    )

    proposal = adapter.propose(
        query="q", unresolved_items=[], current_context=[], current_status="reasoning"
    )
    assert proposal.to_agent_action().action_type.value == "reason"
