from __future__ import annotations

from types import SimpleNamespace

import pytest

from llm.gemini_transport import (
    GeminiAPIError,
    GeminiResponseError,
    GeminiTransport,
    build_gemini_schema,
)


class FakeModels:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)

        if self.error is not None:
            raise self.error

        return self.response


class FakeClient:
    def __init__(self, response=None, error=None):
        self.models = FakeModels(
            response=response,
            error=error,
        )


def make_response(text: str):
    return SimpleNamespace(text=text)


def test_generate_returns_response_text():
    client = FakeClient(
        response=make_response('{"answer":"READY"}')
    )

    transport = GeminiTransport(
        model="gemini-3.5-flash-lite",
        temperature=0.0,
        client=client,
    )

    result = transport.generate("Return structured JSON.")

    assert result == '{"answer":"READY"}'


def test_generate_uses_expected_model():
    client = FakeClient(
        response=make_response('{"answer":"READY"}')
    )

    transport = GeminiTransport(
        model="gemini-3.5-flash-lite",
        client=client,
    )

    transport.generate("Return structured JSON.")

    call = client.models.calls[0]

    assert call["model"] == "gemini-3.5-flash-lite"


def test_generate_uses_requested_temperature():
    client = FakeClient(
        response=make_response('{"answer":"READY"}')
    )

    transport = GeminiTransport(
        temperature=0.0,
        client=client,
    )

    transport.generate("Return structured JSON.")

    config = client.models.calls[0]["config"]

    assert config.temperature == 0.0


def test_generate_requests_json_response():
    client = FakeClient(
        response=make_response('{"answer":"READY"}')
    )

    transport = GeminiTransport(client=client)

    transport.generate("Return structured JSON.")

    config = client.models.calls[0]["config"]

    assert config.response_mime_type == "application/json"


def test_generate_uses_gemini_compatible_schema():
    client = FakeClient(
        response=make_response('{"answer":"READY"}')
    )

    transport = GeminiTransport(client=client)

    transport.generate("Return structured JSON.")

    config = client.models.calls[0]["config"]

    assert isinstance(config.response_schema, dict)


def test_gemini_schema_does_not_contain_additional_properties():
    schema = build_gemini_schema()

    def assert_no_additional_properties(value):
        if isinstance(value, dict):
            assert "additionalProperties" not in value

            for child in value.values():
                assert_no_additional_properties(child)

        elif isinstance(value, list):
            for child in value:
                assert_no_additional_properties(child)

    assert_no_additional_properties(schema)


def test_gemini_schema_retains_top_level_structure():
    schema = build_gemini_schema()

    assert schema["type"] == "object"
    assert "properties" in schema
    assert "reasoning_id" in schema["properties"]
    assert "status" in schema["properties"]
    assert "requirements" in schema["properties"]
    assert "unresolved_items" in schema["properties"]


def test_empty_response_raises():
    client = FakeClient(
        response=make_response("")
    )

    transport = GeminiTransport(client=client)

    with pytest.raises(GeminiResponseError):
        transport.generate("Return structured JSON.")


def test_whitespace_response_raises():
    client = FakeClient(
        response=make_response("   ")
    )

    transport = GeminiTransport(client=client)

    with pytest.raises(GeminiResponseError):
        transport.generate("Return structured JSON.")


def test_api_error_is_wrapped():
    client = FakeClient(
        error=RuntimeError("API failure")
    )

    transport = GeminiTransport(client=client)

    # M9: unknown/non-retryable API errors are never retried and
    # surface as the typed llm.api_retry.PermanentAPIError so the
    # experiment runner can record the failure and terminate cleanly.
    from llm.api_retry import PermanentAPIError

    with pytest.raises(PermanentAPIError, match="permanent API error"):
        transport.generate("Return structured JSON.")


def test_empty_prompt_is_rejected():
    client = FakeClient(
        response=make_response('{"answer":"READY"}')
    )

    transport = GeminiTransport(client=client)

    with pytest.raises(ValueError):
        transport.generate("")


def test_non_string_prompt_is_rejected():
    client = FakeClient(
        response=make_response('{"answer":"READY"}')
    )

    transport = GeminiTransport(client=client)

    with pytest.raises(TypeError):
        transport.generate(None)


def test_fallback_candidate_text_extraction():
    response = SimpleNamespace(
        text=None,
        candidates=[
            SimpleNamespace(
                content=SimpleNamespace(
                    parts=[
                        SimpleNamespace(text='{"answer":"READY"}')
                    ]
                )
            )
        ],
    )

    client = FakeClient(response=response)

    transport = GeminiTransport(client=client)

    result = transport.generate("Return structured JSON.")

    assert result == '{"answer":"READY"}'


def test_multiple_parts_are_concatenated():
    response = SimpleNamespace(
        text=None,
        candidates=[
            SimpleNamespace(
                content=SimpleNamespace(
                    parts=[
                        SimpleNamespace(text='{"answer":'),
                        SimpleNamespace(text='"READY"}'),
                    ]
                )
            )
        ],
    )

    client = FakeClient(response=response)

    transport = GeminiTransport(client=client)

    result = transport.generate("Return structured JSON.")

    assert result == '{"answer":"READY"}'