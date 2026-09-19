from __future__ import annotations

import json

import pytest

from llm.ollama_transport import (
    OllamaAPIError,
    OllamaConnectionError,
    OllamaResponseError,
    OllamaTransport,
)


class FakeResponse:
    def __init__(self, payload: dict):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def read(self) -> bytes:
        return json.dumps(self.payload).encode("utf-8")


def test_transport_builds_structured_output_request():
    captured = {}

    def requester(request, timeout):
        captured["request"] = request
        captured["timeout"] = timeout

        return FakeResponse(
            {
                "message": {
                    "role": "assistant",
                    "content": '{"reasoning_id":"test"}',
                }
            }
        )

    transport = OllamaTransport(
        model="gemma4:12b",
        temperature=0.0,
        requester=requester,
    )

    result = transport.generate("Return a reasoning object.")

    assert result == '{"reasoning_id":"test"}'

    request = captured["request"]

    assert request.full_url == "http://localhost:11434/api/chat"
    assert request.method == "POST"
    assert captured["timeout"] == 300.0

    payload = json.loads(request.data.decode("utf-8"))

    assert payload["model"] == "gemma4:12b"
    assert payload["stream"] is False
    assert payload["options"]["temperature"] == 0.0

    assert payload["messages"] == [
        {
            "role": "user",
            "content": "Return a reasoning object.",
        }
    ]

    assert payload["format"]["type"] == "object"
    assert "properties" in payload["format"]


def test_transport_uses_custom_configuration():
    captured = {}

    def requester(request, timeout):
        captured["request"] = request
        captured["timeout"] = timeout

        return FakeResponse(
            {
                "message": {
                    "role": "assistant",
                    "content": '{"status":"READY"}',
                }
            }
        )

    transport = OllamaTransport(
        model="gemma4:12b",
        base_url="http://127.0.0.1:11434/",
        timeout=42.0,
        temperature=0.2,
        keep_alive="10m",
        requester=requester,
    )

    transport.generate("test")

    assert transport.endpoint == "http://127.0.0.1:11434/api/chat"

    payload = json.loads(
        captured["request"].data.decode("utf-8")
    )

    assert payload["model"] == "gemma4:12b"
    assert payload["options"]["temperature"] == 0.2
    assert payload["keep_alive"] == "10m"
    assert captured["timeout"] == 42.0


def test_empty_prompt_is_rejected():
    transport = OllamaTransport(
        requester=lambda *args, **kwargs: None
    )

    with pytest.raises(ValueError):
        transport.generate("")


def test_empty_model_is_rejected():
    with pytest.raises(ValueError):
        OllamaTransport(
            model="",
            requester=lambda *args, **kwargs: None,
        )


def test_http_error_is_converted_to_ollama_api_error(monkeypatch):
    from urllib.error import HTTPError

    def requester(request, timeout):
        raise HTTPError(
            request.full_url,
            500,
            "Internal Server Error",
            hdrs=None,
            fp=None,
        )

    transport = OllamaTransport(
        requester=requester
    )

    with pytest.raises(OllamaAPIError):
        transport.generate("test")


def test_connection_error_is_converted(monkeypatch):
    from urllib.error import URLError

    def requester(request, timeout):
        raise URLError("connection refused")

    transport = OllamaTransport(
        requester=requester
    )

    with pytest.raises(OllamaConnectionError):
        transport.generate("test")


def test_invalid_json_response_is_rejected():
    class InvalidResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

        def read(self):
            return b"not json"

    def requester(request, timeout):
        return InvalidResponse()

    transport = OllamaTransport(
        requester=requester
    )

    with pytest.raises(OllamaResponseError):
        transport.generate("test")


def test_missing_message_is_rejected():
    def requester(request, timeout):
        return FakeResponse(
            {
                "model": "gemma4:12b",
                "done": True,
            }
        )

    transport = OllamaTransport(
        requester=requester
    )

    with pytest.raises(OllamaResponseError):
        transport.generate("test")


def test_missing_content_is_rejected():
    def requester(request, timeout):
        return FakeResponse(
            {
                "message": {
                    "role": "assistant",
                }
            }
        )

    transport = OllamaTransport(
        requester=requester
    )

    with pytest.raises(OllamaResponseError):
        transport.generate("test")


def test_empty_content_is_rejected():
    def requester(request, timeout):
        return FakeResponse(
            {
                "message": {
                    "role": "assistant",
                    "content": "",
                }
            }
        )

    transport = OllamaTransport(
        requester=requester
    )

    with pytest.raises(OllamaResponseError):
        transport.generate("test")


def test_api_error_inside_success_response_is_rejected():
    def requester(request, timeout):
        return FakeResponse(
            {
                "error": "model not found",
            }
        )

    transport = OllamaTransport(
        requester=requester
    )

    with pytest.raises(OllamaAPIError):
        transport.generate("test")


def test_non_object_response_is_rejected():
    class ListResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

        def read(self):
            return b"[]"

    def requester(request, timeout):
        return ListResponse()

    transport = OllamaTransport(
        requester=requester
    )

    with pytest.raises(OllamaResponseError):
        transport.generate("test")