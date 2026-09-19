from __future__ import annotations

import json
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from scripts.reasoning_schema import ReasoningOutput


class OllamaTransportError(RuntimeError):
    """Base exception for Ollama transport failures."""


class OllamaConnectionError(OllamaTransportError):
    """Raised when the Ollama server cannot be reached."""


class OllamaAPIError(OllamaTransportError):
    """Raised when Ollama returns an API-level error."""


class OllamaResponseError(OllamaTransportError):
    """Raised when Ollama returns an unexpected response."""


class OllamaTransport:
    """
    Provider transport for the local Ollama HTTP API.

    This class implements the provider-neutral interface expected by
    ReasoningAdapter:

        generate(prompt: str) -> str

    Ollama-specific behavior stays isolated here.

    Structured output is enforced using the canonical M5
    ReasoningOutput Pydantic schema.
    """

    DEFAULT_BASE_URL = "http://localhost:11434"
    DEFAULT_TIMEOUT = 300.0
    DEFAULT_TEMPERATURE = 0.0

    def __init__(
        self,
        model: str = "gemma4:12b",
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = DEFAULT_TIMEOUT,
        temperature: float = DEFAULT_TEMPERATURE,
        keep_alive: str | int | None = "5m",
        requester: Callable[..., Any] | None = None,
    ) -> None:
        if not model.strip():
            raise ValueError("model must not be empty.")

        if not base_url.strip():
            raise ValueError("base_url must not be empty.")

        if timeout <= 0:
            raise ValueError("timeout must be greater than zero.")

        if not 0.0 <= temperature:
            raise ValueError("temperature must be greater than or equal to zero.")

        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.temperature = temperature
        self.keep_alive = keep_alive

        # Injectable for deterministic unit testing.
        self._requester = requester or urlopen

    @property
    def endpoint(self) -> str:
        """Return the Ollama chat endpoint."""
        return f"{self.base_url}/api/chat"

    def _build_payload(self, prompt: str) -> dict[str, Any]:
        """
        Build the Ollama /api/chat request.

        The response format is the canonical M5 ReasoningOutput schema.
        This is intentionally generated from the Pydantic model rather
        than maintained as a second hand-written schema.
        """

        if not prompt.strip():
            raise ValueError("prompt must not be empty.")

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            "stream": False,
            "format": ReasoningOutput.model_json_schema(),
            "options": {
                "temperature": self.temperature,
            },
        }

        if self.keep_alive is not None:
            payload["keep_alive"] = self.keep_alive

        return payload

    def generate(self, prompt: str) -> str:
        """
        Send a reasoning prompt to Ollama and return the raw JSON string.

        ReasoningAdapter is responsible for parsing and validating this
        string into ReasoningOutput.
        """

        payload = self._build_payload(prompt)

        request = Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST",
        )

        try:
            with self._requester(
                request,
                timeout=self.timeout,
            ) as response:
                raw_response = response.read()

        except HTTPError as exc:
            try:
                error_body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                error_body = ""

            message = (
                f"Ollama HTTP error {exc.code}: "
                f"{error_body.strip() or exc.reason}"
            )

            raise OllamaAPIError(message) from exc

        except URLError as exc:
            raise OllamaConnectionError(
                f"Could not connect to Ollama at {self.base_url}: {exc.reason}"
            ) from exc

        except TimeoutError as exc:
            raise OllamaConnectionError(
                f"Timed out while connecting to Ollama at {self.base_url}."
            ) from exc

        except OSError as exc:
            raise OllamaConnectionError(
                f"Could not communicate with Ollama at {self.base_url}: {exc}"
            ) from exc

        try:
            response_data = json.loads(
                raw_response.decode("utf-8")
            )
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise OllamaResponseError(
                "Ollama returned a response that was not valid JSON."
            ) from exc

        if not isinstance(response_data, dict):
            raise OllamaResponseError(
                "Ollama response must be a JSON object."
            )

        if "error" in response_data:
            raise OllamaAPIError(
                f"Ollama returned an error: {response_data['error']}"
            )

        message = response_data.get("message")

        if not isinstance(message, dict):
            raise OllamaResponseError(
                "Ollama response is missing the 'message' object."
            )

        content = message.get("content")

        if not isinstance(content, str):
            raise OllamaResponseError(
                "Ollama response is missing string message content."
            )

        if not content.strip():
            raise OllamaResponseError(
                "Ollama returned an empty response."
            )

        return content


__all__ = [
    "OllamaTransport",
    "OllamaTransportError",
    "OllamaConnectionError",
    "OllamaAPIError",
    "OllamaResponseError",
]