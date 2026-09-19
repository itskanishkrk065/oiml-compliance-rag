from __future__ import annotations

"""
Cerebras LLM transport (provider-specific, OpenAI-compatible).

Implements the provider-neutral LLMTransport contract:

    generate(prompt: str) -> str

Endpoint:
    POST https://api.cerebras.ai/v1/chat/completions

Structured output strategy (robustness ladder):
    1. response_format = json_schema  (strict structured output)
    2. response_format = json_object  (JSON mode)      -- on 400
    3. plain generation                                -- on 400

The returned text is always validated downstream by the
ReasoningAdapter (Pydantic) and the canonicalizer, so a weaker
ladder rung never bypasses M5.7/M7/M3.

Reasoning-model hygiene: some Cerebras models return chain-of-thought
prefixed with <think>...</think>; it is stripped deterministically
before returning content.

All calls run under the shared bounded retry policy
(llm.api_retry). Payment-required and authorization errors are
classified as permanent (recorded, never retried).
"""

import json
import re
import urllib.error
import urllib.request
from typing import Any

from llm.api_retry import (
    PermanentAPIError,
    RetryPolicy,
    execute_with_retry,
)
from llm.llm_reasoning_schema import LLMReasoningOutput


DEFAULT_CEREBRAS_MODEL = "qwen-3.8-27b"
DEFAULT_CEREBRAS_URL = "https://api.cerebras.ai/v1/chat/completions"
DEFAULT_TEMPERATURE = 0.0

_THINK_PATTERN = re.compile(r"<think>.*?</think>", re.DOTALL)


class CerebrasTransportError(RuntimeError):
    """Base error for Cerebras transport failures."""


class CerebrasConnectionError(CerebrasTransportError):
    """Raised when the Cerebras API cannot be reached."""


class CerebrasAPIError(CerebrasTransportError):
    """Raised when the Cerebras API returns a non-retryable error."""


class CerebrasResponseError(CerebrasTransportError):
    """Raised when Cerebras returns an unusable response."""


def build_cerebras_schema() -> dict[str, Any]:
    """
    Build the provider-facing JSON schema for structured output.

    Reuses the bounded, non-recursive provider schema from
    LLMReasoningOutput.json_schema_for_llm() (the same representation
    used for Gemini), keeping a single source of truth for the
    provider-facing contract.
    """

    return LLMReasoningOutput.json_schema_for_llm()


def strip_reasoning(text: str) -> str:
    """
    Deterministically strip chain-of-thought blocks that some
    reasoning models prepend to the final content.
    """

    if not text:
        return text
    return _THINK_PATTERN.sub("", text).strip()


class CerebrasTransport:
    """
    Cerebras transport (OpenAI-compatible chat completions).

    Public contract (provider-neutral):

        generate(prompt: str) -> str
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_CEREBRAS_MODEL,
        temperature: float = DEFAULT_TEMPERATURE,
        api_url: str = DEFAULT_CEREBRAS_URL,
        timeout_seconds: float = 120.0,
        max_completion_tokens: int = 8192,
        client: Any | None = None,
        retry_policy: RetryPolicy | None = None,
    ) -> None:
        import os

        self.model = model
        self.temperature = temperature
        self.api_url = api_url
        self.timeout_seconds = timeout_seconds
        self.max_completion_tokens = max_completion_tokens
        self.retry_policy = (
            retry_policy if retry_policy is not None else RetryPolicy()
        )

        self.api_key = api_key if api_key is not None else os.getenv("CEREBRAS_API_KEY")
        if not self.api_key:
            raise CerebrasConnectionError(
                "Cerebras API key is required (pass api_key or set "
                "CEREBRAS_API_KEY)."
            )

        # Injectable HTTP callable for deterministic tests:
        #   client(request_dict) -> response_dict
        self._client = client

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(self, prompt: str) -> str:
        """
        Generate one structured reasoning response.

        Typed llm.api_retry errors (quota exhaustion, permanent API
        errors, exhausted retry budgets) propagate unchanged for clean
        experiment termination.
        """

        if not isinstance(prompt, str):
            raise TypeError("prompt must be a string")
        if not prompt.strip():
            raise ValueError("prompt must not be empty")

        last_unsupported_error: Exception | None = None

        for mode in ("json_schema", "json_object", "plain"):
            payload = self._build_request(prompt, mode)

            try:
                response = execute_with_retry(
                    lambda p=payload: self._post(p),
                    self.retry_policy,
                    description=f"Cerebras transport ({self.model}, {mode})",
                )
            except _UnsupportedResponseFormatError as exc:
                # 400 on the response format: step down the ladder.
                last_unsupported_error = exc
                continue
            text = self._extract_content(response)

            if not text:
                raise CerebrasResponseError(
                    "Cerebras returned an empty response content."
                )

            return text

        raise CerebrasAPIError(
            "Cerebras rejected all response_format modes."
        ) from last_unsupported_error

    # ------------------------------------------------------------------
    # Request building
    # ------------------------------------------------------------------

    def _build_request(self, prompt: str, mode: str) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            "temperature": self.temperature,
            "max_completion_tokens": self.max_completion_tokens,
        }

        if mode == "json_schema":
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "LLMReasoningOutput",
                    "strict": False,
                    "schema": build_cerebras_schema(),
                },
            }
        elif mode == "json_object":
            body["response_format"] = {"type": "json_object"}

        return {
            "url": self.api_url,
            "headers": {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            "body": body,
        }

    # ------------------------------------------------------------------
    # HTTP + response handling
    # ------------------------------------------------------------------

    def _post(self, request: dict[str, Any]) -> dict[str, Any]:
        """
        Execute one HTTP request. Raises _UnsupportedResponseFormatError
        for 400 responses so the format ladder can step down; other
        errors classify through the shared retry policy.
        """

        try:
            if self._client is not None:
                return self._client(request)

            data = json.dumps(request["body"]).encode("utf-8")
            req = urllib.request.Request(
                request["url"],
                data=data,
                headers=request["headers"],
                method="POST",
            )

            with urllib.request.urlopen(
                req, timeout=self.timeout_seconds
            ) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                pass

            if exc.code == 400:
                raise _UnsupportedResponseFormatError(
                    f"400 Bad Request: {body[:500]}"
                ) from exc

            # Let the shared retry policy classify (429/5xx transient,
            # 402/401/404 permanent, etc.).
            raise CerebrasHTTPError(
                f"HTTP {exc.code}: {body[:500]}"
            ) from exc
        except urllib.error.URLError as exc:
            raise CerebrasConnectionError(
                f"Cerebras connection failed: {exc}"
            ) from exc

    @staticmethod
    def _extract_content(response: dict[str, Any]) -> str:
        """
        Extract the generated text from an OpenAI-compatible response,
        stripping reasoning blocks when present.
        """

        choices = response.get("choices") or []
        if not choices:
            return ""

        message = choices[0].get("message") or {}
        content = message.get("content") or ""
        reasoning = message.get("reasoning") or ""

        # Prefer content; if a model returned ONLY reasoning, fail
        # explicitly (empty string handled by caller).
        text = content if isinstance(content, str) else str(content)
        if not text.strip() and isinstance(reasoning, str):
            # Some reasoning models put the final answer inside the
            # reasoning channel; the downstream Pydantic validation
            # will reject it if it is not valid JSON — no silent
            # acceptance.
            text = reasoning

        return strip_reasoning(text)


class _UnsupportedResponseFormatError(PermanentAPIError):
    """
    Internal ladder signal: 400 on response_format.

    Subclasses PermanentAPIError so the shared retry policy propagates
    it immediately (no retries); the transport's format ladder catches
    it and steps down instead of failing.
    """


class CerebrasHTTPError(RuntimeError):
    """HTTP error from Cerebras; classified by the shared retry policy."""


__all__ = [
    "CerebrasTransport",
    "CerebrasTransportError",
    "CerebrasConnectionError",
    "CerebrasAPIError",
    "CerebrasResponseError",
    "CerebrasHTTPError",
    "build_cerebras_schema",
    "strip_reasoning",
    "DEFAULT_CEREBRAS_MODEL",
]
