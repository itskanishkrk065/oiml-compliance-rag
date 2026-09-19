from __future__ import annotations

from typing import Any

from google import genai
from google.genai import types

from llm.api_retry import RetryPolicy, execute_with_retry
from llm.llm_reasoning_schema import LLMReasoningOutput


DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_TEMPERATURE = 0.0


class GeminiTransportError(RuntimeError):
    """Base error for Gemini transport failures."""


class GeminiConnectionError(GeminiTransportError):
    """Raised when the Gemini client cannot be initialized."""


class GeminiAPIError(GeminiTransportError):
    """Raised when the Gemini API request fails."""


class GeminiResponseError(GeminiTransportError):
    """Raised when Gemini returns an unusable response."""


def build_gemini_schema() -> dict[str, Any]:
    """
    Build the provider-facing JSON schema used by Gemini.

    The runtime LLMReasoningOutput model intentionally remains expressive
    and recursive because the canonicalizer and M5 tests need to represent
    nested expressions.

    Gemini structured output cannot safely consume that recursive schema.

    Therefore LLMReasoningOutput.json_schema_for_llm() provides a bounded,
    non-recursive provider-facing representation.

    This function then performs the remaining Gemini-specific sanitization,
    such as removing additionalProperties.
    """

    # IMPORTANT:
    #
    # Do NOT call:
    #
    #     LLMReasoningOutput.model_json_schema()
    #
    # That exposes the recursive LLMExpression definition directly to
    # Gemini and causes:
    #
    #     Recursion error - cyclic reference detected
    #
    # The provider-facing schema is deliberately obtained through the
    # dedicated adapter method.
    schema = LLMReasoningOutput.json_schema_for_llm()

    def sanitize(value: Any) -> Any:
        """
        Remove provider-incompatible schema fields recursively.

        Gemini Developer API currently rejects additionalProperties in
        structured-output schemas.
        """

        if isinstance(value, dict):
            return {
                key: sanitize(item)
                for key, item in value.items()
                if key != "additionalProperties"
            }

        if isinstance(value, list):
            return [sanitize(item) for item in value]

        return value

    sanitized = sanitize(schema)

    if not isinstance(sanitized, dict):
        raise TypeError("Generated Gemini schema must be a dictionary.")

    return sanitized


class GeminiTransport:
    """
    Provider-specific Gemini transport.

    Public contract:

        generate(prompt: str) -> str

    The provider-neutral ReasoningAdapter does not need to know anything
    about Gemini-specific schema limitations.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        temperature: float = DEFAULT_TEMPERATURE,
        client: Any | None = None,
        retry_policy: RetryPolicy | None = None,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.retry_policy = (
            retry_policy if retry_policy is not None else RetryPolicy()
        )
        # Retained for parity with the other transports (in-memory only;
        # never serialized or logged).
        self.api_key = api_key

        if client is not None:
            self._client = client
        else:
            try:
                if api_key is None:
                    self._client = genai.Client()
                else:
                    self._client = genai.Client(api_key=api_key)
            except Exception as exc:
                raise GeminiConnectionError(
                    f"Failed to initialize Gemini client: {exc}"
                ) from exc

    def generate(self, prompt: str) -> str:
        """
        Generate a structured LLM reasoning response.

        Gemini-specific schema adaptation happens internally so the
        ReasoningAdapter remains provider-neutral.

        M9: all API calls run under the bounded, configurable retry
        policy (llm.api_retry). Typed llm.api_retry errors
        (QuotaExhaustedError, PermanentAPIError,
        RetryBudgetExhaustedError) propagate unchanged so callers can
        terminate the experiment cleanly; there is no unbounded retry
        path.
        """

        if not isinstance(prompt, str):
            raise TypeError("prompt must be a string")

        if not prompt.strip():
            raise ValueError("prompt must not be empty")

        schema = build_gemini_schema()

        def _call() -> Any:
            return self._client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=self.temperature,
                    response_mime_type="application/json",
                    response_schema=schema,
                ),
            )

        try:
            response = execute_with_retry(
                _call,
                self.retry_policy,
                description=f"Gemini transport ({self.model})",
            )
        except Exception as exc:
            # llm.api_retry typed errors propagate unchanged for clean
            # experiment termination.
            from llm.api_retry import APIRetryError

            if isinstance(exc, APIRetryError):
                raise
            raise GeminiAPIError(
                f"Gemini API request failed: {exc}"
            ) from exc

        text = self._extract_text(response)

        if not text:
            raise GeminiResponseError(
                "Gemini returned an empty response."
            )

        return text

    @staticmethod
    def _extract_text(response: Any) -> str:
        """
        Extract generated text from a Gemini response.

        ``response.text`` is the normal SDK interface. The fallback supports
        mocked responses and lower-level candidate/content/part structures.
        """

        text = getattr(response, "text", None)

        if isinstance(text, str) and text.strip():
            return text.strip()

        candidates = getattr(response, "candidates", None)

        if not candidates:
            return ""

        for candidate in candidates:
            content = getattr(candidate, "content", None)

            if content is None:
                continue

            parts = getattr(content, "parts", None)

            if not parts:
                continue

            collected: list[str] = []

            for part in parts:
                part_text = getattr(part, "text", None)

                if isinstance(part_text, str):
                    collected.append(part_text)

            result = "".join(collected).strip()

            if result:
                return result

        return ""


__all__ = [
    "GeminiTransport",
    "GeminiTransportError",
    "GeminiConnectionError",
    "GeminiAPIError",
    "GeminiResponseError",
    "build_gemini_schema",
]