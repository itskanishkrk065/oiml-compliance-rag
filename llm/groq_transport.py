from __future__ import annotations

"""
Groq LLM transport (OpenAI-compatible endpoint).

Thin provider specialization of the shared OpenAI-compatible transport
core (llm.openai_compat_transport):

    endpoint: https://api.groq.com/openai/v1/chat/completions
    auth:     Bearer GROQ_API_KEY

All transport behavior (structured-output ladder json_schema ->
json_object -> plain, <think> reasoning stripping, bounded retry
policy, typed error propagation) lives in the shared, tested core.
"""

from llm.openai_compat_transport import (
    OpenAICompatAPIError,
    OpenAICompatConnectionError,
    OpenAICompatResponseError,
    OpenAICompatTransport,
    OpenAICompatTransportError,
    OpenAICompatHTTPError,
    build_openai_compat_schema,
    strip_reasoning,
)


DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
DEFAULT_GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_TEMPERATURE = 0.0


# Provider-friendly aliases.
GroqTransportError = OpenAICompatTransportError
GroqConnectionError = OpenAICompatConnectionError
GroqAPIError = OpenAICompatAPIError
GroqResponseError = OpenAICompatResponseError


class GroqTransport(OpenAICompatTransport):
    """
    Groq transport (OpenAI-compatible chat completions).

    Public contract (provider-neutral):

        generate(prompt: str) -> str
    """

    provider_name = "groq"

    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_GROQ_MODEL,
        temperature: float = DEFAULT_TEMPERATURE,
        api_url: str = DEFAULT_GROQ_URL,
        timeout_seconds: float = 120.0,
        max_completion_tokens: int = 8192,
        client=None,
        retry_policy=None,
    ) -> None:
        super().__init__(
            api_key=api_key,
            model=model,
            temperature=temperature,
            api_url=api_url,
            timeout_seconds=timeout_seconds,
            max_completion_tokens=max_completion_tokens,
            client=client,
            retry_policy=retry_policy,
            key_env_var="GROQ_API_KEY",
        )


build_groq_schema = build_openai_compat_schema


__all__ = [
    "GroqTransport",
    "GroqTransportError",
    "GroqConnectionError",
    "GroqAPIError",
    "GroqResponseError",
    "GroqHTTPError",
    "build_groq_schema",
    "strip_reasoning",
    "DEFAULT_GROQ_MODEL",
]
