from __future__ import annotations

"""
Cerebras LLM transport (OpenAI-compatible endpoint).

Thin provider specialization of the shared OpenAI-compatible transport
core (llm.openai_compat_transport): endpoint URL, default model, key
environment variable, and provider naming. All transport behavior
(structured-output ladder, reasoning stripping, bounded retry policy,
typed error propagation) lives in the shared, tested core.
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


DEFAULT_CEREBRAS_MODEL = "qwen-3.8-27b"
DEFAULT_CEREBRAS_URL = "https://api.cerebras.ai/v1/chat/completions"
DEFAULT_TEMPERATURE = 0.0


# Backwards-compatible aliases (existing tests / runner import these).
CerebrasTransportError = OpenAICompatTransportError
CerebrasConnectionError = OpenAICompatConnectionError
CerebrasAPIError = OpenAICompatAPIError
CerebrasResponseError = OpenAICompatResponseError


class CerebrasTransport(OpenAICompatTransport):
    """
    Cerebras transport (OpenAI-compatible chat completions).

    Public contract (provider-neutral):

        generate(prompt: str) -> str
    """

    provider_name = "cerebras"

    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_CEREBRAS_MODEL,
        temperature: float = DEFAULT_TEMPERATURE,
        api_url: str = DEFAULT_CEREBRAS_URL,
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
            key_env_var="CEREBRAS_API_KEY",
        )


build_cerebras_schema = build_openai_compat_schema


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
