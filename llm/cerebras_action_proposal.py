from __future__ import annotations

"""
Cerebras-backed action proposal adapter (M6).

Mirrors the GeminiActionProposalAdapter contract exactly so System D
can swap providers without any change to its orchestration:

    propose(query=..., unresolved_items=..., current_context=...,
            current_status=...) -> LLMActionProposal

Architectural boundary (unchanged): the LLM only PROPOSES the next
action; conversion to AgentAction and legality checking remain
deterministic (ActionValidator / ActionExecutor).

The prompt and provider-neutral schema builders are reused verbatim
from llm.gemini_action_proposal — they are provider-neutral; only the
transport differs.
"""

import json
from typing import Any, Optional

from agent.action_proposal import ActionProposalParseError, LLMActionProposal
from llm.api_retry import APIRetryError, RetryPolicy
from llm.cerebras_transport import (
    CerebrasTransport,
    strip_reasoning,
)
from llm.gemini_action_proposal import (
    build_action_proposal_prompt,
    build_action_proposal_schema,
)

class CerebrasActionProposalError(RuntimeError):
    """Base error for Cerebras action proposals."""


class CerebrasActionProposalResponseError(
    CerebrasActionProposalError
):
    """Raised when Cerebras returns an invalid action proposal."""


class CerebrasActionProposalAdapter:
    """
    Cerebras-backed action proposal generator.

    Provider-specific only at the transport boundary; conversion into
    AgentAction remains deterministic.
    """

    def __init__(
        self,
        *,
        model: str = "qwen-3.8-27b",
        api_key: Optional[str] = None,
        transport: Optional[CerebrasTransport] = None,
        retry_policy: Optional[RetryPolicy] = None,
    ) -> None:
        self.model = model
        self.retry_policy = (
            retry_policy if retry_policy is not None else RetryPolicy()
        )
        self._transport = transport if transport is not None else CerebrasTransport(
            api_key=api_key,
            model=model,
            retry_policy=self.retry_policy,
        )

    def propose(
        self,
        *,
        query: str,
        unresolved_items: list[Any],
        current_context: list[Any],
        current_status: str,
    ) -> LLMActionProposal:
        prompt = build_action_proposal_prompt(
            query=query,
            unresolved_items=unresolved_items,
            current_context=current_context,
            current_status=current_status,
        )

        response_text = self._transport.generate(
            prompt,
            response_schema=build_action_proposal_schema(),
        )

        payload = self._extract_payload(response_text)

        try:
            return LLMActionProposal.from_dict(payload)
        except ActionProposalParseError as exc:
            raise CerebrasActionProposalResponseError(
                "Cerebras returned an invalid action proposal."
            ) from exc

    @staticmethod
    def _extract_payload(response_text: Any) -> dict[str, Any]:
        if isinstance(response_text, dict):
            return response_text

        if isinstance(response_text, str):
            text = strip_reasoning(response_text).strip()

            # Tolerate fenced JSON blocks (defensive; json_object/json
            # schema modes normally return bare JSON).
            if text.startswith("```"):
                lines = text.splitlines()
                if len(lines) >= 3 and lines[-1].strip() == "```":
                    first = lines[0].strip().lower()
                    if first in {"```json", "```"}:
                        text = "\n".join(lines[1:-1]).strip()

            try:
                payload = json.loads(text)
            except json.JSONDecodeError as exc:
                raise CerebrasActionProposalResponseError(
                    "Cerebras returned non-JSON action proposal."
                ) from exc
            if isinstance(payload, dict):
                return payload

        raise CerebrasActionProposalResponseError(
            "Cerebras returned an unusable action proposal payload."
        )


__all__ = [
    "CerebrasActionProposalAdapter",
    "CerebrasActionProposalError",
    "CerebrasActionProposalResponseError",
]
