"""
M6.14.5 - Gemini Agent Action Proposal Adapter

Provider-specific adapter that asks Gemini to propose the next agent
action after regulatory reasoning has identified unresolved information.

Architectural boundary:

    Gemini
       ↓
    structured JSON
       ↓
    LLMActionProposal
       ↓
    AgentAction
       ↓
    deterministic ActionValidator
       ↓
    ActionExecutor

Gemini never executes an action and never determines whether the action
is legal in the current AgentState.
"""

from __future__ import annotations
import os
from typing import Any, Optional, Protocol

from agent.action_proposal import (
    ActionProposalParseError,
    LLMActionProposal,
)
from llm.api_retry import APIRetryError, RetryPolicy, execute_with_retry


DEFAULT_GEMINI_ACTION_MODEL = "gemini-3.5-flash-lite"


class GeminiActionProposalError(RuntimeError):
    """Base error for Gemini action proposal failures."""


class GeminiActionProposalConnectionError(
    GeminiActionProposalError
):
    """Raised when Gemini cannot be reached."""


class GeminiActionProposalAPIError(
    GeminiActionProposalError
):
    """Raised when Gemini returns an API-level error."""


class GeminiActionProposalResponseError(
    GeminiActionProposalError
):
    """Raised when Gemini returns an unusable response."""


class GeminiActionRequester(Protocol):
    """
    Minimal injectable Gemini requester.

    The adapter only depends on a callable accepting a prompt and
    returning the provider response.
    """

    def __call__(
        self,
        prompt: str,
    ) -> Any:
        ...


def build_action_proposal_schema() -> dict[str, Any]:
    """
    Return the JSON schema expected from Gemini.

    This schema intentionally contains only action-proposal fields.
    """

    return {
        "type": "object",
        "properties": {
            "action_type": {
                "type": "string",
                "enum": [
                    "retrieve",
                    "expand",
                    "inspect_data",
                    "reason",
                    "verify",
                    "stop",
                    "fail",
                ],
            },
            "reason": {
                "type": "string",
            },
            "query": {
                "type": "string",
            },
            "clause_ids": {
                "type": "array",
                "items": {
                    "type": "string",
                },
            },
            "parameter_ids": {
                "type": "array",
                "items": {
                    "type": "string",
                },
            },
            "evidence_ids": {
                "type": "array",
                "items": {
                    "type": "string",
                },
            },
            "confidence": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 1.0,
            },
        },
        "required": [
            "action_type",
            "reason",
        ],
    }


def build_action_proposal_prompt(
    *,
    query: str,
    unresolved_items: list[Any],
    current_context: list[Any],
    current_status: str,
) -> str:
    """
    Build the provider-neutral action proposal prompt.

    The prompt explicitly prevents Gemini from treating action
    proposals as execution authority.
    """

    return f"""
You are the action-planning component of a regulatory compliance
reasoning system.

Your task is ONLY to propose the next action required to acquire
information or continue reasoning.

You do NOT execute the action.

You do NOT determine compliance.

You do NOT declare PASS or FAIL.

You do NOT invent regulatory requirements, test data, evidence,
parameters, or clause IDs.

Use only the information supplied below.

<action_rules>
Allowed action types:

- retrieve
  Retrieve regulatory context using a search query and/or clause IDs.

- expand
  Expand known regulatory relationships using clause IDs.

- inspect_data
  Request inspection of currently available test-case parameters
  or evidence.

- reason
  Perform another reasoning cycle over the accumulated context.

- verify
  Request deterministic verification only when the controller's
  verification gate can legitimately be satisfied.

- stop
  Propose stopping only when no additional action is necessary.

- fail
  Propose termination only when continuing is not meaningful.

The controller and deterministic ActionValidator decide whether the
proposed action is actually legal.

Your confidence value has no authority and cannot override validation.
</action_rules>

<current_state>
query:
{query}

current_status:
{current_status}
</current_state>

<unresolved_items>
{unresolved_items}
</unresolved_items>

<current_regulatory_context>
{current_context}
</current_regulatory_context>

<output_requirements>
Return ONLY one JSON object matching the supplied schema.

Choose exactly one action_type.

If retrieving regulatory information:
- use "retrieve"
- provide a meaningful query
- provide clause_ids when specific clauses are known

If expanding regulatory relationships:
- use "expand"
- provide the relevant clause_ids

If test data or evidence is missing:
- use "inspect_data"
- provide parameter_ids and/or evidence_ids

If another reasoning pass is needed:
- use "reason"

Do not include explanatory text outside the JSON object.
</output_requirements>
""".strip()


class GeminiActionProposalAdapter:
    """
    Gemini-backed action proposal generator.

    The adapter is deliberately provider-specific only at the transport
    boundary. Conversion into AgentAction remains deterministic.
    """

    def __init__(
        self,
        *,
        model: str = DEFAULT_GEMINI_ACTION_MODEL,
        api_key: Optional[str] = None,
        requester: Optional[GeminiActionRequester] = None,
        client: Any = None,
        retry_policy: Optional[RetryPolicy] = None,
    ) -> None:

        self.model = model
        self.api_key = (
            api_key
            if api_key is not None
            else os.getenv("GEMINI_API_KEY")
        )
        self.retry_policy = (
            retry_policy if retry_policy is not None else RetryPolicy()
        )
        self._requester = requester
        self._client = client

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

        response = self._generate(prompt)

        payload = self._extract_payload(response)

        try:
            return LLMActionProposal.from_dict(
                payload
            )
        except ActionProposalParseError as exc:
            raise GeminiActionProposalResponseError(
                "Gemini returned an invalid action proposal."
            ) from exc

    def _generate(
        self,
        prompt: str,
    ) -> Any:

        if self._requester is not None:

            try:
                return self._requester(prompt)
            except GeminiActionProposalError:
                raise
            except APIRetryError:
                raise
            except Exception as exc:
                raise GeminiActionProposalConnectionError(
                    "Gemini action proposal request failed."
                ) from exc

        return self._generate_with_sdk(prompt)

    def _generate_with_sdk(
        self,
        prompt: str,
    ) -> Any:

        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise GeminiActionProposalError(
                "google-genai is required for Gemini action proposals."
            ) from exc

        try:
            client = self._client

            if client is None:

                if not self.api_key:
                    raise GeminiActionProposalError(
                        "Gemini API key is required."
                    )

                client = genai.Client(
                    api_key=self.api_key
                )

            def _call() -> Any:
                return client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0,
                        response_mime_type="application/json",
                        response_schema=build_action_proposal_schema(),
                    ),
                )

            # M9: bounded, configurable retry policy. Typed
            # llm.api_retry errors (quota exhaustion, permanent API
            # errors, exhausted retry budget) propagate unchanged so
            # System D and the experiment runner can terminate the
            # run cleanly. No unbounded retry path exists.
            return execute_with_retry(
                _call,
                self.retry_policy,
                description=(
                    f"Gemini action proposal ({self.model})"
                ),
            )

        except GeminiActionProposalError:
            raise

        except APIRetryError:
            raise

        except Exception as exc:
            raise GeminiActionProposalAPIError(
                "Gemini action proposal generation failed."
            ) from exc

    @staticmethod
    def _extract_payload(
        response: Any,
    ) -> dict[str, Any]:

        if isinstance(response, dict):
            return response

        if isinstance(response, str):

            import json

            try:
                payload = json.loads(response)
            except json.JSONDecodeError as exc:
                raise GeminiActionProposalResponseError(
                    "Gemini returned non-JSON action proposal text."
                ) from exc

            if not isinstance(payload, dict):
                raise GeminiActionProposalResponseError(
                    "Gemini action proposal must be a JSON object."
                )

            return payload

        parsed = getattr(
            response,
            "parsed",
            None,
        )

        if isinstance(parsed, dict):
            return parsed

        text = getattr(
            response,
            "text",
            None,
        )

        if callable(text):
            text = text()

        if isinstance(text, str):

            import json

            try:
                payload = json.loads(text)
            except json.JSONDecodeError as exc:
                raise GeminiActionProposalResponseError(
                    "Gemini returned invalid action proposal JSON."
                ) from exc

            if not isinstance(payload, dict):
                raise GeminiActionProposalResponseError(
                    "Gemini action proposal must be a JSON object."
                )

            return payload

        raise GeminiActionProposalResponseError(
            "Unable to extract an action proposal from Gemini response."
        )