from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable, Protocol

from pydantic import ValidationError

from llm.llm_reasoning_schema import LLMReasoningOutput
from llm.reasoning_prompt import build_reasoning_prompt
from scripts.reasoning_schema import ReasoningInput


class LLMTransport(Protocol):
    """
    Provider-neutral interface.

    A provider implementation only needs to accept a prompt and return
    the model's textual response.
    """

    def generate(self, prompt: str) -> str:
        ...


@dataclass(frozen=True)
class ReasoningAdapterResult:
    """
    Result of the provider-neutral M5 adapter.

    raw_response is retained for experiment logging/debugging.

    reasoning_output is the validated LLM-facing representation.

    structure_reask_count records how many bounded corrective re-asks
    were needed because the model returned a structurally empty output
    (no requirements and no unresolved items).

    IMPORTANT:
        This is intentionally LLMReasoningOutput rather than the
        canonical scripts.reasoning_schema.ReasoningOutput.

    The canonicalizer is responsible for converting:

        LLMReasoningOutput
            ->
        canonical ReasoningOutput
    """

    reasoning_output: LLMReasoningOutput
    raw_response: str
    structure_reask_count: int = 0


class ReasoningAdapterError(RuntimeError):
    """Base exception for M5 adapter failures."""


class ReasoningJSONError(ReasoningAdapterError):
    """Raised when the LLM response cannot be parsed as JSON."""


class ReasoningSchemaError(ReasoningAdapterError):
    """Raised when JSON does not satisfy LLMReasoningOutput."""


class FunctionTransport:
    """
    Small adapter allowing any callable to behave as an LLM transport.

    Useful for:
        - unit tests
        - local models
        - future provider SDKs
        - experiment harnesses
    """

    def __init__(
        self,
        generate_function: Callable[[str], str],
    ) -> None:
        self._generate_function = generate_function

    def generate(self, prompt: str) -> str:
        return self._generate_function(prompt)


# ---------------------------------------------------------------------------
# M9: structural completeness feedback (generic, bounded)
# ---------------------------------------------------------------------------

_STRUCTURAL_REASK_GUIDANCE = (
    "Your previous response was structurally empty: it contained no "
    "requirements and no unresolved items. Regulatory conclusions must "
    "be expressed in the structured fields. If an OIML requirement "
    "applies to the supplied test case, represent it as an entry in "
    "the requirements array with its applicability, required "
    "parameters, calculations, criteria, and evidence requirements. "
    "Do not put the reasoning only into overall_interpretation."
)

_FORMAT_REASK_GUIDANCE = (
    "Your previous response could not be parsed against the required "
    "schema. Return ONE valid JSON object and NOTHING else: no prose, "
    "no markdown fences, no comments. The object must contain exactly "
    "these top-level fields: reasoning_id (string), status (one of "
    "ready, insufficient_context, insufficient_data, invalid_reasoning, "
    "unsupported), requirements (array), unresolved_items (array), "
    "overall_interpretation (string), provenance (array). Each "
    "requirement object contains: clause_id, interpretation, "
    "applicability, obligations, required_parameters, calculations, "
    "criteria, required_evidence, dependencies, provenance. Do not add "
    "any fields that are not listed here."
)


def is_structurally_empty(output: LLMReasoningOutput) -> bool:
    """
    Deterministically detect an actionable-empty structured output.

    An output is structurally empty when it contains neither
    requirements nor unresolved items: nothing downstream can act on
    it, regardless of the declared status or free-text content.

    Outputs that legitimately report missing information through
    unresolved_items are NOT structurally empty.
    """

    return not output.requirements and not output.unresolved_items


def _drop_extra_fields(payload: Any, errors: list[Any]) -> bool:
    """
    Remove keys that Pydantic rejected as extra_forbidden.

    Only deletion is performed — content the schema accepts is never
    altered, invented, or reinterpreted. Returns True when at least one
    key was removed. This makes provider JSON that carries harmless
    extra/misplaced keys (common for models in JSON-object mode)
    parseable without weakening any downstream validation.
    """

    removed = False
    for error in errors:
        if error.get("type") != "extra_forbidden":
            continue
        loc = error.get("loc") or ()
        if not loc or not isinstance(payload, (dict, list)):
            continue
        node: Any = payload
        navigable = True
        for part in loc[:-1]:
            try:
                node = node[part]
            except (KeyError, IndexError, TypeError):
                navigable = False
                break
        if not navigable or not isinstance(node, dict):
            continue
        key = loc[-1]
        if isinstance(key, str) and key in node:
            del node[key]
            removed = True
    return removed


class ReasoningAdapter:
    """
    Provider-neutral M5 reasoning adapter.

    Pipeline:

        ReasoningInput
            ↓
        Prompt construction
            ↓
        LLM transport
            ↓
        JSON parsing
            ↓
        LLMReasoningOutput validation
            ↓
        ReasoningCanonicalizer
            ↓
        canonical M5 ReasoningOutput

    This class does NOT:
        - retrieve documents
        - evaluate expressions
        - decide compliance
        - validate regulatory grounding
        - canonicalize regulatory semantics

    Those responsibilities belong to M4, M3, the canonicalizer,
    and M5.7 respectively.
    """

    def __init__(
        self,
        transport: LLMTransport,
        max_structure_reasks: int = 2,
    ) -> None:
        self.transport = transport
        if max_structure_reasks < 0:
            raise ValueError("max_structure_reasks must be >= 0")
        self.max_structure_reasks = max_structure_reasks

    def build_prompt(
        self,
        reasoning_input: ReasoningInput,
    ) -> str:
        # Transports that enforce the JSON schema natively (OpenAI-
        # compatible providers) get a compact prompt without the
        # redundant schema text — essential under tight TPM limits.
        include_schema = not bool(
            getattr(self.transport, "enforces_schema_natively", False)
        )
        return build_reasoning_prompt(
            reasoning_input,
            include_schema=include_schema,
        )

    def generate(
        self,
        reasoning_input: ReasoningInput,
    ) -> ReasoningAdapterResult:
        """
        Generate and validate one LLM reasoning response.

        The provider transport returns text.

        This adapter validates that text against the LLM-facing schema.

        M9 bounded structural corrective re-ask: if the model returns a
        schema-valid but structurally empty output (no requirements and
        no unresolved items), the adapter re-asks with generic
        corrective guidance, at most max_structure_reasks times. The
        re-ask is provider-neutral (it only appends guidance to the
        prompt) and is bounded; it never bypasses downstream M5.7
        validation.

        It deliberately does NOT convert the result into the canonical
        M5 ReasoningOutput. That conversion belongs to the
        ReasoningCanonicalizer.
        """

        prompt = self.build_prompt(reasoning_input)

        raw_response = self.transport.generate(prompt)

        if not isinstance(raw_response, str):
            raise ReasoningJSONError(
                "LLM transport must return a string response."
            )

        parse_failure: Exception | None = None
        try:
            reasoning_output = self._parse_response(raw_response)
        except (ReasoningJSONError, ReasoningSchemaError) as exc:
            parse_failure = exc

        reask_count = 0
        while reask_count < self.max_structure_reasks:
            if parse_failure is not None:
                guidance = _FORMAT_REASK_GUIDANCE
            elif is_structurally_empty(reasoning_output):
                guidance = _STRUCTURAL_REASK_GUIDANCE
            else:
                break

            reask_count += 1

            retry_input = reasoning_input.model_copy(
                update={"additional_guidance": guidance}
            )

            raw_response = self.transport.generate(
                self.build_prompt(retry_input)
            )

            if not isinstance(raw_response, str):
                raise ReasoningJSONError(
                    "LLM transport must return a string response."
                )

            try:
                reasoning_output = self._parse_response(raw_response)
                parse_failure = None
            except (ReasoningJSONError, ReasoningSchemaError) as exc:
                parse_failure = exc

        if parse_failure is not None:
            raise parse_failure

        return ReasoningAdapterResult(
            reasoning_output=reasoning_output,
            raw_response=raw_response,
            structure_reask_count=reask_count,
        )

    def _parse_response(
        self,
        raw_response: str,
    ) -> LLMReasoningOutput:
        """
        Parse provider output into the LLM-facing reasoning schema.

        No canonicalization happens here.
        """

        cleaned = raw_response.strip()

        if not cleaned:
            raise ReasoningJSONError(
                "LLM returned an empty response."
            )

        # ---------------------------------------------------------------
        # First attempt: direct JSON.
        # ---------------------------------------------------------------

        try:
            return LLMReasoningOutput.model_validate_json(
                cleaned
            )
        except ValidationError as direct_error:
            direct_validation_error = direct_error

        # ---------------------------------------------------------------
        # Sanitizing retry: models in JSON-object mode occasionally emit
        # harmless extra or misplaced keys (schema-forbidden). Dropping
        # ONLY those keys (never altering accepted content) recovers
        # the response without weakening downstream validation.
        # ---------------------------------------------------------------

        try:
            payload = json.loads(cleaned)
        except json.JSONDecodeError:
            payload = None

        if isinstance(payload, dict):
            try:
                return LLMReasoningOutput.model_validate(payload)
            except ValidationError as dict_error:
                if _drop_extra_fields(payload, dict_error.errors()):
                    try:
                        return LLMReasoningOutput.model_validate(payload)
                    except ValidationError:
                        pass

        # ---------------------------------------------------------------
        # Narrow fallback: fenced JSON.
        #
        # We intentionally do not attempt arbitrary JSON extraction from
        # prose because doing so could hide malformed model behavior.
        # ---------------------------------------------------------------

        fenced = self._extract_json_fence(
            cleaned
        )

        if fenced is not None:
            try:
                return LLMReasoningOutput.model_validate_json(
                    fenced
                )
            except ValidationError as fenced_error:
                raise ReasoningSchemaError(
                    "LLM returned JSON, but it does not satisfy "
                    "the LLMReasoningOutput schema."
                ) from fenced_error

        raise ReasoningSchemaError(
            "LLM response is not valid LLMReasoningOutput JSON."
        ) from direct_validation_error

    @staticmethod
    def _extract_json_fence(
        response: str,
    ) -> str | None:
        """
        Accept only a fenced JSON block.

        Supported forms:

            ```json
            {...}
            ```

        or:

            ```
            {...}
            ```

        Arbitrary prose surrounding JSON is intentionally rejected.
        """

        if not response.startswith("```"):
            return None

        lines = response.splitlines()

        if len(lines) < 3:
            return None

        first_line = lines[0].strip().lower()

        if first_line not in {
            "```json",
            "```",
        }:
            return None

        if lines[-1].strip() != "```":
            return None

        body = "\n".join(
            lines[1:-1]
        ).strip()

        return body or None


def generate_reasoning(
    reasoning_input: ReasoningInput,
    transport: LLMTransport,
) -> ReasoningAdapterResult:
    """
    Convenience wrapper for one reasoning call.
    """

    adapter = ReasoningAdapter(
        transport=transport
    )

    return adapter.generate(
        reasoning_input
    )


__all__ = [
    "LLMTransport",
    "ReasoningAdapterResult",
    "ReasoningAdapterError",
    "ReasoningJSONError",
    "ReasoningSchemaError",
    "FunctionTransport",
    "ReasoningAdapter",
    "generate_reasoning",
    "is_structurally_empty",
]