from __future__ import annotations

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
        return build_reasoning_prompt(
            reasoning_input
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

        reasoning_output = self._parse_response(raw_response)

        reask_count = 0
        while (
            is_structurally_empty(reasoning_output)
            and reask_count < self.max_structure_reasks
        ):
            reask_count += 1

            retry_input = reasoning_input.model_copy(
                update={
                    "additional_guidance": _STRUCTURAL_REASK_GUIDANCE,
                }
            )

            raw_response = self.transport.generate(
                self.build_prompt(retry_input)
            )

            if not isinstance(raw_response, str):
                raise ReasoningJSONError(
                    "LLM transport must return a string response."
                )

            reasoning_output = self._parse_response(raw_response)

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