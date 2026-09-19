from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class LLMReasoningStatus(str, Enum):
    READY = "ready"
    INSUFFICIENT_CONTEXT = "insufficient_context"
    INSUFFICIENT_DATA = "insufficient_data"
    INVALID_REASONING = "invalid_reasoning"
    UNSUPPORTED = "unsupported"


class LLMObligationType(str, Enum):
    NUMERICAL = "numerical"
    QUALITATIVE = "qualitative"
    BEHAVIORAL = "behavioral"
    STRUCTURAL = "structural"
    INFORMATION = "information"
    PROHIBITION = "prohibition"
    CAPABILITY = "capability"


class LLMEvidenceType(str, Enum):
    TEST_RECORD = "test_record"
    INSPECTION = "inspection"
    DOCUMENTATION = "documentation"
    CERTIFICATE = "certificate"
    SOFTWARE_RECORD = "software_record"
    DATA_RECORD = "data_record"
    PHYSICAL_EXAMINATION = "physical_examination"
    OTHER = "other"


class LLMUnresolvedCategory(str, Enum):
    MISSING_DATA = "missing_data"
    MISSING_CONTEXT = "missing_context"
    AMBIGUOUS_REQUIREMENT = "ambiguous_requirement"
    UNSUPPORTED_CLAIM = "unsupported_claim"


# ---------------------------------------------------------------------------
# Structured LLM expression model
# ---------------------------------------------------------------------------

class LLMExpression(BaseModel):
    """
    LLM-facing structured regulatory expression.

    Runtime representation
    ----------------------
    This model intentionally remains recursive because the canonicalizer
    and M5 tests need to represent nested expressions such as:

        (n > 4) AND (Max <= 3000)

    or:

        abs(observed_error) <= MPE

    Provider representation
    -----------------------
    The JSON schema exposed to Gemini is replaced with a bounded,
    non-recursive representation by json_schema_for_llm().

    This distinction is deliberate:

        Python runtime model
            -> expressive / recursive

        Gemini provider schema
            -> bounded / non-recursive

    The canonicalizer remains responsible for validating and converting
    the LLM representation into the canonical M2 expression hierarchy.
    """

    model_config = ConfigDict(extra="forbid")

    expression_type: Literal[
        "parameter_reference",
        "literal",
        "arithmetic",
        "function",
        "comparison",
        "logical",
        "membership",
    ]

    parameter_id: str | None = None
    value: Any | None = None

    operator: str | None = None

    operands: list[LLMExpression] = Field(
        default_factory=list
    )

    function: str | None = None

    arguments: list[LLMExpression] = Field(
        default_factory=list
    )

    left: LLMExpression | None = None
    right: LLMExpression | None = None

    reference: (
        LLMExpression
        | list[LLMExpression]
        | None
    ) = None


class LLMParameter(BaseModel):
    """
    LLM-facing parameter requirement.

    This intentionally uses a simple representation rather than the
    canonical M2 Parameter model.

    necessity is an M9 addition: the model PROPOSES a necessity class;
    the deterministic classifier recomputes and overrides it.
    """

    model_config = ConfigDict(extra="forbid")

    parameter_id: str
    description: str
    required: bool = True
    source: str

    necessity: Literal[
        "base_regulatory_required",
        "supporting_evidence",
        "optional_diagnostic",
    ] | None = None


class LLMApplicability(BaseModel):
    """
    LLM-facing applicability representation.

    Applicability has two forms:

        true
        false

    or:

        conditional + structured condition

    A conditional applicability condition MUST be represented using the
    structured LLMExpression model.

    Natural-language explanations are descriptive only and must never be
    used as executable conditions.
    """

    model_config = ConfigDict(extra="forbid")

    status: str

    condition: LLMExpression | None = None

    explanation: str


class LLMObligation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    obligation_id: str
    description: str
    obligation_type: LLMObligationType
    subject: str


class LLMCalculation(BaseModel):
    """
    Simple calculation representation for the LLM.

    Example:

        {
            "calculation_id": "calculate_m",
            "output_parameter_id": "m",
            "operation": "divide",
            "arguments": ["load", "e"]
        }

    The canonical M2 Calculation is produced later.
    """

    model_config = ConfigDict(extra="forbid")

    calculation_id: str
    output_parameter_id: str
    operation: str
    arguments: list[str] = Field(default_factory=list)
    explanation: str


class LLMCriterion(BaseModel):
    """
    Simple criterion representation.

    Example:

        {
            "criterion_id": "mpe_error_check",
            "criterion_type": "numeric_comparison",
            "operator": "lte",
            "left": "abs(observed_error)",
            "right": "MPE"
        }

    The expression is canonicalized later.
    """

    model_config = ConfigDict(extra="forbid")

    criterion_id: str
    criterion_type: str
    operator: str
    left: str | None = None
    right: str | None = None
    outcomes: list[str] = Field(default_factory=list)
    subject: str | None = None
    explanation: str


class LLMEvidenceRequirement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evidence_id: str
    description: str
    evidence_type: LLMEvidenceType
    required: bool = True
    supports: list[str] = Field(default_factory=list)

    necessity: Literal[
        "base_regulatory_required",
        "supporting_evidence",
        "optional_diagnostic",
    ] | None = None


class LLMDependency(BaseModel):
    model_config = ConfigDict(extra="forbid")

    clause_id: str
    reason: str
    required: bool = True


class LLMUnresolvedItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    item_id: str
    category: LLMUnresolvedCategory
    description: str
    parameter_id: str | None = None
    clause_id: str | None = None
    required_for: list[str] = Field(default_factory=list)


class LLMRequirement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    clause_id: str
    interpretation: str

    applicability: LLMApplicability

    obligations: list[LLMObligation] = Field(
        default_factory=list
    )

    required_parameters: list[LLMParameter] = Field(
        default_factory=list
    )

    calculations: list[LLMCalculation] = Field(
        default_factory=list
    )

    criteria: list[LLMCriterion] = Field(
        default_factory=list
    )

    required_evidence: list[LLMEvidenceRequirement] = Field(
        default_factory=list
    )

    dependencies: list[LLMDependency] = Field(
        default_factory=list
    )

    provenance: list[Any] = Field(
        default_factory=list
    )


class LLMReasoningOutput(BaseModel):
    """
    Compact LLM-facing reasoning contract.

    This is deliberately separate from the canonical M5 ReasoningOutput.

    The runtime Pydantic model remains expressive and recursive.

    The provider-facing JSON Schema is made bounded and non-recursive by
    json_schema_for_llm() so that Gemini structured output can consume it.
    """

    model_config = ConfigDict(extra="forbid")

    reasoning_id: str
    status: LLMReasoningStatus

    requirements: list[LLMRequirement] = Field(
        default_factory=list
    )

    unresolved_items: list[LLMUnresolvedItem] = Field(
        default_factory=list
    )

    overall_interpretation: str

    provenance: list[Any] = Field(
        default_factory=list
    )

    @classmethod
    def json_schema_for_llm(cls) -> dict[str, Any]:
        """
        Return the provider-facing JSON Schema.

        Pydantic's normal schema for LLMExpression is recursive. Gemini's
        structured-output schema conversion currently cannot safely consume
        that recursive definition.

        Therefore the runtime model stays recursive, while the provider
        schema replaces the recursive LLMExpression definition with a
        bounded non-recursive representation.

        This does NOT alter runtime validation or canonicalization.
        """

        schema = cls.model_json_schema()

        definitions = schema.get("$defs")

        if not isinstance(definitions, dict):
            return schema

        if "LLMExpression" not in definitions:
            return schema

        # ------------------------------------------------------------------
        # Bounded provider-facing operand.
        #
        # These operands are deliberately limited to simple references and
        # literals. This is sufficient for the common applicability pattern:
        #
        #     n > 4
        #
        # More complex expressions remain representable by the runtime
        # recursive model and can be expanded later in a controlled manner.
        # ------------------------------------------------------------------

        bounded_operand = {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "expression_type": {
                    "type": "string",
                    "enum": [
                        "parameter_reference",
                        "literal",
                    ],
                },
                "parameter_id": {
                    "type": "string",
                },
                "value": {},
            },
            "required": [
                "expression_type",
            ],
        }

        # ------------------------------------------------------------------
        # Bounded provider-facing expression.
        # ------------------------------------------------------------------

        definitions["LLMExpression"] = {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "expression_type": {
                    "type": "string",
                    "enum": [
                        "parameter_reference",
                        "literal",
                        "arithmetic",
                        "function",
                        "comparison",
                        "logical",
                        "membership",
                    ],
                },
                "parameter_id": {
                    "type": "string"
                },
                "value": {},
                "operator": {
                    "type": "string"
                },
                "operands": {
                    "type": "array",
                    "items": bounded_operand,
                },
                "function": {
                    "type": "string"
                        
                },
                "arguments": {
                    "type": "array",
                    "items": bounded_operand,
                },
                "left": bounded_operand,
                "right": bounded_operand,
                "reference": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "expression_type": {
                            "type": "string",
                            "enum": [
                                "parameter_reference",
                                "literal",
                            ],
                        },
                        "parameter_id": {
                            "type": "string",
                        },
                        "value": {},
                    },
                    "required": [
                        "expression_type",
                    ],
                },
            },
            "required": [
                "expression_type",
            ],
        }

        return schema


__all__ = [
    "LLMReasoningStatus",
    "LLMObligationType",
    "LLMEvidenceType",
    "LLMUnresolvedCategory",
    "LLMExpression",
    "LLMParameter",
    "LLMApplicability",
    "LLMObligation",
    "LLMCalculation",
    "LLMCriterion",
    "LLMEvidenceRequirement",
    "LLMDependency",
    "LLMUnresolvedItem",
    "LLMRequirement",
    "LLMReasoningOutput",
]