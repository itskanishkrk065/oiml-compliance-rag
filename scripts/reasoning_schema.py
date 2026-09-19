from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from scripts.schema_v1 import (
    Calculation,
    Criterion,
    Expression,
    Provenance,
)


class ReasoningStatus(str, Enum):
    READY = "ready"
    INSUFFICIENT_CONTEXT = "insufficient_context"
    INSUFFICIENT_DATA = "insufficient_data"
    INVALID_REASONING = "invalid_reasoning"
    UNSUPPORTED = "unsupported"


class ObligationType(str, Enum):
    NUMERICAL = "numerical"
    QUALITATIVE = "qualitative"
    BEHAVIORAL = "behavioral"
    STRUCTURAL = "structural"
    INFORMATION = "information"
    PROHIBITION = "prohibition"
    CAPABILITY = "capability"


class EvidenceType(str, Enum):
    TEST_RECORD = "test_record"
    INSPECTION = "inspection"
    DOCUMENTATION = "documentation"
    CERTIFICATE = "certificate"
    SOFTWARE_RECORD = "software_record"
    DATA_RECORD = "data_record"
    PHYSICAL_EXAMINATION = "physical_examination"
    OTHER = "other"


class UnresolvedCategory(str, Enum):
    MISSING_DATA = "missing_data"
    MISSING_CONTEXT = "missing_context"
    AMBIGUOUS_REQUIREMENT = "ambiguous_requirement"
    UNSUPPORTED_CLAIM = "unsupported_claim"


class SourceType(str, Enum):
    REGULATORY = "regulatory"
    TEST_DATA = "test_data"
    DERIVED = "derived"
    LLM_INTERPRETATION = "llm_interpretation"


class EvidenceInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evidence_id: str
    evidence_type: EvidenceType
    description: str
    data: dict[str, Any] = Field(default_factory=dict)


class TestCase(BaseModel):
    """
    M5 test case.

    __test__ = False prevents pytest from interpreting this domain model
    as a pytest test class merely because its name starts with 'Test'.
    """

    __test__ = False

    model_config = ConfigDict(extra="forbid")

    case_id: str
    instrument: dict[str, Any] = Field(default_factory=dict)
    test_data: dict[str, Any] = Field(default_factory=dict)
    evidence: list[EvidenceInput] = Field(default_factory=list)


class RetrievedContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    retrieval_id: str
    clause_id: str | None = None
    requirement_id: str | None = None
    text: str

    unit_type: Literal[
        "context",
        "requirement",
        "procedure",
        "table",
        "note",
    ]

    section_context: str | None = None
    section_ancestors: list[str] = Field(default_factory=list)

    provenance: Provenance


class ReasoningInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str
    test_case: TestCase
    retrieved_context: list[RetrievedContext] = Field(default_factory=list)

    # M9: optional bounded corrective guidance appended to the prompt
    # when a previous reasoning attempt was structurally empty or
    # produced spurious unresolved items. Generic architectural
    # feedback only; never case-specific content.
    additional_guidance: str | None = None

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("query must not be empty")

        return value


class ReasoningProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_type: SourceType
    retrieval_id: str | None = None
    clause_id: str | None = None
    explanation: str | None = None


class ParameterRequirement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    parameter_id: str
    description: str
    required: bool = True

    source: Literal[
        "test_case",
        "regulatory_context",
        "derived",
    ]

    # M9: the LLM may PROPOSE a necessity class. The deterministic
    # necessity classifier (evidence.parameter_necessity) recomputes
    # and overrides this proposal during M5.7/M7 enforcement.
    # None means "not proposed" and never influences blocking logic.
    necessity: Literal[
        "base_regulatory_required",
        "supporting_evidence",
        "optional_diagnostic",
    ] | None = None

    provenance: list[ReasoningProvenance] = Field(
        default_factory=list
    )


class ApplicabilityReasoning(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal[
        "true",
        "false",
        "unresolved",
    ]

    condition: Expression | None = None
    explanation: str

    provenance: list[ReasoningProvenance] = Field(
        default_factory=list
    )


class ObligationReasoning(BaseModel):
    model_config = ConfigDict(extra="forbid")

    obligation_id: str
    description: str
    obligation_type: ObligationType
    subject: str

    provenance: list[ReasoningProvenance] = Field(
        default_factory=list
    )


class EvidenceRequirement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evidence_id: str
    description: str
    evidence_type: EvidenceType
    required: bool = True

    supports: list[str] = Field(default_factory=list)

    # M9: proposed necessity (overridden deterministically; see
    # ParameterRequirement.necessity).
    necessity: Literal[
        "base_regulatory_required",
        "supporting_evidence",
        "optional_diagnostic",
    ] | None = None

    provenance: list[ReasoningProvenance] = Field(
        default_factory=list
    )


class Dependency(BaseModel):
    model_config = ConfigDict(extra="forbid")

    clause_id: str
    reason: str
    required: bool = True

    provenance: list[ReasoningProvenance] = Field(
        default_factory=list
    )


class UnresolvedItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    item_id: str
    category: UnresolvedCategory
    description: str

    parameter_id: str | None = None
    clause_id: str | None = None

    required_for: list[str] = Field(default_factory=list)


class CalculationReasoning(BaseModel):
    model_config = ConfigDict(extra="forbid")

    calculation: Calculation
    explanation: str

    provenance: list[ReasoningProvenance] = Field(
        default_factory=list
    )


class CriterionReasoning(BaseModel):
    model_config = ConfigDict(extra="forbid")

    criterion: Criterion
    explanation: str

    provenance: list[ReasoningProvenance] = Field(
        default_factory=list
    )


class RequirementReasoning(BaseModel):
    model_config = ConfigDict(extra="forbid")

    clause_id: str
    interpretation: str

    applicability: ApplicabilityReasoning

    obligations: list[ObligationReasoning] = Field(
        default_factory=list
    )

    required_parameters: list[ParameterRequirement] = Field(
        default_factory=list
    )

    calculations: list[CalculationReasoning] = Field(
        default_factory=list
    )

    criteria: list[CriterionReasoning] = Field(
        default_factory=list
    )

    required_evidence: list[EvidenceRequirement] = Field(
        default_factory=list
    )

    dependencies: list[Dependency] = Field(
        default_factory=list
    )

    provenance: list[ReasoningProvenance] = Field(
        default_factory=list
    )


class ReasoningOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reasoning_id: str
    status: ReasoningStatus

    requirements: list[RequirementReasoning] = Field(
        default_factory=list
    )

    unresolved_items: list[UnresolvedItem] = Field(
        default_factory=list
    )

    overall_interpretation: str

    provenance: list[ReasoningProvenance] = Field(
        default_factory=list
    )

    @field_validator("reasoning_id")
    @classmethod
    def validate_reasoning_id(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("reasoning_id must not be empty")

        return value


__all__ = [
    "ReasoningStatus",
    "ObligationType",
    "EvidenceType",
    "UnresolvedCategory",
    "SourceType",
    "EvidenceInput",
    "TestCase",
    "RetrievedContext",
    "ReasoningInput",
    "ReasoningProvenance",
    "ParameterRequirement",
    "ApplicabilityReasoning",
    "ObligationReasoning",
    "EvidenceRequirement",
    "Dependency",
    "UnresolvedItem",
    "CalculationReasoning",
    "CriterionReasoning",
    "RequirementReasoning",
    "ReasoningOutput",
]