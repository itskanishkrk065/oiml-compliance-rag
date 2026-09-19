from __future__ import annotations

"""
M7 — Deterministic Evidence Verification Schema

Defines structured verification result models for validating whether
available test case data and evidence records actually support the
regulatory reasoning and verification requirements produced by M5.

This module consumes canonical M5 models from scripts.reasoning_schema
(EvidenceType, EvidenceInput, EvidenceRequirement, TestCase, etc.)
and does not duplicate them.
"""

from enum import Enum
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field

from scripts.reasoning_schema import EvidenceType, ReasoningProvenance


class EvidenceVerificationStatus(str, Enum):
    """
    Deterministic evidence verification status for an individual requirement
    or the overall verification result.
    """
    SUPPORTED = "SUPPORTED"
    PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"
    UNSUPPORTED = "UNSUPPORTED"
    MISSING = "MISSING"
    INVALID = "INVALID"
    CONFLICTING = "CONFLICTING"


class ParameterSupportStatus(str, Enum):
    """
    Verification status for an individual required parameter.
    """
    SUPPORTED = "SUPPORTED"
    MISSING = "MISSING"
    NULL_VALUE = "NULL_VALUE"
    CONFLICTING = "CONFLICTING"


class EvidenceItemVerification(BaseModel):
    """
    Verification result for an individual required evidence item.
    """
    model_config = ConfigDict(extra="forbid")

    evidence_id: str
    required_type: EvidenceType
    available_type: EvidenceType | None = None
    present: bool
    type_matched: bool
    is_valid: bool
    findings: list[str] = Field(default_factory=list)
    supported_parameters: list[str] = Field(default_factory=list)
    missing_parameters: list[str] = Field(default_factory=list)
    null_parameters: list[str] = Field(default_factory=list)
    provenance: list[ReasoningProvenance] = Field(default_factory=list)


class ParameterVerification(BaseModel):
    """
    Verification result for an individual required parameter.
    """
    model_config = ConfigDict(extra="forbid")

    parameter_id: str
    status: ParameterSupportStatus
    value: Any | None = None
    sources_found: list[str] = Field(default_factory=list)
    conflicting_values: list[Any] = Field(default_factory=list)
    supporting_evidence_ids: list[str] = Field(default_factory=list)
    findings: list[str] = Field(default_factory=list)


class RequirementEvidenceVerification(BaseModel):
    """
    Verification result for a single regulatory requirement (clause).
    """
    model_config = ConfigDict(extra="forbid")

    clause_id: str
    status: EvidenceVerificationStatus
    evidence_verifications: list[EvidenceItemVerification] = Field(default_factory=list)
    parameter_verifications: list[ParameterVerification] = Field(default_factory=list)
    missing_evidence_ids: list[str] = Field(default_factory=list)
    missing_parameter_ids: list[str] = Field(default_factory=list)
    conflicting_parameter_ids: list[str] = Field(default_factory=list)
    findings: list[str] = Field(default_factory=list)


class EvidenceVerificationResult(BaseModel):
    """
    Overall deterministic evidence verification result across all requirements.
    """
    model_config = ConfigDict(extra="forbid")

    case_id: str
    overall_status: EvidenceVerificationStatus
    requirement_verifications: list[RequirementEvidenceVerification] = Field(default_factory=list)
    verified_parameters: dict[str, Any] = Field(default_factory=dict)
    all_findings: list[str] = Field(default_factory=list)

    @property
    def is_supported(self) -> bool:
        return self.overall_status == EvidenceVerificationStatus.SUPPORTED

    @property
    def has_conflicts(self) -> bool:
        return self.overall_status == EvidenceVerificationStatus.CONFLICTING

    @property
    def is_missing_data(self) -> bool:
        return self.overall_status in {
            EvidenceVerificationStatus.MISSING,
            EvidenceVerificationStatus.PARTIALLY_SUPPORTED,
            EvidenceVerificationStatus.UNSUPPORTED,
        }

    @property
    def missing_parameters(self) -> list[str]:
        missing = []
        for req in self.requirement_verifications:
            missing.extend(req.missing_parameter_ids)
        return sorted(set(missing))

    @property
    def conflicting_parameters(self) -> list[str]:
        conflicts = []
        for req in self.requirement_verifications:
            conflicts.extend(req.conflicting_parameter_ids)
        return sorted(set(conflicts))


__all__ = [
    "EvidenceVerificationStatus",
    "ParameterSupportStatus",
    "EvidenceItemVerification",
    "ParameterVerification",
    "RequirementEvidenceVerification",
    "EvidenceVerificationResult",
]
