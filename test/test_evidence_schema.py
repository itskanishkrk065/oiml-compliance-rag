from __future__ import annotations

import pytest
from pydantic import ValidationError

from scripts.reasoning_schema import EvidenceType, ReasoningProvenance, SourceType
from evidence.evidence_schema import (
    EvidenceItemVerification,
    EvidenceVerificationResult,
    EvidenceVerificationStatus,
    ParameterSupportStatus,
    ParameterVerification,
    RequirementEvidenceVerification,
)


def test_evidence_verification_status_values():
    assert EvidenceVerificationStatus.SUPPORTED.value == "SUPPORTED"
    assert EvidenceVerificationStatus.PARTIALLY_SUPPORTED.value == "PARTIALLY_SUPPORTED"
    assert EvidenceVerificationStatus.UNSUPPORTED.value == "UNSUPPORTED"
    assert EvidenceVerificationStatus.MISSING.value == "MISSING"
    assert EvidenceVerificationStatus.INVALID.value == "INVALID"
    assert EvidenceVerificationStatus.CONFLICTING.value == "CONFLICTING"


def test_parameter_support_status_values():
    assert ParameterSupportStatus.SUPPORTED.value == "SUPPORTED"
    assert ParameterSupportStatus.MISSING.value == "MISSING"
    assert ParameterSupportStatus.NULL_VALUE.value == "NULL_VALUE"
    assert ParameterSupportStatus.CONFLICTING.value == "CONFLICTING"


def test_evidence_item_verification_schema():
    prov = ReasoningProvenance(
        source_type=SourceType.REGULATORY,
        clause_id="3.6.2.2",
        explanation="Test provenance",
    )
    item = EvidenceItemVerification(
        evidence_id="support_load_test_record",
        required_type=EvidenceType.TEST_RECORD,
        available_type=EvidenceType.TEST_RECORD,
        present=True,
        type_matched=True,
        is_valid=True,
        findings=["Valid test record."],
        supported_parameters=["applied_load_per_support"],
        missing_parameters=[],
        null_parameters=[],
        provenance=[prov],
    )
    assert item.evidence_id == "support_load_test_record"
    assert item.present is True
    assert item.type_matched is True
    assert len(item.provenance) == 1


def test_evidence_item_verification_forbids_extra():
    with pytest.raises(ValidationError):
        EvidenceItemVerification(
            evidence_id="test",
            required_type=EvidenceType.TEST_RECORD,
            present=True,
            type_matched=True,
            is_valid=True,
            extra_field="disallowed",
        )


def test_evidence_verification_result_properties():
    res_supported = EvidenceVerificationResult(
        case_id="case_001",
        overall_status=EvidenceVerificationStatus.SUPPORTED,
        requirement_verifications=[],
        verified_parameters={"Max": 30.0},
        all_findings=[],
    )
    assert res_supported.is_supported is True
    assert res_supported.has_conflicts is False
    assert res_supported.is_missing_data is False

    res_conflicting = EvidenceVerificationResult(
        case_id="case_002",
        overall_status=EvidenceVerificationStatus.CONFLICTING,
        requirement_verifications=[],
        verified_parameters={},
        all_findings=["Conflict found"],
    )
    assert res_conflicting.is_supported is False
    assert res_conflicting.has_conflicts is True

    res_missing = EvidenceVerificationResult(
        case_id="case_003",
        overall_status=EvidenceVerificationStatus.MISSING,
        requirement_verifications=[],
        verified_parameters={},
        all_findings=["Missing data"],
    )
    assert res_missing.is_missing_data is True
