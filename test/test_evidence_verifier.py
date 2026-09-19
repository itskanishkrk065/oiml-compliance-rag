from __future__ import annotations

import copy
import pytest

from scripts.reasoning_schema import (
    ApplicabilityReasoning,
    EvidenceInput,
    EvidenceRequirement,
    EvidenceType,
    ParameterRequirement,
    ReasoningOutput,
    ReasoningProvenance,
    ReasoningStatus,
    RequirementReasoning,
    SourceType,
    TestCase,
)
from evidence.evidence_schema import (
    EvidenceVerificationStatus,
    ParameterSupportStatus,
)
from evidence.evidence_verifier import EvidenceVerifier


def make_test_case(
    *,
    case_id: str = "CASE_TEST_001",
    instrument: dict | None = None,
    test_data: dict | None = None,
    evidence: list[EvidenceInput] | None = None,
) -> TestCase:
    return TestCase(
        case_id=case_id,
        instrument=instrument or {},
        test_data=test_data or {},
        evidence=evidence or [],
    )


def make_reasoning_output(
    *,
    clause_id: str = "3.6.2.2",
    required_parameters: list[ParameterRequirement] | None = None,
    required_evidence: list[EvidenceRequirement] | None = None,
) -> ReasoningOutput:
    req = RequirementReasoning(
        clause_id=clause_id,
        interpretation="Test interpretation for requirement",
        applicability=ApplicabilityReasoning(
            status="true",
            explanation="Applies unconditionally.",
        ),
        obligations=[],
        required_parameters=required_parameters or [],
        calculations=[],
        criteria=[],
        required_evidence=required_evidence or [],
        dependencies=[],
        provenance=[
            ReasoningProvenance(
                source_type=SourceType.REGULATORY,
                clause_id=clause_id,
                explanation="Grounded clause requirement",
            )
        ],
    )
    return ReasoningOutput(
        reasoning_id="TEST_REASONING_001",
        status=ReasoningStatus.READY,
        requirements=[req],
        unresolved_items=[],
        overall_interpretation="Overall interpretation for test",
        provenance=[],
    )


def test_complete_evidence_supported():
    verifier = EvidenceVerifier()

    test_case = make_test_case(
        instrument={"Max": 30.0, "n": 6},
        evidence=[
            EvidenceInput(
                evidence_id="support_load_test_record",
                evidence_type=EvidenceType.TEST_RECORD,
                description="Eccentricity support load test record",
                data={"applied_load_per_support": 8.0},
            )
        ],
    )

    reasoning = make_reasoning_output(
        required_parameters=[
            ParameterRequirement(
                parameter_id="Max",
                description="Maximum capacity",
                required=True,
                source="test_case",
            ),
            ParameterRequirement(
                parameter_id="n",
                description="Number of support points",
                required=True,
                source="test_case",
            ),
            ParameterRequirement(
                parameter_id="applied_load_per_support",
                description="Load applied per support",
                required=True,
                source="test_case",
            ),
        ],
        required_evidence=[
            EvidenceRequirement(
                evidence_id="support_load_test_record",
                description="Support test record",
                evidence_type=EvidenceType.TEST_RECORD,
                required=True,
                supports=["3.6.2.2"],
            )
        ],
    )

    result = verifier.verify(reasoning, test_case)

    assert result.overall_status == EvidenceVerificationStatus.SUPPORTED
    assert result.is_supported is True
    assert result.verified_parameters == {
        "Max": 30.0,
        "n": 6,
        "applied_load_per_support": 8.0,
    }


def test_missing_evidence_reported_as_missing():
    verifier = EvidenceVerifier()

    test_case = make_test_case(
        instrument={"Max": 30.0},
        evidence=[],
    )

    reasoning = make_reasoning_output(
        required_evidence=[
            EvidenceRequirement(
                evidence_id="support_load_test_record",
                description="Support test record",
                evidence_type=EvidenceType.TEST_RECORD,
                required=True,
                supports=["3.6.2.2"],
            )
        ]
    )

    result = verifier.verify(reasoning, test_case)

    assert result.overall_status == EvidenceVerificationStatus.MISSING
    assert "support_load_test_record" in result.requirement_verifications[0].missing_evidence_ids


def test_wrong_evidence_type_unsupported():
    verifier = EvidenceVerifier()

    test_case = make_test_case(
        evidence=[
            EvidenceInput(
                evidence_id="support_certificate",
                evidence_type=EvidenceType.TEST_RECORD,  # Available is TEST_RECORD
                description="Test record provided instead of certificate",
                data={"certified_load": 8.0},
            )
        ]
    )

    reasoning = make_reasoning_output(
        required_evidence=[
            EvidenceRequirement(
                evidence_id="support_certificate",
                description="Official certificate required",
                evidence_type=EvidenceType.CERTIFICATE,  # Required is CERTIFICATE
                required=True,
                supports=["3.6.2.2"],
            )
        ]
    )

    result = verifier.verify(reasoning, test_case)

    assert result.overall_status == EvidenceVerificationStatus.UNSUPPORTED
    item = result.requirement_verifications[0].evidence_verifications[0]
    assert item.present is True
    assert item.type_matched is False


def test_missing_required_parameter():
    verifier = EvidenceVerifier()

    test_case = make_test_case(
        instrument={"Max": 30.0},
        # Parameter 'n' is missing
    )

    reasoning = make_reasoning_output(
        required_parameters=[
            ParameterRequirement(
                parameter_id="Max",
                description="Maximum capacity",
                required=True,
                source="test_case",
            ),
            ParameterRequirement(
                parameter_id="n",
                description="Number of support points",
                required=True,
                source="test_case",
            ),
        ]
    )

    result = verifier.verify(reasoning, test_case)

    assert result.overall_status == EvidenceVerificationStatus.PARTIALLY_SUPPORTED
    assert "n" in result.requirement_verifications[0].missing_parameter_ids
    assert result.verified_parameters == {"Max": 30.0}


def test_null_parameter_value():
    verifier = EvidenceVerifier()

    test_case = make_test_case(
        instrument={"Max": 30.0, "n": None},
    )

    reasoning = make_reasoning_output(
        required_parameters=[
            ParameterRequirement(
                parameter_id="n",
                description="Support points",
                required=True,
                source="test_case",
            )
        ]
    )

    result = verifier.verify(reasoning, test_case)

    assert result.overall_status == EvidenceVerificationStatus.MISSING
    param_verif = result.requirement_verifications[0].parameter_verifications[0]
    assert param_verif.status == ParameterSupportStatus.NULL_VALUE


def test_conflicting_parameter_values():
    verifier = EvidenceVerifier()

    test_case = make_test_case(
        instrument={"Max": 30.0},
        test_data={"Max": 35.0},  # Conflicting value for Max
    )

    reasoning = make_reasoning_output(
        required_parameters=[
            ParameterRequirement(
                parameter_id="Max",
                description="Maximum capacity",
                required=True,
                source="test_case",
            )
        ]
    )

    result = verifier.verify(reasoning, test_case)

    assert result.overall_status == EvidenceVerificationStatus.CONFLICTING
    assert result.has_conflicts is True
    assert "Max" in result.requirement_verifications[0].conflicting_parameter_ids
    assert "Max" not in result.verified_parameters


def test_multiple_consistent_evidence_sources():
    verifier = EvidenceVerifier()

    test_case = make_test_case(
        instrument={"Max": 30.0},
        evidence=[
            EvidenceInput(
                evidence_id="spec_sheet",
                evidence_type=EvidenceType.DOCUMENTATION,
                description="Specification sheet",
                data={"Max": 30.0, "e": 0.01},
            ),
            EvidenceInput(
                evidence_id="test_record",
                evidence_type=EvidenceType.TEST_RECORD,
                description="Test record",
                data={"Max": 30.0, "load": 10.0},
            ),
        ],
    )

    reasoning = make_reasoning_output(
        required_parameters=[
            ParameterRequirement(
                parameter_id="Max",
                description="Maximum capacity",
                required=True,
                source="test_case",
            )
        ]
    )

    result = verifier.verify(reasoning, test_case)

    assert result.overall_status == EvidenceVerificationStatus.SUPPORTED
    param_verif = result.requirement_verifications[0].parameter_verifications[0]
    assert param_verif.status == ParameterSupportStatus.SUPPORTED
    assert "instrument" in param_verif.sources_found
    assert "evidence:spec_sheet" in param_verif.sources_found
    assert "evidence:test_record" in param_verif.sources_found


def test_irrelevant_evidence_ignored():
    verifier = EvidenceVerifier()

    test_case = make_test_case(
        evidence=[
            EvidenceInput(
                evidence_id="unrelated_temperature_test",
                evidence_type=EvidenceType.TEST_RECORD,
                description="Temperature test",
                data={"temp": 20.0},
            )
        ]
    )

    reasoning = make_reasoning_output(
        required_evidence=[
            EvidenceRequirement(
                evidence_id="support_load_test_record",
                description="Support test record",
                evidence_type=EvidenceType.TEST_RECORD,
                required=True,
                supports=["3.6.2.2"],
            )
        ]
    )

    result = verifier.verify(reasoning, test_case)

    assert result.overall_status == EvidenceVerificationStatus.MISSING
    assert "support_load_test_record" in result.requirement_verifications[0].missing_evidence_ids


def test_immutability_of_inputs():
    verifier = EvidenceVerifier()

    test_case = make_test_case(
        instrument={"Max": 30.0, "n": 6},
        evidence=[
            EvidenceInput(
                evidence_id="support_record",
                evidence_type=EvidenceType.TEST_RECORD,
                description="Support record",
                data={"applied_load": 8.0},
            )
        ],
    )
    reasoning = make_reasoning_output(
        required_parameters=[
            ParameterRequirement(
                parameter_id="Max",
                description="Maximum capacity",
                required=True,
                source="test_case",
            )
        ]
    )

    case_snapshot = copy.deepcopy(test_case.model_dump())
    reasoning_snapshot = copy.deepcopy(reasoning.model_dump())

    verifier.verify(reasoning, test_case)

    assert test_case.model_dump() == case_snapshot
    assert reasoning.model_dump() == reasoning_snapshot


def test_deterministic_repeatability():
    verifier = EvidenceVerifier()

    test_case = make_test_case(
        instrument={"Max": 30.0, "n": 6},
        evidence=[
            EvidenceInput(
                evidence_id="support_record",
                evidence_type=EvidenceType.TEST_RECORD,
                description="Support record",
                data={"applied_load": 8.0},
            )
        ],
    )
    reasoning = make_reasoning_output(
        required_parameters=[
            ParameterRequirement(
                parameter_id="Max",
                description="Maximum capacity",
                required=True,
                source="test_case",
            ),
            ParameterRequirement(
                parameter_id="applied_load",
                description="Applied load",
                required=True,
                source="test_case",
            ),
        ]
    )

    res1 = verifier.verify(reasoning, test_case)
    res2 = verifier.verify(reasoning, test_case)

    assert res1.model_dump() == res2.model_dump()


def test_generic_parameter_synonym_resolution():
    verifier = EvidenceVerifier()

    # Case has 'type: electronic' and 'applied_load_per_support: 6.0'
    test_case = make_test_case(
        instrument={"type": "electronic", "Max": 30.0},
        evidence=[
            EvidenceInput(
                evidence_id="test_record",
                evidence_type=EvidenceType.TEST_RECORD,
                description="Support record",
                data={"applied_load_per_support": 6.0},
            )
        ],
    )

    # Reasoning requests 'instrument_type' and 'applied_load'
    reasoning = make_reasoning_output(
        clause_id="5.3.5",
        required_parameters=[
            ParameterRequirement(
                parameter_id="instrument_type",
                description="Instrument type",
                required=True,
                source="test_case",
            ),
            ParameterRequirement(
                parameter_id="applied_load",
                description="Applied load",
                required=True,
                source="test_case",
            ),
        ],
    )

    res = verifier.verify(reasoning, test_case)
    assert res.overall_status == EvidenceVerificationStatus.SUPPORTED
    assert res.verified_parameters["instrument_type"] == "electronic"
    assert res.verified_parameters["applied_load"] == 6.0
