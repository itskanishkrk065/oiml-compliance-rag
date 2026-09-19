from __future__ import annotations

"""
M7 — Deterministic Evidence Verifier

Core implementation of deterministic evidence verification.

Validates whether available test case data, instrument specifications, and
evidence records actually support the regulatory reasoning and verification
requirements identified by M5.

Architectural boundaries:
    - Fully deterministic (no LLM calls, no heuristic guessing).
    - Never mutates the source TestCase or ReasoningOutput.
    - Preserves provenance and traceability across all findings.
    - Never turns missing or conflicting evidence into an accidental PASS.
"""

from typing import Any
import math

from scripts.reasoning_schema import (
    EvidenceInput,
    EvidenceRequirement,
    EvidenceType,
    ParameterRequirement,
    ReasoningOutput,
    RequirementReasoning,
    TestCase,
)
from evidence.evidence_schema import (
    EvidenceItemVerification,
    EvidenceVerificationResult,
    EvidenceVerificationStatus,
    ParameterSupportStatus,
    ParameterVerification,
    RequirementEvidenceVerification,
)
from evidence.parameter_necessity import (
    RequirementNecessity,
    classify_requirement_necessity,
)


PARAM_SYNONYM_MAP: dict[str, tuple[str, ...]] = {
    "type": ("instrument_type", "device_type"),
    "instrument_type": ("type", "device_type"),
    "accuracy_class": ("class", "instrument_class"),
    "class": ("accuracy_class", "instrument_class"),
    "Max": ("max_capacity", "capacity", "maximum_capacity"),
    "max_capacity": ("Max", "capacity", "maximum_capacity"),
    "e": ("scale_interval", "verification_scale_interval"),
    "scale_interval": ("e", "verification_scale_interval"),
    "n": ("points_of_support", "support_points", "num_supports"),
    "points_of_support": ("n", "support_points"),
    "applied_load": ("applied_load_per_support", "load_per_support", "test_load"),
    "applied_load_per_support": ("applied_load", "load_per_support", "test_load"),
}


def _values_are_conflicting(val1: Any, val2: Any) -> bool:
    """
    Deterministically check if two parameter values conflict.
    Handles numeric equivalence (int/float), strings, and boolean values.
    """
    if val1 == val2:
        return False

    # Check numeric equivalence (e.g., 8 vs 8.0)
    if isinstance(val1, (int, float)) and isinstance(val2, (int, float)):
        if math.isnan(val1) and math.isnan(val2):
            return False
        return not math.isclose(float(val1), float(val2), rel_tol=1e-9, abs_tol=1e-9)

    return True


class EvidenceVerifier:
    """
    Deterministic evidence verification engine for M7.

    Evaluates canonical M5 ReasoningOutput against a TestCase.

    Ablation support: use_necessity_classification=False restores the
    conservative pre-M9 blocking semantics (every declared required
    parameter/evidence item blocks). Default True = frozen M9 behavior.
    """

    def __init__(self, use_necessity_classification: bool = True) -> None:
        self.use_necessity_classification = use_necessity_classification

    def verify(
        self,
        reasoning_output: ReasoningOutput,
        test_case: TestCase,
    ) -> EvidenceVerificationResult:
        """
        Deterministically verify all evidence and parameter requirements across
        all requirements in reasoning_output against test_case.
        """
        if not isinstance(reasoning_output, ReasoningOutput):
            raise TypeError("reasoning_output must be an instance of ReasoningOutput")
        if not isinstance(test_case, TestCase):
            raise TypeError("test_case must be an instance of TestCase")

        available_evidence_map: dict[str, EvidenceInput] = {
            evidence.evidence_id: evidence for evidence in test_case.evidence
        }

        all_findings: list[str] = []
        requirement_verifications: list[RequirementEvidenceVerification] = []
        verified_parameters: dict[str, Any] = {}

        # If no requirements exist in reasoning output
        if not reasoning_output.requirements:
            return EvidenceVerificationResult(
                case_id=test_case.case_id,
                overall_status=EvidenceVerificationStatus.SUPPORTED,
                requirement_verifications=[],
                verified_parameters={},
                all_findings=["No regulatory requirements to verify."],
            )

        for requirement in reasoning_output.requirements:
            req_verif = self._verify_requirement(
                requirement=requirement,
                test_case=test_case,
                available_evidence_map=available_evidence_map,
            )
            requirement_verifications.append(req_verif)
            all_findings.extend(req_verif.findings)

            # Accumulate verified parameters from this requirement
            for param_verif in req_verif.parameter_verifications:
                if (
                    param_verif.status == ParameterSupportStatus.SUPPORTED
                    and param_verif.value is not None
                ):
                    # Check if already present and conflicting with another requirement
                    existing_val = verified_parameters.get(param_verif.parameter_id)
                    if existing_val is not None and _values_are_conflicting(existing_val, param_verif.value):
                        all_findings.append(
                            f"Cross-requirement conflict for parameter '{param_verif.parameter_id}': "
                            f"{existing_val!r} vs {param_verif.value!r}"
                        )
                    else:
                        verified_parameters[param_verif.parameter_id] = param_verif.value

        # Determine overall verification status
        overall_status = self._determine_overall_status(requirement_verifications)

        # If there are conflicts, do not retain conflicting parameters
        if overall_status == EvidenceVerificationStatus.CONFLICTING:
            for req_verif in requirement_verifications:
                for conf_id in req_verif.conflicting_parameter_ids:
                    verified_parameters.pop(conf_id, None)

        return EvidenceVerificationResult(
            case_id=test_case.case_id,
            overall_status=overall_status,
            requirement_verifications=requirement_verifications,
            verified_parameters=verified_parameters,
            all_findings=all_findings,
        )

    def _verify_requirement(
        self,
        requirement: RequirementReasoning,
        test_case: TestCase,
        available_evidence_map: dict[str, EvidenceInput],
    ) -> RequirementEvidenceVerification:
        findings: list[str] = []
        evidence_verifications: list[EvidenceItemVerification] = []
        parameter_verifications: list[ParameterVerification] = []
        missing_evidence_ids: list[str] = []
        missing_parameter_ids: list[str] = []
        conflicting_parameter_ids: list[str] = []

        # M9 Minimal Evidence Principle: the blocking set comes from the
        # deterministic necessity classification (criterion closure
        # through the calculation graph). This replaces both the inline
        # referenced/derived derivation and the previous
        # required_for attribute lookup on EvidenceRequirement (which
        # never resolved and silently made evidence non-blocking
        # whenever criteria existed).
        #
        # Ablation: necessity classification off -> conservative
        # pre-M9 semantics (all declared required items block).
        necessity = classify_requirement_necessity(requirement)
        base_regulatory_required = set(necessity.blocking_parameter_ids)

        # 1. Verify Evidence Requirements
        for req_ev in requirement.required_evidence:
            ev_verif = self._verify_evidence_item(req_ev, available_evidence_map)
            evidence_verifications.append(ev_verif)
            findings.extend(ev_verif.findings)
            if self.use_necessity_classification:
                is_needed = necessity.is_blocking_evidence(req_ev.evidence_id)
            else:
                is_needed = True
            if not ev_verif.present and req_ev.required and is_needed:
                missing_evidence_ids.append(req_ev.evidence_id)

        # 2. Verify Parameter Requirements
        for req_param in requirement.required_parameters:
            param_verif = self._verify_parameter(req_param, test_case, available_evidence_map)
            parameter_verifications.append(param_verif)
            findings.extend(param_verif.findings)

            if self.use_necessity_classification:
                is_needed = necessity.is_blocking_parameter(req_param.parameter_id)
            else:
                is_needed = True

            if param_verif.status == ParameterSupportStatus.MISSING:
                if req_param.required and is_needed:
                    missing_parameter_ids.append(req_param.parameter_id)
            elif param_verif.status == ParameterSupportStatus.NULL_VALUE:
                if req_param.required and is_needed:
                    missing_parameter_ids.append(req_param.parameter_id)
            elif param_verif.status == ParameterSupportStatus.CONFLICTING:
                conflicting_parameter_ids.append(req_param.parameter_id)

        # 3. Determine Requirement Status
        status = self._determine_requirement_status(
            requirement=requirement,
            evidence_verifications=evidence_verifications,
            parameter_verifications=parameter_verifications,
            missing_evidence_ids=missing_evidence_ids,
            missing_parameter_ids=missing_parameter_ids,
            conflicting_parameter_ids=conflicting_parameter_ids,
            base_regulatory_required=base_regulatory_required,
            necessity=(
                necessity if self.use_necessity_classification else None
            ),
        )

        return RequirementEvidenceVerification(
            clause_id=requirement.clause_id,
            status=status,
            evidence_verifications=evidence_verifications,
            parameter_verifications=parameter_verifications,
            missing_evidence_ids=missing_evidence_ids,
            missing_parameter_ids=missing_parameter_ids,
            conflicting_parameter_ids=conflicting_parameter_ids,
            findings=findings,
        )

    def _verify_evidence_item(
        self,
        req_ev: EvidenceRequirement,
        available_evidence_map: dict[str, EvidenceInput],
    ) -> EvidenceItemVerification:
        findings: list[str] = []
        evidence_id = req_ev.evidence_id
        required_type = req_ev.evidence_type

        if evidence_id not in available_evidence_map:
            findings.append(f"Required evidence '{evidence_id}' is missing from test case.")
            return EvidenceItemVerification(
                evidence_id=evidence_id,
                required_type=required_type,
                available_type=None,
                present=False,
                type_matched=False,
                is_valid=True,
                findings=findings,
                supported_parameters=[],
                missing_parameters=[],
                null_parameters=[],
                provenance=list(req_ev.provenance),
            )

        available_ev = available_evidence_map[evidence_id]
        available_type = available_ev.evidence_type
        type_matched = (available_type == required_type)

        if not type_matched:
            findings.append(
                f"Evidence '{evidence_id}' type mismatch: required {required_type.value!r}, "
                f"found {available_type.value!r}."
            )

        # Data integrity check
        is_valid = True
        if not isinstance(available_ev.data, dict):
            is_valid = False
            findings.append(f"Evidence '{evidence_id}' data payload is not a valid dictionary.")

        supported_params: list[str] = []
        null_params: list[str] = []

        if isinstance(available_ev.data, dict):
            for key, val in available_ev.data.items():
                if val is None:
                    null_params.append(key)
                else:
                    supported_params.append(key)

        return EvidenceItemVerification(
            evidence_id=evidence_id,
            required_type=required_type,
            available_type=available_type,
            present=True,
            type_matched=type_matched,
            is_valid=is_valid,
            findings=findings,
            supported_parameters=supported_params,
            missing_parameters=[],
            null_parameters=null_params,
            provenance=list(req_ev.provenance),
        )

    def _verify_parameter(
        self,
        req_param: ParameterRequirement,
        test_case: TestCase,
        available_evidence_map: dict[str, EvidenceInput],
    ) -> ParameterVerification:
        findings: list[str] = []
        param_id = req_param.parameter_id

        found_values: list[tuple[str, Any]] = []

        # 1. Search instrument specification
        if isinstance(test_case.instrument, dict):
            if param_id in test_case.instrument:
                found_values.append(("instrument", test_case.instrument[param_id]))
            for alt in PARAM_SYNONYM_MAP.get(param_id, ()):
                if alt in test_case.instrument:
                    val = test_case.instrument[alt]
                    if not any(src == "instrument" and v == val for src, v in found_values):
                        found_values.append((f"instrument.{alt}", val))

        # 2. Search test data
        if isinstance(test_case.test_data, dict):
            if param_id in test_case.test_data:
                found_values.append(("test_data", test_case.test_data[param_id]))
            for alt in PARAM_SYNONYM_MAP.get(param_id, ()):
                if alt in test_case.test_data:
                    val = test_case.test_data[alt]
                    if not any(src == "test_data" and v == val for src, v in found_values):
                        found_values.append((f"test_data.{alt}", val))

        # 3. Search evidence payloads
        for ev_id, ev in available_evidence_map.items():
            if isinstance(ev.data, dict):
                if param_id in ev.data:
                    found_values.append((f"evidence:{ev_id}", ev.data[param_id]))
                for alt in PARAM_SYNONYM_MAP.get(param_id, ()):
                    if alt in ev.data:
                        val = ev.data[alt]
                        if not any(src == f"evidence:{ev_id}" and v == val for src, v in found_values):
                            found_values.append((f"evidence:{ev_id}.{alt}", val))

        if not found_values:
            if req_param.required:
                findings.append(f"Required parameter '{param_id}' not found in any available source.")
            return ParameterVerification(
                parameter_id=param_id,
                status=ParameterSupportStatus.MISSING,
                value=None,
                sources_found=[],
                conflicting_values=[],
                supporting_evidence_ids=[],
                findings=findings,
            )

        # Check for null values
        non_null_values = [(source, val) for source, val in found_values if val is not None]
        sources_found = [source for source, _ in found_values]
        supporting_evidence_ids = [
            source.split("evidence:", 1)[1]
            for source, _ in found_values
            if source.startswith("evidence:")
        ]

        if not non_null_values:
            findings.append(f"Parameter '{param_id}' found with null value in sources: {sources_found}.")
            return ParameterVerification(
                parameter_id=param_id,
                status=ParameterSupportStatus.NULL_VALUE,
                value=None,
                sources_found=sources_found,
                conflicting_values=[],
                supporting_evidence_ids=supporting_evidence_ids,
                findings=findings,
            )

        # Check for conflicting values among non-null values
        first_val = non_null_values[0][1]
        conflicts = [val for _, val in non_null_values if _values_are_conflicting(first_val, val)]

        if conflicts:
            unique_conflicts = list({repr(v): v for _, v in non_null_values}.values())
            findings.append(
                f"Conflicting values detected for parameter '{param_id}': {unique_conflicts} "
                f"across sources {sources_found}."
            )
            return ParameterVerification(
                parameter_id=param_id,
                status=ParameterSupportStatus.CONFLICTING,
                value=None,
                sources_found=sources_found,
                conflicting_values=unique_conflicts,
                supporting_evidence_ids=supporting_evidence_ids,
                findings=findings,
            )

        # Parameter is supported and consistent
        return ParameterVerification(
            parameter_id=param_id,
            status=ParameterSupportStatus.SUPPORTED,
            value=first_val,
            sources_found=sources_found,
            conflicting_values=[],
            supporting_evidence_ids=supporting_evidence_ids,
            findings=findings,
        )

    def _determine_requirement_status(
        self,
        requirement: RequirementReasoning,
        evidence_verifications: list[EvidenceItemVerification],
        parameter_verifications: list[ParameterVerification],
        missing_evidence_ids: list[str],
        missing_parameter_ids: list[str],
        conflicting_parameter_ids: list[str],
        base_regulatory_required: set[str] | None = None,
        necessity: Any | None = None,
    ) -> EvidenceVerificationStatus:
        if conflicting_parameter_ids:
            return EvidenceVerificationStatus.CONFLICTING

        if any(not ev.is_valid for ev in evidence_verifications if ev.present):
            return EvidenceVerificationStatus.INVALID

        # Check evidence type mismatches
        type_mismatches = any(
            ev.present and not ev.type_matched
            for ev in evidence_verifications
        )

        base_req = base_regulatory_required if base_regulatory_required is not None else set()

        # M9: blocking sets come from the deterministic necessity
        # classification (falling back to the conservative legacy
        # computation only when no necessity object is supplied).
        if necessity is not None:
            blocking_evidence_ids = necessity.blocking_evidence_ids
            blocking_param_ids = set(necessity.blocking_parameter_ids)
        else:
            # Ablation / legacy fallback: conservative blocking — every
            # declared required evidence item and parameter blocks.
            blocking_evidence_ids = frozenset(
                e.evidence_id
                for e in requirement.required_evidence
                if e.required
            )
            blocking_param_ids = {
                p.parameter_id
                for p in requirement.required_parameters
                if p.required
            }

        has_required_evidence = any(
            e.evidence_id in blocking_evidence_ids
            for e in requirement.required_evidence
        )
        required_param_count = len(
            [
                p
                for p in requirement.required_parameters
                if p.required and p.parameter_id in blocking_param_ids
            ]
        )
        has_required_params = required_param_count > 0

        all_evidence_present = not missing_evidence_ids
        all_params_present = not missing_parameter_ids

        # If everything required is present and matched
        if (
            (not has_required_evidence or (all_evidence_present and not type_mismatches))
            and (not has_required_params or all_params_present)
        ):
            return EvidenceVerificationStatus.SUPPORTED

        # If completely missing
        if (
            (not has_required_evidence or len(missing_evidence_ids) == len(requirement.required_evidence))
            and (not has_required_params or len(missing_parameter_ids) == required_param_count)
            and (has_required_evidence or has_required_params)
        ):
            return EvidenceVerificationStatus.MISSING

        # If evidence was provided but of wrong type
        if type_mismatches and all_evidence_present:
            return EvidenceVerificationStatus.UNSUPPORTED

        # Partial support
        return EvidenceVerificationStatus.PARTIALLY_SUPPORTED

    def _determine_overall_status(
        self,
        requirement_verifications: list[RequirementEvidenceVerification],
    ) -> EvidenceVerificationStatus:
        if not requirement_verifications:
            return EvidenceVerificationStatus.SUPPORTED

        statuses = {req.status for req in requirement_verifications}

        if EvidenceVerificationStatus.CONFLICTING in statuses:
            return EvidenceVerificationStatus.CONFLICTING

        if EvidenceVerificationStatus.INVALID in statuses:
            return EvidenceVerificationStatus.INVALID

        if statuses == {EvidenceVerificationStatus.SUPPORTED}:
            return EvidenceVerificationStatus.SUPPORTED

        if statuses == {EvidenceVerificationStatus.MISSING}:
            return EvidenceVerificationStatus.MISSING

        if EvidenceVerificationStatus.PARTIALLY_SUPPORTED in statuses or (
            EvidenceVerificationStatus.SUPPORTED in statuses and EvidenceVerificationStatus.MISSING in statuses
        ):
            return EvidenceVerificationStatus.PARTIALLY_SUPPORTED

        if EvidenceVerificationStatus.UNSUPPORTED in statuses:
            return EvidenceVerificationStatus.UNSUPPORTED

        return EvidenceVerificationStatus.PARTIALLY_SUPPORTED


__all__ = [
    "EvidenceVerifier",
    "PARAM_SYNONYM_MAP",
]
