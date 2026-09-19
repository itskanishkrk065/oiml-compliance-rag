from __future__ import annotations

import json
from pathlib import Path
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
from evidence.evidence_verifier import EvidenceVerifier
from evaluation.evidence_metrics import (
    evaluate_evidence_benchmark,
    evaluate_evidence_case,
)


BENCHMARK_PATH = Path("data/benchmarks/evidence_gold_v1.json")


def load_benchmark_cases():
    with open(BENCHMARK_PATH, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    return data["cases"]


def build_models_from_benchmark_case(raw_case: dict):
    # Build TestCase
    tc_data = raw_case["test_case"]
    evidence_inputs = []
    for ev in tc_data.get("evidence", []):
        evidence_inputs.append(
            EvidenceInput.model_construct(
                evidence_id=ev["evidence_id"],
                evidence_type=EvidenceType(ev["evidence_type"]),
                description=ev.get("description", ""),
                data=ev.get("data"),
            )
        )

    test_case = TestCase(
        case_id=tc_data["case_id"],
        instrument=tc_data.get("instrument", {}),
        test_data=tc_data.get("test_data", {}),
        evidence=evidence_inputs,
    )

    # Build ReasoningOutput
    requirements = []
    for req_data in raw_case.get("reasoning_requirements", []):
        params = [
            ParameterRequirement(
                parameter_id=p["parameter_id"],
                description=p.get("description", p["parameter_id"]),
                required=p.get("required", True),
                source=p.get("source", "test_case"),
            )
            for p in req_data.get("required_parameters", [])
        ]
        evidence_reqs = [
            EvidenceRequirement(
                evidence_id=e["evidence_id"],
                description=e.get("description", e["evidence_id"]),
                evidence_type=EvidenceType(e["evidence_type"]),
                required=e.get("required", True),
                supports=e.get("supports", []),
                provenance=[
                    ReasoningProvenance(
                        source_type=SourceType.REGULATORY,
                        clause_id=req_data["clause_id"],
                        explanation="Gold requirement",
                    )
                ],
            )
            for e in req_data.get("required_evidence", [])
        ]

        requirements.append(
            RequirementReasoning(
                clause_id=req_data["clause_id"],
                interpretation="Benchmark requirement",
                applicability=ApplicabilityReasoning(
                    status="true",
                    explanation="Applies unconditionally",
                ),
                obligations=[],
                required_parameters=params,
                calculations=[],
                criteria=[],
                required_evidence=evidence_reqs,
                dependencies=[],
                provenance=[],
            )
        )

    reasoning_output = ReasoningOutput(
        reasoning_id=f"REASONING_{raw_case['case_id']}",
        status=ReasoningStatus.READY,
        requirements=requirements,
        unresolved_items=[],
        overall_interpretation="Benchmark evaluation",
        provenance=[],
    )

    return test_case, reasoning_output


def test_evidence_gold_benchmark_cases():
    cases = load_benchmark_cases()
    verifier = EvidenceVerifier()
    evaluations = []

    for raw_case in cases:
        test_case, reasoning_output = build_models_from_benchmark_case(raw_case)
        actual_result = verifier.verify(reasoning_output, test_case)
        case_eval = evaluate_evidence_case(actual_result, raw_case)
        evaluations.append(case_eval)

        assert case_eval.passed is True, (
            f"Case {raw_case['case_id']} failed evaluation:\n"
            f"Expected status: {case_eval.expected_status}, Actual: {case_eval.actual_status}\n"
            f"Params match: {case_eval.parameters_match}\n"
            f"Missing evidence match: {case_eval.missing_evidence_match}\n"
            f"Missing params match: {case_eval.missing_parameters_match}\n"
            f"Conflict match: {case_eval.conflict_match}\n"
            f"Findings: {actual_result.all_findings}"
        )

    report = evaluate_evidence_benchmark(evaluations)
    assert report.is_perfect is True
    assert report.total_cases == 10
    assert report.passed_cases == 10
    assert report.status_accuracy == 1.0
    assert report.parameter_accuracy == 1.0
    assert report.missing_evidence_accuracy == 1.0
    assert report.missing_parameter_accuracy == 1.0
    assert report.conflict_accuracy == 1.0
