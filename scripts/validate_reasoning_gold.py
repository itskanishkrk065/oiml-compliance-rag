from __future__ import annotations

import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]

GOLD_PATH = PROJECT_ROOT / "data" / "benchmarks" / "reasoning_gold_v1.json"
STRUCTURE_PATH = (
    PROJECT_ROOT
    / "data"
    / "knowledge_base"
    / "r76_structure_v3_2.json"
)


VALID_DIFFICULTIES = {
    "easy",
    "medium",
    "hard",
}

VALID_CONTEXT_MODES = {
    "controlled",
    "rag",
}

VALID_STATUSES = {
    "ready",
    "insufficient_data",
    "insufficient_context",
    "invalid_reasoning",
    "unsupported",
}

REQUIRED_CASE_FIELDS = {
    "case_id",
    "category",
    "difficulty",
    "context_mode",
    "query",
    "test_case",
    "ground_truth",
}

REQUIRED_GROUND_TRUTH_FIELDS = {
    "required_clauses",
    "required_parameters",
    "applicability",
    "calculations",
    "criteria",
    "required_evidence",
    "dependencies",
    "expected_status",
}


def load_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_gold() -> dict[str, Any]:
    artifact = load_json(GOLD_PATH)

    if not isinstance(artifact, dict):
        raise ValueError("Gold benchmark root must be a JSON object.")

    return artifact


def load_structural_items() -> list[dict[str, Any]]:
    artifact = load_json(STRUCTURE_PATH)

    if isinstance(artifact, dict):
        for key in ("items", "clauses", "records"):
            value = artifact.get(key)
            if isinstance(value, list):
                return value

    if isinstance(artifact, list):
        return artifact

    raise ValueError(
        "Could not locate structural records in "
        f"{STRUCTURE_PATH}."
    )


def collect_clause_ids(items: list[dict[str, Any]]) -> set[str]:
    clause_ids: set[str] = set()

    for item in items:
        if not isinstance(item, dict):
            continue

        clause_id = item.get("clause_id")
        if isinstance(clause_id, str) and clause_id.strip():
            clause_ids.add(clause_id.strip())

        identifier = item.get("identifier")
        if isinstance(identifier, str) and identifier.strip():
            clause_ids.add(identifier.strip())

    return clause_ids


def assert_unique(values: list[str], label: str) -> None:
    duplicates = sorted(
        {
            value
            for value in values
            if values.count(value) > 1
        }
    )

    if duplicates:
        raise ValueError(
            f"{label} contains duplicates: {duplicates}"
        )


def validate_case(
    case: dict[str, Any],
    index: int,
    clause_ids: set[str],
) -> None:
    missing = REQUIRED_CASE_FIELDS - set(case)
    if missing:
        raise ValueError(
            f"Case #{index} missing fields: {sorted(missing)}"
        )

    case_id = case["case_id"]

    if not isinstance(case_id, str) or not case_id.strip():
        raise ValueError(
            f"Case #{index} has invalid case_id."
        )

    if case["difficulty"] not in VALID_DIFFICULTIES:
        raise ValueError(
            f"{case_id}: invalid difficulty "
            f"{case['difficulty']!r}"
        )

    if case["context_mode"] not in VALID_CONTEXT_MODES:
        raise ValueError(
            f"{case_id}: invalid context_mode "
            f"{case['context_mode']!r}"
        )

    if not isinstance(case["query"], str) or not case["query"].strip():
        raise ValueError(
            f"{case_id}: query must be a non-empty string."
        )

    if not isinstance(case["test_case"], dict):
        raise ValueError(
            f"{case_id}: test_case must be an object."
        )

    ground_truth = case["ground_truth"]

    if not isinstance(ground_truth, dict):
        raise ValueError(
            f"{case_id}: ground_truth must be an object."
        )

    missing_gt = REQUIRED_GROUND_TRUTH_FIELDS - set(ground_truth)
    if missing_gt:
        raise ValueError(
            f"{case_id}: ground_truth missing fields: "
            f"{sorted(missing_gt)}"
        )

    status = ground_truth["expected_status"]
    if status not in VALID_STATUSES:
        raise ValueError(
            f"{case_id}: invalid expected_status {status!r}"
        )

    for field in (
        "required_clauses",
        "required_parameters",
        "applicability",
        "calculations",
        "criteria",
        "required_evidence",
        "dependencies",
    ):
        if not isinstance(ground_truth[field], list):
            raise ValueError(
                f"{case_id}: ground_truth.{field} must be a list."
            )

    required_clauses = ground_truth["required_clauses"]
    dependencies = ground_truth["dependencies"]

    for clause_id in required_clauses:
        if not isinstance(clause_id, str) or not clause_id.strip():
            raise ValueError(
                f"{case_id}: invalid required clause ID: "
                f"{clause_id!r}"
            )

        if clause_id not in clause_ids:
            raise ValueError(
                f"{case_id}: required clause {clause_id!r} "
                "does not exist in the frozen structural model."
            )

    for clause_id in dependencies:
        if not isinstance(clause_id, str) or not clause_id.strip():
            raise ValueError(
                f"{case_id}: invalid dependency clause ID: "
                f"{clause_id!r}"
            )

        if clause_id not in clause_ids:
            raise ValueError(
                f"{case_id}: dependency clause {clause_id!r} "
                "does not exist in the frozen structural model."
            )

    all_target_clauses = set(required_clauses)

    for dependency in dependencies:
        if dependency in all_target_clauses:
            continue

    if status == "insufficient_data":
        unresolved = ground_truth.get("unresolved_items", [])

        if not isinstance(unresolved, list) or not unresolved:
            raise ValueError(
                f"{case_id}: insufficient_data cases must contain "
                "unresolved_items."
            )

    if status == "insufficient_context":
        unresolved = ground_truth.get("unresolved_items", [])

        if not isinstance(unresolved, list) or not unresolved:
            raise ValueError(
                f"{case_id}: insufficient_context cases must contain "
                "unresolved_items."
            )


def validate_gold(artifact: dict[str, Any]) -> None:
    required_root_fields = {
        "benchmark",
        "benchmark_version",
        "document",
        "purpose",
        "ground_truth_level",
        "context_modes",
        "evaluation_principle",
        "cases",
    }

    missing = required_root_fields - set(artifact)
    if missing:
        raise ValueError(
            f"Benchmark root missing fields: {sorted(missing)}"
        )

    if artifact["benchmark_version"] != "v1":
        raise ValueError(
            "Unexpected benchmark version: "
            f"{artifact['benchmark_version']!r}"
        )

    if artifact["document"] != "OIML R 76-1:2006":
        raise ValueError(
            "Unexpected benchmark document: "
            f"{artifact['document']!r}"
        )

    cases = artifact["cases"]

    if not isinstance(cases, list):
        raise ValueError("Benchmark cases must be a list.")

    if len(cases) != 10:
        raise ValueError(
            f"Expected exactly 10 initial M5 cases, got {len(cases)}."
        )

    items = load_structural_items()
    clause_ids = collect_clause_ids(items)

    if not clause_ids:
        raise ValueError(
            "No clause IDs could be extracted from the frozen "
            "regulatory structural model."
        )

    case_ids: list[str] = []

    for index, case in enumerate(cases, start=1):
        if not isinstance(case, dict):
            raise ValueError(
                f"Case #{index} must be a JSON object."
            )

        validate_case(
            case=case,
            index=index,
            clause_ids=clause_ids,
        )

        case_ids.append(case["case_id"])

    assert_unique(case_ids, "case IDs")


def main() -> None:
    artifact = load_gold()
    validate_gold(artifact)

    print("=" * 80)
    print("M5.5 — REASONING GOLD BENCHMARK VALIDATION")
    print("=" * 80)
    print()
    print(f"Gold benchmark : {GOLD_PATH}")
    print(f"Cases          : {len(artifact['cases'])}")
    print()
    print("Validation checks:")
    print("  Case IDs                 : PASS")
    print("  Case structure           : PASS")
    print("  Difficulty values        : PASS")
    print("  Context modes            : PASS")
    print("  Expected statuses        : PASS")
    print("  Clause references        : PASS")
    print("  Ground-truth structure   : PASS")
    print()
    print("M5.5 GOLD VALIDATION: PASS")


if __name__ == "__main__":
    main()