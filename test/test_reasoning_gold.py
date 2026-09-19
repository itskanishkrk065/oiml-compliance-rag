from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.validate_reasoning_gold import (
    GOLD_PATH,
    STRUCTURE_PATH,
    collect_clause_ids,
    load_gold,
    load_structural_items,
    validate_gold,
)


def test_gold_file_exists():
    assert GOLD_PATH.exists()


def test_structural_model_exists():
    assert STRUCTURE_PATH.exists()


def test_gold_loads_as_object():
    artifact = load_gold()

    assert isinstance(artifact, dict)
    assert artifact["benchmark_version"] == "v1"
    assert artifact["document"] == "OIML R 76-1:2006"


def test_gold_contains_ten_initial_cases():
    artifact = load_gold()

    assert len(artifact["cases"]) == 10


def test_case_ids_are_unique():
    artifact = load_gold()

    case_ids = [
        case["case_id"]
        for case in artifact["cases"]
    ]

    assert len(case_ids) == len(set(case_ids))


def test_expected_case_categories_are_present():
    artifact = load_gold()

    categories = {
        case["category"]
        for case in artifact["cases"]
    }

    expected = {
        "numerical",
        "boundary",
        "conditional",
        "conditional_boundary",
        "cross_clause",
        "insufficient_data",
        "insufficient_context",
        "behavioral",
        "interface",
        "data_information",
    }

    assert categories == expected


def test_required_clauses_exist_in_frozen_model():
    artifact = load_gold()

    clause_ids = collect_clause_ids(
        load_structural_items()
    )

    for case in artifact["cases"]:
        required_clauses = case["ground_truth"]["required_clauses"]

        for clause_id in required_clauses:
            assert clause_id in clause_ids


def test_missing_data_case_declares_missing_parameter():
    artifact = load_gold()

    case = next(
        case
        for case in artifact["cases"]
        if case["case_id"] == "M5-006"
    )

    assert case["ground_truth"]["expected_status"] == "insufficient_data"

    unresolved = case["ground_truth"]["unresolved_items"]

    assert {
        item["parameter_id"]
        for item in unresolved
    } == {"e"}


def test_missing_context_case_declares_missing_clauses():
    artifact = load_gold()

    case = next(
        case
        for case in artifact["cases"]
        if case["case_id"] == "M5-007"
    )

    assert case["ground_truth"]["expected_status"] == "insufficient_context"

    unresolved = case["ground_truth"]["unresolved_items"]

    assert {
        item["clause_id"]
        for item in unresolved
    } == {"3.1.1", "3.1.2"}


def test_mpe_boundary_uses_lte():
    artifact = load_gold()

    case = next(
        case
        for case in artifact["cases"]
        if case["case_id"] == "M5-002"
    )

    criterion = case["ground_truth"]["criteria"][0]

    assert criterion["operator"] == "lte"
    assert criterion["left"] == "abs(observed_error)"
    assert criterion["right"] == "MPE"


def test_conditional_case_uses_strict_greater_than():
    artifact = load_gold()

    case = next(
        case
        for case in artifact["cases"]
        if case["case_id"] == "M5-003"
    )

    applicability = case["ground_truth"]["applicability"][0]

    assert applicability["operator"] == "gt"
    assert applicability["left"] == "n"
    assert applicability["right"] == 4
    assert applicability["when_true"] == "3.6.2.2"


def test_full_gold_validation_passes():
    artifact = load_gold()

    validate_gold(artifact)