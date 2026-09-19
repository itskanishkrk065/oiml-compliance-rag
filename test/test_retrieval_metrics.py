"""
M4.3.3 — Retrieval evaluation semantics tests.

These tests use small fake retrieval-result objects so the metric contract
can be validated independently of the lexical ranking implementation.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path


# ----------------------------------------------------------------------
# Project paths
# ----------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVALUATION_DIR = PROJECT_ROOT / "evaluation"

sys.path.insert(0, str(EVALUATION_DIR))


from retrieval_metrics import (  # noqa: E402
    aggregate_results,
    classify_result,
    context_recall_at_k,
    direct_precision_at_k,
    direct_recall_at_k,
    direct_reciprocal_rank,
    evaluate_query,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


# ----------------------------------------------------------------------
# Fake retrieval result
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class FakeResult:
    retrieval_id: str
    unit_type: str
    clause_id: str | None
    requirement_id: str | None
    section_context: str | None
    section_ancestors: tuple[str, ...]


def result(
    retrieval_id: str,
    unit_type: str = "context",
    clause_id: str | None = None,
    requirement_id: str | None = None,
    section_context: str | None = None,
    section_ancestors: tuple[str, ...] = (),
) -> FakeResult:
    return FakeResult(
        retrieval_id=retrieval_id,
        unit_type=unit_type,
        clause_id=clause_id,
        requirement_id=requirement_id,
        section_context=section_context,
        section_ancestors=section_ancestors,
    )


# ----------------------------------------------------------------------
# Direct vs contextual target semantics
# ----------------------------------------------------------------------


def test_requirement_result_does_not_count_ancestors_as_direct_targets():
    match = classify_result(
        result(
            "r1",
            unit_type="requirement",
            clause_id="3.6.2.2",
            requirement_id="3.6.2.2",
            section_context="3.6.2",
            section_ancestors=("3.6.2", "3.6", "3"),
        ),
        rank=1,
        required_targets={"3.6.2.2"},
        supporting_targets=set(),
    )

    assert match.direct_targets == ("3.6.2.2",)

    assert "3.6" in match.contextual_targets

    assert match.required_direct_hits == ("3.6.2.2",)


def test_context_result_directly_represents_its_section():
    match = classify_result(
        result(
            "r1",
            unit_type="context",
            section_context="3.6.1",
            section_ancestors=("3.6.1", "3.6", "3"),
        ),
        rank=1,
        required_targets={"3.6.1"},
        supporting_targets=set(),
    )

    assert match.direct_targets == ("3.6.1",)

    assert match.required_direct_hits == ("3.6.1",)


# ----------------------------------------------------------------------
# Precision semantics
# ----------------------------------------------------------------------


def test_single_result_cannot_inflate_precision_with_ancestors():
    matches = [
        classify_result(
            result(
                "r1",
                unit_type="requirement",
                clause_id="3.6.2.2",
                requirement_id="3.6.2.2",
                section_context="3.6.2",
                section_ancestors=("3.6.2", "3.6", "3"),
            ),
            rank=1,
            required_targets={"3.6.2.2"},
            supporting_targets=set(),
        )
    ]

    assert precision_at_k(
        {"3.6.2.2"},
        matches,
        1,
    ) == 1.0


def test_irrelevant_result_reduces_precision():
    matches = [
        classify_result(
            result(
                "r1",
                section_context="2",
            ),
            rank=1,
            required_targets={"3.6.1"},
            supporting_targets=set(),
        ),
        classify_result(
            result(
                "r2",
                section_context="3.6.1",
            ),
            rank=2,
            required_targets={"3.6.1"},
            supporting_targets=set(),
        ),
    ]

    assert precision_at_k(
        {"3.6.1"},
        matches,
        2,
    ) == 0.5


def test_direct_precision_requires_exact_target():
    matches = [
        classify_result(
            result(
                "r1",
                unit_type="requirement",
                clause_id="3.6.2.2",
                requirement_id="3.6.2.2",
                section_context="3.6.2",
                section_ancestors=("3.6.2", "3.6"),
            ),
            rank=1,
            required_targets={"3.6.2"},
            supporting_targets=set(),
        ),
        classify_result(
            result(
                "r2",
                unit_type="context",
                section_context="3.6.2",
            ),
            rank=2,
            required_targets={"3.6.2"},
            supporting_targets=set(),
        ),
    ]

    assert direct_precision_at_k(
        {"3.6.2"},
        matches,
        2,
    ) == 0.5


# ----------------------------------------------------------------------
# Recall semantics
# ----------------------------------------------------------------------


def test_contextual_hit_counts_for_primary_recall():
    matches = [
        classify_result(
            result(
                "r1",
                unit_type="requirement",
                clause_id="3.6.2.2",
                requirement_id="3.6.2.2",
                section_context="3.6.2",
                section_ancestors=("3.6.2", "3.6", "3"),
            ),
            rank=1,
            required_targets={"3.6.2"},
            supporting_targets=set(),
        )
    ]

    assert recall_at_k(
        {"3.6.2"},
        matches,
        1,
    ) == 1.0

    assert direct_recall_at_k(
        {"3.6.2"},
        matches,
        1,
    ) == 0.0

    assert context_recall_at_k(
        {"3.6.2"},
        matches,
        1,
    ) == 1.0


def test_direct_retrieval_is_distinguished_from_contextual_retrieval():
    matches = [
        classify_result(
            result(
                "r1",
                unit_type="requirement",
                clause_id="3.6.2.2",
                requirement_id="3.6.2.2",
                section_context="3.6.2",
                section_ancestors=("3.6.2", "3.6", "3"),
            ),
            rank=1,
            required_targets={"3.6.2.2"},
            supporting_targets=set(),
        )
    ]

    assert direct_recall_at_k(
        {"3.6.2.2"},
        matches,
        1,
    ) == 1.0

    assert context_recall_at_k(
        {"3.6.2.2"},
        matches,
        1,
    ) == 0.0


def test_multi_target_recall_is_target_coverage():
    matches = [
        classify_result(
            result(
                "r1",
                unit_type="context",
                section_context="3.5.1",
            ),
            rank=1,
            required_targets={"3.5.1", "3.1.1"},
            supporting_targets=set(),
        ),
        classify_result(
            result(
                "r2",
                unit_type="context",
                section_context="3.1.1",
            ),
            rank=2,
            required_targets={"3.5.1", "3.1.1"},
            supporting_targets=set(),
        ),
    ]

    assert recall_at_k(
        {"3.5.1", "3.1.1"},
        matches,
        1,
    ) == 0.5

    assert recall_at_k(
        {"3.5.1", "3.1.1"},
        matches,
        2,
    ) == 1.0


# ----------------------------------------------------------------------
# MRR semantics
# ----------------------------------------------------------------------


def test_mrr_uses_first_primary_hit():
    matches = [
        classify_result(
            result(
                "r1",
                section_context="2",
            ),
            rank=1,
            required_targets={"3.6.1"},
            supporting_targets=set(),
        ),
        classify_result(
            result(
                "r2",
                section_context="3.6.1",
            ),
            rank=2,
            required_targets={"3.6.1"},
            supporting_targets=set(),
        ),
    ]

    assert reciprocal_rank(
        {"3.6.1"},
        matches,
    ) == 0.5


def test_direct_mrr_requires_exact_target():
    matches = [
        classify_result(
            result(
                "r1",
                unit_type="requirement",
                clause_id="3.6.2.2",
                requirement_id="3.6.2.2",
                section_context="3.6.2",
                section_ancestors=("3.6.2", "3.6"),
            ),
            rank=1,
            required_targets={"3.6.2"},
            supporting_targets=set(),
        ),
        classify_result(
            result(
                "r2",
                unit_type="context",
                section_context="3.6.2",
            ),
            rank=2,
            required_targets={"3.6.2"},
            supporting_targets=set(),
        ),
    ]

    assert reciprocal_rank(
        {"3.6.2"},
        matches,
    ) == 1.0

    assert direct_reciprocal_rank(
        {"3.6.2"},
        matches,
    ) == 0.5


# ----------------------------------------------------------------------
# Supporting-target semantics
# ----------------------------------------------------------------------


def test_supporting_target_does_not_count_as_primary_relevance():
    match = classify_result(
        result(
            "r1",
            section_context="3.7",
        ),
        rank=1,
        required_targets={"3.6.1"},
        supporting_targets={"3.7"},
    )

    assert match.supporting_hits == ("3.7",)

    assert not match.is_primary_hit

    assert precision_at_k(
        {"3.6.1"},
        [match],
        1,
    ) == 0.0


# ----------------------------------------------------------------------
# Complete query evaluation
# ----------------------------------------------------------------------


def test_evaluate_query_produces_direct_and_context_metrics():
    query = {
        "query_id": "QTEST",
        "query": "repeatability",
        "query_type": "direct",
        "difficulty": "easy",
        "required_sections": ["3.6.1"],
        "supporting_sections": ["3.6"],
    }

    results = [
        result(
            "r1",
            unit_type="requirement",
            clause_id="3.6.2.2",
            requirement_id="3.6.2.2",
            section_context="3.6.2",
            section_ancestors=("3.6.2", "3.6.2", "3.6", "3"),
        ),
        result(
            "r2",
            unit_type="context",
            section_context="3.6.1",
            section_ancestors=("3.6.1", "3.6", "3"),
        ),
    ]

    evaluated = evaluate_query(
        results,
        query,
    )

    assert evaluated["metrics"]["recall@1"] == 0.0

    assert evaluated["metrics"]["recall@3"] == 1.0

    assert evaluated["metrics"]["direct_recall@3"] == 1.0

    assert evaluated["metrics"]["mrr"] == 0.5

    assert evaluated["metrics"]["direct_mrr"] == 0.5


# ----------------------------------------------------------------------
# Edge cases
# ----------------------------------------------------------------------


def test_empty_metric_inputs_are_safe():
    assert precision_at_k(
        set(),
        [],
        1,
    ) == 0.0

    assert recall_at_k(
        set(),
        [],
        1,
    ) == 0.0

    assert direct_recall_at_k(
        set(),
        [],
        1,
    ) == 0.0

    assert context_recall_at_k(
        set(),
        [],
        1,
    ) == 0.0

    assert reciprocal_rank(
        set(),
        [],
    ) == 0.0

    assert direct_reciprocal_rank(
        set(),
        [],
    ) == 0.0


def test_aggregate_results_macro_averages_queries():
    query_results = [
        {
            "metrics": {
                "recall@1": 1.0,
                "precision@1": 1.0,
            }
        },
        {
            "metrics": {
                "recall@1": 0.0,
                "precision@1": 0.5,
            }
        },
    ]

    aggregated = aggregate_results(
        query_results
    )

    assert aggregated["recall@1"] == 0.5

    assert aggregated["precision@1"] == 0.75