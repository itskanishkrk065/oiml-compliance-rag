from __future__ import annotations

import pytest

from scripts.evaluate_retrieval_comparison import (
    build_expansion_comparison,
    build_findings,
    build_overall_comparison,
    load_expansion_results,
    load_hybrid_results,
    validate_evaluation_k,
    validate_shared_configuration,
)


def test_hybrid_artifact_loads() -> None:
    data = load_hybrid_results()

    assert data["benchmark_version"] == "v1"

    results = data["results"]

    assert "lexical" in results
    assert "semantic" in results
    assert "hybrid" in results


def test_expansion_artifact_loads() -> None:
    data = load_expansion_results()

    assert data["benchmark_version"] == "v1"

    results = data["results"]

    assert set(results) >= {
        "1",
        "3",
        "5",
        "10",
    }


def test_frozen_configurations_match() -> None:
    hybrid = load_hybrid_results()
    expansion = load_expansion_results()

    validate_shared_configuration(
        hybrid,
        expansion,
    )

    validate_evaluation_k(
        hybrid,
        expansion,
    )


def test_main_comparison_contains_all_metrics() -> None:
    hybrid = load_hybrid_results()

    comparison = build_overall_comparison(
        hybrid
    )

    required = {
        "recall@1",
        "recall@3",
        "recall@5",
        "recall@10",
        "precision@1",
        "precision@3",
        "precision@5",
        "precision@10",
        "direct_recall@1",
        "direct_recall@3",
        "direct_recall@5",
        "direct_recall@10",
        "direct_precision@1",
        "direct_precision@3",
        "direct_precision@5",
        "direct_precision@10",
        "context_recall@1",
        "context_recall@3",
        "context_recall@5",
        "context_recall@10",
        "mrr",
        "direct_mrr",
    }

    assert required.issubset(
        comparison
    )


def test_hybrid_recall_at_3_matches_frozen_result() -> None:
    hybrid = load_hybrid_results()

    comparison = build_overall_comparison(
        hybrid
    )

    assert comparison[
        "recall@3"
    ][
        "hybrid"
    ] == pytest.approx(
        0.5750
    )


def test_expansion_recall_at_5_matches_frozen_result() -> None:
    hybrid = load_hybrid_results()
    expansion = load_expansion_results()

    comparison = build_expansion_comparison(
        hybrid,
        expansion,
    )

    row = comparison["5"]

    assert row[
        "primary_recall"
    ][
        "hybrid"
    ] == pytest.approx(
        0.5958333333333333
    )

    assert row[
        "primary_recall"
    ][
        "expanded"
    ] == pytest.approx(
        0.6708333333333333
    )

    assert row[
        "primary_recall"
    ][
        "delta"
    ] == pytest.approx(
        0.075
    )


def test_expansion_has_no_degraded_queries_at_k5() -> None:
    hybrid = load_hybrid_results()
    expansion = load_expansion_results()

    comparison = build_expansion_comparison(
        hybrid,
        expansion,
    )

    assert comparison[
        "5"
    ][
        "degraded_queries"
    ] == 0


def test_expansion_at_k10_does_not_change_primary_recall() -> None:
    hybrid = load_hybrid_results()
    expansion = load_expansion_results()

    comparison = build_expansion_comparison(
        hybrid,
        expansion,
    )

    assert comparison[
        "10"
    ][
        "primary_recall"
    ][
        "delta"
    ] == pytest.approx(
        0.0
    )


def test_findings_are_descriptive() -> None:
    hybrid = load_hybrid_results()
    expansion = load_expansion_results()

    overall = build_overall_comparison(
        hybrid
    )

    expansion_comparison = build_expansion_comparison(
        hybrid,
        expansion,
    )

    findings = build_findings(
        overall,
        expansion_comparison,
    )

    assert findings[
        "relationship_expansion_effect_is_budget_sensitive"
    ] is True

    assert findings[
        "relationship_expansion_degraded_queries@5"
    ] == 0