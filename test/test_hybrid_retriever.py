"""
M4.5.3 — Hybrid retriever unit tests.

These tests validate the hybrid retrieval mechanics independently
from the 40-query regulatory benchmark.

The tests deliberately use fake lexical and semantic retrievers so
that:

    - no embedding model is required
    - no external network access is required
    - structural scoring can be tested deterministically
    - score fusion can be tested exactly
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from retrieval.hybrid_retriever import HybridRetriever


# ----------------------------------------------------------------------
# Fake retrieval results
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class FakeResult:
    retrieval_id: str
    score: float
    rank: int


class FakeRetriever:
    def __init__(
        self,
        results: list[FakeResult],
    ) -> None:
        self.results = results

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
    ) -> list[FakeResult]:
        return self.results[:top_k]


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------


def unit(
    retrieval_id: str,
    section_context: str | None = None,
    ancestors: tuple[str, ...] = (),
    unit_type: str = "context",
) -> dict:
    return {
        "retrieval_id": retrieval_id,
        "unit_type": unit_type,
        "clause_id": section_context,
        "requirement_id": (
            section_context
            if unit_type == "requirement"
            else None
        ),
        "context": {
            "section_context": section_context,
            "section_ancestors": list(ancestors),
        },
        "text": f"Text for {retrieval_id}",
        "retrieval_text": f"Text for {retrieval_id}",
        "provenance": {
            "source": "test",
        },
    }


def build_retriever(
    units: list[dict],
    lexical_results: list[FakeResult],
    semantic_results: list[FakeResult],
    **kwargs,
) -> HybridRetriever:
    return HybridRetriever(
        retrieval_units=units,
        lexical_retriever=FakeRetriever(
            lexical_results
        ),
        semantic_retriever=FakeRetriever(
            semantic_results
        ),
        **kwargs,
    )


# ----------------------------------------------------------------------
# Initialization
# ----------------------------------------------------------------------


def test_empty_units_are_rejected():
    with pytest.raises(ValueError):
        HybridRetriever(
            retrieval_units=[],
            lexical_retriever=FakeRetriever([]),
            semantic_retriever=FakeRetriever([]),
        )


def test_duplicate_retrieval_ids_are_rejected():
    units = [
        unit("r1", "3.6"),
        unit("r1", "3.7"),
    ]

    with pytest.raises(ValueError):
        build_retriever(
            units,
            [],
            [],
        )


def test_weights_must_sum_to_one():
    units = [
        unit("r1", "3.6"),
    ]

    with pytest.raises(ValueError):
        build_retriever(
            units,
            [],
            [],
            lexical_weight=0.5,
            semantic_weight=0.5,
            structural_weight=0.5,
        )


def test_negative_weight_is_rejected():
    units = [
        unit("r1", "3.6"),
    ]

    with pytest.raises(ValueError):
        build_retriever(
            units,
            [],
            [],
            lexical_weight=-0.1,
            semantic_weight=0.6,
            structural_weight=0.5,
        )


def test_anchor_k_cannot_exceed_candidate_k():
    units = [
        unit("r1", "3.6"),
    ]

    with pytest.raises(ValueError):
        build_retriever(
            units,
            [],
            [],
            candidate_k=5,
            anchor_k=6,
        )


# ----------------------------------------------------------------------
# Score normalization
# ----------------------------------------------------------------------


def test_min_max_normalization():
    values = [1.0, 2.0, 3.0]

    normalized = HybridRetriever._min_max_normalize(
        values
    )

    assert normalized == [
        0.0,
        0.5,
        1.0,
    ]


def test_equal_positive_scores_normalize_to_one():
    values = [0.5, 0.5, 0.5]

    normalized = HybridRetriever._min_max_normalize(
        values
    )

    assert normalized == [
        1.0,
        1.0,
        1.0,
    ]


def test_equal_zero_scores_normalize_to_zero():
    values = [0.0, 0.0, 0.0]

    normalized = HybridRetriever._min_max_normalize(
        values
    )

    assert normalized == [
        0.0,
        0.0,
        0.0,
    ]


def test_empty_normalization_is_safe():
    assert (
        HybridRetriever._min_max_normalize([])
        == []
    )


# ----------------------------------------------------------------------
# Candidate union
# ----------------------------------------------------------------------


def test_candidate_union_contains_lexical_and_semantic_results():
    units = [
        unit("lexical"),
        unit("semantic"),
        unit("both"),
    ]

    retriever = build_retriever(
        units,
        lexical_results=[
            FakeResult("lexical", 0.8, 1),
            FakeResult("both", 0.5, 2),
        ],
        semantic_results=[
            FakeResult("semantic", 0.9, 1),
            FakeResult("both", 0.7, 2),
        ],
    )

    results = retriever.retrieve(
        "test",
        top_k=10,
    )

    ids = {
        result.retrieval_id
        for result in results
    }

    assert ids == {
        "lexical",
        "semantic",
        "both",
    }


def test_shared_candidate_preserves_both_scores():
    units = [
        unit("both", "3.6"),
        unit("other", "3.7"),
    ]

    retriever = build_retriever(
        units,
        lexical_results=[
            FakeResult("both", 0.8, 1),
        ],
        semantic_results=[
            FakeResult("both", 0.7, 1),
        ],
    )

    results = retriever.retrieve(
        "test",
        top_k=1,
    )

    result = results[0]

    assert result.retrieval_id == "both"
    assert result.lexical_score == 0.8
    assert result.semantic_score == 0.7
    assert result.lexical_rank == 1
    assert result.semantic_rank == 1


# ----------------------------------------------------------------------
# Structural relationships
# ----------------------------------------------------------------------


def test_same_section_gets_structural_support():
    candidate = unit(
        "candidate",
        section_context="3.6.2",
        ancestors=(
            "3.6.2",
            "3.6",
            "3",
        ),
    )

    anchor = unit(
        "anchor",
        section_context="3.6.2",
        ancestors=(
            "3.6.2",
            "3.6",
            "3",
        ),
    )

    score, reason = (
        HybridRetriever._structural_relationship(
            candidate,
            anchor,
        )
    )

    assert score == 0.95
    assert reason == (
        "same section context (3.6.2)"
    )


def test_parent_child_relationship_gets_support():
    candidate = unit(
        "candidate",
        section_context="3.6.2",
        ancestors=(
            "3.6.2",
            "3.6",
            "3",
        ),
    )

    anchor = unit(
        "anchor",
        section_context="3.6",
        ancestors=(
            "3.6",
            "3",
        ),
    )

    score, reason = (
        HybridRetriever._structural_relationship(
            candidate,
            anchor,
        )
    )

    assert score == 0.90
    assert reason is not None


def test_sibling_sections_get_shared_parent_support():
    candidate = unit(
        "candidate",
        section_context="3.6.2",
        ancestors=(
            "3.6.2",
            "3.6",
            "3",
        ),
    )

    anchor = unit(
        "anchor",
        section_context="3.6.1",
        ancestors=(
            "3.6.1",
            "3.6",
            "3",
        ),
    )

    score, reason = (
        HybridRetriever._structural_relationship(
            candidate,
            anchor,
        )
    )

    assert score == 0.70
    assert reason == (
        "shared immediate structural parent (3.6)"
    )


def test_unrelated_sections_have_no_structural_support():
    candidate = unit(
        "candidate",
        section_context="3.6",
        ancestors=(
            "3.6",
            "3",
        ),
    )

    anchor = unit(
        "anchor",
        section_context="5.5",
        ancestors=(
            "5.5",
            "5",
        ),
    )

    score, reason = (
        HybridRetriever._structural_relationship(
            candidate,
            anchor,
        )
    )

    assert score == 0.0
    assert reason is None


def test_same_unit_has_no_structural_self_support():
    candidate = unit(
        "same",
        section_context="3.6",
        ancestors=(
            "3.6",
            "3",
        ),
    )

    score, reason = (
        HybridRetriever._structural_relationship(
            candidate,
            candidate,
        )
    )

    assert score == 0.0
    assert reason is None


# ----------------------------------------------------------------------
# Structural anchor behavior
# ----------------------------------------------------------------------


def test_structural_support_comes_from_retrieved_anchors():
    units = [
        unit(
            "anchor",
            section_context="3.6.2",
            ancestors=(
                "3.6.2",
                "3.6",
                "3",
            ),
        ),
        unit(
            "sibling",
            section_context="3.6.2.2",
            ancestors=(
                "3.6.2.2",
                "3.6.2",
                "3.6",
                "3",
            ),
        ),
        unit(
            "unrelated",
            section_context="5.5",
            ancestors=(
                "5.5",
                "5",
            ),
        ),
    ]

    retriever = build_retriever(
        units,
        lexical_results=[
            FakeResult("anchor", 1.0, 1),
        ],
        semantic_results=[
            FakeResult("anchor", 1.0, 1),
        ],
        candidate_k=5,
        anchor_k=1,
    )

    results = retriever.retrieve(
        "test",
        top_k=10,
    )

    result_by_id = {
        result.retrieval_id: result
        for result in results
    }

    assert (
        result_by_id["sibling"].structural_score
        > 0.0
    )

    assert (
        result_by_id["unrelated"].structural_score
        == 0.0
    )


# ----------------------------------------------------------------------
# Hybrid score
# ----------------------------------------------------------------------


def test_candidate_with_both_signals_is_ranked():
    units = [
        unit("both", "3.6"),
        unit("lexical_only", "5.5"),
        unit("semantic_only", "4.4"),
    ]

    retriever = build_retriever(
        units,
        lexical_results=[
            FakeResult("both", 1.0, 1),
            FakeResult("lexical_only", 0.5, 2),
        ],
        semantic_results=[
            FakeResult("both", 1.0, 1),
            FakeResult("semantic_only", 0.5, 2),
        ],
        structural_weight=0.0,
        lexical_weight=0.5,
        semantic_weight=0.5,
    )

    results = retriever.retrieve(
        "test",
        top_k=3,
    )

    assert results[0].retrieval_id == "both"


def test_structural_signal_can_break_a_tie():
    units = [
        unit(
            "anchor",
            section_context="3.6",
            ancestors=(
                "3.6",
                "3",
            ),
        ),
        unit(
            "related",
            section_context="3.6.1",
            ancestors=(
                "3.6.1",
                "3.6",
                "3",
            ),
        ),
        unit(
            "unrelated",
            section_context="5.5",
            ancestors=(
                "5.5",
                "5",
            ),
        ),
    ]

    retriever = build_retriever(
        units,
        lexical_results=[
            FakeResult("anchor", 1.0, 1),
            FakeResult("related", 0.5, 2),
            FakeResult("unrelated", 0.5, 3),
        ],
        semantic_results=[
            FakeResult("anchor", 1.0, 1),
            FakeResult("related", 0.5, 2),
            FakeResult("unrelated", 0.5, 3),
        ],
        lexical_weight=0.4,
        semantic_weight=0.4,
        structural_weight=0.2,
    )

    results = retriever.retrieve(
        "test",
        top_k=3,
    )

    assert results[0].retrieval_id == "anchor"

    related = next(
        result
        for result in results
        if result.retrieval_id == "related"
    )

    unrelated = next(
        result
        for result in results
        if result.retrieval_id == "unrelated"
    )

    assert (
        related.structural_score
        > unrelated.structural_score
    )


# ----------------------------------------------------------------------
# Deterministic ranking
# ----------------------------------------------------------------------


def test_ranking_is_deterministic():
    units = [
        unit("b", "3.6"),
        unit("a", "3.6"),
    ]

    lexical = [
        FakeResult("b", 0.5, 1),
        FakeResult("a", 0.5, 2),
    ]

    semantic = [
        FakeResult("b", 0.5, 1),
        FakeResult("a", 0.5, 2),
    ]

    retriever = build_retriever(
        units,
        lexical,
        semantic,
        structural_weight=0.0,
        lexical_weight=0.5,
        semantic_weight=0.5,
    )

    first = retriever.retrieve(
        "test",
        top_k=2,
    )

    second = retriever.retrieve(
        "test",
        top_k=2,
    )

    assert [
        result.retrieval_id
        for result in first
    ] == [
        result.retrieval_id
        for result in second
    ]


def test_retrieval_id_is_final_tie_breaker():
    units = [
        unit("b", "3.6"),
        unit("a", "3.6"),
    ]

    retriever = build_retriever(
        units,
        lexical_results=[
            FakeResult("b", 0.5, 1),
            FakeResult("a", 0.5, 2),
        ],
        semantic_results=[
            FakeResult("b", 0.5, 1),
            FakeResult("a", 0.5, 2),
        ],
        lexical_weight=0.5,
        semantic_weight=0.5,
        structural_weight=0.0,
    )

    results = retriever.retrieve(
        "test",
        top_k=2,
    )

    assert [
        result.retrieval_id
        for result in results
    ] == [
        "a",
        "b",
    ]


# ----------------------------------------------------------------------
# Result contract
# ----------------------------------------------------------------------


def test_result_preserves_authoritative_metadata():
    units = [
        {
            **unit(
                "r1",
                section_context="3.6.1",
                ancestors=(
                    "3.6.1",
                    "3.6",
                    "3",
                ),
                unit_type="requirement",
            ),
            "text": "Authoritative regulatory text.",
            "retrieval_text": "Search representation.",
            "provenance": {
                "page": 42,
                "source": "OIML R 76-1:2006",
            },
        }
    ]

    retriever = build_retriever(
        units,
        lexical_results=[
            FakeResult("r1", 1.0, 1),
        ],
        semantic_results=[
            FakeResult("r1", 1.0, 1),
        ],
    )

    results = retriever.retrieve(
        "repeatability",
        top_k=1,
    )

    result = results[0]

    assert result.text == (
        "Authoritative regulatory text."
    )

    assert result.retrieval_text == (
        "Search representation."
    )

    assert result.provenance == {
        "page": 42,
        "source": "OIML R 76-1:2006",
    }

    assert result.section_context == "3.6.1"

    assert result.section_ancestors == (
        "3.6.1",
        "3.6",
        "3",
    )


def test_result_targets_matches_retrieval_contract():
    units = [
        unit(
            "r1",
            section_context="3.6.2.2",
            ancestors=(
                "3.6.2.2",
                "3.6.2",
                "3.6",
                "3",
            ),
            unit_type="requirement",
        )
    ]

    retriever = build_retriever(
        units,
        lexical_results=[
            FakeResult("r1", 1.0, 1),
        ],
        semantic_results=[
            FakeResult("r1", 1.0, 1),
        ],
    )

    result = retriever.retrieve(
        "test",
        top_k=1,
    )[0]

    targets = retriever.result_targets(
        result
    )

    assert "3.6.2.2" in targets
    assert "3.6.2" in targets
    assert "3.6" in targets
    assert "3" in targets


# ----------------------------------------------------------------------
# Validation of retrieval arguments
# ----------------------------------------------------------------------


def test_empty_query_is_rejected():
    units = [
        unit("r1"),
    ]

    retriever = build_retriever(
        units,
        [],
        [],
    )

    with pytest.raises(ValueError):
        retriever.retrieve("")


def test_invalid_top_k_is_rejected():
    units = [
        unit("r1"),
    ]

    retriever = build_retriever(
        units,
        [],
        [],
    )

    with pytest.raises(ValueError):
        retriever.retrieve(
            "test",
            top_k=0,
        )


def test_invalid_candidate_k_is_rejected():
    units = [
        unit("r1"),
    ]

    retriever = build_retriever(
        units,
        [],
        [],
    )

    with pytest.raises(ValueError):
        retriever.retrieve(
            "test",
            candidate_k=0,
        )


def test_candidate_k_cannot_be_less_than_anchor_k():
    units = [
        unit("r1"),
    ]

    retriever = build_retriever(
        units,
        [],
        [],
        candidate_k=5,
        anchor_k=5,
    )

    with pytest.raises(ValueError):
        retriever.retrieve(
            "test",
            candidate_k=4,
        )


# ----------------------------------------------------------------------
# Empty candidate behavior
# ----------------------------------------------------------------------


def test_no_candidates_returns_empty_result():
    units = [
        unit("r1"),
    ]

    retriever = build_retriever(
        units,
        [],
        [],
    )

    results = retriever.retrieve(
        "test",
        top_k=10,
    )

    assert results == []


# ----------------------------------------------------------------------
# Corpus accessor
# ----------------------------------------------------------------------


def test_document_count():
    units = [
        unit("r1"),
        unit("r2"),
        unit("r3"),
    ]

    retriever = build_retriever(
        units,
        [],
        [],
    )

    assert retriever.document_count == 3