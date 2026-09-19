"""
M4.4.2 — Semantic retriever tests.

These tests use a deterministic fake embedding model so the retriever's
behavior can be validated without downloading or depending on a real model.

A separate smoke test can be run with the real all-MiniLM-L6-v2 model.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RETRIEVAL_DIR = PROJECT_ROOT / "retrieval"

sys.path.insert(0, str(RETRIEVAL_DIR))

from semantic_retriever import (  # noqa: E402
    EXPECTED_EMBEDDING_DIMENSION,
    SemanticRetriever,
)


class FakeEmbeddingModel:
    """Small deterministic stand-in for SentenceTransformer."""

    def __init__(self) -> None:
        self.dimension = EXPECTED_EMBEDDING_DIMENSION

    def get_embedding_dimension(self) -> int:
        return self.dimension

    @staticmethod
    def _vector(text: str) -> np.ndarray:
        vector = np.zeros(
            EXPECTED_EMBEDDING_DIMENSION,
            dtype=np.float32,
        )

        lowered = text.lower()

        if "repeatability" in lowered:
            vector[0] = 1.0

        if "eccentric" in lowered or "off-centre" in lowered:
            vector[1] = 1.0

        if "software" in lowered:
            vector[2] = 1.0

        if not np.any(vector):
            vector[3] = 1.0

        norm = np.linalg.norm(vector)

        return vector / norm

    def encode(
        self,
        texts,
        batch_size=32,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ):
        if isinstance(texts, str):
            return self._vector(texts)

        return np.vstack(
            [
                self._vector(text)
                for text in texts
            ]
        )


def unit(
    retrieval_id: str,
    retrieval_text: str,
    unit_type: str = "context",
    clause_id: str | None = None,
    requirement_id: str | None = None,
    section_context: str | None = None,
    section_ancestors: tuple[str, ...] = (),
    text: str | None = None,
) -> dict:
    return {
        "retrieval_id": retrieval_id,
        "unit_type": unit_type,
        "clause_id": clause_id,
        "requirement_id": requirement_id,
        "text": text if text is not None else retrieval_text,
        "retrieval_text": retrieval_text,
        "context": {
            "section_context": section_context,
            "section_ancestors": list(section_ancestors),
        },
        "provenance": {
            "page": 1,
        },
    }


def make_retriever(units):
    return SemanticRetriever(
        units,
        model=FakeEmbeddingModel(),
    )


# ----------------------------------------------------------------------
# Embedding and corpus validation
# ----------------------------------------------------------------------


def test_embedding_dimension_is_384():
    retriever = make_retriever(
        [
            unit(
                "r1",
                "repeatability requirement",
            )
        ]
    )

    assert retriever.embedding_dimension == 384


def test_document_count_matches_corpus():
    units = [
        unit("r1", "repeatability"),
        unit("r2", "eccentric loading"),
        unit("r3", "software"),
    ]

    retriever = make_retriever(units)

    assert retriever.document_count == 3


def test_embedding_matrix_has_expected_shape():
    units = [
        unit("r1", "repeatability"),
        unit("r2", "eccentric loading"),
        unit("r3", "software"),
    ]

    retriever = make_retriever(units)

    assert retriever.embedding_matrix.shape == (
        3,
        EXPECTED_EMBEDDING_DIMENSION,
    )


def test_embeddings_are_normalized():
    retriever = make_retriever(
        [
            unit("r1", "repeatability"),
            unit("r2", "eccentric loading"),
        ]
    )

    norms = np.linalg.norm(
        retriever.embedding_matrix,
        axis=1,
    )

    assert np.allclose(norms, 1.0)


# ----------------------------------------------------------------------
# Retrieval ranking
# ----------------------------------------------------------------------


def test_semantic_query_ranks_matching_meaning_first():
    retriever = make_retriever(
        [
            unit("r1", "software security"),
            unit("r2", "repeatability test"),
            unit("r3", "eccentric loading test"),
        ]
    )

    results = retriever.retrieve(
        "repeatability",
        top_k=3,
    )

    assert results[0].retrieval_id == "r2"
    assert results[0].rank == 1
    assert results[0].score == pytest.approx(1.0)


def test_ranking_is_deterministic_for_equal_scores():
    retriever = make_retriever(
        [
            unit("r2", "repeatability"),
            unit("r1", "repeatability"),
        ]
    )

    results = retriever.retrieve(
        "repeatability",
        top_k=2,
    )

    assert [result.retrieval_id for result in results] == [
        "r1",
        "r2",
    ]


def test_top_k_limits_results():
    """
    top_k means "up to K results", because zero-score results are omitted
    by default.

    Therefore the retriever must never return more than top_k results, but
    it is allowed to return fewer when fewer than K units have positive
    similarity.
    """
    retriever = make_retriever(
        [
            unit("r1", "repeatability"),
            unit("r2", "eccentric loading"),
            unit("r3", "software"),
        ]
    )

    results = retriever.retrieve(
        "repeatability",
        top_k=2,
    )

    assert len(results) <= 2
    assert len(results) == 1
    assert results[0].retrieval_id == "r1"


def test_include_zero_scores_can_fill_top_k():
    retriever = make_retriever(
        [
            unit("r1", "repeatability"),
            unit("r2", "eccentric loading"),
            unit("r3", "software"),
        ]
    )

    results = retriever.retrieve(
        "repeatability",
        top_k=2,
        include_zero_scores=True,
    )

    assert len(results) == 2
    assert results[0].retrieval_id == "r1"
    assert results[1].score == pytest.approx(0.0)


# ----------------------------------------------------------------------
# Input validation
# ----------------------------------------------------------------------


def test_invalid_query_is_rejected():
    retriever = make_retriever(
        [
            unit("r1", "repeatability"),
        ]
    )

    with pytest.raises(ValueError):
        retriever.retrieve("")


def test_invalid_top_k_is_rejected():
    retriever = make_retriever(
        [
            unit("r1", "repeatability"),
        ]
    )

    with pytest.raises(ValueError):
        retriever.retrieve(
            "repeatability",
            top_k=0,
        )


# ----------------------------------------------------------------------
# Metadata and provenance
# ----------------------------------------------------------------------


def test_metadata_and_provenance_are_preserved():
    retriever = make_retriever(
        [
            unit(
                "r1",
                "repeatability",
                unit_type="context",
                clause_id="3.6.1",
                section_context="3.6.1",
                section_ancestors=("3.6.1", "3.6"),
                text="Authoritative OIML text.",
            )
        ]
    )

    result = retriever.retrieve(
        "repeatability",
        top_k=1,
    )[0]

    assert result.retrieval_id == "r1"
    assert result.unit_type == "context"
    assert result.clause_id == "3.6.1"
    assert result.section_context == "3.6.1"
    assert result.section_ancestors == (
        "3.6.1",
        "3.6",
    )
    assert result.text == "Authoritative OIML text."
    assert result.retrieval_text == "repeatability"
    assert result.provenance == {"page": 1}


def test_authoritative_text_is_not_modified():
    original_text = (
        "The difference between the results of several weighings."
    )

    retriever = make_retriever(
        [
            unit(
                "r1",
                "repeatability",
                text=original_text,
            )
        ]
    )

    result = retriever.retrieve(
        "repeatability",
        top_k=1,
    )[0]

    assert result.text == original_text


# ----------------------------------------------------------------------
# Target compatibility
# ----------------------------------------------------------------------


def test_result_targets_match_lexical_target_contract():
    retriever = make_retriever(
        [
            unit(
                "r1",
                "repeatability",
                unit_type="requirement",
                clause_id="3.6.2.2",
                requirement_id="3.6.2.2",
                section_context="3.6.2",
                section_ancestors=("3.6.2", "3.6"),
            )
        ]
    )

    result = retriever.retrieve(
        "repeatability",
        top_k=1,
    )[0]

    assert retriever.result_targets(result) == {
        "3.6.2.2",
        "3.6.2",
        "3.6",
    }


# ----------------------------------------------------------------------
# Error handling
# ----------------------------------------------------------------------


def test_empty_corpus_is_rejected():
    with pytest.raises(ValueError):
        make_retriever([])


def test_wrong_embedding_dimension_is_rejected():
    class WrongDimensionModel(FakeEmbeddingModel):
        def get_embedding_dimension(self) -> int:
            return 128

    with pytest.raises(ValueError):
        SemanticRetriever(
            [
                unit("r1", "repeatability"),
            ],
            model=WrongDimensionModel(),
        )


def test_empty_retrieval_text_is_rejected():
    with pytest.raises(ValueError):
        make_retriever(
            [
                unit(
                    "r1",
                    "",
                )
            ]
        )