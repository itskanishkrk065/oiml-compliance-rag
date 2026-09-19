"""
Tests for M4.3.2 — Deterministic Lexical Retrieval Baseline.
"""

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RETRIEVAL_DIR = PROJECT_ROOT / "retrieval"

sys.path.insert(0, str(RETRIEVAL_DIR))


from lexical_retriever import LexicalRetriever


def make_units():
    return [
        {
            "retrieval_id": "r001",
            "unit_type": "context",
            "clause_id": None,
            "requirement_id": None,
            "text": (
                "The difference between the results of several weighings "
                "of the same load shall not be greater than the absolute "
                "value of the maximum permissible error."
            ),
            "context": {
                "section_context": "3.6.1",
                "parent_clause": "3.6",
                "section_ancestors": ["3.6.1", "3.6"],
            },
            "relationships": {
                "parent": None,
                "previous_sibling": None,
                "next_sibling": None,
                "section_context": "3.6.1",
                "references": [],
            },
            "retrieval_text": (
                "Document: OIML R 76-1:2006\n"
                "Unit type: context\n"
                "Section context: 3.6.1\n"
                "Section ancestry: 3.6.1 > 3.6\n"
                "Regulatory text: The difference between the results "
                "of several weighings of the same load shall not be "
                "greater than the absolute value of the maximum "
                "permissible error."
            ),
            "provenance": {
                "source_pdf": "data/raw/r076-1-e06.pdf",
                "source_item_ids": ["item_000001"],
                "pages": [30],
                "block_ids": [1],
            },
        },
        {
            "retrieval_id": "r002",
            "unit_type": "requirement",
            "clause_id": "3.6.2.2",
            "requirement_id": "3.6.2.2",
            "text": (
                "On an instrument with a load receptor having n points "
                "of support, with n > 4, the fraction 1/(n-1) of the "
                "sum of the maximum capacity and maximum additive tare "
                "effect shall be applied to each point of support."
            ),
            "context": {
                "section_context": "3.6.2",
                "parent_clause": "3.6.2",
                "section_ancestors": ["3.6.2", "3.6"],
            },
            "relationships": {
                "parent": "3.6.2",
                "previous_sibling": None,
                "next_sibling": None,
                "section_context": "3.6.2",
                "references": [],
            },
            "retrieval_text": (
                "Document: OIML R 76-1:2006\n"
                "Unit type: requirement\n"
                "Section context: 3.6.2\n"
                "Section ancestry: 3.6.2 > 3.6\n"
                "Regulatory text: On an instrument with a load receptor "
                "having n points of support, with n > 4, the fraction "
                "1/(n-1) of the sum of the maximum capacity and maximum "
                "additive tare effect shall be applied to each point "
                "of support."
            ),
            "provenance": {
                "source_pdf": "data/raw/r076-1-e06.pdf",
                "source_item_ids": ["item_000002"],
                "pages": [32],
                "block_ids": [2],
            },
        },
        {
            "retrieval_id": "r003",
            "unit_type": "requirement",
            "clause_id": "5.3.6.1",
            "requirement_id": "5.3.6.1",
            "text": (
                "The interface must not permit functions that could "
                "falsify displayed, processed or stored results."
            ),
            "context": {
                "section_context": "5.3.6.1",
                "parent_clause": "5.3.6",
                "section_ancestors": ["5.3.6.1", "5.3.6", "5.3"],
            },
            "relationships": {
                "parent": "5.3.6",
                "previous_sibling": None,
                "next_sibling": None,
                "section_context": "5.3.6.1",
                "references": [],
            },
            "retrieval_text": (
                "Document: OIML R 76-1:2006\n"
                "Unit type: requirement\n"
                "Section context: 5.3.6.1\n"
                "Section ancestry: 5.3.6.1 > 5.3.6 > 5.3\n"
                "Regulatory text: The interface must not permit "
                "functions that could falsify displayed, processed "
                "or stored results."
            ),
            "provenance": {
                "source_pdf": "data/raw/r076-1-e06.pdf",
                "source_item_ids": ["item_000003"],
                "pages": [80],
                "block_ids": [3],
            },
        },
    ]


def test_tokenization_is_deterministic():
    retriever = LexicalRetriever(make_units())

    first = retriever.tokenize(
        "What is the maximum permissible error?"
    )
    second = retriever.tokenize(
        "What is the maximum permissible error?"
    )

    assert first == second
    assert "maximum" in first
    assert "permissible" in first
    assert "error" in first
    assert "the" not in first


def test_index_contains_all_units():
    retriever = LexicalRetriever(make_units())

    assert retriever.document_count == 3
    assert retriever.vocabulary_size > 0


def test_retrieval_returns_ranked_results():
    retriever = LexicalRetriever(make_units())

    results = retriever.retrieve(
        "repeatability repeated weighings same load",
        top_k=3,
    )

    assert results
    assert results[0].retrieval_id == "r001"
    assert results[0].rank == 1

    scores = [result.score for result in results]

    assert scores == sorted(scores, reverse=True)


def test_retrieval_is_deterministic():
    retriever = LexicalRetriever(make_units())

    first = retriever.retrieve(
        "load receptor support points",
        top_k=3,
    )

    second = retriever.retrieve(
        "load receptor support points",
        top_k=3,
    )

    assert first == second


def test_top_k_is_respected():
    retriever = LexicalRetriever(make_units())

    results = retriever.retrieve(
        "instrument requirement",
        top_k=2,
    )

    assert len(results) <= 2


def test_empty_query_rejected():
    retriever = LexicalRetriever(make_units())

    try:
        retriever.retrieve("")
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for empty query.")


def test_invalid_top_k_rejected():
    retriever = LexicalRetriever(make_units())

    try:
        retriever.retrieve("instrument", top_k=0)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for top_k=0.")


def test_result_preserves_provenance():
    retriever = LexicalRetriever(make_units())

    results = retriever.retrieve(
        "repeatability same load",
        top_k=1,
    )

    result = results[0]

    assert result.retrieval_id == "r001"
    assert result.unit_type == "context"
    assert result.section_context == "3.6.1"
    assert result.text
    assert result.retrieval_text
    assert result.provenance["pages"] == [30]


def test_requirement_target_mapping():
    retriever = LexicalRetriever(make_units())

    results = retriever.retrieve(
        "n greater than four support points",
        top_k=1,
    )

    result = results[0]

    targets = retriever.result_targets(result)

    assert "3.6.2.2" in targets
    assert "3.6.2" in targets
    assert "3.6" in targets


def test_context_target_mapping():
    retriever = LexicalRetriever(make_units())

    results = retriever.retrieve(
        "repeatability repeated weighings",
        top_k=1,
    )

    targets = retriever.result_targets(results[0])

    assert "3.6.1" in targets
    assert "3.6" in targets


def test_zero_score_results_are_excluded_by_default():
    retriever = LexicalRetriever(make_units())

    results = retriever.retrieve(
        "completely unrelated xyzterm",
        top_k=3,
    )

    assert results == []


def test_zero_score_results_can_be_requested():
    retriever = LexicalRetriever(make_units())

    results = retriever.retrieve(
        "completely unrelated xyzterm",
        top_k=3,
        include_zero_scores=True,
    )

    assert len(results) == 3
    assert all(result.score == 0.0 for result in results)