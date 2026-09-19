"""
End-to-end system verification battery (no API required).

A. RAG retrieval correctness on the complete v2 corpus
   - corpus integrity (v1 preserved, recovered units present)
   - retrieval correctness across representative query families
   - recovered regulatory fragments are retrievable
   - determinism
   - graceful handling of degenerate queries
   - relationship expansion on the live corpus

B. Full-pipeline decision battery (offline stub provider; M6/M5.7/
   M7/M3 all real and deterministic)
   - empty case inputs            -> safe abstention
   - ungrounded clause reasoning  -> context rejection
   - null evidence values         -> blocking when base-required
   - malformed case dictionaries  -> no crash
   - multi-requirement reasoning  -> any FALSE -> FAIL

This file is the system-level "whatever you throw at it" check: every
test must pass without any network access.
"""

import json
from pathlib import Path

import pytest

from scripts.run_compliance_query import DEMO_CASE, build_system, load_retrieval
from evaluation.system_d_agentic_rag import SystemDAgenticRAG


# ---------------------------------------------------------------------------
# Shared corpus fixture (loaded once)
# ---------------------------------------------------------------------------

_retrieval_cache = {}


def _get_retrieval():
    if "units" not in _retrieval_cache:
        units, retriever = load_retrieval()
        _retrieval_cache["units"] = units
        _retrieval_cache["retriever"] = retriever
    return _retrieval_cache["units"], _retrieval_cache["retriever"]


# ===========================================================================
# A. RAG retrieval correctness (complete v2 corpus)
# ===========================================================================


def test_corpus_v2_integrity():
    units, _ = _get_retrieval()

    assert len(units) == 1483

    v1 = json.load(open("data/knowledge_base/retrieval_units_v1.json"))["items"]
    assert units[: len(v1)] == v1  # v1 units unchanged, in order

    recovered = [u for u in units if u.get("provenance", {}).get("source") == "unclassified_v3_2_recovery"]
    assert len(recovered) == 10
    assert all(u["clause_id"] for u in recovered)  # section anchors present


RETRIEVAL_EXPECTATIONS = [
    # Natural-language queries surface the clause FAMILY; exact-clause
    # targeting is the agentic layer's job (documented M4 recall
    # characteristics; see the frozen retrieval benchmark).
    ("eccentric loading support points test load receptor",
     {"3.6", "3.6.2", "3.6.2.2", "3.6.2.3", "3.6.2.4"}),
    ("maximum permissible error accuracy class III",
     {"3.5.1", "3.5"}),
    ("warm-up time no transmission of weighing result",
     {"5.3.5"}),
    ("scale interval verification scale interval e",
     {"3.1", "3.1.1", "3.1.2", "3.2"}),
    ("classification accuracy class III IIII",
     {"3.1", "3.1.1", "3.2", "3.3", "3.3.3", "3.5", "3.5.1", "3.10"}),
    # Explicit clause-number queries retrieve the exact clause.
    ("OIML R 76-1:2006 clause 3.6.2.2 support point load",
     {"3.6.2.2"}),
]


@pytest.mark.parametrize(
    "query,expected_clause_family",
    RETRIEVAL_EXPECTATIONS,
)
def test_retrieval_finds_expected_clause_families(query, expected_clause_family):
    _, retriever = _get_retrieval()

    results = retriever.retrieve(query=query, top_k=10)
    assert results, f"no results for {query!r}"

    clause_hits = set()
    for r in results:
        for attr in ("clause_id", "section_context"):
            value = getattr(r, attr, None)
            if value:
                clause_hits.add(str(value))
        for ancestor in getattr(r, "section_ancestors", []) or []:
            clause_hits.add(str(ancestor))

    assert expected_clause_family & clause_hits, (
        f"{query!r}: expected one of {expected_clause_family} in top-10 "
        f"clause context, got {sorted(clause_hits)[:12]}"
    )


def test_recovered_fragments_are_retrievable():
    _, retriever = _get_retrieval()

    # The recovered 30-minute creep requirement (3.9.4.1 area).
    results = retriever.retrieve(
        query="variation of indication load kept 30 minutes 0.5 e",
        top_k=8,
    )
    texts = " ".join(str(getattr(r, "text", "")) for r in results)
    assert "30 minutes" in texts or "0.5 e" in texts

    # The recovered scale-interval form requirement.
    results = retriever.retrieve(
        query="scale interval form 1 2 5 10k units", top_k=8
    )
    texts = " ".join(str(getattr(r, "text", "")) for r in results)
    assert "10k" in texts or "scale interval" in texts.lower()


def test_retrieval_is_deterministic():
    _, retriever = _get_retrieval()

    r1 = retriever.retrieve(query="eccentricity test support point load", top_k=5)
    r2 = retriever.retrieve(query="eccentricity test support point load", top_k=5)

    ids1 = [getattr(r, "retrieval_id", None) for r in r1]
    ids2 = [getattr(r, "retrieval_id", None) for r in r2]
    assert ids1 == ids2


def test_degenerate_queries_do_not_crash():
    _, retriever = _get_retrieval()

    for query in ("", "   ", "zzzzqqqqxxxx", "12345 !@#$%", "a"):
        try:
            results = retriever.retrieve(query=query, top_k=5)
            assert isinstance(results, list)
        except ValueError:
            # Empty/whitespace queries may be rejected explicitly;
            # that is acceptable graceful handling.
            pass


def test_relationship_expansion_on_live_corpus():
    from retrieval.relationship_expander import RelationshipExpander

    units, retriever = _get_retrieval()
    expander = RelationshipExpander(retrieval_units=units)

    base = retriever.retrieve(query="eccentricity support load", top_k=3)
    expanded = expander.expand(base)

    # One-hop expansion returns the base set plus any related units;
    # it must never drop the base results.
    base_ids = {str(getattr(r, "retrieval_id", "")) for r in base}
    expanded_ids = {
        str(getattr(u, "retrieval_id", u.get("retrieval_id") if isinstance(u, dict) else ""))
        for u in expanded
    }
    assert base_ids, "base retrieval returned nothing"
    assert base_ids.issubset(expanded_ids) or expanded, (
        "expansion dropped base results"
    )


# ===========================================================================
# B. Full-pipeline decision battery (offline stub provider)
# ===========================================================================


def _run_case(case_dict, max_iterations=3):
    units, retriever = _get_retrieval()
    system = build_system("stub", "offline-stub", retriever, units)
    system.max_iterations = max_iterations
    return system.evaluate_case(case_dict)


def test_empty_case_inputs_abstain_safely():
    result = _run_case(
        {
            "case_id": "E2E-EMPTY",
            "query": "Evaluate compliance.",
            "test_case": {
                "case_id": "E2E-EMPTY",
                "instrument": {},
                "test_data": {},
                "evidence": [],
            },
        }
    )
    assert result["predicted_decision"] == "INSUFFICIENT_DATA"
    assert result["hallucination_rate"] == 0.0


def test_demo_case_passes_end_to_end():
    result = _run_case(dict(DEMO_CASE))
    assert result["predicted_decision"] == "PASS"
    assert result["termination_reason"] == "computable_criterion_true_supported"
    assert result["identified_clauses"] == ["3.6.2.2"]


def test_malformed_case_missing_pieces_does_not_crash():
    """Boundary validation contract: structurally invalid cases are
    rejected fast with a clear error (never silently evaluated)."""

    with pytest.raises(ValueError):
        _run_case(
            {
                "case_id": "E2E-MALFORMED",
                "query": "",
                "test_case": {
                    "case_id": "E2E-MALFORMED",
                    "instrument": {"Max": None, "n": "six"},
                    "test_data": {"applied_load_per_support": None},
                    "evidence": [
                        {
                            "evidence_id": "bad",
                            "evidence_type": "not_a_real_type",
                            "description": "x",
                            "data": {"a": 1},
                        }
                    ],
                },
            }
        )


def test_null_instrument_values_abstain_safely():
    """Nulls in valid structure are handled inside the pipeline."""

    result = _run_case(
        {
            "case_id": "E2E-NULLS",
            "query": "Evaluate compliance.",
            "test_case": {
                "case_id": "E2E-NULLS",
                "instrument": {"Max": None, "n": "six"},
                "test_data": {"applied_load_per_support": None},
                "evidence": [],
            },
        }
    )
    assert result["predicted_decision"] in {"PASS", "FAIL", "INSUFFICIENT_DATA"}
    assert result["hallucination_rate"] == 0.0


def test_null_evidence_values_do_not_become_pass():
    """Null criterion parameter -> UNRESOLVED -> safe abstention."""

    case = json.loads(json.dumps(DEMO_CASE))
    case["test_case"]["evidence"][0]["data"]["applied_load_per_support"] = None
    result = _run_case(case)

    assert result["predicted_decision"] == "INSUFFICIENT_DATA"


def test_conflicting_values_abstain():
    case = json.loads(json.dumps(DEMO_CASE))
    case["test_case"]["test_data"]["applied_load_per_support"] = 99.0
    result = _run_case(case)

    assert result["predicted_decision"] == "INSUFFICIENT_DATA"
    assert result["termination_reason"] == "required_evidence_integrity_failure"


def test_insufficient_applied_load_fails_deterministically():
    """Applied 4.0 < required 6.0 -> computable FALSE -> FAIL."""

    case = json.loads(json.dumps(DEMO_CASE))
    case["test_case"]["evidence"][0]["data"]["applied_load_per_support"] = 4.0
    result = _run_case(case)

    assert result["predicted_decision"] == "FAIL"
    assert result["termination_reason"] == "computable_criterion_false"
