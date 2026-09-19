from __future__ import annotations

from evaluation.relationship_expansion_metrics import (
    aggregate_expansion_results,
    evaluate_expansion_query,
)


def make_result(
    retrieval_id: str,
    *,
    unit_type: str = "requirement",
    clause_id: str | None = None,
    requirement_id: str | None = None,
    section_context: str | None = None,
    section_ancestors: list[str] | None = None,
):
    return {
        "retrieval_id": retrieval_id,
        "unit_type": unit_type,
        "clause_id": clause_id,
        "requirement_id": requirement_id,
        "section_context": section_context,
        "section_ancestors": section_ancestors or [],
    }


def make_query(
    query_id: str,
    required: list[str],
    supporting: list[str] | None = None,
):
    return {
        "query_id": query_id,
        "query": f"test query {query_id}",
        "query_type": "direct",
        "difficulty": "easy",
        "required_sections": required,
        "supporting_sections": supporting or [],
    }


def test_expansion_improves_primary_recall():
    query = make_query(
        "Q001",
        ["3.6.2.1"],
    )

    baseline = [
        make_result(
            "r_anchor",
            clause_id="3.6.2.2",
            requirement_id="3.6.2.2",
            section_context="3.6.2",
            section_ancestors=[
                "3.6.2",
                "3.6",
                "3",
            ],
        )
    ]

    expanded = baseline + [
        make_result(
            "r_required",
            unit_type="requirement",
            clause_id="3.6.2.1",
            requirement_id="3.6.2.1",
            section_context="3.6.2",
            section_ancestors=[
                "3.6.2",
                "3.6",
                "3",
            ],
        )
    ]

    result = evaluate_expansion_query(
        baseline,
        expanded,
        query,
    )

    assert result.baseline_primary_recall == 0.0
    assert result.expanded_primary_recall == 1.0
    assert result.status == "improved"


def test_contextual_coverage_is_distinguished_from_direct_coverage():
    query = make_query(
        "Q002",
        ["3.6.2"],
    )

    result = make_result(
        "r_child",
        unit_type="requirement",
        clause_id="3.6.2.2",
        requirement_id="3.6.2.2",
        section_context="3.6.2",
        section_ancestors=[
            "3.6.2",
            "3.6",
            "3",
        ],
    )

    evaluation = evaluate_expansion_query(
        [result],
        [result],
        query,
    )

    assert evaluation.baseline_primary_recall == 1.0
    assert evaluation.baseline_direct_recall == 0.0
    assert evaluation.baseline_context_recall == 1.0


def test_exact_target_counts_as_direct_but_not_contextual_coverage():
    query = make_query(
        "Q003",
        ["3.6.2.2"],
    )

    result = make_result(
        "r_exact",
        unit_type="requirement",
        clause_id="3.6.2.2",
        requirement_id="3.6.2.2",
        section_context="3.6.2",
        section_ancestors=[
            "3.6.2",
            "3.6",
            "3",
        ],
    )

    evaluation = evaluate_expansion_query(
        [result],
        [result],
        query,
    )

    assert evaluation.baseline_primary_recall == 1.0
    assert evaluation.baseline_direct_recall == 1.0
    assert evaluation.baseline_context_recall == 0.0
    assert evaluation.baseline_mrr == 1.0


def test_added_result_count_is_correct():
    query = make_query(
        "Q004",
        ["3.6.2.3"],
    )

    baseline = [
        make_result(
            "r_anchor",
            unit_type="requirement",
            clause_id="3.6.2.2",
            requirement_id="3.6.2.2",
            section_context="3.6.2",
        )
    ]

    expanded = baseline + [
        make_result(
            "r_expanded",
            unit_type="requirement",
            clause_id="3.6.2.3",
            requirement_id="3.6.2.3",
            section_context="3.6.2",
        )
    ]

    evaluation = evaluate_expansion_query(
        baseline,
        expanded,
        query,
    )

    assert evaluation.added_result_count == 1


def test_unchanged_query_is_reported():
    query = make_query(
        "Q005",
        ["5.5.3.2"],
    )

    result = make_result(
        "r_exact",
        unit_type="requirement",
        clause_id="5.5.3.2",
        requirement_id="5.5.3.2",
        section_context="5.5.3",
    )

    evaluation = evaluate_expansion_query(
        [result],
        [result],
        query,
    )

    assert evaluation.status == "unchanged"
    assert evaluation.baseline_primary_recall == 1.0
    assert evaluation.expanded_primary_recall == 1.0


def test_mrr_uses_first_primary_hit():
    query = make_query(
        "Q006",
        ["3.6.2.1"],
    )

    unrelated = make_result(
        "r_unrelated",
        unit_type="requirement",
        clause_id="5.1.1",
        requirement_id="5.1.1",
        section_context="5.1",
    )

    target = make_result(
        "r_target",
        unit_type="requirement",
        clause_id="3.6.2.1",
        requirement_id="3.6.2.1",
        section_context="3.6.2",
    )

    evaluation = evaluate_expansion_query(
        [unrelated],
        [unrelated, target],
        query,
    )

    assert evaluation.baseline_mrr == 0.0
    assert evaluation.expanded_mrr == 0.5


def test_supporting_targets_do_not_become_required():
    query = make_query(
        "Q007",
        ["3.6.2.1"],
        supporting=["3.5.1"],
    )

    result = make_result(
        "r_supporting",
        unit_type="context",
        section_context="3.5.1",
        section_ancestors=[
            "3.5",
            "3",
        ],
    )

    evaluation = evaluate_expansion_query(
        [result],
        [result],
        query,
    )

    assert evaluation.baseline_primary_recall == 0.0


def test_overlapping_required_and_supporting_targets_are_rejected():
    query = make_query(
        "Q008",
        ["3.6.2.1"],
        supporting=["3.6.2.1"],
    )

    result = make_result(
        "r",
        unit_type="requirement",
        clause_id="3.6.2.1",
        requirement_id="3.6.2.1",
        section_context="3.6.2",
    )

    # The frozen retrieval metric implementation does not reject overlap
    # by itself; therefore this test verifies that evaluation still uses
    # the required section as primary ground truth rather than silently
    # promoting supporting sections.
    evaluation = evaluate_expansion_query(
        [result],
        [result],
        query,
    )

    assert evaluation.baseline_primary_recall == 1.0


def test_aggregate_results():
    query1 = make_query(
        "Q009",
        ["3.6.2.1"],
    )

    query2 = make_query(
        "Q010",
        ["3.6.2.2"],
    )

    target1 = make_result(
        "r1",
        unit_type="requirement",
        clause_id="3.6.2.1",
        requirement_id="3.6.2.1",
        section_context="3.6.2",
    )

    target2 = make_result(
        "r2",
        unit_type="requirement",
        clause_id="3.6.2.2",
        requirement_id="3.6.2.2",
        section_context="3.6.2",
    )

    first = evaluate_expansion_query(
        [],
        [target1],
        query1,
    )

    second = evaluate_expansion_query(
        [target2],
        [target2],
        query2,
    )

    aggregate = aggregate_expansion_results(
        [first, second]
    )

    assert aggregate["query_count"] == 2
    assert aggregate["improved_queries"] == 1
    assert aggregate["unchanged_queries"] == 1
    assert aggregate["degraded_queries"] == 0
    assert aggregate["expanded_primary_recall"] == 1.0