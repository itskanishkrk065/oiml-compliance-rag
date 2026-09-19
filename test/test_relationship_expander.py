from __future__ import annotations

from retrieval.relationship_expander import RelationshipExpander


def make_unit(
    retrieval_id: str,
    *,
    clause_id: str | None = None,
    source_item_ids: list[str] | None = None,
    section_context: str | None = None,
    parent: str | None = None,
    previous_sibling: str | None = None,
    next_sibling: str | None = None,
) -> dict:
    return {
        "retrieval_id": retrieval_id,
        "unit_type": "requirement",
        "clause_id": clause_id,
        "requirement_id": clause_id,
        "text": f"text for {retrieval_id}",
        "retrieval_text": f"text for {retrieval_id}",
        "context": {
            "section_context": section_context,
            "parent_clause": parent,
            "section_ancestors": (
                [section_context] if section_context else []
            ),
        },
        "relationships": {
            "parent": parent,
            "previous_sibling": previous_sibling,
            "next_sibling": next_sibling,
            "section_context": section_context,
            "references": [],
        },
        "provenance": {
            "source_pdf": "r076-1-e06.pdf",
            "source_item_ids": source_item_ids or [],
            "pages": [1],
            "block_ids": ["block_1"],
        },
    }


def make_hybrid_result(
    retrieval_id: str,
    *,
    rank: int = 1,
    final_score: float = 0.9,
) -> dict:
    return {
        "retrieval_id": retrieval_id,
        "unit_type": "requirement",
        "clause_id": retrieval_id,
        "requirement_id": retrieval_id,
        "section_context": retrieval_id,
        "section_ancestors": [retrieval_id],
        "text": f"text for {retrieval_id}",
        "retrieval_text": f"text for {retrieval_id}",
        "provenance": {
            "source_pdf": "r076-1-e06.pdf",
            "source_item_ids": [f"item_{retrieval_id}"],
            "pages": [1],
            "block_ids": ["block_1"],
        },
        "final_score": final_score,
        "lexical_score": 0.8,
        "semantic_score": 0.7,
        "lexical_normalized": 0.8,
        "semantic_normalized": 0.7,
        "structural_score": 0.5,
        "lexical_rank": 1,
        "semantic_rank": 2,
        "structural_reasons": [],
        "rank": rank,
    }


def test_parent_resolution():
    units = [
        make_unit(
            "r_parent",
            clause_id="3.6.2",
            source_item_ids=["item_parent"],
        ),
        make_unit(
            "r_child",
            clause_id="3.6.2.2",
            source_item_ids=["item_child"],
            section_context="3.6.2",
            parent="3.6.2",
        ),
    ]

    expander = RelationshipExpander(units)

    result = expander.expand(
        [make_hybrid_result("r_child")]
    )

    assert [item.retrieval_id for item in result] == [
        "r_child",
        "r_parent",
    ]

    assert result[1].is_expansion is True
    assert result[1].expansion_reasons[0].relationship in {
        "parent",
        "section_context",
    }


def test_sibling_source_item_ids_resolve_to_retrieval_ids():
    units = [
        make_unit(
            "r_1",
            clause_id="3.6.2.1",
            source_item_ids=["item_001"],
            section_context="3.6.2",
            next_sibling="item_002",
        ),
        make_unit(
            "r_2",
            clause_id="3.6.2.2",
            source_item_ids=["item_002"],
            section_context="3.6.2",
            previous_sibling="item_001",
        ),
    ]

    expander = RelationshipExpander(units)

    result = expander.expand(
        [make_hybrid_result("r_1")]
    )

    ids = [item.retrieval_id for item in result]

    assert "r_2" in ids

    expanded = next(
        item for item in result if item.retrieval_id == "r_2"
    )

    assert expanded.is_expansion is True
    assert any(
        record.relationship == "next_sibling"
        for record in expanded.expansion_reasons
    )


def test_one_hop_expansion_does_not_recurse():
    units = [
        make_unit(
            "r_1",
            clause_id="3.6.2.1",
            source_item_ids=["item_001"],
            section_context="3.6.2",
            next_sibling="item_002",
        ),
        make_unit(
            "r_2",
            clause_id="3.6.2.2",
            source_item_ids=["item_002"],
            section_context="3.6.2",
            previous_sibling="item_001",
            next_sibling="item_003",
        ),
        make_unit(
            "r_3",
            clause_id="3.6.2.3",
            source_item_ids=["item_003"],
            section_context="3.6.2",
            previous_sibling="item_002",
        ),
    ]

    expander = RelationshipExpander(units)

    result = expander.expand(
        [make_hybrid_result("r_1")]
    )

    ids = [item.retrieval_id for item in result]

    assert ids == ["r_1", "r_2"]
    assert "r_3" not in ids


def test_multiple_relationships_are_deduplicated():
    units = [
        make_unit(
            "r_parent",
            clause_id="3.6.2",
            source_item_ids=["item_parent"],
        ),
        make_unit(
            "r_child",
            clause_id="3.6.2.2",
            source_item_ids=["item_child"],
            section_context="3.6.2",
            parent="3.6.2",
        ),
    ]

    expander = RelationshipExpander(units)

    result = expander.expand(
        [make_hybrid_result("r_child")]
    )

    ids = [item.retrieval_id for item in result]

    assert ids.count("r_parent") == 1


def test_original_hybrid_result_is_preserved():
    units = [
        make_unit(
            "r_anchor",
            clause_id="3.6.2.2",
            source_item_ids=["item_anchor"],
        ),
        make_unit(
            "r_related",
            clause_id="3.6.2.3",
            source_item_ids=["item_related"],
        ),
    ]

    expander = RelationshipExpander(units)

    original = make_hybrid_result(
        "r_anchor",
        rank=1,
        final_score=0.8734,
    )

    result = expander.expand([original])

    anchor = result[0]

    assert anchor.retrieval_id == "r_anchor"
    assert anchor.final_score == 0.8734
    assert anchor.lexical_score == 0.8
    assert anchor.semantic_score == 0.7
    assert anchor.is_expansion is False
    assert anchor.expansion_reasons == []


def test_expansion_does_not_invent_retrieval_scores():
    units = [
        make_unit(
            "r_anchor",
            clause_id="3.6.2.2",
            source_item_ids=["item_anchor"],
            next_sibling="item_related",
        ),
        make_unit(
            "r_related",
            clause_id="3.6.2.3",
            source_item_ids=["item_related"],
        ),
    ]

    expander = RelationshipExpander(units)

    result = expander.expand(
        [make_hybrid_result("r_anchor")]
    )

    related = next(
        item for item in result
        if item.retrieval_id == "r_related"
    )

    assert related.is_expansion is True
    assert related.final_score == 0.0
    assert related.lexical_score == 0.0
    assert related.semantic_score == 0.0
    assert related.structural_score == 0.0
    assert related.expansion_score == 1.0


def test_expansion_records_provenance():
    units = [
        make_unit(
            "r_anchor",
            clause_id="3.6.2.2",
            source_item_ids=["item_anchor"],
            next_sibling="item_related",
        ),
        make_unit(
            "r_related",
            clause_id="3.6.2.3",
            source_item_ids=["item_related"],
        ),
    ]

    expander = RelationshipExpander(units)

    result = expander.expand(
        [make_hybrid_result("r_anchor")]
    )

    related = next(
        item for item in result
        if item.retrieval_id == "r_related"
    )

    assert len(related.expansion_reasons) == 1

    record = related.expansion_reasons[0]

    assert record.source_retrieval_id == "r_anchor"
    assert record.target_retrieval_id == "r_related"
    assert record.relationship == "next_sibling"
    assert record.hop == 1


def test_self_relationship_is_excluded():
    units = [
        make_unit(
            "r_anchor",
            clause_id="3.6.2.2",
            source_item_ids=["item_anchor"],
            next_sibling="item_anchor",
        ),
    ]

    expander = RelationshipExpander(units)

    result = expander.expand(
        [make_hybrid_result("r_anchor")]
    )

    assert len(result) == 1
    assert result[0].retrieval_id == "r_anchor"


def test_missing_relationship_target_is_ignored():
    units = [
        make_unit(
            "r_anchor",
            clause_id="3.6.2.2",
            source_item_ids=["item_anchor"],
            next_sibling="item_does_not_exist",
        ),
    ]

    expander = RelationshipExpander(units)

    result = expander.expand(
        [make_hybrid_result("r_anchor")]
    )

    assert len(result) == 1


def test_deterministic_expansion_order():
    units = [
        make_unit(
            "r_anchor",
            clause_id="3.6.2.2",
            source_item_ids=["item_anchor"],
            previous_sibling="item_prev",
            next_sibling="item_next",
        ),
        make_unit(
            "r_prev",
            clause_id="3.6.2.1",
            source_item_ids=["item_prev"],
        ),
        make_unit(
            "r_next",
            clause_id="3.6.2.3",
            source_item_ids=["item_next"],
        ),
    ]

    expander = RelationshipExpander(units)

    first = expander.expanded_context_ids(
        [make_hybrid_result("r_anchor")]
    )

    second = expander.expanded_context_ids(
        [make_hybrid_result("r_anchor")]
    )

    assert first == second


def test_multiple_anchors_are_preserved_in_original_order():
    units = [
        make_unit(
            "r_1",
            clause_id="3.6.2.1",
            source_item_ids=["item_1"],
        ),
        make_unit(
            "r_2",
            clause_id="3.6.2.2",
            source_item_ids=["item_2"],
        ),
    ]

    expander = RelationshipExpander(units)

    results = expander.expand(
        [
            make_hybrid_result("r_2", rank=1),
            make_hybrid_result("r_1", rank=2),
        ]
    )

    assert [item.retrieval_id for item in results[:2]] == [
        "r_2",
        "r_1",
    ]


def test_unknown_hybrid_retrieval_id_is_rejected():
    units = [
        make_unit(
            "r_known",
            clause_id="3.6.2.1",
            source_item_ids=["item_known"],
        ),
    ]

    expander = RelationshipExpander(units)

    try:
        expander.expand(
            [make_hybrid_result("r_unknown")]
        )
    except ValueError as exc:
        assert "unknown retrieval unit" in str(exc)
    else:
        raise AssertionError(
            "Expected unknown retrieval ID to raise ValueError."
        )


def test_empty_input_returns_empty():
    units = [
        make_unit(
            "r_1",
            clause_id="3.6.2.1",
            source_item_ids=["item_1"],
        ),
    ]

    expander = RelationshipExpander(units)

    assert expander.expand([]) == []


def test_document_count():
    units = [
        make_unit(
            "r_1",
            clause_id="3.6.2.1",
            source_item_ids=["item_1"],
        ),
        make_unit(
            "r_2",
            clause_id="3.6.2.2",
            source_item_ids=["item_2"],
        ),
    ]

    expander = RelationshipExpander(units)

    assert expander.document_count == 2