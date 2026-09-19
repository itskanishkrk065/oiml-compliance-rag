from dataclasses import dataclass

import pytest

from agent.agent_state import (
    AgentState,
    RetrievalHistoryEntry,
)
from agent.retrieval_planner import (
    RetrievalPlan,
    RetrievalPlanner,
    RetrievalPriority,
    RetrievalStrategy,
)


@pytest.fixture
def planner():
    return RetrievalPlanner()


@pytest.fixture
def state():
    return AgentState(
        run_id="M6-PLANNER-001",
        case={"case_id": "TEST-001"},
        query="Evaluate OIML compliance.",
    )


def test_retrieval_plan_requires_reason():
    with pytest.raises(ValueError):
        RetrievalPlan(
            strategy=RetrievalStrategy.DIRECT_CLAUSE,
            reason="   ",
        )


def test_retrieval_plan_normalizes_values():
    plan = RetrievalPlan(
        strategy=RetrievalStrategy.DIRECT_CLAUSE,
        reason="Retrieve clause.",
        query="  Maximum   permissible error ",
        clause_ids=(" 3.5.1 ", "3.1.2"),
    )

    assert plan.query == "Maximum   permissible error"
    assert plan.clause_ids == ("3.5.1", "3.1.2")


def test_direct_clause_plan():
    result = RetrievalPlanner().plan(
        [
            {
                "category": "MISSING_CONTEXT",
                "description": "Clause 3.5.1 is missing.",
                "clause_id": "3.5.1",
                "query": "maximum permissible error",
            }
        ],
        AgentState(
            run_id="TEST",
            case={},
            query="test",
        ),
    )

    assert result is not None
    assert result.strategy == RetrievalStrategy.DIRECT_CLAUSE
    assert result.clause_ids == ("3.5.1",)
    assert result.priority == RetrievalPriority.HIGH


def test_multiple_clause_plan():
    state = AgentState(
        run_id="TEST",
        case={},
        query="test",
    )

    result = RetrievalPlanner().plan(
        [
            {
                "category": "MISSING_CONTEXT",
                "description": "Required clauses are missing.",
                "clause_ids": ["3.5.1", "3.1.2"],
            }
        ],
        state,
    )

    assert result is not None
    assert result.strategy == RetrievalStrategy.DIRECT_CLAUSE
    assert result.clause_ids == (
        "3.1.2",
        "3.5.1",
    )


def test_relationship_expansion_plan():
    state = AgentState(
        run_id="TEST",
        case={},
        query="test",
    )

    result = RetrievalPlanner().plan(
        [
            {
                "category": "MISSING_CONTEXT",
                "description": "Dependency is unresolved.",
                "dependency_clause_ids": ["3.1.2"],
            }
        ],
        state,
    )

    assert result is not None
    assert (
        result.strategy
        == RetrievalStrategy.RELATIONSHIP_EXPANSION
    )
    assert result.clause_ids == ("3.1.2",)


def test_data_inspection_has_high_priority():
    state = AgentState(
        run_id="TEST",
        case={},
        query="test",
    )

    result = RetrievalPlanner().plan(
        [
            {
                "category": "MISSING_DATA",
                "description": "Observed error is missing.",
                "parameter_ids": ["observed_error"],
            }
        ],
        state,
    )

    assert result is not None
    assert result.strategy == RetrievalStrategy.DATA_INSPECTION
    assert result.parameter_ids == ("observed_error",)
    assert result.priority == RetrievalPriority.HIGH


def test_evidence_missing_triggers_data_inspection():
    state = AgentState(
        run_id="TEST",
        case={},
        query="test",
    )

    result = RetrievalPlanner().plan(
        [
            {
                "category": "MISSING_DATA",
                "description": "Required evidence is missing.",
                "evidence_ids": ["test_record"],
            }
        ],
        state,
    )

    assert result is not None
    assert result.strategy == RetrievalStrategy.DATA_INSPECTION
    assert result.evidence_ids == ("test_record",)


def test_generic_context_uses_hybrid_search():
    state = AgentState(
        run_id="TEST",
        case={},
        query="test",
    )

    result = RetrievalPlanner().plan(
        [
            {
                "category": "MISSING_CONTEXT",
                "description": (
                    "The applicable regulatory information "
                    "is missing."
                ),
                "query": "applicable eccentric loading requirement",
            }
        ],
        state,
    )

    assert result is not None
    assert result.strategy == RetrievalStrategy.HYBRID_SEARCH
    assert result.query == (
        "applicable eccentric loading requirement"
    )


def test_data_priority_beats_generic_context():
    state = AgentState(
        run_id="TEST",
        case={},
        query="test",
    )

    result = RetrievalPlanner().plan(
        [
            {
                "category": "MISSING_CONTEXT",
                "description": "Missing regulatory context.",
                "clause_id": "3.5.1",
            },
            {
                "category": "MISSING_DATA",
                "description": "Observed error is missing.",
                "parameter_ids": ["observed_error"],
            },
        ],
        state,
    )

    assert result is not None
    assert result.strategy == RetrievalStrategy.DATA_INSPECTION


def test_duplicate_plan_is_removed():
    state = AgentState(
        run_id="TEST",
        case={},
        query="test",
    )

    unresolved = [
        {
            "category": "MISSING_CONTEXT",
            "description": "Clause missing.",
            "clause_id": "3.5.1",
            "query": "MPE",
        },
        {
            "category": "MISSING_CONTEXT",
            "description": "Clause missing.",
            "clause_id": "3.5.1",
            "query": "MPE",
        },
    ]

    plans = RetrievalPlanner().plan_all(
        unresolved,
        state,
    )

    assert len(plans) == 1


def test_previously_executed_plan_is_removed():
    state = AgentState(
        run_id="TEST",
        case={},
        query="test",
    )

    state.add_retrieval_history(
        RetrievalHistoryEntry(
            iteration=1,
            strategy="direct_clause",
            query="MPE",
            requested_clause_ids=("3.5.1",),
        )
    )

    result = RetrievalPlanner().plan(
        [
            {
                "category": "MISSING_CONTEXT",
                "description": "Clause missing.",
                "clause_id": "3.5.1",
                "query": "MPE",
            }
        ],
        state,
    )

    assert result is None


def test_different_query_is_not_considered_duplicate():
    state = AgentState(
        run_id="TEST",
        case={},
        query="test",
    )

    state.add_retrieval_history(
        RetrievalHistoryEntry(
            iteration=1,
            strategy="direct_clause",
            query="MPE",
            requested_clause_ids=("3.5.1",),
        )
    )

    result = RetrievalPlanner().plan(
        [
            {
                "category": "MISSING_CONTEXT",
                "description": "Clause missing.",
                "clause_id": "3.5.1",
                "query": "maximum permissible error",
            }
        ],
        state,
    )

    assert result is not None


def test_plan_all_returns_priority_order():
    state = AgentState(
        run_id="TEST",
        case={},
        query="test",
    )

    plans = RetrievalPlanner().plan_all(
        [
            {
                "category": "MISSING_CONTEXT",
                "description": "Generic regulatory context missing.",
                "query": "influence quantity requirement",
            },
            {
                "category": "MISSING_DATA",
                "description": "Observed error missing.",
                "parameter_ids": ["observed_error"],
            },
            {
                "category": "MISSING_CONTEXT",
                "description": "Clause missing.",
                "clause_id": "3.5.1",
            },
        ],
        state,
    )

    assert len(plans) == 3
    assert plans[0].priority == RetrievalPriority.HIGH
    assert plans[1].priority == RetrievalPriority.HIGH
    assert plans[2].priority == RetrievalPriority.MEDIUM


def test_dict_and_object_unresolved_items_are_supported():
    @dataclass
    class Unresolved:
        category: str
        description: str
        clause_id: str

    state = AgentState(
        run_id="TEST",
        case={},
        query="test",
    )

    result = RetrievalPlanner().plan(
        [
            Unresolved(
                category="MISSING_CONTEXT",
                description="Clause is missing.",
                clause_id="3.5.1",
            )
        ],
        state,
    )

    assert result is not None
    assert result.strategy == RetrievalStrategy.DIRECT_CLAUSE


def test_unknown_unresolved_item_produces_no_plan():
    state = AgentState(
        run_id="TEST",
        case={},
        query="test",
    )

    result = RetrievalPlanner().plan(
        [
            {
                "category": "UNKNOWN",
                "description": "Something happened.",
            }
        ],
        state,
    )

    assert result is None


def test_fingerprint_is_deterministic():
    plan = RetrievalPlan(
        strategy=RetrievalStrategy.DIRECT_CLAUSE,
        reason="Retrieve clause.",
        query="Maximum   Permissible Error",
        clause_ids=("3.5.1", "3.1.2"),
    )

    assert (
        plan.fingerprint()
        == (
            "direct_clause|maximum permissible error|"
            "3.1.2,3.5.1"
        )
    )