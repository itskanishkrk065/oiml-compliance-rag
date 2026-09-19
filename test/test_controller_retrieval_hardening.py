from __future__ import annotations

from dataclasses import dataclass, field

from agent.agent_state import AgentStatus, DecisionStatus
from agent.controller import AgentController
from agent.retrieval_planner import (
    RetrievalPlan,
    RetrievalPriority,
    RetrievalStrategy,
)


# ----------------------------------------------------------------------
# Test doubles
# ----------------------------------------------------------------------


@dataclass
class FakeCase:
    test_data: dict = field(default_factory=dict)
    evidence: dict = field(default_factory=dict)


class FakeRetriever:

    def __init__(self, results=None):
        self.results = list(results or [])
        self.calls = []

    def retrieve(
        self,
        query="",
        clause_ids=None,
    ):
        self.calls.append(
            {
                "query": query,
                "clause_ids": clause_ids or [],
            }
        )

        return self.results


class FakeRelationshipExpander:

    def __init__(self, results=None):
        self.results = list(results or [])
        self.calls = []

    def expand(self, clause_ids):
        self.calls.append(
            list(clause_ids)
        )

        return self.results


class FakeReasoner:

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    def reason(
        self,
        query,
        case,
        retrieved_context,
    ):
        self.calls.append(
            {
                "query": query,
                "case": case,
                "context": list(
                    retrieved_context
                ),
            }
        )

        if not self.outputs:
            return None

        return self.outputs.pop(0)


class FakeValidator:

    def __init__(self, statuses):
        self.statuses = list(statuses)
        self.calls = []

    def validate(self, reasoning_output):
        self.calls.append(
            reasoning_output
        )

        if not self.statuses:
            return "VALID"

        return self.statuses.pop(0)


class FakeEvidenceVerifier:

    def __init__(self, result=True):
        self.result = result
        self.calls = []

    def verify(
        self,
        case,
        reasoning,
    ):
        self.calls.append(
            {
                "case": case,
                "reasoning": reasoning,
            }
        )

        return self.result


class FakeEvaluator:

    def __init__(self, results=None):
        self.results = list(results or [])
        self.calls = []

    def evaluate(
        self,
        item,
        case,
    ):
        self.calls.append(
            {
                "item": item,
                "case": case,
            }
        )

        if not self.results:
            return True

        return self.results.pop(0)


class FakePlanner:

    def __init__(self, plans=None):
        self.plans = list(plans or [])
        self.calls = []

    def plan(
        self,
        unresolved_items,
        state,
    ):
        self.calls.append(
            {
                "unresolved_items": list(
                    unresolved_items
                ),
                "state": state,
            }
        )

        if not self.plans:
            return None

        return self.plans.pop(0)


class MultiPlanPlanner:

    def __init__(self, plans=None):
        self.plans = list(plans or [])
        self.calls = []

    def plan_all(
        self,
        unresolved_items,
        state,
    ):
        self.calls.append(
            {
                "unresolved_items": list(
                    unresolved_items
                ),
                "state": state,
            }
        )

        return list(self.plans)


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------


def context(
    clause_id,
    unit_id=None,
):
    return {
        "clause_id": clause_id,
        "unit_id": (
            unit_id
            if unit_id is not None
            else clause_id
        ),
        "text": (
            f"Context for {clause_id}"
        ),
    }


def reasoning(
    clause_id="3.5.1",
    unresolved=None,
):
    return {
        "status": "ready",
        "requirements": [
            {
                "clause_id": clause_id,
                "required_parameters": [],
                "required_evidence": [],
                "calculations": [
                    {
                        "name": "derived_value",
                        "expression": {
                            "type": "literal",
                            "value": 1,
                        },
                    }
                ],
                "criteria": [
                    {
                        "type": "comparison",
                        "operator": "gte",
                        "left": {
                            "type": "literal",
                            "value": 1,
                        },
                        "right": {
                            "type": "literal",
                            "value": 1,
                        },
                    }
                ],
            }
        ],
        "unresolved_items": (
            unresolved or []
        ),
    }


def plan(
    strategy,
    reason,
    query="",
    clause_ids=(),
    parameter_ids=(),
    evidence_ids=(),
):
    return RetrievalPlan(
        strategy=strategy,
        reason=reason,
        query=query,
        clause_ids=tuple(
            clause_ids
        ),
        parameter_ids=tuple(
            parameter_ids
        ),
        evidence_ids=tuple(
            evidence_ids
        ),
        priority=RetrievalPriority.HIGH,
    )


def make_controller(
    retriever,
    reasoner,
    validator,
    evaluator=None,
    evidence_verifier=None,
    planner=None,
    relationship_expander=None,
    max_iterations=5,
    max_retrieval_calls=8,
):
    return AgentController(
        retriever=retriever,
        relationship_expander=(
            relationship_expander
        ),
        reasoner=reasoner,
        reasoning_validator=validator,
        evaluator=evaluator,
        evidence_verifier=evidence_verifier,
        retrieval_planner=planner,
        max_iterations=max_iterations,
        max_retrieval_calls=max_retrieval_calls,
    )


# ======================================================================
# M6.11.3 — RETRIEVAL LOOP & BUDGET HARDENING
# ======================================================================


def test_duplicate_retrieval_is_not_executed_twice():

    retriever = FakeRetriever(
        [
            context("3.5.1"),
        ]
    )

    controller = make_controller(
        retriever,
        FakeReasoner([]),
        FakeValidator([]),
    )

    state = controller.run(
        "requirement",
        FakeCase(),
    ).state

    # The initial run already performed one retrieval.
    # Clear that call so this test isolates duplicate
    # retrieval behavior.
    retriever.calls.clear()

    duplicate_plan = plan(
        RetrievalStrategy.DIRECT_CLAUSE,
        "Retrieve clause",
        query="3.5.1",
        clause_ids=("3.5.1",),
    )

    first_result = controller._execute_retrieval(
        state,
        duplicate_plan,
    )

    second_result = controller._execute_retrieval(
        state,
        duplicate_plan,
    )

    assert first_result is True
    assert second_result is False

    assert len(
        retriever.calls
    ) == 1

    duplicate_events = [
        event
        for event in controller._trace
        if event.get("event")
        == "retrieval_skipped_duplicate"
    ]

    assert len(
        duplicate_events
    ) == 1


def test_same_retrieval_fingerprint_is_recorded():

    first = plan(
        RetrievalStrategy.DIRECT_CLAUSE,
        "Retrieve clause",
        query="3.5.1",
        clause_ids=("3.5.1",),
    )

    second = plan(
        RetrievalStrategy.DIRECT_CLAUSE,
        "Retrieve clause again",
        query="  3.5.1  ",
        clause_ids=("3.5.1",),
    )

    assert (
        first.fingerprint()
        == second.fingerprint()
    )


def test_retrieval_call_budget_is_enforced():

    retriever = FakeRetriever(
        [
            context("3.5.1"),
        ]
    )

    planner = FakePlanner(
        [
            plan(
                RetrievalStrategy.DIRECT_CLAUSE,
                "Second retrieval",
                query="3.5.1 dependency",
                clause_ids=("3.5.1",),
            )
        ]
    )

    controller = make_controller(
        retriever,
        FakeReasoner(
            [
                reasoning(
                    unresolved=[
                        {
                            "category": "MISSING_CONTEXT",
                        }
                    ]
                )
            ]
        ),
        FakeValidator(
            [
                "INSUFFICIENT_CONTEXT",
            ]
        ),
        FakeEvaluator(),
        FakeEvidenceVerifier(True),
        planner,
        max_retrieval_calls=1,
    )

    result = controller.run(
        "requirement",
        FakeCase(),
    )

    assert result.status == (
        AgentStatus.BUDGET_EXCEEDED
    )

    assert result.decision == (
        DecisionStatus.INSUFFICIENT_DATA
    )

    assert result.state.retrieval_calls == 1


def test_iteration_budget_is_enforced():

    retriever = FakeRetriever(
        [
            context("3.5.1"),
        ]
    )

    planner = FakePlanner(
        [
            plan(
                RetrievalStrategy.DIRECT_CLAUSE,
                "Missing context",
                query="3.5.1",
                clause_ids=("3.5.1",),
            )
        ]
    )

    controller = make_controller(
        retriever,
        FakeReasoner(
            [
                reasoning(
                    unresolved=[
                        {
                            "category": "MISSING_CONTEXT",
                        }
                    ]
                )
            ]
        ),
        FakeValidator(
            [
                "INSUFFICIENT_CONTEXT",
            ]
        ),
        FakeEvaluator(),
        FakeEvidenceVerifier(True),
        planner,
        max_iterations=1,
    )

    result = controller.run(
        "requirement",
        FakeCase(),
    )

    assert result.status == (
        AgentStatus.BUDGET_EXCEEDED
    )

    assert result.decision == (
        DecisionStatus.INSUFFICIENT_DATA
    )

    assert result.state.iteration == 1


def test_failed_retrieval_can_recover_with_next_plan():

    # Initial retrieval must succeed so that the controller
    # reaches the targeted-retrieval stage.
    retriever = FakeRetriever(
        [
            context("3.5.1"),
        ]
    )

    successful_expander = FakeRelationshipExpander(
        [
            context("3.1.2"),
        ]
    )

    # The first targeted plan intentionally asks for a clause
    # that the retriever cannot return. The second plan is a
    # relationship-expansion fallback.
    failed_plan = plan(
        RetrievalStrategy.DIRECT_CLAUSE,
        "First retrieval fails",
        query="missing clause",
        clause_ids=("9.9.9",),
    )

    successful_plan = plan(
        RetrievalStrategy.RELATIONSHIP_EXPANSION,
        "Recover through relationship expansion",
        clause_ids=("3.1.2",),
    )

    planner = MultiPlanPlanner(
        [
            failed_plan,
            successful_plan,
        ]
    )

    reasoner = FakeReasoner(
        [
            reasoning(
                unresolved=[
                    {
                        "category": "MISSING_CONTEXT",
                    }
                ]
            ),
            reasoning(),
        ]
    )

    controller = make_controller(
        retriever,
        reasoner,
        FakeValidator(
            [
                "INSUFFICIENT_CONTEXT",
                "VALID",
            ]
        ),
        FakeEvaluator(
            [
                True,
                True,
            ]
        ),
        FakeEvidenceVerifier(True),
        planner,
        relationship_expander=successful_expander,
    )

    result = controller.run(
        "requirement with dependency",
        FakeCase(),
    )

    assert result.status == (
        AgentStatus.COMPLETED
    )

    assert result.decision == (
        DecisionStatus.PASS
    )

    # The planner was invoked because the first reasoning
    # pass identified missing regulatory context.
    assert len(
        planner.calls
    ) == 1

    # Recovery is observable through the second reasoning pass:
    # the controller did not terminate after the first failed
    # targeted retrieval attempt.
    assert len(
        reasoner.calls
    ) == 2

    # The controller retained the initial regulatory context.
    assert any(
        item.get("clause_id") == "3.5.1"
        for item in result.state.retrieved_context
    )


def test_complete_reasoning_does_not_trigger_unnecessary_retrieval():

    retriever = FakeRetriever(
        [
            context("3.5.1"),
        ]
    )

    planner = FakePlanner()

    controller = make_controller(
        retriever,
        FakeReasoner(
            [
                reasoning(),
            ]
        ),
        FakeValidator(
            [
                "VALID",
            ]
        ),
        FakeEvaluator(
            [
                True,
                True,
            ]
        ),
        FakeEvidenceVerifier(True),
        planner,
    )

    result = controller.run(
        "complete requirement",
        FakeCase(),
    )

    assert result.status == (
        AgentStatus.COMPLETED
    )

    assert result.decision == (
        DecisionStatus.PASS
    )

    assert planner.calls == []


def test_terminal_state_cannot_reenter_retrieval_loop():

    retriever = FakeRetriever(
        [
            context("3.5.1"),
        ]
    )

    planner = FakePlanner(
        [
            plan(
                RetrievalStrategy.DIRECT_CLAUSE,
                "Missing context",
                query="3.5.1",
                clause_ids=("3.5.1",),
            )
        ]
    )

    controller = make_controller(
        retriever,
        FakeReasoner(
            [
                reasoning(
                    unresolved=[
                        {
                            "category": "MISSING_CONTEXT",
                        }
                    ]
                )
            ]
        ),
        FakeValidator(
            [
                "INSUFFICIENT_CONTEXT",
            ]
        ),
        FakeEvaluator(),
        FakeEvidenceVerifier(True),
        planner,
        max_retrieval_calls=1,
    )

    result = controller.run(
        "requirement",
        FakeCase(),
    )

    assert result.status == (
        AgentStatus.BUDGET_EXCEEDED
    )

    terminal_events = [
        event
        for event in result.trace
        if event.get("event")
        == "run_terminated"
    ]

    assert len(
        terminal_events
    ) == 1

    assert (
        terminal_events[0]["status"]
        == AgentStatus.BUDGET_EXCEEDED.value
    )