from dataclasses import dataclass, field

from agent.agent_state import (
    AgentStatus,
    DecisionStatus,
)
from agent.controller import (
    AgentController,
)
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


class FakeCanonicalizer:

    def canonicalize(self, output):
        return output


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
                "required_parameters": [
                    "observed_error"
                ],
                "required_evidence": [
                    "accuracy_class"
                ],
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
        clause_ids=tuple(clause_ids),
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
):
    return AgentController(
        retriever=retriever,
        reasoner=reasoner,
        reasoning_validator=validator,
        evaluator=evaluator,
        evidence_verifier=evidence_verifier,
        canonicalizer=FakeCanonicalizer(),
        retrieval_planner=planner,
    )


# ----------------------------------------------------------------------
# Basic successful workflow
# ----------------------------------------------------------------------


def test_controller_initial_retrieval_reasoning_and_verification():

    retriever = FakeRetriever(
        [
            context("3.5.1"),
        ]
    )

    reasoner = FakeReasoner(
        [
            reasoning(),
        ]
    )

    validator = FakeValidator(
        [
            "VALID",
        ]
    )

    evaluator = FakeEvaluator(
        [
            True,
            True,
        ]
    )

    verifier = FakeEvidenceVerifier(
        True
    )

    controller = make_controller(
        retriever,
        reasoner,
        validator,
        evaluator,
        verifier,
    )

    result = controller.run(
        "accuracy requirement",
        FakeCase(
            test_data={
                "observed_error": 1
            },
            evidence={
                "accuracy_class": "III"
            },
        ),
    )

    assert (
        result.status
        == AgentStatus.COMPLETED
    )

    assert (
        result.decision
        == DecisionStatus.PASS
    )

    assert len(
        retriever.calls
    ) == 1

    assert len(
        reasoner.calls
    ) == 1

    assert len(
        verifier.calls
    ) == 1

    assert len(
        evaluator.calls
    ) == 2


# ----------------------------------------------------------------------
# FAIL
# ----------------------------------------------------------------------


def test_controller_returns_fail_from_deterministic_evaluation():

    retriever = FakeRetriever(
        [
            context("3.5.1"),
        ]
    )

    reasoner = FakeReasoner(
        [
            reasoning(),
        ]
    )

    validator = FakeValidator(
        [
            "VALID",
        ]
    )

    evaluator = FakeEvaluator(
        [
            True,
            False,
        ]
    )

    controller = make_controller(
        retriever,
        reasoner,
        validator,
        evaluator,
        FakeEvidenceVerifier(
            True
        ),
    )

    result = controller.run(
        "accuracy requirement",
        FakeCase(),
    )

    assert (
        result.status
        == AgentStatus.COMPLETED
    )

    assert (
        result.decision
        == DecisionStatus.FAIL
    )


# ----------------------------------------------------------------------
# UNRESOLVED
# ----------------------------------------------------------------------


def test_controller_returns_insufficient_data_for_unresolved_evaluation():

    retriever = FakeRetriever(
        [
            context("3.5.1"),
        ]
    )

    reasoner = FakeReasoner(
        [
            reasoning(),
        ]
    )

    validator = FakeValidator(
        [
            "VALID",
        ]
    )

    evaluator = FakeEvaluator(
        [
            "UNRESOLVED",
        ]
    )

    controller = make_controller(
        retriever,
        reasoner,
        validator,
        evaluator,
        FakeEvidenceVerifier(
            True
        ),
    )

    result = controller.run(
        "accuracy requirement",
        FakeCase(),
    )

    assert (
        result.status
        == AgentStatus.COMPLETED
    )

    assert (
        result.decision
        == DecisionStatus.INSUFFICIENT_DATA
    )


# ----------------------------------------------------------------------
# Missing regulatory context
# ----------------------------------------------------------------------


def test_controller_performs_targeted_retrieval_for_missing_context():

    retriever = FakeRetriever(
        [
            context("3.5.1"),
        ]
    )

    second_plan = plan(
        RetrievalStrategy.DIRECT_CLAUSE,
        "Missing regulatory context",
        query="3.5.1 maximum permissible error",
        clause_ids=("3.5.1",),
    )

    planner = FakePlanner(
        [
            second_plan,
        ]
    )

    reasoner = FakeReasoner(
        [
            reasoning(
                unresolved=[
                    {
                        "category": "MISSING_CONTEXT",
                        "description": (
                            "MPE information missing"
                        ),
                    }
                ]
            ),
            reasoning(),
        ]
    )

    validator = FakeValidator(
        [
            "INSUFFICIENT_CONTEXT",
            "VALID",
        ]
    )

    controller = make_controller(
        retriever,
        reasoner,
        validator,
        FakeEvaluator(
            [
                True,
                True,
            ]
        ),
        FakeEvidenceVerifier(
            True
        ),
        planner,
    )

    result = controller.run(
        "maximum permissible error",
        FakeCase(),
    )

    assert (
        result.status
        == AgentStatus.COMPLETED
    )

    assert (
        result.decision
        == DecisionStatus.PASS
    )

    assert len(
        planner.calls
    ) == 1

    assert len(
        reasoner.calls
    ) == 2

    assert len(
        retriever.calls
    ) == 2


# ----------------------------------------------------------------------
# Missing test data
# ----------------------------------------------------------------------


def test_controller_inspects_data_when_data_is_missing():

    retriever = FakeRetriever(
        [
            context("3.5.1"),
        ]
    )

    data_plan = plan(
        RetrievalStrategy.DATA_INSPECTION,
        "Missing test parameter",
        parameter_ids=(
            "observed_error",
        ),
    )

    planner = FakePlanner(
        [
            data_plan,
        ]
    )

    reasoner = FakeReasoner(
        [
            reasoning(
                unresolved=[
                    {
                        "category": "MISSING_DATA",
                        "parameter_ids": [
                            "observed_error"
                        ],
                    }
                ]
            ),
            reasoning(),
        ]
    )

    validator = FakeValidator(
        [
            "INSUFFICIENT_DATA",
            "VALID",
        ]
    )

    controller = make_controller(
        retriever,
        reasoner,
        validator,
        FakeEvaluator(
            [
                True,
                True,
            ]
        ),
        FakeEvidenceVerifier(
            True
        ),
        planner,
    )

    result = controller.run(
        "accuracy requirement",
        FakeCase(
            test_data={
                "observed_error": 1
            }
        ),
    )

    assert (
        result.status
        == AgentStatus.COMPLETED
    )

    assert (
        result.decision
        == DecisionStatus.PASS
    )

    assert len(
        planner.calls
    ) == 1

    assert len(
        reasoner.calls
    ) == 2


# ----------------------------------------------------------------------
# Initial retrieval failure
# ----------------------------------------------------------------------


def test_controller_returns_insufficient_context_when_initial_retrieval_is_empty():

    retriever = FakeRetriever(
        []
    )

    controller = make_controller(
        retriever,
        FakeReasoner([]),
        FakeValidator([]),
    )

    result = controller.run(
        "OIML requirement",
        FakeCase(),
    )

    assert (
        result.status
        == AgentStatus.INSUFFICIENT_CONTEXT
    )

    assert (
        result.decision
        == DecisionStatus.INSUFFICIENT_DATA
    )


# ----------------------------------------------------------------------
# Reasoner failure
# ----------------------------------------------------------------------


def test_controller_fails_when_reasoner_returns_none():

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

    result = controller.run(
        "requirement",
        FakeCase(),
    )

    assert (
        result.status
        == AgentStatus.FAILED
    )

    assert (
        result.decision
        == DecisionStatus.INSUFFICIENT_DATA
    )


# ----------------------------------------------------------------------
# Evidence gate
# ----------------------------------------------------------------------


def test_controller_does_not_verify_when_evidence_fails():

    retriever = FakeRetriever(
        [
            context("3.5.1"),
        ]
    )

    verifier = FakeEvidenceVerifier(
        False
    )

    controller = make_controller(
        retriever,
        FakeReasoner(
            [
                reasoning()
            ]
        ),
        FakeValidator(
            [
                "VALID"
            ]
        ),
        FakeEvaluator(
            [
                True,
                True,
            ]
        ),
        verifier,
    )

    result = controller.run(
        "requirement",
        FakeCase(),
    )

    assert (
        result.status
        == AgentStatus.COMPLETED
    )

    assert (
        result.decision
        == DecisionStatus.INSUFFICIENT_DATA
    )


# ----------------------------------------------------------------------
# Context deduplication
# ----------------------------------------------------------------------


def test_controller_deduplicates_context():

    retriever = FakeRetriever(
        [
            context(
                "3.5.1",
                "unit-1",
            ),
            context(
                "3.5.1",
                "unit-1",
            ),
        ]
    )

    controller = make_controller(
        retriever,
        FakeReasoner(
            [
                reasoning()
            ]
        ),
        FakeValidator(
            [
                "VALID"
            ]
        ),
        FakeEvaluator(
            [
                True,
                True,
            ]
        ),
        FakeEvidenceVerifier(
            True
        ),
    )

    result = controller.run(
        "requirement",
        FakeCase(),
    )

    assert (
        result.status
        == AgentStatus.COMPLETED
    )

    assert len(
        result.state.retrieved_context
    ) == 1


# ----------------------------------------------------------------------
# Retrieval budget
# ----------------------------------------------------------------------


def test_controller_enforces_retrieval_budget():

    retriever = FakeRetriever(
        [
            context("3.5.1"),
        ]
    )

    planner = FakePlanner(
        [
            plan(
                RetrievalStrategy.DIRECT_CLAUSE,
                f"missing context {i}",
                query=f"query-{i}",
                clause_ids=(
                    f"3.5.{i}",
                ),
            )
            for i in range(10)
        ]
    )

    reasoner = FakeReasoner(
        [
            reasoning(
                unresolved=[
                    {
                        "category": "MISSING_CONTEXT"
                    }
                ]
            )
            for _ in range(10)
        ]
    )

    validator = FakeValidator(
        [
            "INSUFFICIENT_CONTEXT"
            for _ in range(10)
        ]
    )

    controller = AgentController(
        retriever=retriever,
        reasoner=reasoner,
        reasoning_validator=validator,
        retrieval_planner=planner,
        max_retrieval_calls=2,
    )

    result = controller.run(
        "requirement",
        FakeCase(),
    )

    assert (
        result.status
        == AgentStatus.BUDGET_EXCEEDED
    )

    assert (
        result.state.retrieval_calls
        <= 2
    )


# ----------------------------------------------------------------------
# Iteration budget
# ----------------------------------------------------------------------


def test_controller_enforces_iteration_budget():

    retriever = FakeRetriever(
        [
            context("3.5.1"),
        ]
    )

    planner = FakePlanner(
        [
            plan(
                RetrievalStrategy.DIRECT_CLAUSE,
                f"missing context {i}",
                query=f"query-{i}",
                clause_ids=(
                    f"3.5.{i}",
                ),
            )
            for i in range(10)
        ]
    )

    reasoner = FakeReasoner(
        [
            reasoning(
                unresolved=[
                    {
                        "category": "MISSING_CONTEXT"
                    }
                ]
            )
            for _ in range(10)
        ]
    )

    validator = FakeValidator(
        [
            "INSUFFICIENT_CONTEXT"
            for _ in range(10)
        ]
    )

    controller = AgentController(
        retriever=retriever,
        reasoner=reasoner,
        reasoning_validator=validator,
        retrieval_planner=planner,
        max_iterations=2,
    )

    result = controller.run(
        "requirement",
        FakeCase(),
    )

    assert (
        result.status
        == AgentStatus.BUDGET_EXCEEDED
    )


# ----------------------------------------------------------------------
# Trace
# ----------------------------------------------------------------------


def test_controller_records_trace():

    retriever = FakeRetriever(
        [
            context("3.5.1"),
        ]
    )

    controller = make_controller(
        retriever,
        FakeReasoner(
            [
                reasoning()
            ]
        ),
        FakeValidator(
            [
                "VALID"
            ]
        ),
        FakeEvaluator(
            [
                True,
                True,
            ]
        ),
        FakeEvidenceVerifier(
            True
        ),
    )

    result = controller.run(
        "requirement",
        FakeCase(),
    )

    events = [
        item["event"]
        for item in result.trace
    ]

    assert (
        "run_started"
        in events
    )

    assert (
        "iteration_started"
        in events
    )

    assert (
        "retrieval_started"
        in events
    )

    assert (
        "retrieval_completed"
        in events
    )

    assert (
        "reasoning_validated"
        in events
    )

    assert (
        "run_terminated"
        in events
    )


# ----------------------------------------------------------------------
# State / decision separation
# ----------------------------------------------------------------------


def test_workflow_status_is_separate_from_compliance_decision():

    retriever = FakeRetriever(
        [
            context("3.5.1"),
        ]
    )

    controller = make_controller(
        retriever,
        FakeReasoner(
            [
                reasoning()
            ]
        ),
        FakeValidator(
            [
                "VALID"
            ]
        ),
        FakeEvaluator(
            [
                True,
                False,
            ]
        ),
        FakeEvidenceVerifier(
            True
        ),
    )

    result = controller.run(
        "requirement",
        FakeCase(),
    )

    assert (
        result.status
        == AgentStatus.COMPLETED
    )

    assert (
        result.decision
        == DecisionStatus.FAIL
    )

    assert (
        result.status
        != result.decision
    )


# ----------------------------------------------------------------------
# Relationship expansion
# ----------------------------------------------------------------------


def test_controller_can_execute_relationship_expansion():

    retriever = FakeRetriever(
        [
            context("3.5.1"),
        ]
    )

    expander = FakeRelationshipExpander(
        [
            context("3.1.2"),
        ]
    )

    planner = FakePlanner(
        [
            plan(
                RetrievalStrategy.RELATIONSHIP_EXPANSION,
                "Missing dependency",
                clause_ids=(
                    "3.1.2",
                ),
            )
        ]
    )

    reasoner = FakeReasoner(
        [
            reasoning(
                unresolved=[
                    {
                        "category": "MISSING_CONTEXT",
                        "dependency_clause_ids": [
                            "3.1.2"
                        ],
                    }
                ]
            ),
            reasoning(),
        ]
    )

    validator = FakeValidator(
        [
            "INSUFFICIENT_CONTEXT",
            "VALID",
        ]
    )

    controller = AgentController(
        retriever=retriever,
        relationship_expander=expander,
        reasoner=reasoner,
        reasoning_validator=validator,
        evaluator=FakeEvaluator(
            [
                True,
                True,
            ]
        ),
        evidence_verifier=FakeEvidenceVerifier(
            True
        ),
        retrieval_planner=planner,
    )

    result = controller.run(
        "requirement with dependency",
        FakeCase(),
    )

    assert (
        result.status
        == AgentStatus.COMPLETED
    )

    assert (
        result.decision
        == DecisionStatus.PASS
    )

    assert len(
        expander.calls
    ) == 1

    assert expander.calls[0] == [
        "3.1.2"
    ]