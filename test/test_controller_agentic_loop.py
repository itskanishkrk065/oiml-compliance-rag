from __future__ import annotations

from dataclasses import dataclass

from agent.action_executor import ActionExecutor
from agent.agent_action import ActionType, AgentAction
from agent.agent_state import (
    AgentState,
    AgentStatus,
    DecisionStatus,
)
from agent.controller import AgentController
from agent.retrieval_planner import (
    RetrievalPlan,
    RetrievalPriority,
    RetrievalStrategy,
)


# ======================================================================
# DETERMINISTIC FIXTURES
# ======================================================================


@dataclass
class FakeCase:
    test_data: dict
    evidence: dict


@dataclass
class FakeReasoningOutput:
    """
    Minimal deterministic reasoning representation.

    The controller only needs:
        requirements
        unresolved_items
    for the M6 orchestration tests.
    """

    requirements: list
    unresolved_items: list


class SequenceReasoner:
    """
    Deterministic reasoning fixture.

    Each reasoning call returns the next predefined output.
    """

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = 0

    def reason(
        self,
        query,
        case,
        retrieved_context,
    ):
        self.calls += 1

        if not self.outputs:
            return None

        index = min(
            self.calls - 1,
            len(self.outputs) - 1,
        )

        return self.outputs[index]


class RecordingRetriever:
    """
    Deterministic regulatory retriever.

    Results are selected by normalized query.
    """

    def __init__(self, responses=None):
        self.responses = responses or {}
        self.calls = []

    def retrieve(
        self,
        query,
        clause_ids=None,
    ):
        normalized_query = " ".join(
            query.lower().split()
        )

        self.calls.append(
            {
                "query": query,
                "clause_ids": tuple(
                    clause_ids or ()
                ),
            }
        )

        return list(
            self.responses.get(
                normalized_query,
                [],
            )
        )


class RecordingExpander:
    """
    Deterministic relationship-expansion fixture.
    """

    def __init__(self, responses=None):
        self.responses = responses or {}
        self.calls = []

    def expand(self, clause_ids):
        normalized = tuple(
            sorted(clause_ids)
        )

        self.calls.append(normalized)

        return list(
            self.responses.get(
                normalized,
                [],
            )
        )


class RecordingController(AgentController):
    """
    Controller fixture that records deterministic orchestration events.

    Production M6 components remain responsible for state transitions,
    action validation, planning, execution and verification.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.retrieval_operations = []
        self.reason_operations = 0
        self.verify_operations = 0

    def _verify(
        self,
        state,
        reasoning_output,
    ):
        self.verify_operations += 1

        return DecisionStatus.PASS


# ======================================================================
# HELPERS
# ======================================================================


def make_case(
    test_data=None,
    evidence=None,
):
    return FakeCase(
        test_data=test_data or {},
        evidence=evidence or {},
    )


def make_reasoning(
    unresolved_items=None,
    requirements=None,
):
    return FakeReasoningOutput(
        requirements=requirements or [],
        unresolved_items=unresolved_items or [],
    )


def make_requirement(
    clause_id="3.1.1",
    calculations=None,
    criteria=None,
    required_parameters=None,
    required_evidence=None,
):
    return {
        "clause_id": clause_id,
        "interpretation": "Deterministic test requirement.",
        "applicability": {},
        "obligations": [],
        "required_parameters": (
            required_parameters or []
        ),
        "calculations": calculations or [],
        "criteria": criteria or [],
        "required_evidence": (
            required_evidence or []
        ),
        "dependencies": [],
        "provenance": [],
    }


def make_context(
    clause_id,
    unit_id=None,
    text=None,
):
    return {
        "clause_id": clause_id,
        "unit_id": unit_id or f"unit-{clause_id}",
        "text": text or f"Regulatory text for {clause_id}.",
    }


# ======================================================================
# M6.14.2-A
# ONE-SHOT SUFFICIENT CONTEXT
# ======================================================================


def test_one_shot_sufficient_context_does_not_require_second_reasoning_cycle():
    """
    If the initial reasoning result contains sufficient information,
    the agent should not perform unnecessary targeted retrieval.

    This fixture tests the desired M6.14 behavior independently of
    real LLM reasoning.
    """

    reasoning = SequenceReasoner(
        [
            make_reasoning(
                requirements=[
                    make_requirement(
                        calculations=[
                            {
                                "name": "m",
                                "expression": {
                                    "type": "literal",
                                    "value": 1,
                                },
                            }
                        ],
                        criteria=[
                            {
                                "type": "numeric",
                                "expression": {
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
                                },
                            }
                        ],
                    )
                ]
            )
        ]
    )

    retriever = RecordingRetriever(
        responses={
            "test query": [
                make_context("3.1.1"),
            ]
        }
    )

    controller = RecordingController(
        retriever=retriever,
        reasoner=reasoning,
    )

    # The current production controller may terminate through the
    # existing verification path depending on evaluator availability.
    # The fixture is primarily checking retrieval/reasoning behavior.
    result = controller.run(
        "test query",
        make_case(),
    )

    assert retriever.calls
    assert reasoning.calls == 1
    assert len(result.state.reasoning_outputs) == 1


# ======================================================================
# M6.14.2-B
# MISSING DEPENDENCY → TARGETED RETRIEVAL → REASON AGAIN
# ======================================================================


def test_missing_dependency_requires_targeted_retrieval_and_second_reasoning_cycle():
    """
    The defining agentic behavior:

        reason
          ↓
        identify missing dependency
          ↓
        targeted retrieval
          ↓
        reason again
    """

    first_reasoning = make_reasoning(
        unresolved_items=[
            {
                "category": "dependency",
                "description": (
                    "Unresolved dependency requires regulatory clause."
                ),
                "dependency_clause_ids": (
                    "3.6.2.3",
                ),
            }
        ],
        requirements=[
            make_requirement(
                clause_id="3.6.2.2",
            )
        ],
    )

    second_reasoning = make_reasoning(
        unresolved_items=[],
        requirements=[
            make_requirement(
                clause_id="3.6.2.2",
                calculations=[
                    {
                        "name": "derived_value",
                        "expression": {
                            "type": "literal",
                            "value": 1,
                        },
                    }
                ],
                criteria=[
                    {
                        "type": "numeric",
                        "expression": {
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
                        },
                    }
                ],
            )
        ],
    )

    reasoner = SequenceReasoner(
        [
            first_reasoning,
            second_reasoning,
        ]
    )

    expander = RecordingExpander(
        responses={
            ("3.6.2.3",): [
                make_context("3.6.2.3"),
            ]
        }
    )

    controller = RecordingController(
        relationship_expander=expander,
        reasoner=reasoner,
    )

    state = AgentState(
        run_id="m6-014-b",
        case=make_case(),
        query="dependency test",
    )

    # Seed initial regulatory context.
    state.retrieved_context.append(
        make_context("3.6.2.2")
    )

    # First reasoning cycle.
    state.status = AgentStatus.REASONING

    first_output = controller._reason(state)

    state.reasoning_outputs.append(
        first_output
    )

    controller._update_identified_information(
        state,
        first_output,
    )

    assert state.unresolved_items

    # Deterministic planner should identify relationship expansion.
    plans = controller.retrieval_planner.plan_all(
        state.unresolved_items,
        state,
    )

    assert len(plans) == 1

    plan = plans[0]

    assert (
        plan.strategy
        == RetrievalStrategy.RELATIONSHIP_EXPANSION
    )
    assert plan.clause_ids == (
        "3.6.2.3",
    )

    # Execute through the real controller retrieval path.
    assert controller._execute_retrieval(
        state,
        plan,
    )

    assert len(expander.calls) == 1

    assert "3.6.2.3" in {
        item["clause_id"]
        for item in state.retrieved_context
    }

    # New context must trigger a new reasoning cycle.
    second_output = controller._reason(state)

    state.reasoning_outputs.append(
        second_output
    )

    controller._update_identified_information(
        state,
        second_output,
    )

    assert reasoner.calls == 2
    assert state.unresolved_items == []
    assert len(state.reasoning_outputs) == 2


# ======================================================================
# M6.14.2-C
# MULTI-HOP DEPENDENCY
# ======================================================================


def test_multi_hop_dependency_accumulates_context_across_reasoning_cycles():
    """
    Demonstrates:

        Requirement A
          ↓
        dependency B
          ↓
        retrieve B
          ↓
        dependency C
          ↓
        retrieve C
          ↓
        final reasoning
    """

    outputs = [
        make_reasoning(
            unresolved_items=[
                {
                    "category": "dependency",
                    "description": "Need clause B.",
                    "dependency_clause_ids": (
                        "B",
                    ),
                }
            ]
        ),
        make_reasoning(
            unresolved_items=[
                {
                    "category": "dependency",
                    "description": "Need clause C.",
                    "dependency_clause_ids": (
                        "C",
                    ),
                }
            ]
        ),
        make_reasoning(
            unresolved_items=[],
            requirements=[
                make_requirement(
                    clause_id="A",
                    calculations=[
                        {
                            "name": "value",
                            "expression": {
                                "type": "literal",
                                "value": 1,
                            },
                        }
                    ],
                    criteria=[
                        {
                            "type": "numeric",
                            "expression": {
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
                            },
                        }
                    ],
                )
            ],
        ),
    ]

    reasoner = SequenceReasoner(outputs)

    expander = RecordingExpander(
        responses={
            ("B",): [
                make_context("B"),
            ],
            ("C",): [
                make_context("C"),
            ],
        }
    )

    controller = RecordingController(
        relationship_expander=expander,
        reasoner=reasoner,
    )

    state = AgentState(
        run_id="m6-014-c",
        case=make_case(),
        query="multi hop",
    )

    state.retrieved_context.append(
        make_context("A")
    )

    # --------------------------------------------------------------
    # Cycle 1
    # --------------------------------------------------------------

    state.status = AgentStatus.REASONING

    output = controller._reason(state)
    state.reasoning_outputs.append(output)
    controller._update_identified_information(
        state,
        output,
    )

    plans = controller.retrieval_planner.plan_all(
        state.unresolved_items,
        state,
    )

    assert plans[0].clause_ids == ("B",)

    assert controller._execute_retrieval(
        state,
        plans[0],
    )

    # --------------------------------------------------------------
    # Cycle 2
    # --------------------------------------------------------------

    output = controller._reason(state)
    state.reasoning_outputs.append(output)
    controller._update_identified_information(
        state,
        output,
    )

    plans = controller.retrieval_planner.plan_all(
        state.unresolved_items,
        state,
    )

    assert plans[0].clause_ids == ("C",)

    assert controller._execute_retrieval(
        state,
        plans[0],
    )

    # --------------------------------------------------------------
    # Cycle 3
    # --------------------------------------------------------------

    output = controller._reason(state)
    state.reasoning_outputs.append(output)
    controller._update_identified_information(
        state,
        output,
    )

    assert reasoner.calls == 3
    assert state.unresolved_items == []

    context_ids = {
        item["clause_id"]
        for item in state.retrieved_context
    }

    assert context_ids == {
        "A",
        "B",
        "C",
    }


# ======================================================================
# M6.14.2-D
# MISSING TEST DATA
# ======================================================================


def test_missing_test_data_is_inspected_and_remains_unresolved_when_absent():
    """
    Missing test data must not be converted into a compliance decision.

    If the requested parameter does not exist in the case, the workflow
    remains unresolved and should eventually terminate as
    INSUFFICIENT_DATA.
    """

    reasoning = make_reasoning(
        unresolved_items=[
            {
                "category": "missing_data",
                "description": "Missing observed error.",
                "parameter_ids": (
                    "observed_error",
                ),
            }
        ]
    )

    controller = RecordingController()

    state = AgentState(
        run_id="m6-014-d",
        case=make_case(
            test_data={}
        ),
        query="missing data",
    )

    state.retrieved_context.append(
        make_context("3.1.1")
    )

    state.status = AgentStatus.REASONING

    output = reasoning

    state.reasoning_outputs.append(output)

    controller._update_identified_information(
        state,
        output,
    )

    plans = controller.retrieval_planner.plan_all(
        state.unresolved_items,
        state,
    )

    assert len(plans) == 1
    assert (
        plans[0].strategy
        == RetrievalStrategy.DATA_INSPECTION
    )

    result = controller._execute_retrieval(
        state,
        plans[0],
    )

    assert result is False

    assert state.retrieved_context == [
        make_context("3.1.1")
    ]


# ======================================================================
# M6.14.2-E
# RETRIEVAL FAILURE → RECOVERY
# ======================================================================


def test_retrieval_failure_can_be_followed_by_an_alternative_strategy():
    """
    A failed retrieval strategy should not automatically terminate the
    agent if another deterministic strategy can still acquire the
    required context.
    """

    class FailingRetriever:
        def __init__(self):
            self.calls = []

        def retrieve(
            self,
            query,
            clause_ids=None,
        ):
            self.calls.append(query)
            raise RuntimeError(
                "Primary retrieval unavailable."
            )

    class RecoveringExpander:
        def __init__(self):
            self.calls = []

        def expand(self, clause_ids):
            self.calls.append(
                tuple(sorted(clause_ids))
            )

            return [
                make_context(
                    clause_ids[0]
                )
            ]

    retriever = FailingRetriever()
    expander = RecoveringExpander()

    controller = RecordingController(
        retriever=retriever,
        relationship_expander=expander,
    )

    state = AgentState(
        run_id="m6-014-e",
        case=make_case(),
        query="recovery",
    )

    state.iteration = 1
    state.status = AgentStatus.NEEDS_RETRIEVAL

    direct_plan = RetrievalPlan(
        strategy=RetrievalStrategy.DIRECT_CLAUSE,
        reason="Primary retrieval path.",
        query="missing clause",
        clause_ids=("3.6.2.3",),
        priority=RetrievalPriority.HIGH,
    )

    first = controller._execute_retrieval(
        state,
        direct_plan,
    )

    assert first is False
    assert not state.is_terminal()
    assert state.retrieval_calls == 1

    expansion_plan = RetrievalPlan(
        strategy=RetrievalStrategy.RELATIONSHIP_EXPANSION,
        reason="Recovery through relationship expansion.",
        clause_ids=("3.6.2.3",),
        priority=RetrievalPriority.HIGH,
    )

    second = controller._execute_retrieval(
        state,
        expansion_plan,
    )

    assert second is True
    assert not state.is_terminal()

    assert len(expander.calls) == 1

    assert any(
        item["clause_id"] == "3.6.2.3"
        for item in state.retrieved_context
    )


# ======================================================================
# M6.14.2-F
# ALREADY SUFFICIENT CONTEXT
# ======================================================================


def test_sufficient_reasoning_has_no_unresolved_items_for_planner():
    """
    When reasoning reports no unresolved information, the planner must
    not invent a retrieval request.
    """

    controller = RecordingController()

    state = AgentState(
        run_id="m6-014-f",
        case=make_case(),
        query="sufficient context",
    )

    state.retrieved_context.append(
        make_context("3.1.1")
    )

    output = make_reasoning(
        unresolved_items=[],
        requirements=[
            make_requirement(
                clause_id="3.1.1",
            )
        ],
    )

    state.reasoning_outputs.append(output)

    controller._update_identified_information(
        state,
        output,
    )

    plans = controller.retrieval_planner.plan_all(
        state.unresolved_items,
        state,
    )

    assert plans == []
    assert state.unresolved_items == []


# ======================================================================
# M6.14.2-G
# UNRESOLVABLE CONTEXT
# ======================================================================


def test_unresolvable_regulatory_gap_has_no_planner_action():
    """
    If an unresolved item cannot be mapped to a deterministic retrieval
    strategy, the planner must return no plan.

    The controller can then apply its terminal insufficient-context
    policy.
    """

    controller = RecordingController()

    state = AgentState(
        run_id="m6-014-g",
        case=make_case(),
        query="unresolvable",
    )

    state.unresolved_items = [
        {
            "category": "unknown_category",
            "description": (
                "Information requirement cannot be mapped "
                "to an acquisition strategy."
            ),
        }
    ]

    plans = controller.retrieval_planner.plan_all(
        state.unresolved_items,
        state,
    )

    assert plans == []


# ======================================================================
# STATE / TRACE INVARIANTS
# ======================================================================


def test_reasoning_outputs_are_retained_across_cycles():
    """
    All reasoning cycles remain available for traceability while the
    latest output represents the current reasoning state.
    """

    controller = RecordingController()

    state = AgentState(
        run_id="m6-014-history",
        case=make_case(),
        query="history",
    )

    first = make_reasoning(
        unresolved_items=[
            {
                "category": "dependency",
                "dependency_clause_ids": ("B",),
            }
        ]
    )

    second = make_reasoning(
        unresolved_items=[],
        requirements=[
            make_requirement(
                clause_id="A",
            )
        ],
    )

    state.reasoning_outputs.extend(
        [first, second]
    )

    assert len(state.reasoning_outputs) == 2
    assert state.reasoning_outputs[0] is first
    assert state.reasoning_outputs[1] is second
    assert state.reasoning_outputs[-1] is second


def test_retrieval_context_is_monotonic():
    """
    New retrieval results are added without deleting earlier context.
    """

    controller = RecordingController()

    state = AgentState(
        run_id="m6-014-context",
        case=make_case(),
        query="context",
    )

    state.retrieved_context.append(
        make_context("A")
    )

    plan = RetrievalPlan(
        strategy=RetrievalStrategy.RELATIONSHIP_EXPANSION,
        reason="Acquire B.",
        clause_ids=("B",),
    )

    controller.relationship_expander = RecordingExpander(
        responses={
            ("B",): [
                make_context("B"),
            ]
        }
    )

    assert controller._execute_retrieval(
        state,
        plan,
    )

    context_ids = {
        item["clause_id"]
        for item in state.retrieved_context
    }

    assert context_ids == {
        "A",
        "B",
    }


def test_duplicate_retrieval_does_not_expand_context_or_consume_new_call():
    """
    Equivalent retrieval requests are rejected by the existing
    fingerprint mechanism.
    """

    controller = RecordingController()

    state = AgentState(
        run_id="m6-014-duplicate",
        case=make_case(),
        query="duplicate",
    )

    controller.relationship_expander = RecordingExpander(
        responses={
            ("B",): [
                make_context("B"),
            ]
        }
    )

    plan = RetrievalPlan(
        strategy=RetrievalStrategy.RELATIONSHIP_EXPANSION,
        reason="Acquire B.",
        clause_ids=("B",),
    )

    assert controller._execute_retrieval(
        state,
        plan,
    )

    calls_after_first = state.retrieval_calls
    context_after_first = len(
        state.retrieved_context
    )

    assert controller._execute_retrieval(
        state,
        plan,
    ) is False

    assert state.retrieval_calls == calls_after_first
    assert len(
        state.retrieved_context
    ) == context_after_first


def test_retrieval_history_records_each_distinct_attempt():
    """
    Retrieval trajectory remains available for experimental analysis.
    """

    controller = RecordingController()

    controller.relationship_expander = RecordingExpander(
        responses={
            ("B",): [
                make_context("B"),
            ],
            ("C",): [
                make_context("C"),
            ],
        }
    )

    state = AgentState(
        run_id="m6-014-trace",
        case=make_case(),
        query="trace",
    )

    plans = [
        RetrievalPlan(
            strategy=RetrievalStrategy.RELATIONSHIP_EXPANSION,
            reason="Acquire B.",
            clause_ids=("B",),
        ),
        RetrievalPlan(
            strategy=RetrievalStrategy.RELATIONSHIP_EXPANSION,
            reason="Acquire C.",
            clause_ids=("C",),
        ),
    ]

    for plan in plans:
        assert controller._execute_retrieval(
            state,
            plan,
        )

    assert len(
        state.retrieval_history
    ) == 2

    assert (
        state.retrieval_history[0]
        .requested_clause_ids
        == ("B",)
    )

    assert (
        state.retrieval_history[1]
        .requested_clause_ids
        == ("C",)
    )


# ======================================================================
# ACTION-DRIVEN LOOP CONTRACT
# ======================================================================


def test_action_driven_loop_can_perform_retrieve_then_reason():
    """
    Controlled action sequence:

        RETRIEVE
          ↓
        REASON

    Both actions must pass through the real ActionExecutor.
    """

    controller = RecordingController(
        action_executor=ActionExecutor()
    )

    actions = [
        AgentAction(
            action_type=ActionType.RETRIEVE,
            reason="Acquire initial regulatory context.",
            query="initial regulatory context",
        ),
        AgentAction(
            action_type=ActionType.REASON,
            reason="Reason over acquired context.",
        ),
    ]

    result = controller._run_action_loop(
        query="agentic test",
        case=make_case(),
        actions=actions,
    )

    state = result.state

    assert len(state.action_history) == 2

    assert (
        state.action_history[0].action_type
        == "retrieve"
    )

    assert (
        state.action_history[1].action_type
        == "reason"
    )

    assert all(
        entry.validation_status == "VALID"
        for entry in state.action_history
    )


def test_action_loop_preserves_iteration_state_between_actions():
    """
    Action execution must operate over the same AgentState rather than
    creating a fresh state for every action.
    """

    controller = RecordingController(
        action_executor=ActionExecutor()
    )

    actions = [
        AgentAction(
            action_type=ActionType.RETRIEVE,
            reason="Initial retrieval.",
            query="initial",
        ),
        AgentAction(
            action_type=ActionType.REASON,
            reason="Reason over initial context.",
        ),
    ]

    result = controller._run_action_loop(
        query="state preservation",
        case=make_case(),
        actions=actions,
    )

    state = result.state

    assert state.run_id
    assert state.query == "state preservation"
    assert state.case.test_data == {}
    assert len(state.action_history) == 2


def test_action_loop_does_not_allow_stop_before_verification():
    """
    STOP remains subordinate to the deterministic stopping gate.
    """

    controller = RecordingController(
        action_executor=ActionExecutor()
    )

    result = controller._run_action_loop(
        query="premature stop",
        case=make_case(),
        actions=[
            AgentAction(
                action_type=ActionType.STOP,
                reason="Stop immediately.",
            )
        ],
    )

    state = result.state

    assert state.is_terminal() is False
    assert state.status == AgentStatus.INITIALIZING
    assert len(state.action_history) == 1
    assert (
        state.action_history[0].validation_status
        == "INVALID"
    )