"""
M9 — System D Reasoning-Control Loop Tests (integration level).

Drives SystemDAgenticRAG.evaluate_case end-to-end with deterministic
stub adapters (no network) and the REAL canonicalizer, M5.7 validator,
M7 evidence verifier, M6 planner, and M3 evaluator.

Covers the M9 requirements:

    G. fully computable FALSE criterion cannot trigger additional
       retrieval (generic COMP-005 failure class);
    H. unresolved criterion may legitimately continue iteration;
    I. conflicting required evidence still produces INSUFFICIENT_DATA
       (evidence integrity outranks a computable criterion);
    plus: auxiliary evidence demands never block a computable TRUE
    criterion (generic COMP-004/COMP-011 failure class), and the
    bounded retrieval budget is enforced.

All scenarios are generic: synthetic clauses/parameters only, no
benchmark case IDs.
"""

import json

from agent.agent_action import ActionType, AgentAction
from evaluation.system_d_agentic_rag import SystemDAgenticRAG
from llm.reasoning_adapter import FunctionTransport, ReasoningAdapter


# ---------------------------------------------------------------------------
# Deterministic stubs
# ---------------------------------------------------------------------------


class StubRetriever:
    def __init__(self, units):
        self.units = units
        self.calls = []

    def retrieve(self, query, top_k=10):
        self.calls.append(query)
        return self.units


class StubProposal:
    def __init__(self, action):
        self.action = action

    def to_agent_action(self):
        return self.action


class StubActionAdapter:
    def __init__(self, actions):
        self.actions = list(actions)
        self.index = 0

    def propose(self, **kwargs):
        action = self.actions[min(self.index, len(self.actions) - 1)]
        self.index += 1
        return StubProposal(action)


RETRIEVE_UNITS = [
    {
        "retrieval_id": "ru-001",
        "clause_id": "3.6.2.2",
        "text": (
            "The fraction 1/(n - 1) of the sum of the maximum capacity "
            "and the maximum additive tare effect shall be applied to "
            "each point of support."
        ),
        "unit_type": "requirement",
        "section_context": None,
        "section_ancestors": [],
    }
]


def make_reasoning_transport(outputs):
    """
    FunctionTransport over a queue of LLM-facing reasoning dicts; the
    last output is repeated when the queue is exhausted.
    """

    queue = list(outputs)

    def generate(prompt):
        if len(queue) > 1:
            return json.dumps(queue.pop(0))
        return json.dumps(queue[0])

    return FunctionTransport(generate)


def llm_reasoning(
    *,
    clause_id="3.6.2.2",
    with_criteria=True,
    with_calculation=True,
    unresolved=None,
    aux_parameter=False,
    aux_evidence=False,
    required_evidence=None,
    criterion="gte",
):
    """Build an LLM-facing reasoning output dict (provider schema)."""

    parameters = [
        {"parameter_id": "Max", "description": "Maximum capacity", "required": True, "source": "test_case"},
        {"parameter_id": "n", "description": "Support points", "required": True, "source": "test_case"},
        {"parameter_id": "additive_tare", "description": "Additive tare", "required": True, "source": "test_case"},
        {"parameter_id": "applied_load_per_support", "description": "Applied load", "required": True, "source": "test_case"},
    ]
    if aux_parameter:
        parameters.append(
            {
                "parameter_id": "support_point_errors",
                "description": "Auxiliary support point indication errors",
                "required": True,
                "source": "test_case",
                "necessity": "supporting_evidence",
            }
        )

    calculations = []
    if with_calculation and with_criteria:
        calculations.append(
            {
                "calculation_id": "calc_required_load",
                "output_parameter_id": "required_load",
                "operation": "divide",
                "arguments": ["(Max + additive_tare)", "(n - 1)"],
                "explanation": "Required load per support point",
            }
        )

    criteria = []
    if with_criteria:
        criteria.append(
            {
                "criterion_id": "crit_support_load",
                "criterion_type": "numeric_comparison",
                "operator": criterion,
                "left": "applied_load_per_support",
                "right": "required_load",
                "outcomes": [],
                "explanation": "Applied load must be at least required load",
            }
        )

    evidence = []
    if required_evidence is None and not aux_evidence:
        evidence.append(
            {
                "evidence_id": "support_load_test_record",
                "description": "Support load test record",
                "evidence_type": "test_record",
                "required": True,
                "supports": ["applied_load_per_support"],
            }
        )
    if aux_evidence:
        evidence.append(
            {
                "evidence_id": "ev_support_point_errors",
                "description": "Auxiliary support point error record",
                "evidence_type": "test_record",
                "required": True,
                "supports": ["support_point_errors"],
                "necessity": "supporting_evidence",
            }
        )

    return {
        "reasoning_id": "reasoning-loop-test",
        "status": "ready",
        "requirements": [
            {
                "clause_id": clause_id,
                "interpretation": "Support load sufficiency",
                "applicability": {"status": "true", "explanation": "n > 4"},
                "obligations": [],
                "required_parameters": parameters,
                "calculations": calculations,
                "criteria": criteria,
                "required_evidence": evidence,
                "dependencies": [],
                "provenance": [
                    {
                        "source_type": "regulatory",
                        "clause_id": clause_id,
                        "explanation": "grounded",
                    }
                ],
            }
        ],
        "unresolved_items": unresolved or [],
        "overall_interpretation": "Support load evaluation",
        "provenance": [],
    }


def make_case(
    *,
    instrument=None,
    test_data=None,
    evidence_data=8.0,
    case_id="LOOP-001",
):
    return {
        "case_id": case_id,
        "query": "Evaluate support load compliance.",
        "test_case": {
            "case_id": case_id,
            "instrument": instrument
            or {"accuracy_class": "III", "Max": 50.0, "e": 0.02, "n": 6, "additive_tare": 0.0},
            "test_data": test_data or {},
            "evidence": [
                {
                    "evidence_id": "support_load_test_record",
                    "evidence_type": "test_record",
                    "description": "Support load test record",
                    "data": {"applied_load_per_support": evidence_data},
                }
            ],
        },
    }


def make_system(outputs, actions, max_iterations=5, max_retrievals=8, retriever=None):
    retriever = retriever or StubRetriever(RETRIEVE_UNITS)
    system = SystemDAgenticRAG(
        retriever=retriever,
        retrieval_units=[],
        max_iterations=max_iterations,
        max_retrievals=max_retrievals,
        run_id_prefix="M9-TEST-",
        action_adapter=StubActionAdapter(actions),
        reasoning_adapter=ReasoningAdapter(
            transport=make_reasoning_transport(outputs)
        ),
    )
    return system, retriever


def retrieve_action():
    return AgentAction(
        action_type=ActionType.RETRIEVE,
        reason="Initial retrieval",
        query="OIML support load requirement",
    )


# ---------------------------------------------------------------------------
# Test G / COMP-005 failure class: computable FALSE criterion cannot be
# overridden by additional-evidence requests (even spurious ones).
# ---------------------------------------------------------------------------


def test_computable_false_criterion_forces_fail_without_further_retrieval():
    # (50 + 0) / (6 - 1) = 10 > 8 -> criterion FALSE. The LLM also
    # claims the applied load is "missing" even though it is present
    # in the evidence record (spurious unresolved item).
    spurious_claim = {
        "item_id": "u1",
        "category": "missing_data",
        "description": "Applied load per support test data is missing",
        "parameter_id": "applied_load_per_support",
    }
    system, retriever = make_system(
        outputs=[llm_reasoning(unresolved=[spurious_claim])],
        actions=[retrieve_action()],
        max_iterations=5,
    )

    result = system.evaluate_case(make_case(evidence_data=8.0))

    assert result["predicted_decision"] == "FAIL"
    assert result["termination_reason"] == "computable_criterion_false"
    # Deterministic FALSE terminates on the first reasoning pass: no
    # further retrieval despite the spurious information request.
    assert len(retriever.calls) == 1
    assert result["iterations"] == 1
    assert result["llm_calls"] == 2  # 1 action proposal + 1 reasoning


# ---------------------------------------------------------------------------
# Test H: unresolved criterion (genuinely missing parameter) may
# legitimately continue iteration within the bounded budget.
# ---------------------------------------------------------------------------


def test_unresolved_criterion_allows_bounded_iteration():
    # Criterion references a genuinely absent parameter; the system
    # iterates (bounded) instead of guessing, then abstains.
    outputs = [
        llm_reasoning(
            with_calculation=False,
            unresolved=[
                {
                    "item_id": "u1",
                    "category": "missing_data",
                    "description": "observed error data is missing",
                    "parameter_id": "observed_error",
                }
            ],
        )
    ]
    # Replace criterion with one referencing a genuinely absent param:
    outputs[0]["requirements"][0]["criteria"] = [
        {
            "criterion_id": "crit_error",
            "criterion_type": "numeric_comparison",
            "operator": "lte",
            "left": "observed_error",
            "right": "0.01",
            "outcomes": [],
            "explanation": "error within tolerance",
        }
    ]

    system, retriever = make_system(
        outputs=outputs,
        actions=[retrieve_action()],
        max_iterations=3,
    )

    result = system.evaluate_case(make_case())

    assert result["predicted_decision"] == "INSUFFICIENT_DATA"
    assert result["iterations"] == 3  # budget used, bounded
    assert len(retriever.calls) == 1  # no retrieval spiral


# ---------------------------------------------------------------------------
# Test I: conflicting required evidence still produces INSUFFICIENT_DATA
# even when the criterion is computable.
# ---------------------------------------------------------------------------


def test_conflicting_evidence_outranks_computable_criterion():
    # Evidence says 8.0, test data says 12.0 -> conflict; the decision
    # must abstain regardless of criterion computability.
    system, retriever = make_system(
        outputs=[llm_reasoning()],
        actions=[retrieve_action()],
    )

    result = system.evaluate_case(
        make_case(test_data={"applied_load_per_support": 12.0}, evidence_data=8.0)
    )

    assert result["predicted_decision"] == "INSUFFICIENT_DATA"
    assert result["termination_reason"] == "required_evidence_integrity_failure"


# ---------------------------------------------------------------------------
# COMP-004 / COMP-011 failure class: auxiliary evidence/parameter
# demands never block a computable TRUE criterion.
# ---------------------------------------------------------------------------


def test_auxiliary_evidence_demands_do_not_block_computable_true_criterion():
    # (30 + 0) / (6 - 1) = 6.0 = applied 6.0 -> TRUE. The LLM also
    # demands auxiliary support-point error measurements that are not
    # required by the criterion and are absent from the case.
    system, retriever = make_system(
        outputs=[llm_reasoning(aux_parameter=True, aux_evidence=True)],
        actions=[retrieve_action()],
    )

    result = system.evaluate_case(
        make_case(
            instrument={"accuracy_class": "III", "Max": 30.0, "e": 0.01, "n": 6, "additive_tare": 0.0},
            evidence_data=6.0,
        )
    )

    assert result["predicted_decision"] == "PASS"
    assert result["termination_reason"] == "computable_criterion_true_supported"
    assert result["iterations"] == 1
    assert len(retriever.calls) == 1


# ---------------------------------------------------------------------------
# Evidence support is still required for PASS (M7 not weakened).
# ---------------------------------------------------------------------------


def test_computable_true_criterion_without_required_evidence_support_abstains():
    # Criterion computable and TRUE ((30+0)/5 = 6.0 = applied 6.0),
    # but the required evidence record (which supplies the criterion
    # parameter) is absent.
    case = make_case(
        instrument={"accuracy_class": "III", "Max": 30.0, "e": 0.01, "n": 6, "additive_tare": 0.0},
        evidence_data=6.0,
    )
    case["test_case"]["evidence"] = []  # no evidence at all
    case["test_case"]["test_data"] = {"applied_load_per_support": 6.0}

    system, retriever = make_system(
        outputs=[llm_reasoning()],
        actions=[retrieve_action()],
    )
    # Grounding retrieval still returns the clause unit.
    result = system.evaluate_case(case)

    assert result["predicted_decision"] == "INSUFFICIENT_DATA"
    assert result["termination_reason"] == "criterion_true_required_evidence_unsupported"


# ---------------------------------------------------------------------------
# Bounded retrieval budget is enforced.
# ---------------------------------------------------------------------------


def test_retrieval_budget_is_enforced():
    outputs = [
        llm_reasoning(
            with_calculation=False,
            unresolved=[
                {
                    "item_id": "u1",
                    "category": "missing_data",
                    "description": "observed error data is missing",
                    "parameter_id": "observed_error",
                }
            ],
        )
    ]
    outputs[0]["requirements"][0]["criteria"] = [
        {
            "criterion_id": "crit_error",
            "criterion_type": "numeric_comparison",
            "operator": "lte",
            "left": "observed_error",
            "right": "0.01",
            "outcomes": [],
            "explanation": "error within tolerance",
        }
    ]

    system, retriever = make_system(
        outputs=outputs,
        actions=[retrieve_action(), retrieve_action(), retrieve_action()],
        max_iterations=4,
        max_retrievals=1,
    )

    result = system.evaluate_case(make_case())

    # Only the first retrieval executes; later RETRIEVE proposals are
    # converted to REASON once the budget is exhausted.
    assert len(retriever.calls) == 1
    assert result["iterations"] >= 2
