"""
M9 — Component-Ablation Control Tests.

Verifies that the ablation feature flags:

1. default to frozen-M9 behavior (all controls on);
2. each flag, when disabled, produces the documented ablation semantics;
3. the frozen decision paths are unchanged when flags are left default.

Ablation semantics under test:
    computability_gate off  -> M8-style terminal logic (FALSE dominates,
                                no evidence-integrity precedence, no
                                spurious-item filtering, no forced
                                re-reason)
    necessity off           -> conservative pre-M9 blocking (all declared
                                required items block)
    evidence verification off -> M7 skipped; PASS on all-TRUE criteria
                                without evidence support
"""

import json

from evaluation.system_d_agentic_rag import SystemDAgenticRAG
from llm.reasoning_adapter import FunctionTransport, ReasoningAdapter

from test_m9_reasoning_control_loop import (
    RETRIEVE_UNITS,
    StubActionAdapter,
    StubRetriever,
    llm_reasoning,
    make_case,
    make_reasoning_transport,
    retrieve_action,
)
from agent.agent_action import ActionType, AgentAction


def make_system(
    outputs,
    actions,
    *,
    max_iterations=3,
    enable_computability_gate=True,
    enable_necessity_classification=True,
    enable_evidence_verification=True,
    retriever=None,
):
    retriever = retriever or StubRetriever(RETRIEVE_UNITS)
    return SystemDAgenticRAG(
        retriever=retriever,
        retrieval_units=[],
        max_iterations=max_iterations,
        run_id_prefix="M9-ABL-TEST-",
        action_adapter=StubActionAdapter(actions),
        reasoning_adapter=ReasoningAdapter(
            transport=make_reasoning_transport(outputs)
        ),
        enable_computability_gate=enable_computability_gate,
        enable_necessity_classification=enable_necessity_classification,
        enable_evidence_verification=enable_evidence_verification,
    ), retriever


def test_ablation_flags_default_to_frozen_behavior():
    system, _ = make_system(
        outputs=[llm_reasoning()], actions=[retrieve_action()]
    )
    assert system.enable_computability_gate is True
    assert system.enable_necessity_classification is True
    assert system.enable_evidence_verification is True


def test_gate_ablation_restores_m8_precedence_false_over_conflict():
    # Conflicting applied-load values AND a computable FALSE criterion.
    # The conflicting evidence value is discarded by M7, so evaluation
    # proceeds on the test-data value (8.0 < 10.0 -> FALSE):
    #   frozen M9  -> INSUFFICIENT_DATA (evidence integrity precedence)
    #   gate off   -> FAIL (M8 semantics: FALSE dominates)
    frozen_system, _ = make_system(
        outputs=[llm_reasoning()], actions=[retrieve_action()]
    )
    case = make_case(test_data={"applied_load_per_support": 8.0}, evidence_data=12.0)
    frozen = frozen_system.evaluate_case(case)
    assert frozen["predicted_decision"] == "INSUFFICIENT_DATA"
    assert frozen["termination_reason"] == "required_evidence_integrity_failure"

    ablated_system, _ = make_system(
        outputs=[llm_reasoning()],
        actions=[retrieve_action()],
        enable_computability_gate=False,
    )
    ablated = ablated_system.evaluate_case(case)
    assert ablated["predicted_decision"] == "FAIL"
    assert ablated["termination_reason"] == "m8_style_criterion_false"


def test_necessity_ablation_restores_conservative_blocking():
    # Computable TRUE criterion + an auxiliary (non-criterion) parameter
    # demand that is absent:
    #   frozen M9  -> PASS (aux is supporting_evidence, non-blocking)
    #   necessity off -> the missing aux parameter blocks (M7 MISSING)
    #                  -> INSUFFICIENT_DATA
    case = make_case(
        instrument={
            "accuracy_class": "III",
            "Max": 30.0,
            "e": 0.01,
            "n": 6,
            "additive_tare": 0.0,
        },
        evidence_data=6.0,
    )

    frozen_system, _ = make_system(
        outputs=[llm_reasoning(aux_parameter=True, aux_evidence=True)],
        actions=[retrieve_action()],
    )
    frozen = frozen_system.evaluate_case(case)
    assert frozen["predicted_decision"] == "PASS"

    ablated_system, _ = make_system(
        outputs=[llm_reasoning(aux_parameter=True, aux_evidence=True)],
        actions=[retrieve_action()],
        enable_necessity_classification=False,
    )
    ablated = ablated_system.evaluate_case(case)
    assert ablated["predicted_decision"] == "INSUFFICIENT_DATA"
    assert ablated["termination_reason"] == (
        "criterion_true_required_evidence_unsupported"
    )


def test_m7_ablation_passes_without_evidence_support():
    # Computable TRUE criterion whose criterion parameter is supplied
    # only through an evidence record. With M7 enabled the record's
    # absence abstains; with M7 ablated the parameters come from
    # instrument/test data alone — so supply them in test_data:
    case = make_case(
        instrument={
            "accuracy_class": "III",
            "Max": 30.0,
            "e": 0.01,
            "n": 6,
            "additive_tare": 0.0,
        },
        test_data={"applied_load_per_support": 6.0},
        evidence_data=6.0,
    )
    case["test_case"]["evidence"] = []  # no evidence at all

    m7_on_system, _ = make_system(
        outputs=[llm_reasoning()],
        actions=[retrieve_action()],
    )
    m7_on = m7_on_system.evaluate_case(case)
    assert m7_on["predicted_decision"] == "INSUFFICIENT_DATA"

    m7_off_system, _ = make_system(
        outputs=[llm_reasoning()],
        actions=[retrieve_action()],
        enable_evidence_verification=False,
    )
    m7_off = m7_off_system.evaluate_case(case)
    assert m7_off["predicted_decision"] == "PASS"
    assert m7_off["termination_reason"] == "computable_criterion_true_supported"


def test_gate_ablation_disables_spurious_item_filtering():
    # A spurious missing-data claim (parameter actually available) plus
    # a computable FALSE criterion:
    #   frozen M9 -> FAIL at iteration 1 (gate + spurious filtering)
    #   gate off  -> M8-style FAIL still fires on FALSE (criteria exist),
    #                but through the ablated path
    spurious_claim = {
        "item_id": "u1",
        "category": "missing_data",
        "description": "Applied load per support test data is missing",
        "parameter_id": "applied_load_per_support",
    }
    outputs = [llm_reasoning(unresolved=[spurious_claim])]

    frozen_system, _ = make_system(outputs=outputs, actions=[retrieve_action()])
    frozen = frozen_system.evaluate_case(make_case(evidence_data=8.0))
    assert frozen["termination_reason"] == "computable_criterion_false"

    ablated_system, _ = make_system(
        outputs=outputs,
        actions=[retrieve_action()],
        enable_computability_gate=False,
    )
    ablated = ablated_system.evaluate_case(make_case(evidence_data=8.0))
    assert ablated["predicted_decision"] == "FAIL"
    assert ablated["termination_reason"] == "m8_style_criterion_false"
