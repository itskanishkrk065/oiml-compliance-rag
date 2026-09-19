from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agent.controller import AgentController
from agent.agent_state import AgentStatus, DecisionStatus


@dataclass
class FakeCase:
    test_data: dict[str, Any]
    evidence: dict[str, Any]


class FakeRetriever:
    def __init__(self):
        self.calls = []

    def retrieve(self, query="", clause_ids=None):
        self.calls.append(
            {
                "query": query,
                "clause_ids": clause_ids,
            }
        )

        return [
            {
                "clause_id": "3.5.1",
                "unit_id": "3.5.1",
                "text": "Regulatory requirement",
            }
        ]


class FakeReasoner:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = 0

    def reason(self, query, case, retrieved_context):
        self.calls += 1

        if not self.outputs:
            return None

        return self.outputs.pop(0)


class FakeValidator:
    def __init__(self, statuses):
        self.statuses = list(statuses)

    def validate(self, reasoning_output):
        if not self.statuses:
            return "VALID"

        return self.statuses.pop(0)


class FakeEvidenceVerifier:
    def __init__(self, result=True):
        self.result = result
        self.calls = 0

    def verify(self, case, reasoning):
        self.calls += 1
        return self.result


class FakeEvaluator:
    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    def evaluate(self, item, case):
        self.calls.append(item)

        if not self.results:
            return None

        return self.results.pop(0)


def complete_reasoning():
    return {
        "status": "ready",

        # This field is deliberately irrelevant to controller authority.
        "decision": "pass",

        "requirements": [
            {
                "clause_id": "3.5.1",
                "required_parameters": [
                    "observed_error",
                ],
                "required_evidence": [
                    "accuracy_class",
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

        "unresolved_items": [],
    }


def reasoning_missing_data():
    reasoning = complete_reasoning()

    reasoning["unresolved_items"] = [
        {
            "category": "MISSING_DATA",
            "description": (
                "Required measurement data is unavailable."
            ),
            "parameter_ids": [
                "observed_error",
            ],
        }
    ]

    return reasoning


def reasoning_missing_context():
    reasoning = complete_reasoning()

    reasoning["unresolved_items"] = [
        {
            "category": "MISSING_CONTEXT",
            "description": (
                "Required regulatory context is unavailable."
            ),
            "clause_id": "3.5.1",
        }
    ]

    return reasoning


def reasoning_with_unresolved_evidence():
    reasoning = complete_reasoning()

    reasoning["unresolved_items"] = [
        {
            "category": "MISSING_DATA",
            "description": (
                "Required certificate evidence is unavailable."
            ),
            "evidence_ids": [
                "accuracy_certificate",
            ],
        }
    ]

    return reasoning


def make_case():
    return FakeCase(
        test_data={
            "observed_error": 1,
        },
        evidence={
            "accuracy_class": "III",
        },
    )


def make_controller(
    retriever,
    reasoner,
    validator,
    evaluator,
    evidence_verifier=None,
):
    return AgentController(
        retriever=retriever,
        reasoner=reasoner,
        reasoning_validator=validator,
        evaluator=evaluator,
        evidence_verifier=(
            evidence_verifier
            or FakeEvidenceVerifier(True)
        ),
    )


# ======================================================================
# M6.11.2 — PREMATURE STOPPING HARDENING
# ======================================================================


def test_explicit_missing_data_blocks_pass():
    """
    An explicit unresolved MISSING_DATA item must prevent the controller
    from entering verification.
    """

    retriever = FakeRetriever()

    controller = make_controller(
        retriever,
        FakeReasoner(
            [
                reasoning_missing_data(),
            ]
        ),
        FakeValidator(
            ["VALID"]
        ),
        FakeEvaluator(
            [True, True]
        ),
    )

    result = controller.run(
        "accuracy requirement",
        make_case(),
    )

    assert result.decision != DecisionStatus.PASS

    assert (
        result.decision
        == DecisionStatus.INSUFFICIENT_DATA
    )


def test_explicit_missing_context_blocks_pass():
    """
    Missing regulatory context must prevent premature compliance
    verification.
    """

    retriever = FakeRetriever()

    controller = make_controller(
        retriever,
        FakeReasoner(
            [
                reasoning_missing_context(),
            ]
        ),
        FakeValidator(
            ["VALID"]
        ),
        FakeEvaluator(
            [True, True]
        ),
    )

    result = controller.run(
        "accuracy requirement",
        make_case(),
    )

    assert result.decision != DecisionStatus.PASS

    assert (
        result.decision
        == DecisionStatus.INSUFFICIENT_DATA
    )


def test_unresolved_evidence_blocks_pass():
    """
    Missing evidence represented through unresolved_items must prevent
    PASS.
    """

    retriever = FakeRetriever()

    controller = make_controller(
        retriever,
        FakeReasoner(
            [
                reasoning_with_unresolved_evidence(),
            ]
        ),
        FakeValidator(
            ["VALID"]
        ),
        FakeEvaluator(
            [True, True]
        ),
    )

    result = controller.run(
        "accuracy requirement",
        make_case(),
    )

    assert result.decision != DecisionStatus.PASS


def test_unresolved_item_prevents_evaluator_execution():
    """
    The deterministic evaluator must not execute while the reasoning
    state is explicitly unresolved.
    """

    retriever = FakeRetriever()

    evaluator = FakeEvaluator(
        [True, True]
    )

    controller = make_controller(
        retriever,
        FakeReasoner(
            [
                reasoning_missing_data(),
            ]
        ),
        FakeValidator(
            ["VALID"]
        ),
        evaluator,
    )

    result = controller.run(
        "accuracy requirement",
        make_case(),
    )

    assert (
        result.decision
        == DecisionStatus.INSUFFICIENT_DATA
    )

    assert evaluator.calls == []


def test_llm_pass_claim_cannot_override_unresolved_state():
    """
    Even an explicit LLM PASS claim cannot bypass unresolved_items.
    """

    reasoning = reasoning_missing_data()

    reasoning["decision"] = "pass"

    evaluator = FakeEvaluator(
        [True, True]
    )

    controller = make_controller(
        FakeRetriever(),
        FakeReasoner(
            [reasoning]
        ),
        FakeValidator(
            ["VALID"]
        ),
        evaluator,
    )

    result = controller.run(
        "accuracy requirement",
        make_case(),
    )

    assert result.decision != DecisionStatus.PASS
    assert evaluator.calls == []


def test_complete_case_is_allowed_to_stop():
    """
    A complete, validated reasoning result with successful evidence and
    deterministic evaluation may terminate successfully.
    """

    retriever = FakeRetriever()

    evaluator = FakeEvaluator(
        [True, True]
    )

    evidence_verifier = FakeEvidenceVerifier(
        True
    )

    controller = make_controller(
        retriever,
        FakeReasoner(
            [
                complete_reasoning()
            ]
        ),
        FakeValidator(
            ["VALID"]
        ),
        evaluator,
        evidence_verifier,
    )

    result = controller.run(
        "accuracy requirement",
        make_case(),
    )

    assert result.status == AgentStatus.COMPLETED

    assert (
        result.decision
        == DecisionStatus.PASS
    )

    assert evidence_verifier.calls == 1
    assert len(evaluator.calls) == 2


def test_failed_evidence_verification_prevents_pass():
    """
    Even with otherwise complete reasoning, failed evidence verification
    must prevent PASS.
    """

    controller = make_controller(
        FakeRetriever(),
        FakeReasoner(
            [
                complete_reasoning()
            ]
        ),
        FakeValidator(
            ["VALID"]
        ),
        FakeEvaluator(
            [True, True]
        ),
        evidence_verifier=FakeEvidenceVerifier(
            False
        ),
    )

    result = controller.run(
        "accuracy requirement",
        make_case(),
    )

    assert result.status == AgentStatus.COMPLETED

    assert (
        result.decision
        == DecisionStatus.INSUFFICIENT_DATA
    )