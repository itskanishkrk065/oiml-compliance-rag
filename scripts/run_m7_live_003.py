from __future__ import annotations

"""
M7 — LIVE-003

Live integration experiment for the complete evidence-grounded agentic regulatory loop:

    Gemini action proposal
        -> AgentAction
        -> deterministic validation
        -> ActionExecutor
        -> real M4 hybrid / direct clause retrieval
        -> cumulative AgentState context
        -> M5 Gemini structured reasoning
        -> canonicalization
        -> deterministic M5.7 semantic validation gate
        -> M7 deterministic evidence verification gate
        -> M3 deterministic calculation & criteria evaluation
        -> final compliance decision (PASS / FAIL / INSUFFICIENT_DATA)

Configuration:
    Gemini model: gemini-3.5-flash-lite
    M4 model: sentence-transformers/all-MiniLM-L6-v2
    M4 weights: 0.35 / 0.35 / 0.30
    Max iterations: 5
    Max retrievals: 8
    Max invalid retries: 2
"""

import json
import os
import sys
from dataclasses import dataclass
from typing import Any

from agent.action_executor import ActionExecutor
from agent.agent_action import ActionType, AgentAction
from agent.agent_state import (
    AgentState,
    AgentStatus,
    DecisionStatus,
    RetrievalHistoryEntry,
)
from agent.retrieval_planner import RetrievalPlan, RetrievalPlanner, RetrievalStrategy
from evaluation.evaluator import EvaluationResult, EvaluationState, evaluate
from evaluation.reasoning_validator import ReasoningValidator
from evidence.evidence_schema import (
    EvidenceVerificationResult,
    EvidenceVerificationStatus,
)
from evidence.evidence_verifier import EvidenceVerifier
from llm.gemini_action_proposal import GeminiActionProposalAdapter
from llm.gemini_transport import GeminiTransport
from llm.reasoning_adapter import ReasoningAdapter
from llm.reasoning_canonicalizer import CanonicalizationError, ReasoningCanonicalizer
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.lexical_retriever import LexicalRetriever
from retrieval.semantic_retriever import SemanticRetriever
from scripts.reasoning_schema import (
    EvidenceInput,
    EvidenceType,
    ReasoningInput,
    RetrievedContext,
    TestCase,
)
from scripts.schema_v1 import Provenance


GEMINI_MODEL = "gemini-3.5-flash-lite"
SEMANTIC_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
LEXICAL_WEIGHT = 0.35
SEMANTIC_WEIGHT = 0.35
STRUCTURAL_WEIGHT = 0.30
CANDIDATE_K = 50
ANCHOR_K = 5
RETRIEVAL_TOP_K = 10

MAX_AGENT_ITERATIONS = 5
MAX_RETRIEVAL_CALLS = 8
MAX_INVALID_ACTION_RETRIES = 2

KNOWN_CLAUSE_IDS = {"3.6.2.2"}
RETRIEVAL_UNITS_PATH = "data/knowledge_base/retrieval_units_v1.json"
EMBEDDINGS_PATH = "data/embeddings/semantic_all-MiniLM-L6-v2_v1.npz"


def load_retrieval_units() -> list[dict[str, Any]]:
    with open(RETRIEVAL_UNITS_PATH, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    items = payload["items"]
    if not isinstance(items, list):
        raise TypeError("Retrieval-unit payload must contain a list under 'items'.")
    return items


def load_cached_embeddings(retrieval_units: list[dict[str, Any]]):
    import numpy as np
    data = np.load(EMBEDDINGS_PATH)
    if "embeddings" not in data:
        raise KeyError(f"Cached embeddings file missing 'embeddings': {EMBEDDINGS_PATH}")
    embeddings = data["embeddings"]
    if len(embeddings) != len(retrieval_units):
        raise ValueError(
            f"Embedding count mismatch: {len(embeddings)} != {len(retrieval_units)}"
        )
    return embeddings


def build_live_test_case() -> TestCase:
    """
    Live research case for OIML R 76-1:2006 §3.6.2.2 eccentricity support loading.
    Supplies complete instrument parameters and test record to evaluate end-to-end
    reasoning and evidence verification.
    """
    return TestCase(
        case_id="M7-LIVE-003",
        instrument={
            "accuracy_class": "III",
            "Max": 30.0,
            "e": 0.01,
            "n": 6,
            "additive_tare": 0.0,
        },
        test_data={},
        evidence=[
            EvidenceInput(
                evidence_id="support_load_test_record",
                evidence_type=EvidenceType.TEST_RECORD,
                description="Eccentricity test record for load applied per support point.",
                data={
                    "applied_load_per_support": 8.0,
                    "observed_error": 0.01,
                },
            )
        ],
    )


def _unit_to_context(unit: Any) -> RetrievedContext:
    if isinstance(unit, dict):
        retrieval_id = str(unit.get("retrieval_id", "") or "")
        clause_id = unit.get("clause_id")
        requirement_id = unit.get("requirement_id")
        text = str(unit.get("text", "") or "")
        unit_type = unit.get("unit_type")
        section_context = unit.get("section_context")
        section_ancestors = list(unit.get("section_ancestors", []) or [])
        provenance_raw = unit.get("provenance")
    else:
        retrieval_id = str(getattr(unit, "retrieval_id", "") or "")
        clause_id = getattr(unit, "clause_id", None)
        requirement_id = getattr(unit, "requirement_id", None)
        text = str(getattr(unit, "text", "") or "")
        unit_type = getattr(unit, "unit_type", None)
        section_context = getattr(unit, "section_context", None)
        section_ancestors = list(getattr(unit, "section_ancestors", []) or [])
        provenance_raw = getattr(unit, "provenance", None)

    if isinstance(provenance_raw, Provenance):
        provenance = provenance_raw
    else:
        fallback_clause_id = (
            clause_id
            or section_context
            or (provenance_raw.get("clause_id") if isinstance(provenance_raw, dict) else None)
            or "retrieved-context"
        )
        source_text = text
        if not source_text.strip() and isinstance(provenance_raw, dict):
            source_text = str(
                provenance_raw.get("source_text")
                or provenance_raw.get("text")
                or ""
            )
        provenance = Provenance(
            clause_id=str(fallback_clause_id),
            source_text=source_text,
        )

    return RetrievedContext(
        retrieval_id=retrieval_id,
        clause_id=clause_id,
        requirement_id=requirement_id,
        text=text,
        unit_type=unit_type,
        section_context=section_context,
        section_ancestors=section_ancestors,
        provenance=provenance,
    )


def merge_context(state: AgentState, units: list[Any]) -> tuple[int, int]:
    existing_ids = {context.retrieval_id for context in state.retrieved_context}
    before = len(state.retrieved_context)

    for unit in units:
        context = _unit_to_context(unit)
        if not context.retrieval_id or context.retrieval_id in existing_ids:
            continue
        state.retrieved_context.append(context)
        existing_ids.add(context.retrieval_id)

    after = len(state.retrieved_context)
    return before, after


def execute_hybrid_retrieval(action: AgentAction, state: AgentState, retriever: HybridRetriever) -> bool:
    query = (action.query or "").strip()
    if not query:
        raise ValueError("RETRIEVE action requires non-empty query.")
    if state.retrieval_calls >= MAX_RETRIEVAL_CALLS:
        raise RuntimeError("Maximum retrieval calls exceeded.")

    results = retriever.retrieve(query=query, top_k=RETRIEVAL_TOP_K)
    before, after = merge_context(state, results)
    state.retrieval_calls += 1

    requested_clause_ids = tuple(sorted(set(action.clause_ids)))
    returned_clause_ids = tuple(
        sorted({str(getattr(r, "clause_id")) for r in results if getattr(r, "clause_id", None)})
    )

    state.add_retrieval_history(
        RetrievalHistoryEntry(
            iteration=state.iteration,
            strategy=RetrievalStrategy.HYBRID_SEARCH.value,
            query=query,
            requested_clause_ids=requested_clause_ids,
            returned_clause_ids=returned_clause_ids,
            result_count=len(results),
            outcome="success" if results else "no_results",
        )
    )

    print(f"    Retrieval mode    : hybrid_search (results={len(results)}, context={before}->{after})")
    return bool(results)


def execute_direct_clause(action: AgentAction, state: AgentState, retrieval_units: list[dict[str, Any]]) -> bool:
    if not action.clause_ids:
        raise ValueError("DIRECT_CLAUSE requires clause_ids.")
    if state.retrieval_calls >= MAX_RETRIEVAL_CALLS:
        raise RuntimeError("Maximum retrieval calls exceeded.")

    requested_set = {str(c).strip() for c in action.clause_ids if str(c).strip()}
    matched_units = [u for u in retrieval_units if str(u.get("clause_id")) in requested_set]

    before, after = merge_context(state, matched_units)
    state.retrieval_calls += 1

    returned_clause_ids = tuple(
        sorted({str(u.get("clause_id")) for u in matched_units if u.get("clause_id")})
    )

    state.add_retrieval_history(
        RetrievalHistoryEntry(
            iteration=state.iteration,
            strategy=RetrievalStrategy.DIRECT_CLAUSE.value,
            query=action.query or "direct clause lookup",
            requested_clause_ids=tuple(sorted(requested_set)),
            returned_clause_ids=returned_clause_ids,
            result_count=len(matched_units),
            outcome="success" if matched_units else "no_results",
        )
    )

    print(f"    Retrieval mode    : direct_clause (matches={len(matched_units)}, context={before}->{after})")
    return bool(matched_units)


def _context_clause_ids(state: AgentState) -> list[str]:
    ids: set[str] = set()
    for context in state.retrieved_context:
        if context.clause_id:
            ids.add(context.clause_id)
        if context.section_context:
            ids.add(context.section_context)
        ids.update(context.section_ancestors)
    return sorted(ids)


def propose_action_compat(adapter: GeminiActionProposalAdapter, state: AgentState) -> Any:
    import inspect
    sig = inspect.signature(adapter.propose)
    values = {
        "query": state.query,
        "unresolved_items": list(state.unresolved_items),
        "current_context": list(state.retrieved_context),
        "current_status": state.status.value,
    }
    kwargs = {k: values[k] for k in sig.parameters if k in values}
    return adapter.propose(**kwargs)


@dataclass
class M3EvaluationRecord:
    requirement_id: str
    item_id: str
    role: str
    result: EvaluationResult


def run_deterministic_m3(
    canonical_output: Any,
    verified_parameters: dict[str, Any],
) -> tuple[str, list[M3EvaluationRecord]]:
    parameters = dict(verified_parameters)
    records: list[M3EvaluationRecord] = []

    for requirement in canonical_output.requirements:
        req_id = str(requirement.clause_id)

        # 1. Calculations
        for calc in requirement.calculations:
            expr = getattr(calc.calculation, "expression", None)
            if expr is None:
                continue
            res = evaluate(expr, parameters)
            item_id = str(calc.calculation.calculation_id or "calc")
            records.append(M3EvaluationRecord(req_id, item_id, "calculation", res))
            if res.state == EvaluationState.TRUE and res.value is not None:
                parameters[calc.calculation.output_parameter_id] = res.value

        # 2. Criteria
        for crit in requirement.criteria:
            expr = getattr(crit.criterion, "expression", None)
            if expr is None:
                continue
            res = evaluate(expr, parameters)
            item_id = str(crit.criterion.criterion_id or "crit")
            records.append(M3EvaluationRecord(req_id, item_id, "criterion", res))

    crit_records = [r for r in records if r.role == "criterion"]

    if not crit_records:
        return "INSUFFICIENT_DATA", records

    if any(r.result.state == EvaluationState.FALSE for r in crit_records):
        return "FAIL", records

    if any(r.result.state == EvaluationState.UNRESOLVED for r in records):
        return "INSUFFICIENT_DATA", records

    if all(r.result.state == EvaluationState.TRUE for r in crit_records):
        return "PASS", records

    return "INSUFFICIENT_DATA", records


def main() -> int:
    if not os.getenv("GEMINI_API_KEY"):
        print("ERROR: GEMINI_API_KEY is not set.", file=sys.stderr)
        return 1

    print("=" * 78)
    print("M7 — LIVE-003")
    print("Gemini -> Retrieval -> Reasoning -> M5.7 Validation -> M7 Evidence -> M3 Evaluation")
    print("=" * 78)

    retrieval_units = load_retrieval_units()
    embeddings = load_cached_embeddings(retrieval_units)

    lexical_retriever = LexicalRetriever(retrieval_units)
    semantic_retriever = SemanticRetriever(retrieval_units, model_name=SEMANTIC_MODEL_NAME)
    semantic_retriever._embeddings = embeddings

    retriever = HybridRetriever(
        retrieval_units=retrieval_units,
        lexical_retriever=lexical_retriever,
        semantic_retriever=semantic_retriever,
        lexical_weight=LEXICAL_WEIGHT,
        semantic_weight=SEMANTIC_WEIGHT,
        structural_weight=STRUCTURAL_WEIGHT,
        candidate_k=CANDIDATE_K,
        anchor_k=ANCHOR_K,
    )

    action_adapter = GeminiActionProposalAdapter()
    reasoning_transport = GeminiTransport(model=GEMINI_MODEL, temperature=0.0)
    reasoning_adapter = ReasoningAdapter(transport=reasoning_transport)
    canonicalizer = ReasoningCanonicalizer()
    planner = RetrievalPlanner()
    evidence_verifier = EvidenceVerifier()

    case = build_live_test_case()
    state = AgentState(
        run_id="M7-LIVE-003",
        case=case,
        query="Determine applicable requirements and verify compliance for OIML R 76-1:2006 clause 3.6.2.2.",
    )
    state.retrieved_context.clear()

    executor = ActionExecutor(max_invalid_action_retries=MAX_INVALID_ACTION_RETRIES)
    invalid_attempts = 0
    current_plan: RetrievalPlan | None = None

    for iteration in range(1, MAX_AGENT_ITERATIONS + 1):
        state.iteration = iteration
        if state.is_terminal():
            break

        print(f"\n--- ITERATION {iteration} ---")
        state.status = AgentStatus.REASONING
        proposal = propose_action_compat(action_adapter, state)

        print(f"  Gemini action proposal: {proposal.action_type.value} | reason={proposal.reason}")
        action = proposal.to_agent_action()

        state.status = AgentStatus.VALIDATING

        def callback(val_action: AgentAction, val_state: AgentState) -> bool:
            if val_action.action_type == ActionType.RETRIEVE:
                planner_strategy = current_plan.strategy.value if current_plan else None
                if planner_strategy == RetrievalStrategy.DIRECT_CLAUSE.value or (
                    val_action.clause_ids
                    and any(c in KNOWN_CLAUSE_IDS for c in val_action.clause_ids)
                    and not any(c in _context_clause_ids(val_state) for c in val_action.clause_ids)
                ):
                    return execute_direct_clause(val_action, val_state, retrieval_units)
                return execute_hybrid_retrieval(val_action, val_state, retriever)
            if val_action.action_type == ActionType.INSPECT_DATA:
                return True
            raise RuntimeError(f"Unsupported callback action: {val_action.action_type}")

        execution = executor.execute(
            action=action,
            state=state,
            known_clause_ids=KNOWN_CLAUSE_IDS,
            known_parameter_ids=set(case.instrument) | set(case.test_data),
            known_evidence_ids={e.evidence_id for e in case.evidence},
            executor=callback,
        )

        if not execution.executed:
            invalid_attempts += 1
            if invalid_attempts >= MAX_INVALID_ACTION_RETRIES:
                state.terminate(AgentStatus.INVALID, "Maximum invalid retries exceeded.")
                break
            continue

        invalid_attempts = 0

        # Run M5 reasoning
        if action.action_type in {ActionType.RETRIEVE, ActionType.EXPAND, ActionType.REASON}:
            state.status = AgentStatus.REASONING
            reasoning_input = ReasoningInput(
                query=state.query,
                test_case=state.case,
                retrieved_context=list(state.retrieved_context),
            )

            try:
                adapter_res = reasoning_adapter.generate(reasoning_input)
                canonical = canonicalizer.canonicalize(adapter_res.reasoning_output)
            except Exception as exc:
                state.add_error(f"Reasoning failure: {exc}")
                state.terminate(AgentStatus.FAILED, f"Reasoning failed: {exc}")
                break

            state.reasoning_outputs.append(canonical)
            state.unresolved_items = list(canonical.unresolved_items)

            # M5.7 Semantic Validation
            validator = ReasoningValidator(
                reasoning_output=canonical,
                retrieved_context=state.retrieved_context,
                test_case=state.case,
            )
            val_res = validator.validate()
            print(f"  M5.7 validation: {val_res.status.value} (issues={len(val_res.issues)})")

            if val_res.status.value == "valid":
                if canonical.status.value == "ready" and not canonical.unresolved_items:
                    # M7 Evidence Verification
                    print("\n  >>> Running M7 Evidence Verification...")
                    ev_result = evidence_verifier.verify(canonical, state.case)
                    print(f"  M7 overall status: {ev_result.overall_status.value}")
                    print(f"  M7 verified params: {ev_result.verified_parameters}")

                    if not ev_result.is_supported:
                        state.decision = DecisionStatus.INSUFFICIENT_DATA
                        state.terminate(
                            AgentStatus.INSUFFICIENT_DATA,
                            f"M7 Evidence verification status: {ev_result.overall_status.value}",
                        )
                        break

                    # M3 Deterministic Evaluation
                    print("\n  >>> Running M3 Deterministic Evaluation...")
                    decision_str, records = run_deterministic_m3(
                        canonical,
                        ev_result.verified_parameters,
                    )
                    print(f"  M3 decision: {decision_str} (records={len(records)})")
                    for r in records:
                        state_val = getattr(r.result.state, "value", r.result.state)
                        print(f"    - {r.role}:{r.item_id} -> {state_val} (val={r.result.value})")

                    if decision_str == "PASS":
                        state.decision = DecisionStatus.PASS
                        state.terminate(AgentStatus.COMPLETED, "M3 evaluated PASS.")
                    elif decision_str == "FAIL":
                        state.decision = DecisionStatus.FAIL
                        state.terminate(AgentStatus.COMPLETED, "M3 evaluated FAIL.")
                    else:
                        state.decision = DecisionStatus.INSUFFICIENT_DATA
                        state.terminate(AgentStatus.INSUFFICIENT_DATA, "M3 evaluated INSUFFICIENT_DATA.")
                    break

            elif val_res.status.value == "insufficient_data":
                state.decision = DecisionStatus.INSUFFICIENT_DATA
                state.terminate(AgentStatus.INSUFFICIENT_DATA, "M5.7 flagged insufficient data.")
                break

            # M6 Retrieval Planning
            if state.unresolved_items:
                plans = planner.plan_all(state.unresolved_items, state)
                if plans:
                    current_plan = plans[0]
                    print(f"  M6 planner next strategy: {current_plan.strategy.value}")

    print("\n" + "=" * 78)
    print(f"FINAL M7 LIVE-003 TRAJECTORY: status={state.status.value} | decision={state.decision}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
