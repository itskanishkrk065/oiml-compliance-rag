from __future__ import annotations

"""
M6.14.8 — LIVE-002

Standalone live integration experiment for the agentic regulatory loop.

Pipeline under test:

    Gemini action proposal
        -> AgentAction
        -> deterministic validation
        -> ActionExecutor
        -> real M4 retrieval
        -> cumulative AgentState context
        -> M5 Gemini reasoning
        -> canonicalization
        -> deterministic M5.7 validation
        -> deterministic M6 retrieval planning
        -> next action / next reasoning cycle

This experiment intentionally does not modify the production controller and
does not perform final compliance verification. It evaluates the information
acquisition + reasoning loop.

Frozen components/configuration:
    Gemini action/reasoning model: gemini-3.5-flash-lite
    M4 semantic model: sentence-transformers/all-MiniLM-L6-v2
    M4 weights: 0.35 / 0.35 / 0.30
    M4 candidate K: 50
    M4 anchor K: 5
    M4 top K: 10
    Max iterations: 5
    Max retrieval calls: 8
    Max invalid action retries: 2
"""

import os
import sys
from dataclasses import dataclass
from typing import Any

from evaluation.evaluator import EvaluationResult, EvaluationState, evaluate
from agent.action_executor import ActionExecutor
from agent.action_validator import ActionValidationCode
from agent.agent_action import ActionType, AgentAction
from agent.agent_state import (
    ActionHistoryEntry,
    AgentState,
    AgentStatus,
    DecisionStatus,
    ExecutionStatus,
    RetrievalHistoryEntry,
)
from agent.retrieval_planner import RetrievalPlan, RetrievalPlanner, RetrievalStrategy
from evaluation.reasoning_validator import ReasoningValidator
from llm.gemini_action_proposal import GeminiActionProposalAdapter
from llm.gemini_transport import GeminiTransport
from llm.reasoning_adapter import ReasoningAdapter
from llm.reasoning_canonicalizer import CanonicalizationError, ReasoningCanonicalizer
from scripts.reasoning_schema import (
    EvidenceInput,
    EvidenceType,
    ReasoningInput,
    RetrievedContext,
    TestCase,
)
from scripts.schema_v1 import Provenance
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.lexical_retriever import LexicalRetriever
from retrieval.semantic_retriever import SemanticRetriever


# ---------------------------------------------------------------------------
# Frozen experiment configuration
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Imports/helpers for frozen M4 loading
# ---------------------------------------------------------------------------


def load_retrieval_units() -> list[dict[str, Any]]:
    import json

    with open(RETRIEVAL_UNITS_PATH, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    items = payload["items"]

    if not isinstance(items, list):
        raise TypeError("Retrieval-unit payload must contain a list under 'items'.")

    return items


def load_cached_embeddings(
    retrieval_units: list[dict[str, Any]],
):
    import numpy as np

    data = np.load(EMBEDDINGS_PATH)

    if "embeddings" not in data:
        raise KeyError(
            f"Cached embeddings file does not contain 'embeddings': "
            f"{EMBEDDINGS_PATH}"
        )

    embeddings = data["embeddings"]

    if len(embeddings) != len(retrieval_units):
        raise ValueError(
            "Embedding count does not match retrieval-unit count: "
            f"{len(embeddings)} != {len(retrieval_units)}"
        )

    return embeddings


# ---------------------------------------------------------------------------
# Experiment case
# ---------------------------------------------------------------------------


def build_test_case() -> TestCase:
    """
    Controlled M6.14.8 case for deterministic verification of OIML
    R 76-1:2006 clause 3.6.2.2.

    The case contains the values needed to verify the support-point load:

        (Max + maximum_additive_tare_effect) / (n - 1)
        = (30 + 2) / (5 - 1)
        = 8 kg

    This reference calculation is deliberately NOT supplied to Gemini.
    The LLM must infer the requirement from retrieved regulatory context.
    M3 evaluates whatever executable calculation/criterion Gemini produces.
    """

    return TestCase(
        case_id="M6.14.8-LIVE-002",
        instrument={
            "instrument_type": "non_automatic_weighing_instrument",
            "accuracy_class": "III",
            "Max": 30.0,
            "e": 0.01,
            "n": 5,
            "maximum_additive_tare_effect": 2.0,
        },
        test_data={
            "applied_load_per_support": 8.0,
            "observed_error": 0.01,
        },
        evidence=[
            EvidenceInput(
                evidence_id="instrument_specification",
                evidence_type=EvidenceType.DOCUMENTATION,
                description=(
                    "Instrument specification recording Max, number of "
                    "support points, and maximum additive tare effect."
                ),
                data={
                    "Max": 30.0,
                    "n": 5,
                    "maximum_additive_tare_effect": 2.0,
                },
            ),
            EvidenceInput(
                evidence_id="accuracy_class_record",
                evidence_type=EvidenceType.TEST_RECORD,
                description="Recorded accuracy class of the instrument.",
                data={"accuracy_class": "III"},
            ),
            EvidenceInput(
                evidence_id="verification_scale_record",
                evidence_type=EvidenceType.TEST_RECORD,
                description="Recorded verification scale interval.",
                data={"e": 0.01},
            ),
            EvidenceInput(
                evidence_id="support_load_test_record",
                evidence_type=EvidenceType.TEST_RECORD,
                description="Recorded load applied at a support point.",
                data={"applied_load_per_support": 8.0},
            ),
            EvidenceInput(
                evidence_id="error_test_record",
                evidence_type=EvidenceType.TEST_RECORD,
                description="Recorded observed error during the test.",
                data={"observed_error": 0.01},
            ),
        ],
    )


# ---------------------------------------------------------------------------
# Context conversion
# ---------------------------------------------------------------------------


def _unit_to_context(unit: Any) -> RetrievedContext:
    """
    Convert a frozen M4 HybridResult or dictionary unit into the canonical M5 RetrievedContext.
    """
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
            or (
                provenance_raw.get("clause_id")
                if isinstance(provenance_raw, dict)
                else None
            )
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


def merge_context(
    state: AgentState,
    units: list[Any],
) -> tuple[int, int]:
    """
    Monotonically merge M4 units into AgentState.

    Deduplication key:
        retrieval_id

    M4 retrieval units are immutable evidence objects for this experiment;
    existing context is never replaced.
    """

    existing_ids = {
        context.retrieval_id
        for context in state.retrieved_context
    }

    before = len(state.retrieved_context)

    for unit in units:
        context = _unit_to_context(unit)

        if not context.retrieval_id:
            continue

        if context.retrieval_id in existing_ids:
            continue

        state.retrieved_context.append(context)
        existing_ids.add(context.retrieval_id)

    after = len(state.retrieved_context)
    return before, after


# ---------------------------------------------------------------------------
# M4 action execution
# ---------------------------------------------------------------------------


def execute_hybrid_retrieval(
    action: AgentAction,
    state: AgentState,
    retriever: HybridRetriever,
) -> bool:
    if action.action_type != ActionType.RETRIEVE:
        raise ValueError(
            f"execute_hybrid_retrieval received {action.action_type!r}"
        )

    query = (action.query or "").strip()

    if not query:
        raise ValueError("RETRIEVE action requires a non-empty query.")

    if state.retrieval_calls >= MAX_RETRIEVAL_CALLS:
        raise RuntimeError("Maximum retrieval-call budget reached.")

    results = retriever.retrieve(
        query=query,
        top_k=RETRIEVAL_TOP_K,
    )

    before, after = merge_context(
        state,
        results,
    )

    state.retrieval_calls += 1

    requested_clause_ids = tuple(
        sorted(set(action.clause_ids))
    )

    returned_clause_ids = tuple(
        sorted(
            {
                str(getattr(result, "clause_id"))
                for result in results
                if getattr(result, "clause_id", None)
            }
        )
    )

    entry = RetrievalHistoryEntry(
        iteration=state.iteration,
        strategy=RetrievalStrategy.HYBRID_SEARCH.value,
        query=query,
        requested_clause_ids=requested_clause_ids,
        returned_clause_ids=returned_clause_ids,
        result_count=len(results),
        outcome="success" if results else "no_results",
    )

    state.add_retrieval_history(entry)

    print("    Retrieval mode    : hybrid_search")
    print(f"    M4 results         : {len(results)}")
    print(f"    Context            : {before} -> {after} (+{after - before})")
    print(f"    Retrieval calls    : {state.retrieval_calls}")

    if results:
        print("    Top retrieved units:")
        for index, result in enumerate(results[:5], start=1):
            clause_id = getattr(result, "clause_id", None)
            unit_type = getattr(result, "unit_type", None)
            score = getattr(result, "final_score", None) or getattr(result, "score", None)
            text = " ".join(
                str(getattr(result, "text", "")).split()
            )
            if len(text) > 180:
                text = text[:177] + "..."

            print(
                f"      {index}. "
                f"{clause_id or '-'} | "
                f"{unit_type or '-'} | "
                f"score={score!r}"
            )
            print(f"         {text}")

    return bool(results)


def execute_direct_clause(
    action: AgentAction,
    state: AgentState,
    retrieval_units: list[dict[str, Any]],
) -> bool:
    if not action.clause_ids:
        raise ValueError(
            "DIRECT_CLAUSE retrieval requires at least one clause ID."
        )

    if state.retrieval_calls >= MAX_RETRIEVAL_CALLS:
        raise RuntimeError("Maximum retrieval-call budget reached.")

    requested_clause_ids = tuple(
        sorted(
            set(
                str(clause_id).strip()
                for clause_id in action.clause_ids
                if str(clause_id).strip()
            )
        )
    )

    if not requested_clause_ids:
        raise ValueError(
            "DIRECT_CLAUSE retrieval contains no valid clause IDs."
        )

    requested_set = set(requested_clause_ids)
    matched_units: list[dict[str, Any]] = []

    for unit in retrieval_units:
        clause_id = unit.get("clause_id")
        if clause_id is None:
            continue
        if str(clause_id) in requested_set:
            matched_units.append(unit)

    before, after = merge_context(
        state,
        matched_units,
    )

    state.retrieval_calls += 1

    returned_clause_ids = tuple(
        sorted(
            {
                str(unit.get("clause_id"))
                for unit in matched_units
                if unit.get("clause_id")
            }
        )
    )

    state.add_retrieval_history(
        RetrievalHistoryEntry(
            iteration=state.iteration,
            strategy=RetrievalStrategy.DIRECT_CLAUSE.value,
            query=action.query or "deterministic clause lookup",
            requested_clause_ids=requested_clause_ids,
            returned_clause_ids=returned_clause_ids,
            result_count=len(matched_units),
            outcome="success" if matched_units else "no_results",
        )
    )

    print("    Retrieval mode    : direct_clause")
    print(f"    Requested clauses : {requested_clause_ids}")
    print(f"    Exact matches     : {len(matched_units)}")
    print(f"    Context            : {before} -> {after} (+{after - before})")
    print(f"    Retrieval calls    : {state.retrieval_calls}")

    if matched_units:
        print("    Exact clause units:")
        for index, unit in enumerate(matched_units[:5], start=1):
            clause_id = unit.get("clause_id")
            unit_type = unit.get("unit_type")
            text = " ".join(str(unit.get("text", "")).split())
            if len(text) > 180:
                text = text[:177] + "..."
            print(f"      {index}. {clause_id or '-'} | {unit_type or '-'}")
            print(f"         {text}")

    return bool(matched_units)


# ---------------------------------------------------------------------------
# M5 reasoning
# ---------------------------------------------------------------------------


@dataclass
class ReasoningCycleResult:
    llm_output: Any
    canonical_output: Any
    validation_result: Any


def run_reasoning_cycle(
    state: AgentState,
    reasoning_adapter: ReasoningAdapter,
    canonicalizer: ReasoningCanonicalizer,
) -> ReasoningCycleResult:
    state.status = AgentStatus.REASONING

    reasoning_input = ReasoningInput(
        query=state.query,
        test_case=state.case,
        retrieved_context=list(state.retrieved_context),
    )

    adapter_result = reasoning_adapter.generate(
        reasoning_input
    )

    llm_output = adapter_result.reasoning_output

    canonical_output = canonicalizer.canonicalize(
        llm_output
    )

    state.reasoning_outputs.append(
        canonical_output
    )

    state.unresolved_items = list(
        canonical_output.unresolved_items
    )

    state.identified_requirements = sorted(
        {
            requirement.clause_id
            for requirement in canonical_output.requirements
        }
    )

    state.identified_parameters = sorted(
        {
            parameter.parameter_id
            for requirement in canonical_output.requirements
            for parameter in requirement.required_parameters
        }
    )

    state.identified_evidence = sorted(
        {
            evidence.evidence_id
            for requirement in canonical_output.requirements
            for evidence in requirement.required_evidence
        }
    )

    validator = ReasoningValidator(
        reasoning_output=canonical_output,
        retrieved_context=state.retrieved_context,
        test_case=state.case,
    )

    validation_result = validator.validate()

    return ReasoningCycleResult(
        llm_output=llm_output,
        canonical_output=canonical_output,
        validation_result=validation_result,
    )


# ---------------------------------------------------------------------------
# State/decision helpers
# ---------------------------------------------------------------------------


def _validation_summary(result: Any) -> str:
    status = getattr(result, "status", None)
    issues = getattr(result, "issues", [])

    lines = [f"status={getattr(status, 'value', status)}"]

    for issue in issues:
        lines.append(
            f"{getattr(issue.category, 'value', issue.category)}: "
            f"{issue.message}"
        )

    return " | ".join(lines)


def _context_clause_ids(state: AgentState) -> list[str]:
    ids: set[str] = set()

    for context in state.retrieved_context:
        if context.clause_id:
            ids.add(context.clause_id)

        if context.section_context:
            ids.add(context.section_context)

        ids.update(context.section_ancestors)

    return sorted(ids)


def print_reasoning_cycle(
    cycle_number: int,
    cycle: ReasoningCycleResult,
) -> None:
    llm_output = cycle.llm_output
    canonical = cycle.canonical_output
    validation = cycle.validation_result

    print(f"\n  M5 reasoning cycle {cycle_number}")
    print(
        f"    LLM status         : "
        f"{getattr(llm_output.status, 'value', llm_output.status)}"
    )
    print(
        f"    Requirements       : "
        f"{[r.clause_id for r in canonical.requirements]}"
    )
    print(
        f"    Unresolved         : "
        f"{len(canonical.unresolved_items)}"
    )

    for item in canonical.unresolved_items:
        print(
            f"      - {item.item_id} | "
            f"{item.category.value} | "
            f"{item.description}"
        )

    print(
        f"    M5.7 validation   : "
        f"{getattr(validation.status, 'value', validation.status)}"
    )

    if validation.issues:
        for issue in validation.issues:
            print(
                f"      - {issue.category.value}: "
                f"{issue.message}"
            )


# ---------------------------------------------------------------------------
# Deterministic planner/action bridge
# ---------------------------------------------------------------------------


def build_planned_action(
    plan: RetrievalPlan,
) -> AgentAction:
    """
    Convert the deterministic M6 retrieval plan into an executable action.

    Planner output decides HOW information is acquired. The action remains
    subject to ActionValidator/ActionExecutor.
    """

    if plan.strategy == RetrievalStrategy.DATA_INSPECTION:
        return AgentAction(
            action_type=ActionType.INSPECT_DATA,
            reason=plan.reason,
            parameter_ids=tuple(plan.parameter_ids),
            evidence_ids=tuple(plan.evidence_ids),
        )

    if plan.strategy == RetrievalStrategy.RELATIONSHIP_EXPANSION:
        return AgentAction(
            action_type=ActionType.EXPAND,
            reason=plan.reason,
            clause_ids=tuple(plan.clause_ids),
        )

    if plan.strategy in {
        RetrievalStrategy.DIRECT_CLAUSE,
        RetrievalStrategy.HYBRID_SEARCH,
    }:
        return AgentAction(
            action_type=ActionType.RETRIEVE,
            reason=plan.reason,
            query=plan.query,
            clause_ids=tuple(plan.clause_ids),
        )

    raise ValueError(
        f"Unsupported retrieval strategy for live experiment: "
        f"{plan.strategy}"
    )


# ---------------------------------------------------------------------------
# M3 deterministic verification
# ---------------------------------------------------------------------------


@dataclass
class M3EvaluationRecord:
    requirement_id: str
    item_id: str
    role: str
    result: EvaluationResult


@dataclass
class DeterministicVerificationResult:
    decision: str
    records: list[M3EvaluationRecord]
    parameters: dict[str, Any]


def _parameter_surface(case: TestCase) -> dict[str, Any]:
    """Build the deterministic parameter surface from the case only."""
    parameters: dict[str, Any] = {}
    parameters.update(case.instrument)
    parameters.update(case.test_data)

    for evidence in case.evidence:
        data = getattr(evidence, "data", None) or {}
        if isinstance(data, dict):
            for key, value in data.items():
                parameters.setdefault(key, value)

    return parameters


def _expression_result(
    expression: Any,
    parameters: dict[str, Any],
) -> EvaluationResult:
    return evaluate(expression, parameters)


def run_deterministic_verification(
    state: AgentState,
    canonical_output: Any,
) -> DeterministicVerificationResult:
    """
    Evaluate canonical M5 calculations and criteria using M3.

    Important boundary:
      - M3 never invents or repairs the LLM expression.
      - Calculations are evaluated before criteria and may add derived
        parameters to the local parameter surface.
      - Only Boolean criterion records contribute to PASS/FAIL.
      - A numeric calculation resolving to TRUE is NOT a compliance pass.
    """
    parameters = _parameter_surface(state.case)
    records: list[M3EvaluationRecord] = []

    for requirement in canonical_output.requirements:
        requirement_id = str(requirement.clause_id)

        for calculation in requirement.calculations:
            expression = getattr(calculation, "expression", None)
            if expression is None:
                continue

            result = _expression_result(expression, parameters)
            item_id = str(
                getattr(calculation, "calculation_id", None)
                or getattr(calculation, "output_parameter_id", None)
                or "calculation"
            )

            records.append(
                M3EvaluationRecord(
                    requirement_id=requirement_id,
                    item_id=item_id,
                    role="calculation",
                    result=result,
                )
            )

            output_parameter_id = getattr(
                calculation,
                "output_parameter_id",
                None,
            )
            if (
                result.state == EvaluationState.TRUE
                and output_parameter_id
                and result.value is not None
            ):
                parameters[str(output_parameter_id)] = result.value

        for criterion in requirement.criteria:
            expression = getattr(criterion, "expression", None)
            if expression is None:
                continue

            result = _expression_result(expression, parameters)
            item_id = str(
                getattr(criterion, "criterion_id", None)
                or "criterion"
            )

            records.append(
                M3EvaluationRecord(
                    requirement_id=requirement_id,
                    item_id=item_id,
                    role="criterion",
                    result=result,
                )
            )

    criterion_records = [
        record
        for record in records
        if record.role == "criterion"
    ]

    calculation_records = [
        record
        for record in records
        if record.role == "calculation"
    ]

    if not criterion_records:
        return DeterministicVerificationResult(
            decision="INSUFFICIENT_DATA",
            records=records,
            parameters=parameters,
        )

    if any(
        record.result.state == EvaluationState.UNRESOLVED
        for record in calculation_records
    ):
        return DeterministicVerificationResult(
            decision="INSUFFICIENT_DATA",
            records=records,
            parameters=parameters,
        )

    if any(
        record.result.state == EvaluationState.UNRESOLVED
        for record in criterion_records
    ):
        return DeterministicVerificationResult(
            decision="INSUFFICIENT_DATA",
            records=records,
            parameters=parameters,
        )

    if any(
        record.result.state == EvaluationState.FALSE
        for record in criterion_records
    ):
        return DeterministicVerificationResult(
            decision="FAIL",
            records=records,
            parameters=parameters,
        )

    if all(
        record.result.state == EvaluationState.TRUE
        for record in criterion_records
    ):
        return DeterministicVerificationResult(
            decision="PASS",
            records=records,
            parameters=parameters,
        )

    return DeterministicVerificationResult(
        decision="INSUFFICIENT_DATA",
        records=records,
        parameters=parameters,
    )


def print_verification_result(
    verification: DeterministicVerificationResult,
) -> None:
    print("\n  M3 deterministic verification")
    print(f"    Decision           : {verification.decision}")

    if not verification.records:
        print("    Records            : 0")
        return

    print(f"    Records            : {len(verification.records)}")

    for record in verification.records:
        result = record.result
        state_value = getattr(result.state, "value", result.state)
        print(
            f"    {record.role:12} | "
            f"{record.requirement_id} | "
            f"{record.item_id} | "
            f"state={state_value} | "
            f"value={result.value!r}"
        )
        if result.error:
            print(f"      error={result.error}")
        if result.unresolved_parameters:
            print(
                "      unresolved="
                f"{result.unresolved_parameters}"
            )


# ---------------------------------------------------------------------------
# Gemini action-proposal compatibility bridge
# ---------------------------------------------------------------------------


def propose_action_compat(
    adapter: GeminiActionProposalAdapter,
    state: AgentState,
) -> Any:
    """
    Call the frozen Gemini action-proposal adapter using its actual public
    ``propose`` signature.

    The LIVE-002 runner must not assume that the adapter accepts an
    ``AgentState`` keyword named ``state``.  The adapter API used by the
    project exposes the information needed for proposal generation through
    explicit arguments, so this bridge maps those arguments from AgentState
    without changing the adapter itself.

    Supported semantic argument names are intentionally explicit.  If the
    installed adapter introduces a new required argument, fail with a clear
    signature error rather than silently dropping information.
    """
    import inspect

    propose = adapter.propose
    signature = inspect.signature(propose)

    values: dict[str, Any] = {
        "query": state.query,
        "unresolved_items": list(state.unresolved_items),
        "current_context": list(state.retrieved_context),
        "current_status": state.status.value,
    }

    kwargs: dict[str, Any] = {}
    missing: list[str] = []

    for name, parameter in signature.parameters.items():
        if name == "self":
            continue

        if parameter.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue

        if name in values:
            kwargs[name] = values[name]
        elif parameter.default is inspect.Parameter.empty:
            missing.append(name)

    if missing:
        raise TypeError(
            "GeminiActionProposalAdapter.propose has unsupported required "
            f"parameters: {missing}. Actual signature: {signature}"
        )

    return propose(**kwargs)


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------


def main() -> int:
    if not os.getenv("GEMINI_API_KEY"):
        print(
            "ERROR: GEMINI_API_KEY is not set.",
            file=sys.stderr,
        )
        return 1

    print("=" * 78)
    print("M6.14.8 — LIVE-002")
    print("Gemini → Agentic Retrieval → M5 Reasoning → M6 Planning")
    print("=" * 78)

    print("\nConfiguration")
    print(f"  Gemini model       : {GEMINI_MODEL}")
    print(f"  M4 model           : {SEMANTIC_MODEL_NAME}")
    print(
        f"  M4 weights         : "
        f"{LEXICAL_WEIGHT}/{SEMANTIC_WEIGHT}/{STRUCTURAL_WEIGHT}"
    )
    print(f"  M4 candidate K     : {CANDIDATE_K}")
    print(f"  M4 anchor K        : {ANCHOR_K}")
    print(f"  M4 retrieval K     : {RETRIEVAL_TOP_K}")
    print(f"  Max iterations     : {MAX_AGENT_ITERATIONS}")
    print(f"  Max retrievals     : {MAX_RETRIEVAL_CALLS}")
    print(f"  Max invalid retries: {MAX_INVALID_ACTION_RETRIES}")

    # ------------------------------------------------------------------
    # Real M4
    # ------------------------------------------------------------------

    print("\nLoading M4...")
    retrieval_units = load_retrieval_units()
    embeddings = load_cached_embeddings(retrieval_units)

    lexical_retriever = LexicalRetriever(
        retrieval_units
    )

    # The frozen SemanticRetriever API builds its own corpus embeddings and
    # exposes the final matrix through _embeddings.  We validate the frozen
    # cached matrix above, then replace the freshly built matrix so retrieval
    # uses the exact frozen M4 embeddings artifact.
    semantic_retriever = SemanticRetriever(
        retrieval_units,
        model_name=SEMANTIC_MODEL_NAME,
    )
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

    print(f"  M4 Retrieval units : {len(retrieval_units)}")
    print(f"  M4 Embeddings      : {embeddings.shape}")
    print(
        f"  M4 Lexical docs    : "
        f"{getattr(lexical_retriever, 'document_count', 'unknown')}"
    )
    print(
        f"  M4 Semantic docs   : "
        f"{len(semantic_retriever.units)}"
    )
    print(
        f"  M4 Hybrid docs     : "
        f"{len(retrieval_units)}"
    )

    # ------------------------------------------------------------------
    # Real Gemini components
    # ------------------------------------------------------------------

    action_adapter = GeminiActionProposalAdapter()

    reasoning_transport = GeminiTransport(
        model=GEMINI_MODEL,
        temperature=0.0,
    )

    reasoning_adapter = ReasoningAdapter(
        transport=reasoning_transport
    )

    canonicalizer = ReasoningCanonicalizer()
    planner = RetrievalPlanner()

    # ------------------------------------------------------------------
    # Real AgentState
    # ------------------------------------------------------------------

    case = build_test_case()

    state = AgentState(
        run_id="M6.14.8-LIVE-002",
        case=case,
        query=(
            "Determine the applicable metrological and technical "
            "requirements for this non-automatic weighing instrument, "
            "starting from OIML R 76-1:2006 clause 3.6.2.2."
        ),
    )

    print("\nInitial state")
    print(f"  Agent status       : {state.status.value}")
    print(f"  Iteration          : {state.iteration}")
    print(f"  Retrieval calls    : {state.retrieval_calls}")
    print(f"  Retrieved context  : {len(state.retrieved_context)}")
    print(
        f"  Known clause IDs   : "
        f"{sorted(KNOWN_CLAUSE_IDS)}"
    )

    # ------------------------------------------------------------------
    # Initial context: deliberately small. The clause identity is known
    # to the deterministic action validator, but its regulatory content
    # must still be acquired from M4.
    # ------------------------------------------------------------------

    state.retrieved_context.clear()

    executor = ActionExecutor(
        max_invalid_action_retries=MAX_INVALID_ACTION_RETRIES
    )

    invalid_attempts = 0
    completed_reasoning_cycles = 0
    current_plan: RetrievalPlan | None = None

    # ------------------------------------------------------------------
    # Iterative agentic loop
    # ------------------------------------------------------------------

    for iteration in range(1, MAX_AGENT_ITERATIONS + 1):
        state.iteration = iteration

        if state.is_terminal():
            break

        print("\n" + "-" * 78)
        print(f"ITERATION {iteration}")
        print("-" * 78)

        # --------------------------------------------------------------
        # Ask Gemini what action to take.
        #
        # The action proposal prompt receives the accumulated context.
        # --------------------------------------------------------------

        state.status = AgentStatus.REASONING

        proposal = propose_action_compat(action_adapter, state)

        print("\n  Gemini action proposal")
        print(
            f"    Action type       : {proposal.action_type.value}"
        )
        print(
            f"    Reason            : {proposal.reason}"
        )
        print(
            f"    Query             : {proposal.query!r}"
        )
        print(
            f"    Clause IDs        : {proposal.clause_ids}"
        )
        print(
            f"    Parameters        : {proposal.parameter_ids}"
        )
        print(
            f"    Evidence          : {proposal.evidence_ids}"
        )
        print(
            f"    Confidence        : {proposal.confidence}"
        )

        action = proposal.to_agent_action()

        print(
            f"\n  Executable action   : "
            f"{action.action_type.value}"
        )

        # --------------------------------------------------------------
        # Deterministic action execution.
        # --------------------------------------------------------------

        state.status = AgentStatus.VALIDATING

        def callback(
            validated_action: AgentAction,
            validated_state: AgentState,
        ) -> bool:
            if validated_action.action_type == ActionType.RETRIEVE:
                planner_strategy = current_plan.strategy.value if current_plan else None
                if planner_strategy == RetrievalStrategy.DIRECT_CLAUSE.value or (
                    validated_action.clause_ids
                    and any(c in KNOWN_CLAUSE_IDS for c in validated_action.clause_ids)
                    and not any(c in _context_clause_ids(validated_state) for c in validated_action.clause_ids)
                ):
                    return execute_direct_clause(
                        validated_action,
                        validated_state,
                        retrieval_units,
                    )

                return execute_hybrid_retrieval(
                    validated_action,
                    validated_state,
                    retriever,
                )

            if validated_action.action_type == ActionType.INSPECT_DATA:
                # The data are already available in the controlled case.
                # This action therefore does not acquire external data.
                # The state remains unchanged.
                return True

            if validated_action.action_type == ActionType.EXPAND:
                # Relationship expansion requires the frozen M4 graph
                # interface and is intentionally not substituted with a
                # guessed API in this experiment.
                raise RuntimeError(
                    "EXPAND execution is not wired in M6.14.8 LIVE-002; "
                    "use RETRIEVE through the frozen HybridRetriever."
                )

            raise RuntimeError(
                f"Unsupported live callback action: "
                f"{validated_action.action_type}"
            )

        execution = executor.execute(
            action=action,
            state=state,
            known_clause_ids=KNOWN_CLAUSE_IDS,
            known_parameter_ids=set(case.instrument) | set(case.test_data),
            known_evidence_ids={
                evidence.evidence_id
                for evidence in case.evidence
            },
            executor=callback,
        )

        print("\n  Action execution")
        print(
            f"    Validation status : "
            f"{execution.validation.code.value if execution.validation else '-'}"
        )
        print(
            f"    Validation reason : "
            f"{execution.validation.reason if execution.validation else '-'}"
        )
        print(
            f"    Execution status  : "
            f"{execution.execution_status.value}"
        )
        print(
            f"    Executed          : {execution.executed}"
        )

        if not execution.executed:
            invalid_attempts += 1

            print(
                f"    Invalid attempts  : {invalid_attempts}/"
                f"{MAX_INVALID_ACTION_RETRIES}"
            )

            if invalid_attempts >= MAX_INVALID_ACTION_RETRIES:
                state.terminate(
                    AgentStatus.INVALID,
                    "Maximum invalid action retries exceeded.",
                )
                break

            # Invalid actions do not become regulatory context and do not
            # trigger M5 reasoning.
            continue

        # Successful action resets the local invalid-action counter.
        invalid_attempts = 0

        # --------------------------------------------------------------
        # If an action acquired regulatory context, immediately run M5
        # reasoning over the accumulated context.
        # --------------------------------------------------------------

        if action.action_type in {
            ActionType.RETRIEVE,
            ActionType.EXPAND,
        }:
            state.status = AgentStatus.REASONING

            try:
                cycle = run_reasoning_cycle(
                    state=state,
                    reasoning_adapter=reasoning_adapter,
                    canonicalizer=canonicalizer,
                )
            except CanonicalizationError as exc:
                state.add_error(
                    f"Canonicalization error: {exc}"
                )
                state.terminate(
                    AgentStatus.INVALID,
                    "M5 reasoning could not be canonicalized.",
                )
                break
            except Exception as exc:
                state.add_error(
                    f"M5 reasoning failure: {exc}"
                )
                state.terminate(
                    AgentStatus.FAILED,
                    "M5 reasoning call failed.",
                )
                break

            completed_reasoning_cycles += 1
            print_reasoning_cycle(
                completed_reasoning_cycles,
                cycle,
            )

            validation_status = cycle.validation_result.status

            print(
                f"\n  Context clause IDs  : "
                f"{_context_clause_ids(state)}"
            )

            # ----------------------------------------------------------
            # M5.7 is the semantic validation gate.
            # ----------------------------------------------------------

            if validation_status.value == "valid":
                if (
                    cycle.canonical_output.status.value
                    == "ready"
                    and not cycle.canonical_output.unresolved_items
                ):
                    state.status = AgentStatus.READY_FOR_VERIFICATION

                    print(
                        "\n  M6 stop condition  : "
                        "READY_FOR_VERIFICATION"
                    )

                    verification = run_deterministic_verification(
                        state=state,
                        canonical_output=cycle.canonical_output,
                    )

                    print_verification_result(verification)

                    if verification.decision == "PASS":
                        state.decision = DecisionStatus.PASS
                        state.terminate(
                            AgentStatus.COMPLETED,
                            "Deterministic M3 verification passed all executable criteria.",
                        )
                    elif verification.decision == "FAIL":
                        state.decision = DecisionStatus.FAIL
                        state.terminate(
                            AgentStatus.COMPLETED,
                            "Deterministic M3 verification found a violated criterion.",
                        )
                    else:
                        state.decision = DecisionStatus.INSUFFICIENT_DATA
                        state.terminate(
                            AgentStatus.INSUFFICIENT_DATA,
                            "Deterministic M3 verification could not resolve all required calculations/criteria.",
                        )
                    break

            elif validation_status.value == "insufficient_data":
                state.status = AgentStatus.INSUFFICIENT_DATA
                state.terminate(
                    AgentStatus.INSUFFICIENT_DATA,
                    "M5.7 determined that required test data/evidence "
                    "is insufficient.",
                )
                break

            elif validation_status.value == "insufficient_context":
                state.status = AgentStatus.NEEDS_RETRIEVAL

            else:
                state.status = AgentStatus.INVALID

                # Invalid reasoning is a deterministic failure boundary.
                # We do not ask Gemini to override M5.7.
                state.terminate(
                    AgentStatus.INVALID,
                    "M5.7 rejected the reasoning output.",
                )
                break

            # ----------------------------------------------------------
            # If reasoning remains unresolved, M6 planner decides what
            # information-acquisition strategy should happen next.
            # ----------------------------------------------------------

            if state.unresolved_items:
                plans = planner.plan_all(
                    state.unresolved_items,
                    state,
                )

                if not plans:
                    state.terminate(
                        AgentStatus.INSUFFICIENT_CONTEXT,
                        "Unresolved regulatory information has no "
                        "supported deterministic retrieval plan.",
                    )
                    break

                plan = plans[0]
                current_plan = plan

                print("\n  M6 deterministic planner")
                print(
                    f"    Strategy          : {plan.strategy.value}"
                )
                print(
                    f"    Reason            : {plan.reason}"
                )
                print(
                    f"    Query             : {plan.query!r}"
                )
                print(
                    f"    Clause IDs        : {plan.clause_ids}"
                )
                print(
                    f"    Parameters        : {plan.parameter_ids}"
                )
                print(
                    f"    Evidence          : {plan.evidence_ids}"
                )
                print(
                    f"    Priority          : {plan.priority.value}"
                )

                # The next iteration lets the Gemini action proposal
                # operate over the newly accumulated state. This is
                # intentionally not an automatic planner->executor bypass:
                # the action boundary remains LLM proposal -> validation.
                continue

        elif action.action_type == ActionType.INSPECT_DATA:
            state.status = AgentStatus.REASONING

            # No external data source exists in this standalone
            # experiment. The test case itself is the authoritative
            # available-data surface.
            available_parameters = (
                set(case.instrument)
                | set(case.test_data)
            )
            available_evidence = {
                evidence.evidence_id
                for evidence in case.evidence
            }

            print("\n  Data inspection")
            print(
                f"    Parameters        : "
                f"{sorted(available_parameters)}"
            )
            print(
                f"    Evidence          : "
                f"{sorted(available_evidence)}"
            )

            # Let M5 reason again using the now-explicit data surface.
            try:
                cycle = run_reasoning_cycle(
                    state=state,
                    reasoning_adapter=reasoning_adapter,
                    canonicalizer=canonicalizer,
                )
            except CanonicalizationError as exc:
                state.add_error(
                    f"Canonicalization error: {exc}"
                )
                state.terminate(
                    AgentStatus.INVALID,
                    "M5 reasoning could not be canonicalized.",
                )
                break
            except Exception as exc:
                state.add_error(
                    f"M5 reasoning failure: {exc}"
                )
                state.terminate(
                    AgentStatus.FAILED,
                    "M5 reasoning call failed.",
                )
                break

            completed_reasoning_cycles += 1
            print_reasoning_cycle(
                completed_reasoning_cycles,
                cycle,
            )

            if (
                cycle.validation_result.status.value
                == "insufficient_data"
            ):
                state.terminate(
                    AgentStatus.INSUFFICIENT_DATA,
                    "Required data/evidence remain unavailable.",
                )
                break

    # ------------------------------------------------------------------
    # Budget terminal condition
    # ------------------------------------------------------------------

    if not state.is_terminal() and state.status != AgentStatus.READY_FOR_VERIFICATION:
        state.terminate(
            AgentStatus.BUDGET_EXCEEDED,
            "Maximum M6.14.8 iteration budget reached before "
            "validated reasoning became ready.",
        )

    # ------------------------------------------------------------------
    # Final trajectory report
    # ------------------------------------------------------------------

    print("\n" + "=" * 78)
    print("FINAL M6.14.8 TRAJECTORY")
    print("=" * 78)

    print(f"Agent status       : {state.status.value}")
    print(f"Decision           : {getattr(state.decision, 'value', state.decision)}")
    print(f"Iteration          : {state.iteration}")
    print(f"Retrieval calls    : {state.retrieval_calls}")
    print(f"Retrieved context  : {len(state.retrieved_context)}")
    print(f"Reasoning outputs  : {len(state.reasoning_outputs)}")
    print(
        f"Identified clauses : "
        f"{state.identified_requirements}"
    )
    print(
        f"Identified params  : "
        f"{state.identified_parameters}"
    )
    print(
        f"Identified evidence: "
        f"{state.identified_evidence}"
    )
    print(
        f"Unresolved items   : "
        f"{len(state.unresolved_items)}"
    )
    print(
        f"Action history     : "
        f"{len(state.action_history)}"
    )
    print(
        f"Retrieval history  : "
        f"{len(state.retrieval_history)}"
    )
    print(
        f"Errors             : "
        f"{len(state.errors)}"
    )
    print(
        f"Terminal reason    : "
        f"{state.terminal_reason}"
    )

    if state.retrieval_history:
        print("\nRetrieval history")
        for entry in state.retrieval_history:
            print(
                f"  iteration={entry.iteration} | "
                f"strategy={entry.strategy} | "
                f"query={entry.query!r} | "
                f"requested={entry.requested_clause_ids} | "
                f"returned={entry.returned_clause_ids} | "
                f"results={entry.result_count} | "
                f"outcome={entry.outcome}"
            )

    if state.action_history:
        print("\nAction history")
        for entry in state.action_history:
            print(
                f"  iteration={entry.iteration} | "
                f"action={entry.action_type} | "
                f"validation={entry.validation_status} | "
                f"execution={entry.execution_status}"
            )
            if entry.validation_error:
                print(
                    f"    validation_error={entry.validation_error}"
                )
            if entry.execution_error:
                print(
                    f"    execution_error={entry.execution_error}"
                )

    if state.errors:
        print("\nErrors")
        for error in state.errors:
            print(f"  - {error}")

    print("\nResearch interpretation")
    if state.status == AgentStatus.COMPLETED:
        decision = getattr(state.decision, "value", state.decision)
        print(
            f"  M6.14.8 completed the live agentic loop and deterministic "
            f"verification with decision: {decision}."
        )
        print(
            "  The decision is produced by deterministic M3 evaluation of "
            "the canonicalized M5 reasoning output; Gemini does not directly "
            "declare numerical compliance."
        )
        return 0

    if state.status == AgentStatus.READY_FOR_VERIFICATION:
        print(
            "  READY_FOR_VERIFICATION: M5.7 accepted the reasoning, but "
            "the deterministic verification stage was not completed."
        )
        return 0

    if state.status == AgentStatus.INSUFFICIENT_DATA:
        print(
            "  INSUFFICIENT_DATA: the live agent correctly stopped "
            "because required test data/evidence were unavailable."
        )
        return 0

    if state.status == AgentStatus.INSUFFICIENT_CONTEXT:
        print(
            "  INSUFFICIENT_CONTEXT: the live agent could not obtain "
            "sufficient grounded regulatory context."
        )
        return 0

    print(
        f"  EXPERIMENT DID NOT REACH VERIFIED REASONING: "
        f"{state.status.value}"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
