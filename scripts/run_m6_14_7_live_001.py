from __future__ import annotations

"""
M6.14.7 — LIVE-001

Standalone live integration experiment for the agentic regulatory loop.

Pipeline under test:

    Gemini action proposal
        -> AgentAction
        -> deterministic validation
        -> ActionExecutor
        -> real M4 retrieval / deterministic clause lookup
        -> cumulative AgentState context
        -> Gemini M5 reasoning
        -> LLMReasoningOutput
        -> deterministic canonicalization
        -> deterministic M5.7 validation
        -> deterministic M6 retrieval planning
        -> next action / next reasoning cycle

This experiment intentionally does not modify the production controller and
does not perform final compliance verification.

M6.14.7 recovery behavior:

    If M5 reports insufficient_context but produces no unresolved item,
    the experiment may recover only when the controlled task explicitly
    declares a known regulatory clause target.

    That recovery becomes:

        M5 insufficient_context
            -> explicit task target
            -> DIRECT_CLAUSE
            -> M5 again

This fallback is deliberately narrow and is not a general replacement for
M5 unresolved-item generation.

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

from pydantic import ValidationError

from agent.action_executor import ActionExecutor
from agent.agent_action import ActionType, AgentAction
from agent.agent_state import (
    AgentState,
    AgentStatus,
    RetrievalHistoryEntry,
)
from agent.retrieval_planner import (
    RetrievalPlan,
    RetrievalPlanner,
    RetrievalStrategy,
)
from evaluation.reasoning_validator import ReasoningValidator
from llm.gemini_action_proposal import GeminiActionProposalAdapter
from llm.gemini_transport import GeminiTransport
from llm.llm_reasoning_schema import LLMReasoningOutput
from llm.reasoning_canonicalizer import (
    CanonicalizationError,
    ReasoningCanonicalizer,
)
from llm.reasoning_prompt import build_reasoning_prompt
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

RETRIEVAL_UNITS_PATH = (
    "data/knowledge_base/retrieval_units_v1.json"
)

EMBEDDINGS_PATH = (
    "data/embeddings/"
    "semantic_all-MiniLM-L6-v2_v1.npz"
)


# ---------------------------------------------------------------------------
# Frozen M4 loading
# ---------------------------------------------------------------------------


def load_retrieval_units() -> list[dict[str, Any]]:
    import json

    with open(
        RETRIEVAL_UNITS_PATH,
        "r",
        encoding="utf-8",
    ) as handle:
        payload = json.load(handle)

    items = payload["items"]

    if not isinstance(items, list):
        raise TypeError(
            "Retrieval-unit payload must contain a list under 'items'."
        )

    return items


def load_cached_embeddings(
    retrieval_units: list[dict[str, Any]],
):
    import numpy as np

    data = np.load(EMBEDDINGS_PATH)

    if "embeddings" not in data:
        raise KeyError(
            "Cached embeddings file does not contain 'embeddings': "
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
# Controlled experiment case
# ---------------------------------------------------------------------------


def build_test_case() -> TestCase:
    return TestCase(
        case_id="M6.14.7-LIVE-001",
        instrument={
            "instrument_type": (
                "non_automatic_weighing_instrument"
            ),
            "accuracy_class": "III",
            "Max": 30.0,
            "e": 0.01,
        },
        test_data={
            "load": 5.0,
            "observed_error": 0.02,
        },
        evidence=[
            EvidenceInput(
                evidence_id="accuracy_class_record",
                evidence_type=EvidenceType.TEST_RECORD,
                description=(
                    "Recorded accuracy class of the instrument."
                ),
                data={"accuracy_class": "III"},
            ),
            EvidenceInput(
                evidence_id="verification_scale_record",
                evidence_type=EvidenceType.TEST_RECORD,
                description=(
                    "Recorded verification scale interval."
                ),
                data={"e": 0.01},
            ),
            EvidenceInput(
                evidence_id="load_test_record",
                evidence_type=EvidenceType.TEST_RECORD,
                description="Recorded test load.",
                data={"load": 5.0},
            ),
            EvidenceInput(
                evidence_id="error_test_record",
                evidence_type=EvidenceType.TEST_RECORD,
                description="Recorded observed error.",
                data={"observed_error": 0.02},
            ),
        ],
    )


# ---------------------------------------------------------------------------
# M4 -> M5 provenance adapter
# ---------------------------------------------------------------------------


def _provenance_from_m4(
    unit: Any,
) -> Provenance:

    provenance_raw = getattr(
        unit,
        "provenance",
        None,
    )

    if isinstance(
        provenance_raw,
        Provenance,
    ):
        return provenance_raw

    if isinstance(unit, dict):

        provenance_raw = unit.get(
            "provenance"
        )

        clause_id = (
            unit.get("clause_id")
            or unit.get("section_context")
            or "retrieved-context"
        )

        text = str(
            unit.get("text", "")
            or ""
        )

    else:

        clause_id = (
            getattr(unit, "clause_id", None)
            or getattr(unit, "section_context", None)
            or "retrieved-context"
        )

        text = str(
            getattr(unit, "text", "")
            or ""
        )

    clause_id = str(
        clause_id
    )

    source_file: str | None = None
    page: int | None = None
    notes: str | None = None

    if isinstance(
        provenance_raw,
        dict,
    ):

        source_file_raw = (
            provenance_raw.get("source_pdf")
            or provenance_raw.get("source_file")
        )

        if source_file_raw:
            source_file = str(
                source_file_raw
            )

        pages_raw = provenance_raw.get(
            "pages"
        )

        if isinstance(
            pages_raw,
            (list, tuple),
        ):

            if pages_raw:

                try:
                    page = int(
                        pages_raw[0]
                    )

                except (
                    TypeError,
                    ValueError,
                ):
                    page = None

        elif pages_raw is not None:

            try:
                page = int(
                    pages_raw
                )

            except (
                TypeError,
                ValueError,
            ):
                page = None

        source_item_ids = (
            provenance_raw.get(
                "source_item_ids"
            )
        )

        block_ids = (
            provenance_raw.get(
                "block_ids"
            )
        )

        note_parts: list[str] = []

        if source_item_ids:

            note_parts.append(
                "M4 source_item_ids="
                f"{list(source_item_ids)}"
            )

        if block_ids:

            note_parts.append(
                "M4 block_ids="
                f"{list(block_ids)}"
            )

        if note_parts:
            notes = "; ".join(
                note_parts
            )

    return Provenance(
        document="OIML R 76-1:2006",
        clause_id=clause_id,
        page=page,
        source_text=(
            text
            if text
            else None
        ),
        source_file=source_file,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# M4 -> M5 context adapter
# ---------------------------------------------------------------------------


def _unit_to_context(
    unit: Any,
) -> RetrievedContext:

    provenance = _provenance_from_m4(
        unit
    )

    if isinstance(unit, dict):

        retrieval_id = str(
            unit.get("retrieval_id", "")
            or ""
        )

        clause_id = unit.get(
            "clause_id"
        )

        requirement_id = unit.get(
            "requirement_id"
        )

        text = str(
            unit.get("text", "")
            or ""
        )

        unit_type = unit.get(
            "unit_type"
        )

        section_context = unit.get(
            "section_context"
        )

        section_ancestors = list(
            unit.get(
                "section_ancestors",
                [],
            )
            or []
        )

    else:

        retrieval_id = str(
            getattr(unit, "retrieval_id", "")
            or ""
        )

        clause_id = getattr(
            unit,
            "clause_id",
            None,
        )

        requirement_id = getattr(
            unit,
            "requirement_id",
            None,
        )

        text = str(
            getattr(unit, "text", "")
            or ""
        )

        unit_type = getattr(
            unit,
            "unit_type",
        )

        section_context = getattr(
            unit,
            "section_context",
            None,
        )

        section_ancestors = list(
            getattr(
                unit,
                "section_ancestors",
                [],
            )
            or []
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

    existing_ids = {
        context.retrieval_id
        for context in state.retrieved_context
    }

    before = len(
        state.retrieved_context
    )

    for unit in units:

        context = _unit_to_context(
            unit
        )

        if not context.retrieval_id:
            continue

        if context.retrieval_id in existing_ids:
            continue

        state.retrieved_context.append(
            context
        )

        existing_ids.add(
            context.retrieval_id
        )

    after = len(
        state.retrieved_context
    )

    return before, after


# ---------------------------------------------------------------------------
# M4 hybrid retrieval
# ---------------------------------------------------------------------------


def execute_hybrid_retrieval(
    action: AgentAction,
    state: AgentState,
    retriever: HybridRetriever,
) -> bool:

    query = (
        action.query or ""
    ).strip()

    if not query:
        raise ValueError(
            "RETRIEVE action requires a non-empty query."
        )

    if (
        state.retrieval_calls
        >= MAX_RETRIEVAL_CALLS
    ):
        raise RuntimeError(
            "Maximum retrieval-call budget reached."
        )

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
        sorted(
            set(action.clause_ids)
        )
    )

    returned_clause_ids = tuple(
        sorted(
            {
                str(
                    getattr(
                        result,
                        "clause_id",
                    )
                )
                for result in results
                if getattr(
                    result,
                    "clause_id",
                    None,
                )
            }
        )
    )

    state.add_retrieval_history(
        RetrievalHistoryEntry(
            iteration=state.iteration,
            strategy=(
                RetrievalStrategy.HYBRID_SEARCH.value
            ),
            query=query,
            requested_clause_ids=(
                requested_clause_ids
            ),
            returned_clause_ids=(
                returned_clause_ids
            ),
            result_count=len(results),
            outcome=(
                "success"
                if results
                else "no_results"
            ),
        )
    )

    print(
        "    Retrieval mode    : hybrid_search"
    )

    print(
        f"    M4 results         : "
        f"{len(results)}"
    )

    print(
        f"    Context            : "
        f"{before} -> {after} "
        f"(+{after - before})"
    )

    print(
        f"    Retrieval calls    : "
        f"{state.retrieval_calls}"
    )

    if results:

        print(
            "    Top retrieved units:"
        )

        for index, result in enumerate(
            results[:5],
            start=1,
        ):

            clause_id = getattr(
                result,
                "clause_id",
                None,
            )

            unit_type = getattr(
                result,
                "unit_type",
                None,
            )

            score = getattr(
                result,
                "final_score",
                None,
            )

            if score is None:
                score = getattr(
                    result,
                    "score",
                    None,
                )

            text = " ".join(
                str(
                    getattr(
                        result,
                        "text",
                        "",
                    )
                ).split()
            )

            if len(text) > 180:
                text = (
                    text[:177]
                    + "..."
                )

            print(
                f"      {index}. "
                f"{clause_id or '-'} | "
                f"{unit_type or '-'} | "
                f"score={score!r}"
            )

            print(
                f"         {text}"
            )

    return bool(results)


# ---------------------------------------------------------------------------
# M4 deterministic DIRECT_CLAUSE resolver
# ---------------------------------------------------------------------------


def execute_direct_clause(
    action: AgentAction,
    state: AgentState,
    retrieval_units: list[dict[str, Any]],
) -> bool:

    if not action.clause_ids:
        raise ValueError(
            "DIRECT_CLAUSE retrieval requires at least one clause ID."
        )

    if (
        state.retrieval_calls
        >= MAX_RETRIEVAL_CALLS
    ):
        raise RuntimeError(
            "Maximum retrieval-call budget reached."
        )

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

    requested_set = set(
        requested_clause_ids
    )

    matched_units: list[dict[str, Any]] = []

    for unit in retrieval_units:

        clause_id = unit.get(
            "clause_id"
        )

        if clause_id is None:
            continue

        if str(clause_id) in requested_set:
            matched_units.append(
                unit
            )

    before, after = merge_context(
        state,
        matched_units,
    )

    state.retrieval_calls += 1

    returned_clause_ids = tuple(
        sorted(
            {
                str(
                    unit.get(
                        "clause_id"
                    )
                )
                for unit in matched_units
                if unit.get(
                    "clause_id"
                )
            }
        )
    )

    state.add_retrieval_history(
        RetrievalHistoryEntry(
            iteration=state.iteration,
            strategy=(
                RetrievalStrategy.DIRECT_CLAUSE.value
            ),
            query=(
                action.query
                or "deterministic clause lookup"
            ),
            requested_clause_ids=(
                requested_clause_ids
            ),
            returned_clause_ids=(
                returned_clause_ids
            ),
            result_count=len(matched_units),
            outcome=(
                "success"
                if matched_units
                else "no_results"
            ),
        )
    )

    print(
        "    Retrieval mode    : direct_clause"
    )

    print(
        f"    Requested clauses : "
        f"{requested_clause_ids}"
    )

    print(
        f"    Exact matches     : "
        f"{len(matched_units)}"
    )

    print(
        f"    Context            : "
        f"{before} -> {after} "
        f"(+{after - before})"
    )

    print(
        f"    Retrieval calls    : "
        f"{state.retrieval_calls}"
    )

    if matched_units:

        print(
            "    Exact clause units:"
        )

        for index, unit in enumerate(
            matched_units,
            start=1,
        ):

            clause_id = unit.get(
                "clause_id"
            )

            unit_type = unit.get(
                "unit_type"
            )

            text = " ".join(
                str(
                    unit.get(
                        "text",
                        "",
                    )
                ).split()
            )

            if len(text) > 240:
                text = (
                    text[:237]
                    + "..."
                )

            print(
                f"      {index}. "
                f"{clause_id} | "
                f"{unit_type}"
            )

            print(
                f"         {text}"
            )

    return bool(matched_units)


# ---------------------------------------------------------------------------
# M5 LIVE reasoning
# ---------------------------------------------------------------------------


@dataclass
class ReasoningCycleResult:
    llm_output: LLMReasoningOutput
    canonical_output: Any
    validation_result: Any


def run_live_m5_reasoning(
    state: AgentState,
    reasoning_transport: GeminiTransport,
    canonicalizer: ReasoningCanonicalizer,
) -> ReasoningCycleResult:

    state.status = AgentStatus.REASONING

    reasoning_input = ReasoningInput(
        query=state.query,
        test_case=state.case,
        retrieved_context=list(
            state.retrieved_context
        ),
    )

    prompt = build_reasoning_prompt(
        reasoning_input
    )

    raw_response = reasoning_transport.generate(
        prompt
    )

    cleaned = raw_response.strip()

    if not cleaned:
        raise RuntimeError(
            "Gemini M5 reasoning returned an empty response."
        )

    try:

        llm_output = (
            LLMReasoningOutput.model_validate_json(
                cleaned
            )
        )

    except ValidationError as direct_error:

        fenced = _extract_json_fence(
            cleaned
        )

        if fenced is None:
            raise RuntimeError(
                "Gemini M5 reasoning did not return "
                "valid LLMReasoningOutput JSON."
            ) from direct_error

        try:

            llm_output = (
                LLMReasoningOutput.model_validate_json(
                    fenced
                )
            )

        except ValidationError as fenced_error:

            raise RuntimeError(
                "Gemini M5 reasoning returned JSON, "
                "but it does not satisfy LLMReasoningOutput."
            ) from fenced_error

    try:

        canonical_output = (
            canonicalizer.canonicalize(
                llm_output
            )
        )

    except CanonicalizationError:

        # --------------------------------------------------------------
        # DIAGNOSTIC-ONLY PATH
        #
        # The LLM output has already passed the Pydantic
        # LLMReasoningOutput schema. Print it before re-raising the
        # canonicalization failure.
        #
        # No recovery, coercion, mutation, or fallback happens here.
        # --------------------------------------------------------------

        print(
            "\n  " + "=" * 66
        )

        print(
            "  M5 CANONICALIZATION FAILURE — "
            "RAW VALIDATED LLM OUTPUT"
        )

        print(
            "  " + "=" * 66
        )

        try:

            import json

            print(
                json.dumps(
                    llm_output.model_dump(
                        mode="json"
                    ),
                    indent=2,
                    ensure_ascii=False,
                )
            )

        except Exception as dump_error:

            print(
                "  Could not serialize LLM output:"
            )

            print(
                f"  {dump_error}"
            )

        print(
            "  " + "=" * 66
        )

        raise

    state.reasoning_outputs.append(
        canonical_output
    )

    state.unresolved_items = list(
        canonical_output.unresolved_items
    )

    state.identified_requirements = sorted(
        {
            requirement.clause_id
            for requirement
            in canonical_output.requirements
        }
    )

    state.identified_parameters = sorted(
        {
            parameter.parameter_id
            for requirement
            in canonical_output.requirements
            for parameter
            in requirement.required_parameters
        }
    )

    state.identified_evidence = sorted(
        {
            evidence.evidence_id
            for requirement
            in canonical_output.requirements
            for evidence
            in requirement.required_evidence
        }
    )

    validator = ReasoningValidator(
        reasoning_output=canonical_output,
        retrieved_context=(
            state.retrieved_context
        ),
        test_case=state.case,
    )

    validation_result = (
        validator.validate()
    )

    return ReasoningCycleResult(
        llm_output=llm_output,
        canonical_output=canonical_output,
        validation_result=validation_result,
    )


def _extract_json_fence(
    response: str,
) -> str | None:

    if not response.startswith(
        "```"
    ):
        return None

    lines = response.splitlines()

    if len(lines) < 3:
        return None

    first_line = (
        lines[0].strip().lower()
    )

    if first_line not in {
        "```json",
        "```",
    }:
        return None

    if lines[-1].strip() != "```":
        return None

    body = "\n".join(
        lines[1:-1]
    ).strip()

    return body or None


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------


def _context_clause_ids(
    state: AgentState,
) -> list[str]:

    ids: set[str] = set()

    for context in state.retrieved_context:

        if context.clause_id:
            ids.add(
                context.clause_id
            )

        if context.section_context:
            ids.add(
                context.section_context
            )

        ids.update(
            context.section_ancestors
        )

    return sorted(ids)


def print_full_m5_output(
    cycle_number: int,
    cycle: ReasoningCycleResult,
) -> None:

    print(
        "\n  " + "=" * 66
    )

    print(
        f"  FULL M5 STRUCTURED OUTPUT — CYCLE {cycle_number}"
    )

    print(
        "  " + "=" * 66
    )

    try:

        output_dict = (
            cycle.llm_output.model_dump(
                mode="json"
            )
        )

        import json

        formatted = json.dumps(
            output_dict,
            indent=2,
            ensure_ascii=False,
        )

        print(formatted)

    except Exception as exc:

        print(
            "  Could not serialize full M5 output:"
        )

        print(
            f"  {exc}"
        )

    print(
        "  " + "=" * 66
    )


def print_reasoning_cycle(
    cycle_number: int,
    cycle: ReasoningCycleResult,
) -> None:

    llm_output = cycle.llm_output
    canonical = cycle.canonical_output
    validation = cycle.validation_result

    print(
        f"\n  M5 reasoning cycle "
        f"{cycle_number}"
    )

    print(
        "    LLM status         : "
        f"{getattr(llm_output.status, 'value', llm_output.status)}"
    )

    print(
        "    Requirements       : "
        f"{[r.clause_id for r in canonical.requirements]}"
    )

    print(
        "    Unresolved         : "
        f"{len(canonical.unresolved_items)}"
    )

    for item in (
        canonical.unresolved_items
    ):

        print(
            f"      - {item.item_id} | "
            f"{item.category.value} | "
            f"{item.description}"
        )

    print(
        "    M5.7 validation   : "
        f"{getattr(validation.status, 'value', validation.status)}"
    )

    if validation.issues:

        for issue in validation.issues:

            print(
                f"      - {issue.category.value}: "
                f"{issue.message}"
            )


# ---------------------------------------------------------------------------
# Planner -> action
# ---------------------------------------------------------------------------


def build_planned_action(
    plan: RetrievalPlan,
) -> AgentAction:

    if (
        plan.strategy
        == RetrievalStrategy.DATA_INSPECTION
    ):

        return AgentAction(
            action_type=ActionType.INSPECT_DATA,
            reason=plan.reason,
            parameter_ids=tuple(
                plan.parameter_ids
            ),
            evidence_ids=tuple(
                plan.evidence_ids
            ),
        )

    if (
        plan.strategy
        == RetrievalStrategy.RELATIONSHIP_EXPANSION
    ):

        return AgentAction(
            action_type=ActionType.EXPAND,
            reason=plan.reason,
            clause_ids=tuple(
                plan.clause_ids
            ),
        )

    if plan.strategy in {
        RetrievalStrategy.DIRECT_CLAUSE,
        RetrievalStrategy.HYBRID_SEARCH,
    }:

        return AgentAction(
            action_type=ActionType.RETRIEVE,
            reason=plan.reason,
            query=plan.query,
            clause_ids=tuple(
                plan.clause_ids
            ),
        )

    raise ValueError(
        "Unsupported retrieval strategy: "
        f"{plan.strategy}"
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:

    if not os.getenv(
        "GEMINI_API_KEY"
    ):

        print(
            "ERROR: GEMINI_API_KEY is not set.",
            file=sys.stderr,
        )

        return 1

    print("=" * 78)

    print(
        "M6.14.7 — LIVE-001"
    )

    print(
        "Gemini → Agentic Retrieval → "
        "M5 Reasoning → M6 Planning"
    )

    print("=" * 78)

    print("\nConfiguration")

    print(
        f"  Gemini model       : "
        f"{GEMINI_MODEL}"
    )

    print(
        f"  M4 model           : "
        f"{SEMANTIC_MODEL_NAME}"
    )

    print(
        f"  M4 weights         : "
        f"{LEXICAL_WEIGHT}/"
        f"{SEMANTIC_WEIGHT}/"
        f"{STRUCTURAL_WEIGHT}"
    )

    print(
        f"  M4 candidate K     : "
        f"{CANDIDATE_K}"
    )

    print(
        f"  M4 anchor K        : "
        f"{ANCHOR_K}"
    )

    print(
        f"  M4 retrieval K     : "
        f"{RETRIEVAL_TOP_K}"
    )

    print(
        f"  Max iterations     : "
        f"{MAX_AGENT_ITERATIONS}"
    )

    print(
        f"  Max retrievals     : "
        f"{MAX_RETRIEVAL_CALLS}"
    )

    print(
        f"  Max invalid retries: "
        f"{MAX_INVALID_ACTION_RETRIES}"
    )

    # ------------------------------------------------------------------
    # M4
    # ------------------------------------------------------------------

    print("\nLoading M4...")

    retrieval_units = (
        load_retrieval_units()
    )

    embeddings = (
        load_cached_embeddings(
            retrieval_units
        )
    )

    lexical_retriever = (
        LexicalRetriever(
            retrieval_units
        )
    )

    semantic_retriever = (
        SemanticRetriever(
            retrieval_units,
            model_name=SEMANTIC_MODEL_NAME,
            embeddings=embeddings,
        )
    )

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

    print(
        f"  M4 Retrieval units : "
        f"{len(retrieval_units)}"
    )

    print(
        f"  M4 Embeddings      : "
        f"{embeddings.shape}"
    )

    print(
        f"  M4 Lexical docs    : "
        f"{len(lexical_retriever.units)}"
    )

    print(
        f"  M4 Semantic docs   : "
        f"{len(semantic_retriever.units)}"
    )

    print(
        f"  M4 Hybrid docs     : "
        f"{len(retriever.units)}"
    )

    # ------------------------------------------------------------------
    # Gemini
    # ------------------------------------------------------------------

    action_adapter = (
        GeminiActionProposalAdapter()
    )

    reasoning_transport = (
        GeminiTransport(
            model=GEMINI_MODEL,
            temperature=0.0,
        )
    )

    canonicalizer = (
        ReasoningCanonicalizer()
    )

    planner = RetrievalPlanner()

    # ------------------------------------------------------------------
    # AgentState
    # ------------------------------------------------------------------

    case = build_test_case()

    state = AgentState(
        run_id="M6.14.7-LIVE-001",
        case=case,
        query=(
            "Determine the applicable metrological "
            "and technical requirements for this "
            "non-automatic weighing instrument, "
            "starting from OIML R 76-1:2006 "
            "clause 3.6.2.2."
        ),
    )

    print("\nInitial state")

    print(
        f"  Agent status       : "
        f"{state.status.value}"
    )

    print(
        f"  Iteration          : "
        f"{state.iteration}"
    )

    print(
        f"  Retrieval calls    : "
        f"{state.retrieval_calls}"
    )

    print(
        f"  Retrieved context  : "
        f"{len(state.retrieved_context)}"
    )

    print(
        f"  Known clause IDs   : "
        f"{sorted(KNOWN_CLAUSE_IDS)}"
    )

    executor = ActionExecutor(
        max_invalid_action_retries=(
            MAX_INVALID_ACTION_RETRIES
        )
    )

    invalid_attempts = 0
    completed_reasoning_cycles = 0

    # ------------------------------------------------------------------
    # Generic deterministic action execution boundary
    # ------------------------------------------------------------------

    def execute_action(
        action: AgentAction,
        *,
        planner_strategy: str | None = None,
    ):

        nonlocal invalid_attempts

        state.status = (
            AgentStatus.VALIDATING
        )

        def callback(
            validated_action: AgentAction,
            validated_state: AgentState,
        ) -> bool:

            if (
                validated_action.action_type
                == ActionType.RETRIEVE
            ):

                if (
                    planner_strategy
                    == RetrievalStrategy.DIRECT_CLAUSE.value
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

            if (
                validated_action.action_type
                == ActionType.INSPECT_DATA
            ):

                return True

            if (
                validated_action.action_type
                == ActionType.REASON
            ):

                return True

            if (
                validated_action.action_type
                == ActionType.EXPAND
            ):

                raise RuntimeError(
                    "EXPAND execution is not wired in "
                    "M6.14.7 LIVE-001; use DIRECT_CLAUSE "
                    "or HYBRID_SEARCH for this experiment."
                )

            raise RuntimeError(
                "Unsupported live callback action: "
                f"{validated_action.action_type}"
            )

        execution = executor.execute(
            action=action,
            state=state,
            known_clause_ids=KNOWN_CLAUSE_IDS,
            known_parameter_ids=(
                set(case.instrument)
                | set(case.test_data)
            ),
            known_evidence_ids={
                evidence.evidence_id
                for evidence in case.evidence
            },
            executor=callback,
        )

        print(
            "\n  Action execution"
        )

        print(
            "    Validation status : "
            f"{execution.validation.code.value if execution.validation else '-'}"
        )

        print(
            "    Validation reason : "
            f"{execution.validation.reason if execution.validation else '-'}"
        )

        print(
            "    Execution status  : "
            f"{execution.execution_status.value}"
        )

        print(
            f"    Executed          : "
            f"{execution.executed}"
        )

        if not execution.executed:

            if (
                execution.validation is not None
                and execution.validation.valid
            ):

                print(
                    "    Failure class     : "
                    "execution failure after valid validation"
                )

                state.add_error(
                    "Action execution failed: "
                    f"{execution.execution_error or 'unknown execution error'}"
                )

            else:

                invalid_attempts += 1

                print(
                    f"    Invalid attempts  : "
                    f"{invalid_attempts}/"
                    f"{MAX_INVALID_ACTION_RETRIES}"
                )

        else:

            invalid_attempts = 0

        return execution

    # ------------------------------------------------------------------
    # Shared M5 reasoning execution
    # ------------------------------------------------------------------

    def execute_reasoning_cycle(
        trigger: str,
    ) -> ReasoningCycleResult | None:

        nonlocal completed_reasoning_cycles

        print(
            "\n  M5 reasoning trigger : "
            f"{trigger}"
        )

        state.status = (
            AgentStatus.REASONING
        )

        try:

            cycle = (
                run_live_m5_reasoning(
                    state=state,
                    reasoning_transport=(
                        reasoning_transport
                    ),
                    canonicalizer=(
                        canonicalizer
                    ),
                )
            )

        except CanonicalizationError as exc:

            state.add_error(
                "Canonicalization error: "
                f"{exc}"
            )

            state.terminate(
                AgentStatus.INVALID,
                "M5 reasoning could not be canonicalized.",
            )

            return None

        except Exception as exc:

            state.add_error(
                "M5 reasoning failure: "
                f"{exc}"
            )

            state.terminate(
                AgentStatus.FAILED,
                "M5 reasoning call failed.",
            )

            return None

        completed_reasoning_cycles += 1

        print_full_m5_output(
            completed_reasoning_cycles,
            cycle,
        )

        print_reasoning_cycle(
            completed_reasoning_cycles,
            cycle,
        )

        print(
            "\n  Context clause IDs  : "
            f"{_context_clause_ids(state)}"
        )

        return cycle

    # ------------------------------------------------------------------
    # Shared M5/M6 post-reasoning gate
    # ------------------------------------------------------------------

    def handle_reasoning_result(
        cycle: ReasoningCycleResult,
    ) -> str:

        validation_status = (
            cycle.validation_result.status.value
        )

        canonical_status = (
            cycle.canonical_output.status.value
        )

        if (
            validation_status
            == "valid"
            and canonical_status
            == "ready"
            and not cycle.canonical_output.unresolved_items
        ):

            state.status = (
                AgentStatus.READY_FOR_VERIFICATION
            )

            return "ready"

        if (
            validation_status
            == "insufficient_data"
        ):

            state.terminate(
                AgentStatus.INSUFFICIENT_DATA,
                "M5.7 determined that required test "
                "data/evidence is insufficient.",
            )

            return "insufficient_data"

        if (
            validation_status
            == "insufficient_context"
            or (
                validation_status == "valid"
                and canonical_status
                == "insufficient_context"
            )
        ):

            if state.unresolved_items:

                state.status = (
                    AgentStatus.NEEDS_RETRIEVAL
                )

                return "needs_retrieval"

            if KNOWN_CLAUSE_IDS:

                print(
                    "\n  M6 recovery"
                )

                print(
                    "    M5 status         : "
                    "insufficient_context"
                )

                print(
                    "    Unresolved items  : "
                    "0"
                )

                print(
                    "    Explicit targets  : "
                    f"{sorted(KNOWN_CLAUSE_IDS)}"
                )

                print(
                    "    Recovery strategy : "
                    "direct_clause"
                )

                print(
                    "    Recovery reason   : "
                    "M5 identified insufficient context "
                    "but did not emit an actionable "
                    "unresolved item; the controlled task "
                    "contains an explicit regulatory target."
                )

                state.status = (
                    AgentStatus.NEEDS_RETRIEVAL
                )

                return "recovered_target"

            state.terminate(
                AgentStatus.INSUFFICIENT_CONTEXT,
                "M5 reported insufficient context but "
                "provided no unresolved retrieval target "
                "and the task contained no explicit "
                "regulatory target for deterministic recovery.",
            )

            return "invalid"

        state.terminate(
            AgentStatus.INVALID,
            "M5.7 rejected the reasoning output.",
        )

        return "invalid"

    # ------------------------------------------------------------------
    # Deterministic planner execution
    # ------------------------------------------------------------------

    def execute_planner_retrieval() -> str:

        nonlocal invalid_attempts

        if not state.unresolved_items:
            return "none"

        plans = planner.plan_all(
            state.unresolved_items,
            state,
        )

        if not plans:

            state.terminate(
                AgentStatus.INSUFFICIENT_CONTEXT,
                "Unresolved regulatory information "
                "has no supported deterministic "
                "retrieval plan.",
            )

            return "failed"

        plan = plans[0]

        print(
            "\n  M6 deterministic planner"
        )

        print(
            "    Strategy          : "
            f"{plan.strategy.value}"
        )

        print(
            "    Reason            : "
            f"{plan.reason}"
        )

        print(
            "    Query             : "
            f"{plan.query!r}"
        )

        print(
            "    Clause IDs        : "
            f"{plan.clause_ids}"
        )

        print(
            "    Parameters        : "
            f"{plan.parameter_ids}"
        )

        print(
            "    Evidence          : "
            f"{plan.evidence_ids}"
        )

        print(
            "    Priority          : "
            f"{plan.priority.value}"
        )

        try:

            planned_action = (
                build_planned_action(
                    plan
                )
            )

        except Exception as exc:

            state.add_error(
                "Planner action construction failed: "
                f"{exc}"
            )

            state.terminate(
                AgentStatus.INVALID,
                "M6 planner produced an unsupported action.",
            )

            return "failed"

        print(
            "\n  Planned action"
        )

        print(
            "    Action type       : "
            f"{planned_action.action_type.value}"
        )

        print(
            "    Reason            : "
            f"{planned_action.reason}"
        )

        print(
            "    Query             : "
            f"{planned_action.query!r}"
        )

        planner_execution = (
            execute_action(
                planned_action,
                planner_strategy=(
                    plan.strategy.value
                ),
            )
        )

        if not planner_execution.executed:

            if (
                planner_execution.validation is not None
                and planner_execution.validation.valid
            ):

                state.terminate(
                    AgentStatus.FAILED,
                    "A deterministically valid planner "
                    "action failed during execution.",
                )

                return "failed"

            if (
                invalid_attempts
                >= MAX_INVALID_ACTION_RETRIES
            ):

                state.terminate(
                    AgentStatus.INVALID,
                    "Maximum invalid action retries "
                    "exceeded during planner execution.",
                )

                return "invalid"

            return "invalid"

        return "executed"

    # ------------------------------------------------------------------
    # Explicit task-target recovery
    # ------------------------------------------------------------------

    def execute_explicit_target_recovery() -> str:

        action = AgentAction(
            action_type=ActionType.RETRIEVE,
            reason=(
                "Deterministic M6 recovery: retrieve the "
                "explicit regulatory target declared by "
                "the controlled experiment."
            ),
            query=(
                "deterministic exact clause lookup"
            ),
            clause_ids=tuple(
                sorted(KNOWN_CLAUSE_IDS)
            ),
        )

        print(
            "\n  M6 recovery action"
        )

        print(
            "    Action type       : "
            f"{action.action_type.value}"
        )

        print(
            "    Reason            : "
            f"{action.reason}"
        )

        print(
            "    Clause IDs        : "
            f"{action.clause_ids}"
        )

        execution = execute_action(
            action,
            planner_strategy=(
                RetrievalStrategy.DIRECT_CLAUSE.value
            ),
        )

        if execution.executed:
            return "executed"

        if (
            execution.validation is not None
            and execution.validation.valid
        ):

            state.terminate(
                AgentStatus.FAILED,
                "Explicit-target recovery action was "
                "valid but failed during execution.",
            )

            return "failed"

        if (
            invalid_attempts
            >= MAX_INVALID_ACTION_RETRIES
        ):

            state.terminate(
                AgentStatus.INVALID,
                "Maximum invalid action retries "
                "exceeded during explicit-target recovery.",
            )

            return "invalid"

        return "invalid"

    # ------------------------------------------------------------------
    # Agentic loop
    # ------------------------------------------------------------------

    for iteration in range(
        1,
        MAX_AGENT_ITERATIONS + 1,
    ):

        state.iteration = iteration

        if state.is_terminal():
            break

        print("\n" + "-" * 78)

        print(
            f"ITERATION {iteration}"
        )

        print("-" * 78)

        state.status = (
            AgentStatus.REASONING
        )

        try:

            proposal = (
                action_adapter.propose(
                    query=state.query,
                    unresolved_items=(
                        state.unresolved_items
                    ),
                    current_context=(
                        state.retrieved_context
                    ),
                    current_status=(
                        state.status.value
                    ),
                )
            )

        except Exception as exc:

            state.add_error(
                "Gemini action proposal failed: "
                f"{exc}"
            )

            state.terminate(
                AgentStatus.FAILED,
                "Gemini action proposal failed.",
            )

            break

        print(
            "\n  Gemini action proposal"
        )

        print(
            "    Action type       : "
            f"{proposal.action_type.value}"
        )

        print(
            "    Reason            : "
            f"{proposal.reason}"
        )

        print(
            "    Query             : "
            f"{proposal.query!r}"
        )

        print(
            "    Clause IDs        : "
            f"{proposal.clause_ids}"
        )

        print(
            "    Parameters        : "
            f"{proposal.parameter_ids}"
        )

        print(
            "    Evidence          : "
            f"{proposal.evidence_ids}"
        )

        print(
            "    Confidence        : "
            f"{proposal.confidence}"
        )

        action = (
            proposal.to_agent_action()
        )

        print(
            "\n  Executable action   : "
            f"{action.action_type.value}"
        )

        execution = execute_action(
            action
        )

        if not execution.executed:

            if (
                execution.validation is not None
                and execution.validation.valid
            ):

                state.terminate(
                    AgentStatus.FAILED,
                    "A deterministically valid action "
                    "failed during execution.",
                )

                break

            if (
                invalid_attempts
                >= MAX_INVALID_ACTION_RETRIES
            ):

                state.terminate(
                    AgentStatus.INVALID,
                    "Maximum invalid action retries exceeded.",
                )

                break

            continue

        if action.action_type == ActionType.REASON:

            cycle = execute_reasoning_cycle(
                trigger="Gemini proposed REASON"
            )

            if cycle is None:
                break

            reasoning_outcome = (
                handle_reasoning_result(
                    cycle
                )
            )

            if reasoning_outcome == "ready":

                print(
                    "\n  M6 stop condition  : "
                    "READY_FOR_VERIFICATION"
                )

                print(
                    "  M6.14.7 SUCCESS: "
                    "validated M5 reasoning achieved."
                )

                break

            if reasoning_outcome == "insufficient_data":
                break

            if reasoning_outcome == "invalid":
                break

            if reasoning_outcome == "recovered_target":

                recovery = (
                    execute_explicit_target_recovery()
                )

                if recovery == "failed":
                    break

                if recovery == "invalid":
                    if (
                        state.status
                        == AgentStatus.INVALID
                    ):
                        break

                continue

            if reasoning_outcome == "needs_retrieval":

                planner_result = (
                    execute_planner_retrieval()
                )

                if planner_result == "failed":
                    break

                if planner_result == "invalid":
                    if (
                        state.status
                        == AgentStatus.INVALID
                    ):
                        break

                continue

        if action.action_type in {
            ActionType.RETRIEVE,
            ActionType.EXPAND,
        }:

            cycle = execute_reasoning_cycle(
                trigger=(
                    f"Gemini proposed "
                    f"{action.action_type.value.upper()}"
                )
            )

            if cycle is None:
                break

            reasoning_outcome = (
                handle_reasoning_result(
                    cycle
                )
            )

            if reasoning_outcome == "ready":

                print(
                    "\n  M6 stop condition  : "
                    "READY_FOR_VERIFICATION"
                )

                print(
                    "  M6.14.7 SUCCESS: "
                    "validated M5 reasoning achieved."
                )

                break

            if reasoning_outcome == "insufficient_data":
                break

            if reasoning_outcome == "invalid":
                break

            if reasoning_outcome == "recovered_target":

                recovery = (
                    execute_explicit_target_recovery()
                )

                if recovery == "failed":
                    break

                if recovery == "invalid":
                    if (
                        state.status
                        == AgentStatus.INVALID
                    ):
                        break

                continue

            if reasoning_outcome == "needs_retrieval":

                planner_result = (
                    execute_planner_retrieval()
                )

                if planner_result == "failed":
                    break

                if planner_result == "invalid":
                    if (
                        state.status
                        == AgentStatus.INVALID
                    ):
                        break

                continue

        elif (
            action.action_type
            == ActionType.INSPECT_DATA
        ):

            state.status = (
                AgentStatus.REASONING
            )

            available_parameters = (
                set(case.instrument)
                | set(case.test_data)
            )

            available_evidence = {
                evidence.evidence_id
                for evidence in case.evidence
            }

            print(
                "\n  Data inspection"
            )

            print(
                "    Parameters        : "
                f"{sorted(available_parameters)}"
            )

            print(
                "    Evidence          : "
                f"{sorted(available_evidence)}"
            )

            cycle = execute_reasoning_cycle(
                trigger="Gemini proposed INSPECT_DATA"
            )

            if cycle is None:
                break

            reasoning_outcome = (
                handle_reasoning_result(
                    cycle
                )
            )

            if reasoning_outcome == "ready":

                print(
                    "\n  M6 stop condition  : "
                    "READY_FOR_VERIFICATION"
                )

                print(
                    "  M6.14.7 SUCCESS: "
                    "validated M5 reasoning achieved."
                )

                break

            if reasoning_outcome in {
                "insufficient_data",
                "invalid",
            }:
                break

            if reasoning_outcome == "recovered_target":

                recovery = (
                    execute_explicit_target_recovery()
                )

                if recovery == "failed":
                    break

                if recovery == "invalid":
                    if (
                        state.status
                        == AgentStatus.INVALID
                    ):
                        break

                continue

            if reasoning_outcome == "needs_retrieval":

                planner_result = (
                    execute_planner_retrieval()
                )

                if planner_result == "failed":
                    break

                if planner_result == "invalid":
                    if (
                        state.status
                        == AgentStatus.INVALID
                    ):
                        break

                continue

    # ------------------------------------------------------------------
    # Budget terminal condition
    # ------------------------------------------------------------------

    if (
        not state.is_terminal()
        and state.status
        != AgentStatus.READY_FOR_VERIFICATION
    ):

        state.terminate(
            AgentStatus.BUDGET_EXCEEDED,
            "Maximum M6.14.7 iteration budget reached "
            "before validated reasoning became ready.",
        )

    # ------------------------------------------------------------------
    # Final trajectory
    # ------------------------------------------------------------------

    print("\n" + "=" * 78)

    print(
        "FINAL M6.14.7 TRAJECTORY"
    )

    print("=" * 78)

    print(
        f"Agent status       : "
        f"{state.status.value}"
    )

    print(
        f"Iteration          : "
        f"{state.iteration}"
    )

    print(
        f"Retrieval calls    : "
        f"{state.retrieval_calls}"
    )

    print(
        f"Retrieved context  : "
        f"{len(state.retrieved_context)}"
    )

    print(
        f"Reasoning outputs  : "
        f"{len(state.reasoning_outputs)}"
    )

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

        print(
            "\nRetrieval history"
        )

        for entry in (
            state.retrieval_history
        ):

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

        print(
            "\nAction history"
        )

        for entry in (
            state.action_history
        ):

            print(
                f"  iteration={entry.iteration} | "
                f"action={entry.action_type} | "
                f"validation={entry.validation_status} | "
                f"execution={entry.execution_status}"
            )

            if entry.validation_error:

                print(
                    "    validation_error="
                    f"{entry.validation_error}"
                )

            if entry.execution_error:

                print(
                    "    execution_error="
                    f"{entry.execution_error}"
                )

    if state.errors:

        print(
            "\nErrors"
        )

        for error in state.errors:

            print(
                f"  - {error}"
            )

    print(
        "\nResearch interpretation"
    )

    if (
        state.status
        == AgentStatus.READY_FOR_VERIFICATION
    ):

        print(
            "  PASS: M6.14.7 demonstrated a live "
            "Gemini → M4 → M5 reasoning loop "
            "reaching validated reasoning."
        )

        print(
            "  This is NOT a final regulatory "
            "compliance PASS."
        )

        return 0

    if (
        state.status
        == AgentStatus.INSUFFICIENT_DATA
    ):

        print(
            "  INSUFFICIENT_DATA: the live agent "
            "correctly stopped because required "
            "test data/evidence were unavailable."
        )

        return 0

    if (
        state.status
        == AgentStatus.INSUFFICIENT_CONTEXT
    ):

        print(
            "  INSUFFICIENT_CONTEXT: the live agent "
            "could not obtain sufficient grounded "
            "regulatory context."
        )

        return 0

    print(
        "  EXPERIMENT DID NOT REACH VERIFIED "
        "REASONING: "
        f"{state.status.value}"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )