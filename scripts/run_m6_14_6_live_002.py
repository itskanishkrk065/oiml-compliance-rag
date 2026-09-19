from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agent.action_executor import ActionExecutor
from agent.agent_action import AgentAction, ActionType
from agent.agent_state import (
    AgentState,
    AgentStatus,
    ExecutionStatus,
    RetrievalHistoryEntry,
)
from agent.action_validator import ActionValidator
from llm.gemini_action_proposal import GeminiActionProposalAdapter
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.lexical_retriever import LexicalRetriever
from retrieval.semantic_retriever import SemanticRetriever

from scripts.evaluate_hybrid_baseline import (
    load_cached_embeddings,
    load_retrieval_units,
)


# ============================================================================
# FROZEN CONFIGURATION
# ============================================================================

GEMINI_MODEL_NAME = "gemini-3.5-flash-lite"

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


# ============================================================================
# INITIAL REGULATORY ANCHORS
# ============================================================================
#
# These are known before the first reasoning cycle.
#
# They are not inferred by Gemini.
#
# They are supplied as trusted starting references so the deterministic
# ActionValidator can distinguish legitimate regulatory references from
# arbitrary / hallucinated clause references.
# ============================================================================

KNOWN_CLAUSE_IDS = {
    "3.6.2.2",
}


# ============================================================================
# LIVE CASE
# ============================================================================

@dataclass
class LiveCase:
    case_id: str
    instrument: dict[str, Any]
    test_data: dict[str, Any]
    evidence: dict[str, Any]


# ============================================================================
# M4 RETRIEVAL STACK
# ============================================================================

def build_m4_retriever() -> HybridRetriever:
    print("=" * 72)
    print("LOADING FROZEN M4 RETRIEVAL STACK")
    print("=" * 72)

    retrieval_units = load_retrieval_units()
    embeddings = load_cached_embeddings(
        retrieval_units
    )

    print(
        f"M4 Retrieval units : "
        f"{len(retrieval_units)}"
    )

    print(
        f"M4 Embeddings      : "
        f"{embeddings.shape}"
    )

    lexical_retriever = LexicalRetriever(
        retrieval_units
    )

    semantic_retriever = SemanticRetriever(
        retrieval_units,
        model_name=SEMANTIC_MODEL_NAME,
        embeddings=embeddings,
    )

    hybrid_retriever = HybridRetriever(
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
        f"M4 Lexical docs    : "
        f"{len(retrieval_units)}"
    )

    print(
        f"M4 Semantic docs   : "
        f"{len(retrieval_units)}"
    )

    print(
        f"M4 Hybrid docs     : "
        f"{len(retrieval_units)}"
    )

    return hybrid_retriever


# ============================================================================
# RETRIEVAL HELPERS
# ============================================================================

def normalize_retrieval_results(
    result: Any,
) -> list[Any]:
    if result is None:
        return []

    if isinstance(result, list):
        return result

    if isinstance(result, tuple):
        return list(result)

    return [result]


def context_key(
    item: Any,
) -> tuple[str, str]:
    """
    Deduplicate retrieved context using:

        clause_id + retrieval_id
    """

    if isinstance(item, dict):
        clause_id = str(
            item.get("clause_id") or ""
        )

        retrieval_id = str(
            item.get("retrieval_id")
            or item.get("unit_id")
            or ""
        )

        return clause_id, retrieval_id

    clause_id = str(
        getattr(
            item,
            "clause_id",
            "",
        )
        or ""
    )

    retrieval_id = str(
        getattr(
            item,
            "retrieval_id",
            "",
        )
        or getattr(
            item,
            "unit_id",
            "",
        )
        or ""
    )

    return clause_id, retrieval_id


def get_clause_id(
    item: Any,
) -> str | None:
    if isinstance(item, dict):
        value = item.get("clause_id")
    else:
        value = getattr(
            item,
            "clause_id",
            None,
        )

    if value is None:
        return None

    return str(value)


# ============================================================================
# ACTION EXECUTION
# ============================================================================

def execute_action(
    action: AgentAction,
    state: AgentState,
    retriever: HybridRetriever,
) -> bool:
    """
    Execute an already validated AgentAction.

    Important architectural boundary:

        Gemini
          ↓
        AgentAction
          ↓
        ActionExecutor
          ↓
        deterministic validation
          ↓
        this function
          ↓
        actual execution

    Gemini never directly executes M4.
    """

    # ==================================================================
    # RETRIEVE
    # ==================================================================

    if action.action_type == ActionType.RETRIEVE:

        if not action.query:
            raise ValueError(
                "Retrieve action requires a query."
            )

        if (
            state.retrieval_calls
            >= MAX_RETRIEVAL_CALLS
        ):
            state.terminate(
                AgentStatus.BUDGET_EXCEEDED,
                "Maximum retrieval calls exceeded.",
            )

            return False

        print()
        print(
            "Executing real M4 retrieval..."
        )

        results = retriever.retrieve(
            query=action.query,
            top_k=RETRIEVAL_TOP_K,
        )

        items = normalize_retrieval_results(
            results
        )

        existing = {
            context_key(item)
            for item in state.retrieved_context
        }

        added_items = 0
        returned_clause_ids: list[str] = []

        for item in items:

            key = context_key(item)

            if key not in existing:

                state.retrieved_context.append(
                    item
                )

                existing.add(key)

                added_items += 1

            clause_id = get_clause_id(
                item
            )

            if clause_id:
                returned_clause_ids.append(
                    clause_id
                )

        state.retrieval_calls += 1

        state.add_retrieval_history(
            RetrievalHistoryEntry(
                iteration=state.iteration,
                strategy="hybrid_search",
                query=action.query,
                requested_clause_ids=tuple(
                    sorted(
                        set(
                            action.clause_ids
                        )
                    )
                ),
                returned_clause_ids=tuple(
                    sorted(
                        set(
                            returned_clause_ids
                        )
                    )
                ),
                result_count=len(items),
                outcome=(
                    "SUCCESS"
                    if items
                    else "EMPTY"
                ),
            )
        )

        print(
            f"M4 returned        : "
            f"{len(items)}"
        )

        print(
            f"Context added       : "
            f"{added_items}"
        )

        print(
            f"Total context       : "
            f"{len(state.retrieved_context)}"
        )

        print(
            f"Retrieval calls     : "
            f"{state.retrieval_calls}"
        )

        if items:

            print()
            print(
                "Top retrieved units:"
            )

            for index, item in enumerate(
                items[:10],
                start=1,
            ):

                clause_id = get_clause_id(
                    item
                )

                if isinstance(
                    item,
                    dict,
                ):

                    text = item.get(
                        "text",
                        "",
                    )

                    score = item.get(
                        "score"
                    )

                else:

                    text = getattr(
                        item,
                        "text",
                        "",
                    )

                    score = getattr(
                        item,
                        "score",
                        None,
                    )

                print(
                    f"{index:2d}. "
                    f"clause={clause_id!r} "
                    f"score={score!r}"
                )

                if text:

                    compact = " ".join(
                        str(text).split()
                    )

                    if len(compact) > 180:
                        compact = (
                            compact[:177]
                            + "..."
                        )

                    print(
                        f"    {compact}"
                    )

        return bool(items)

    # ==================================================================
    # REASON
    # ==================================================================

    if action.action_type == ActionType.REASON:

        print()
        print(
            "REASON action proposed."
        )

        state.status = (
            AgentStatus.REASONING
        )

        return True

    # ==================================================================
    # INSPECT DATA
    # ==================================================================

    if (
        action.action_type
        == ActionType.INSPECT_DATA
    ):

        print()
        print(
            "INSPECT_DATA action proposed."
        )

        return True

    # ==================================================================
    # EXPAND
    # ==================================================================

    if action.action_type == ActionType.EXPAND:

        print()
        print(
            "EXPAND action proposed, but the "
            "frozen M4 RelationshipExpander "
            "interface is not wired into LIVE-002."
        )

        raise RuntimeError(
            "Relationship expansion is not "
            "executed in LIVE-002."
        )

    # ==================================================================
    # VERIFY
    # ==================================================================

    if action.action_type == ActionType.VERIFY:

        print()
        print(
            "VERIFY action proposed, but LIVE-002 "
            "does not yet establish the full "
            "production verification gate."
        )

        return False

    # ==================================================================
    # STOP
    # ==================================================================

    if action.action_type == ActionType.STOP:

        print()
        print(
            "STOP action proposed."
        )

        return True

    # ==================================================================
    # FAIL
    # ==================================================================

    if action.action_type == ActionType.FAIL:

        print()
        print(
            "FAIL action proposed."
        )

        state.terminate(
            AgentStatus.FAILED,
            "Gemini proposed FAIL action.",
        )

        return False

    raise ValueError(
        f"Unsupported action type: "
        f"{action.action_type}"
    )


# ============================================================================
# GEMINI CONTEXT SERIALIZATION
# ============================================================================

def context_for_gemini(
    state: AgentState,
) -> list[dict[str, Any]]:
    """
    Convert accumulated regulatory context into a compact serializable form.

    Context is cumulative across agent cycles.
    """

    output: list[
        dict[str, Any]
    ] = []

    for item in state.retrieved_context:

        if isinstance(
            item,
            dict,
        ):

            output.append(
                {
                    "retrieval_id": item.get(
                        "retrieval_id"
                    ),
                    "clause_id": item.get(
                        "clause_id"
                    ),
                    "unit_type": item.get(
                        "unit_type"
                    ),
                    "text": item.get(
                        "text"
                    ),
                    "section_context": item.get(
                        "section_context"
                    ),
                    "section_ancestors": item.get(
                        "section_ancestors"
                    ),
                    "provenance": item.get(
                        "provenance"
                    ),
                }
            )

        else:

            output.append(
                {
                    "retrieval_id": getattr(
                        item,
                        "retrieval_id",
                        None,
                    ),
                    "clause_id": getattr(
                        item,
                        "clause_id",
                        None,
                    ),
                    "unit_type": getattr(
                        item,
                        "unit_type",
                        None,
                    ),
                    "text": getattr(
                        item,
                        "text",
                        None,
                    ),
                    "section_context": getattr(
                        item,
                        "section_context",
                        None,
                    ),
                    "section_ancestors": getattr(
                        item,
                        "section_ancestors",
                        None,
                    ),
                    "provenance": getattr(
                        item,
                        "provenance",
                        None,
                    ),
                }
            )

    return output


# ============================================================================
# CYCLE RESULT
# ============================================================================

@dataclass
class CycleResult:
    iteration: int
    action_type: str
    validation_code: str
    execution_status: str
    context_before: int
    context_after: int
    retrieval_calls: int
    executed: bool
    terminal: bool


# ============================================================================
# MAIN
# ============================================================================

def main() -> None:

    print()
    print("=" * 72)
    print("M6.14.6 LIVE-002")
    print("Gemini-driven agentic retrieval loop")
    print("=" * 72)
    print()

    print(
        f"Gemini model       : "
        f"{GEMINI_MODEL_NAME}"
    )

    print(
        f"M4 model           : "
        f"{SEMANTIC_MODEL_NAME}"
    )

    print(
        f"M4 weights         : "
        f"{LEXICAL_WEIGHT}/"
        f"{SEMANTIC_WEIGHT}/"
        f"{STRUCTURAL_WEIGHT}"
    )

    print(
        f"M4 candidate K     : "
        f"{CANDIDATE_K}"
    )

    print(
        f"M4 anchor K        : "
        f"{ANCHOR_K}"
    )

    print(
        f"M4 retrieval K     : "
        f"{RETRIEVAL_TOP_K}"
    )

    print(
        f"Max iterations     : "
        f"{MAX_AGENT_ITERATIONS}"
    )

    print(
        f"Max retrievals     : "
        f"{MAX_RETRIEVAL_CALLS}"
    )

    print()

    # ==================================================================
    # M4
    # ==================================================================

    retriever = build_m4_retriever()

    # ==================================================================
    # GEMINI
    #
    # The frozen GeminiActionProposalAdapter constructor does not accept
    # model_name. Its existing default is gemini-3.5-flash-lite.
    # ==================================================================

    adapter = GeminiActionProposalAdapter()

    # ==================================================================
    # ACTION INFRASTRUCTURE
    # ==================================================================

    action_validator = ActionValidator()

    action_executor = ActionExecutor(
        validator=action_validator,
        max_invalid_action_retries=(
            MAX_INVALID_ACTION_RETRIES
        ),
    )

    # ==================================================================
    # CASE
    # ==================================================================

    case = LiveCase(
        case_id="LIVE-002",
        instrument={
            "type": (
                "non-automatic "
                "weighing instrument"
            ),
        },
        test_data={},
        evidence={},
    )

    state = AgentState(
        run_id="LIVE-002",
        case=case,
        query=(
            "Determine the applicable "
            "metrological and technical "
            "requirements for a non-automatic "
            "weighing instrument, starting "
            "from clause 3.6.2.2."
        ),
    )

    print()
    print("=" * 72)
    print("INITIAL STATE")
    print("=" * 72)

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
        f"Known clause IDs   : "
        f"{sorted(KNOWN_CLAUSE_IDS)}"
    )

    print()

    cycle_results: list[
        CycleResult
    ] = []

    invalid_attempts = 0

    # ==================================================================
    # AGENT LOOP
    # ==================================================================

    for cycle in range(
        1,
        MAX_AGENT_ITERATIONS + 1,
    ):

        if state.is_terminal():
            break

        state.iteration = cycle

        print()
        print("=" * 72)
        print(
            f"AGENT CYCLE {cycle}"
        )
        print("=" * 72)

        print(
            f"Current status     : "
            f"{state.status.value}"
        )

        print(
            f"Current context    : "
            f"{len(state.retrieved_context)} units"
        )

        print(
            f"Retrieval calls    : "
            f"{state.retrieval_calls}"
        )

        print(
            f"Unresolved items   : "
            f"{len(state.unresolved_items)}"
        )

        # ==============================================================
        # GEMINI ACTION PROPOSAL
        # ==============================================================

        print()
        print(
            "Requesting next action "
            "from Gemini..."
        )

        proposal = adapter.propose(
            query=state.query,
            unresolved_items=(
                state.unresolved_items
            ),
            current_context=(
                context_for_gemini(state)
            ),
            current_status=(
                state.status.value
            ),
        )

        print()
        print(
            "Gemini proposal:"
        )

        print(
            f"Action type : "
            f"{proposal.action_type}"
        )

        print(
            f"Reason      : "
            f"{proposal.reason}"
        )

        print(
            f"Query       : "
            f"{proposal.query}"
        )

        print(
            f"Clause IDs  : "
            f"{proposal.clause_ids}"
        )

        print(
            f"Parameters  : "
            f"{proposal.parameter_ids}"
        )

        print(
            f"Evidence    : "
            f"{proposal.evidence_ids}"
        )

        print(
            f"Confidence  : "
            f"{proposal.confidence}"
        )

        # ==============================================================
        # CONVERT TO EXECUTABLE ACTION
        # ==============================================================

        action = (
            proposal.to_agent_action()
        )

        print()
        print(
            "Converted AgentAction:"
        )

        print(
            f"  action_type = "
            f"{action.action_type.value}"
        )

        print(
            f"  reason      = "
            f"{action.reason}"
        )

        # ==============================================================
        # SET STATE FOR VALIDATION
        # ==============================================================

        if action.action_type in {
            ActionType.RETRIEVE,
            ActionType.EXPAND,
            ActionType.INSPECT_DATA,
        }:

            state.status = (
                AgentStatus.NEEDS_RETRIEVAL
            )

        elif (
            action.action_type
            == ActionType.REASON
        ):

            state.status = (
                AgentStatus.REASONING
            )

        else:

            state.status = (
                AgentStatus.VALIDATING
            )

        # ==============================================================
        # KNOWN IDS
        #
        # The initial regulatory anchor is trusted input.
        #
        # Later reasoning-discovered requirements are added to the
        # known set.
        # ==============================================================

        known_clause_ids = set(
            KNOWN_CLAUSE_IDS
        )

        known_clause_ids.update(
            state.identified_requirements
        )

        known_parameter_ids = set(
            state.identified_parameters
        )

        known_evidence_ids = set(
            state.identified_evidence
        )

        context_before = len(
            state.retrieved_context
        )

        # ==============================================================
        # DETERMINISTIC ACTION EXECUTOR
        # ==============================================================

        print()
        print(
            "Executing through "
            "deterministic ActionExecutor..."
        )

        # IMPORTANT:
        #
        # ActionExecutor's frozen callback contract is:
        #
        #     Callable[[AgentAction, AgentState], Any]
        #
        # Therefore the callback MUST accept both arguments.
        #
        # The state passed by ActionExecutor is used directly.
        # ==============================================================

        def validated_callback(
            validated_action: AgentAction,
            validated_state: AgentState,
        ) -> bool:

            return execute_action(
                action=validated_action,
                state=validated_state,
                retriever=retriever,
            )

        execution_result = (
            action_executor.execute(
                action=action,
                state=state,
                executor=validated_callback,
                known_clause_ids=(
                    known_clause_ids
                ),
                known_parameter_ids=(
                    known_parameter_ids
                ),
                known_evidence_ids=(
                    known_evidence_ids
                ),
                verification_ready=False,
                stop_allowed=False,
            )
        )

        validation = (
            execution_result.validation
        )

        validation_status = (
            "VALID"
            if validation.valid
            else "INVALID"
        )

        validation_code = str(
            validation.code.value
            if hasattr(
                validation.code,
                "value",
            )
            else validation.code
        )

        validation_reason = str(
            validation.reason
        )

        execution_status = str(
            execution_result
            .execution_status.value
            if hasattr(
                execution_result.execution_status,
                "value",
            )
            else execution_result.execution_status
        )

        executed = bool(
            execution_result.executed
        )

        terminal = bool(
            execution_result.terminal
        )

        execution_error = (
            execution_result.execution_error
        )

        print()
        print(
            "Action execution result:"
        )

        print(
            f"  Validation status : "
            f"{validation_status}"
        )

        print(
            f"  Validation code   : "
            f"{validation_code}"
        )

        print(
            f"  Validation reason : "
            f"{validation_reason}"
        )

        print(
            f"  Execution status  : "
            f"{execution_status}"
        )

        print(
            f"  Executed          : "
            f"{executed}"
        )

        print(
            f"  Terminal          : "
            f"{terminal}"
        )

        print(
            f"  Execution error   : "
            f"{execution_error}"
        )

        context_after = len(
            state.retrieved_context
        )

        # ==============================================================
        # INVALID ACTION
        # ==============================================================

        if not validation.valid:

            invalid_attempts += 1

            print()
            print(
                "Action rejected by "
                "deterministic validation."
            )

            if (
                invalid_attempts
                >= MAX_INVALID_ACTION_RETRIES
            ):

                state.terminate(
                    AgentStatus.INVALID,
                    "Maximum invalid action "
                    "retries exceeded.",
                )

                break

            continue

        # ==============================================================
        # EXECUTION FAILURE
        # ==============================================================

        if (
            execution_status
            == ExecutionStatus.FAILED.value
        ):

            print()
            print(
                "Validated action failed "
                "during execution."
            )

            if execution_error:

                state.add_error(
                    str(execution_error)
                )

            continue

        # ==============================================================
        # RECORD SUCCESSFUL CYCLE
        # ==============================================================

        cycle_results.append(
            CycleResult(
                iteration=cycle,
                action_type=(
                    action.action_type.value
                ),
                validation_code=(
                    validation_code
                ),
                execution_status=(
                    execution_status
                ),
                context_before=(
                    context_before
                ),
                context_after=(
                    context_after
                ),
                retrieval_calls=(
                    state.retrieval_calls
                ),
                executed=executed,
                terminal=terminal,
            )
        )

        # ==============================================================
        # RETRIEVE SUCCESS
        # ==============================================================

        if (
            action.action_type
            == ActionType.RETRIEVE
            and executed
        ):

            invalid_attempts = 0

            print()
            print(
                "Retrieval succeeded."
            )

            print(
                "Accumulated regulatory "
                "context will be supplied "
                "to Gemini on the next cycle."
            )

            continue

        # ==============================================================
        # REASON
        # ==============================================================

        if (
            action.action_type
            == ActionType.REASON
        ):

            invalid_attempts = 0

            print()
            print(
                "REASON action executed."
            )

            continue

        # ==============================================================
        # STOP
        # ==============================================================

        if (
            action.action_type
            == ActionType.STOP
        ):

            state.terminate(
                AgentStatus.INVALID,
                "Premature STOP proposal "
                "in LIVE-002.",
            )

            break

        # ==============================================================
        # VERIFY
        # ==============================================================

        if (
            action.action_type
            == ActionType.VERIFY
        ):

            state.terminate(
                AgentStatus.INSUFFICIENT_DATA,
                "Verification gate not "
                "established in LIVE-002.",
            )

            break

        # ==============================================================
        # EXPAND
        # ==============================================================

        if (
            action.action_type
            == ActionType.EXPAND
            and not executed
        ):

            state.terminate(
                AgentStatus.FAILED,
                "Relationship expansion is "
                "not wired into LIVE-002.",
            )

            break

    # ==================================================================
    # FINAL STATE
    # ==================================================================

    print()
    print("=" * 72)
    print("LIVE-002 FINAL STATE")
    print("=" * 72)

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

    # ==================================================================
    # CYCLE SUMMARY
    # ==================================================================

    print()
    print("=" * 72)
    print("CYCLE SUMMARY")
    print("=" * 72)

    if not cycle_results:
        print(
            "No successfully executed cycles."
        )

    for result in cycle_results:

        delta = (
            result.context_after
            - result.context_before
        )

        print(
            f"Cycle {result.iteration}: "
            f"{result.action_type} | "
            f"validation="
            f"{result.validation_code} | "
            f"execution="
            f"{result.execution_status} | "
            f"context "
            f"{result.context_before}"
            f"→"
            f"{result.context_after} "
            f"(+{delta}) | "
            f"retrieval_calls="
            f"{result.retrieval_calls}"
        )

    # ==================================================================
    # RETRIEVAL HISTORY
    # ==================================================================

    print()
    print("=" * 72)
    print("RETRIEVAL HISTORY")
    print("=" * 72)

    if not state.retrieval_history:
        print(
            "No retrieval history."
        )

    for entry in (
        state.retrieval_history
    ):

        print(
            f"iteration={entry.iteration} | "
            f"strategy={entry.strategy} | "
            f"query={entry.query!r} | "
            f"requested="
            f"{entry.requested_clause_ids} | "
            f"returned="
            f"{entry.returned_clause_ids} | "
            f"results="
            f"{entry.result_count} | "
            f"outcome="
            f"{entry.outcome}"
        )

    # ==================================================================
    # ACTION HISTORY
    # ==================================================================

    print()
    print("=" * 72)
    print("ACTION HISTORY")
    print("=" * 72)

    if not state.action_history:
        print(
            "No action history."
        )

    for entry in state.action_history:

        print(
            f"{entry.action_id} | "
            f"iteration="
            f"{entry.iteration} | "
            f"action="
            f"{entry.action_type} | "
            f"validation="
            f"{entry.validation_status} | "
            f"execution="
            f"{entry.execution_status}"
        )

    # ==================================================================
    # INTERPRETATION
    # ==================================================================

    print()
    print("=" * 72)
    print("LIVE-002 INTERPRETATION")
    print("=" * 72)

    if (
        state.retrieval_calls > 0
        and len(
            state.retrieved_context
        ) > 0
    ):

        print(
            "SUCCESS: Gemini proposed actions "
            "that passed deterministic "
            "validation and caused real M4 "
            "retrieval."
        )

        if len(cycle_results) >= 2:

            print(
                "The experiment reached multiple "
                "executed agent cycles with "
                "accumulated regulatory context."
            )

        else:

            print(
                "At least one real retrieval cycle "
                "executed; a later reasoning cycle "
                "was not yet completed."
            )

    elif (
        state.status
        == AgentStatus.INVALID
    ):

        print(
            "FAILED: Gemini proposals were "
            "generated, but deterministic "
            "action validation rejected them "
            "before M4 execution."
        )

    elif (
        state.status
        == AgentStatus.FAILED
    ):

        print(
            "FAILED: the live action loop "
            "encountered an execution failure "
            "before completing the intended "
            "agentic cycle."
        )

    else:

        print(
            "INCOMPLETE: the live action loop "
            "did not yet produce real retrieved "
            "regulatory context."
        )


if __name__ == "__main__":
    main()