"""
M6.14.6-LIVE-001 — Gemini → AgentAction → Validator → Executor → M4

Purpose
-------
Exercise the real agentic action boundary using:

    Gemini 3.5 Flash-Lite
        ↓
    LLMActionProposal
        ↓
    AgentAction
        ↓
    ActionValidator
        ↓
    ActionExecutor
        ↓
    frozen M4 HybridRetriever
        ↓
    real OIML R 76-1:2006 retrieval units

This is an isolated live integration experiment.

It deliberately does NOT modify the production AgentController.

Research boundary
-----------------
Gemini proposes an information-acquisition action.

The deterministic validator decides whether that action is legal.

The deterministic ActionExecutor decides whether it may execute.

M4 performs the actual regulatory retrieval.

Gemini does not make a compliance decision.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from agent.action_executor import ActionExecutor
from agent.agent_action import AgentAction
from agent.agent_state import (
    AgentState,
    AgentStatus,
    ExecutionStatus,
)

from llm.gemini_action_proposal import (
    GeminiActionProposalAdapter,
)

from retrieval.lexical_retriever import LexicalRetriever
from retrieval.semantic_retriever import SemanticRetriever
from retrieval.hybrid_retriever import HybridRetriever


# ============================================================================
# Paths
# ============================================================================

ROOT = Path(__file__).resolve().parents[1]

RETRIEVAL_UNITS_PATH = (
    ROOT
    / "data"
    / "knowledge_base"
    / "retrieval_units_v1.json"
)

EMBEDDINGS_PATH = (
    ROOT
    / "data"
    / "embeddings"
    / "semantic_all-MiniLM-L6-v2_v1.npz"
)


# ============================================================================
# Frozen M4 configuration
# ============================================================================

SEMANTIC_MODEL_NAME = (
    "sentence-transformers/all-MiniLM-L6-v2"
)

LEXICAL_WEIGHT = 0.35
SEMANTIC_WEIGHT = 0.35
STRUCTURAL_WEIGHT = 0.30

CANDIDATE_K = 50
ANCHOR_K = 5

TOP_K = 10


# ============================================================================
# Live experiment configuration
# ============================================================================

RUN_ID = "M6.14.6-LIVE-001"

CASE_ID = "LIVE-001"

QUERY = (
    "Determine the applicable requirements for a "
    "non-automatic weighing instrument and identify "
    "the regulatory requirements needed for compliance."
)

KNOWN_CLAUSE_IDS = {
    "3.6.2.2",
}


# ============================================================================
# JSON loading
# ============================================================================


def load_json(path: Path) -> Any:
    """Load a UTF-8 JSON file."""

    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found:\n  {path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as handle:
        return json.load(handle)


def load_retrieval_units() -> list[dict[str, Any]]:
    """Load the frozen M4 retrieval units."""

    data = load_json(
        RETRIEVAL_UNITS_PATH
    )

    if not isinstance(data, dict):
        raise ValueError(
            "Retrieval-unit file must contain a JSON object."
        )

    items = data.get("items")

    if not isinstance(items, list):
        raise ValueError(
            "Retrieval-unit file must contain an 'items' list."
        )

    if not items:
        raise ValueError(
            "Retrieval-unit file contains an empty 'items' list."
        )

    return items


def load_embeddings(
    retrieval_units: list[dict[str, Any]],
) -> np.ndarray:
    """Load and validate the frozen M4 embedding matrix."""

    if not EMBEDDINGS_PATH.exists():
        raise FileNotFoundError(
            "Required embeddings file not found:\n"
            f"  {EMBEDDINGS_PATH}"
        )

    data = np.load(
        EMBEDDINGS_PATH,
        allow_pickle=False,
    )

    if "embeddings" not in data:
        raise ValueError(
            "Embedding artifact does not contain "
            "an 'embeddings' array."
        )

    embeddings = data["embeddings"]

    if not isinstance(
        embeddings,
        np.ndarray,
    ):
        raise ValueError(
            "Embedding artifact contains an invalid "
            "embeddings object."
        )

    if embeddings.ndim != 2:
        raise ValueError(
            "Embedding matrix must be two-dimensional."
        )

    if embeddings.shape[0] != len(
        retrieval_units
    ):
        raise ValueError(
            "Embedding row count does not match "
            "retrieval-unit count: "
            f"{embeddings.shape[0]} != "
            f"{len(retrieval_units)}"
        )

    return embeddings


# ============================================================================
# M4 construction
# ============================================================================


def build_hybrid_retriever() -> HybridRetriever:
    """Construct the exact frozen M4 hybrid retriever."""

    print()
    print("[M4] Loading frozen retrieval units...")

    retrieval_units = load_retrieval_units()

    print(
        f"[M4] Retrieval units : "
        f"{len(retrieval_units)}"
    )

    print()
    print("[M4] Loading frozen semantic embeddings...")

    embeddings = load_embeddings(
        retrieval_units
    )

    print(
        f"[M4] Embeddings      : "
        f"{embeddings.shape}"
    )

    print()
    print("[M4] Building lexical retriever...")

    lexical_retriever = LexicalRetriever(
        retrieval_units
    )

    print(
        f"[M4] Lexical docs    : "
        f"{lexical_retriever.document_count}"
    )

    print()
    print("[M4] Building semantic retriever...")

    semantic_retriever = SemanticRetriever(
        retrieval_units,
        model_name=SEMANTIC_MODEL_NAME,
        embeddings=embeddings,
    )

    print(
        f"[M4] Semantic docs   : "
        f"{semantic_retriever.document_count}"
    )

    print()
    print("[M4] Building hybrid retriever...")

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
        f"[M4] Hybrid docs     : "
        f"{hybrid_retriever.document_count}"
    )

    return hybrid_retriever


# ============================================================================
# Gemini
# ============================================================================


def build_gemini_adapter() -> GeminiActionProposalAdapter:
    """Construct the frozen M6.14.5 Gemini action adapter."""

    return GeminiActionProposalAdapter()


# ============================================================================
# Action conversion
# ============================================================================


def convert_proposal_to_action(
    proposal: Any,
) -> AgentAction:
    """Convert the provider-neutral LLM proposal into AgentAction."""

    return proposal.to_agent_action()


# ============================================================================
# Main experiment
# ============================================================================


def main() -> None:
    print("=" * 72)
    print("M6.14.6-LIVE-001")
    print("Gemini → AgentAction → Validator → Executor → Real M4")
    print("=" * 72)

    print()
    print("[CONFIG]")
    print(f"Run ID            : {RUN_ID}")
    print(f"Case ID           : {CASE_ID}")
    print(
        "Gemini model      : "
        "gemini-3.5-flash-lite"
    )
    print(
        f"M4 model          : "
        f"{SEMANTIC_MODEL_NAME}"
    )
    print(
        f"M4 weights        : "
        f"{LEXICAL_WEIGHT}/"
        f"{SEMANTIC_WEIGHT}/"
        f"{STRUCTURAL_WEIGHT}"
    )
    print(
        f"M4 candidate K    : "
        f"{CANDIDATE_K}"
    )
    print(
        f"M4 anchor K       : "
        f"{ANCHOR_K}"
    )
    print(
        f"M4 top K          : "
        f"{TOP_K}"
    )

    # ------------------------------------------------------------------
    # Build real M4
    # ------------------------------------------------------------------

    hybrid_retriever = build_hybrid_retriever()

    # ------------------------------------------------------------------
    # Create real AgentState
    # ------------------------------------------------------------------

    state = AgentState(
        run_id=RUN_ID,
        case={
            "case_id": CASE_ID,
        },
        query=QUERY,
        status=AgentStatus.INITIALIZING,
    )

    # ------------------------------------------------------------------
    # Gemini action proposal
    # ------------------------------------------------------------------

    print()
    print("=" * 72)
    print("[1] GEMINI ACTION PROPOSAL")
    print("=" * 72)

    adapter = build_gemini_adapter()

    current_context = [
        {
            "clause_id": "3.6.2.2",
            "text": (
                "Clause 3.6.2.2 refers to applicable requirements "
                "specified by another Recommendation."
            ),
        }
    ]

    unresolved_items = [
        {
            "category": "AMBIGUOUS_REQUIREMENT",
            "clause_id": "3.6.2.2",
            "description": (
                "The applicable requirements referenced by "
                "clause 3.6.2.2 are not currently present "
                "in the regulatory context."
            ),
        }
    ]

    proposal = adapter.propose(
        query=QUERY,
        unresolved_items=unresolved_items,
        current_context=current_context,
        current_status=state.status.value,
    )

    print()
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

    # ------------------------------------------------------------------
    # Convert proposal
    # ------------------------------------------------------------------

    print()
    print("=" * 72)
    print("[2] AGENT ACTION")
    print("=" * 72)

    action = convert_proposal_to_action(
        proposal
    )

    print(
        f"Action type : "
        f"{action.action_type.value}"
    )

    print(
        f"Reason      : "
        f"{action.reason}"
    )

    print(
        f"Query       : "
        f"{action.query}"
    )

    print(
        f"Clause IDs  : "
        f"{action.clause_ids}"
    )

    print(
        f"Parameters  : "
        f"{action.parameter_ids}"
    )

    print(
        f"Evidence    : "
        f"{action.evidence_ids}"
    )

    print(
        f"Confidence  : "
        f"{action.confidence}"
    )

    # ------------------------------------------------------------------
    # Real deterministic validator + executor
    # ------------------------------------------------------------------

    print()
    print("=" * 72)
    print("[3] VALIDATION + EXECUTION")
    print("=" * 72)

    action_executor = ActionExecutor()

    retrieval_results: list[Any] = []

    def real_m4_executor(
        current_action: AgentAction,
        current_state: AgentState,
    ) -> None:
        """
        Execute the action against the real frozen M4 retriever.
        """

        if not current_action.query:
            raise ValueError(
                "RETRIEVE action has no query."
            )

        current_state.status = AgentStatus.RETRIEVING

        results = hybrid_retriever.retrieve(
            query=current_action.query,
            top_k=TOP_K,
        )

        retrieval_results.extend(
            results
        )

    result = action_executor.execute(
        action=action,
        state=state,
        executor=real_m4_executor,
        known_clause_ids=KNOWN_CLAUSE_IDS,
    )

    print()
    print(
        f"Validation status : "
        f"{'VALID' if result.validation.valid else 'INVALID'}"
    )

    print(
        f"Validation code   : "
        f"{result.validation.code.name}"
    )

    print(
        f"Validation reason : "
        f"{result.validation.reason}"
    )

    print(
        f"Execution status  : "
        f"{result.execution_status.value}"
    )

    print(
        f"Executed          : "
        f"{result.executed}"
    )

    print(
        f"Terminal          : "
        f"{result.terminal}"
    )

    # ------------------------------------------------------------------
    # Real M4 retrieval results
    # ------------------------------------------------------------------

    print()
    print("=" * 72)
    print("[4] REAL M4 RETRIEVAL RESULT")
    print("=" * 72)

    if not result.executed:
        print(
            "M4 was NOT executed because the action "
            "failed deterministic validation."
        )

    elif result.execution_status == ExecutionStatus.FAILED:
        print(
            "M4 execution failed:"
        )
        print(
            f"  {result.execution_error}"
        )

    else:
        print(
            f"Results returned : "
            f"{len(retrieval_results)}"
        )

        for index, retrieval_result in enumerate(
            retrieval_results,
            start=1,
        ):
            clause_id = getattr(
                retrieval_result,
                "clause_id",
                None,
            )

            unit_type = getattr(
                retrieval_result,
                "unit_type",
                None,
            )

            score = getattr(
                retrieval_result,
                "final_score",
                None,
            )

            text = getattr(
                retrieval_result,
                "text",
                "",
            )

            clean_text = (
                text[:400]
                .replace("\n", " ")
                .strip()
            )

            print()
            print(
                f"{index:02d}. "
                f"clause={clause_id!r} "
                f"type={unit_type!r} "
                f"score={score!r}"
            )

            print(
                f"    {clean_text}"
            )

    # ------------------------------------------------------------------
    # Action history
    # ------------------------------------------------------------------

    print()
    print("=" * 72)
    print("[5] ACTION HISTORY")
    print("=" * 72)

    for index, entry in enumerate(
        state.action_history,
        start=1,
    ):
        print()
        print(
            f"Action #{index}"
        )

        print(
            f"  action_id          : "
            f"{entry.action_id}"
        )

        print(
            f"  iteration          : "
            f"{entry.iteration}"
        )

        print(
            f"  action_type        : "
            f"{entry.action_type}"
        )

        print(
            f"  reason             : "
            f"{entry.reason}"
        )

        # ActionExecutor stores these history fields as their
        # string enum values ("VALID", "executed", etc.).
        print(
            f"  validation_status  : "
            f"{entry.validation_status}"
        )

        print(
            f"  execution_status   : "
            f"{entry.execution_status}"
        )

        print(
            f"  validation_error   : "
            f"{entry.validation_error}"
        )

        print(
            f"  execution_error    : "
            f"{entry.execution_error}"
        )

    # ------------------------------------------------------------------
    # Final state
    # ------------------------------------------------------------------

    print()
    print("=" * 72)
    print("[6] FINAL STATE")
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
        f"Action history     : "
        f"{len(state.action_history)}"
    )

    print(
        f"Retrieved context  : "
        f"{len(state.retrieved_context)}"
    )

    print()
    print("=" * 72)
    print("LIVE-001 COMPLETE")
    print("=" * 72)


if __name__ == "__main__":
    main()