"""
M4.5.4 — Hybrid Retrieval Benchmark

Evaluates the frozen hybrid retrieval baseline against the frozen
OIML R 76-1:2006 gold retrieval benchmark.

Methods:
    1. Lexical TF-IDF retrieval
    2. Semantic SentenceTransformer retrieval
    3. Hybrid lexical + semantic + structural retrieval

Frozen evaluation semantics:
    evaluation/retrieval_metrics.py

Important:
    - Does not modify retrieval_units_v1.json.
    - Does not modify retrieval_gold_v1.json.
    - Does not modify retrieval_metrics.py.
    - Uses the same 40-query benchmark as M4.3.3.
    - Uses the same K values: 1, 3, 5, 10.
    - Hybrid weights are fixed before benchmark evaluation.

Usage:
    PYTHONPATH=. python scripts/evaluate_hybrid_baseline.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from retrieval.lexical_retriever import LexicalRetriever
from retrieval.semantic_retriever import SemanticRetriever
from retrieval.hybrid_retriever import HybridRetriever

from evaluation.retrieval_metrics import (
    K_VALUES,
    evaluate_query,
    aggregate_results,
    evaluate_by_dimension,
)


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

GOLD_BENCHMARK_PATH = (
    ROOT
    / "data"
    / "benchmarks"
    / "retrieval_gold_v1.json"
)

EMBEDDINGS_PATH = (
    ROOT
    / "data"
    / "embeddings"
    / "semantic_all-MiniLM-L6-v2_v1.npz"
)

RESULTS_PATH = (
    ROOT
    / "data"
    / "benchmarks"
    / "hybrid_baseline_results_v1.json"
)


# ============================================================================
# Frozen experimental configuration
# ============================================================================

SEMANTIC_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

LEXICAL_WEIGHT = 0.35
SEMANTIC_WEIGHT = 0.35
STRUCTURAL_WEIGHT = 0.30

CANDIDATE_K = 50
ANCHOR_K = 5

MAX_K = max(K_VALUES)


# ============================================================================
# JSON loading
# ============================================================================


def load_json(path: Path) -> Any:
    """Load a UTF-8 JSON file."""
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found:\n  {path}"
        )

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_retrieval_units() -> list[dict[str, Any]]:
    """
    Load retrieval units from the frozen M4.2 artifact.

    retrieval_units_v1.json has this structure:

        {
            "document": "...",
            "source_pdf": "...",
            "builder_version": "...",
            "source_model": {...},
            "retrieval_model": {...},
            "statistics": {...},
            "items": [...]
        }

    The actual retrieval units are stored in "items".
    """
    data = load_json(RETRIEVAL_UNITS_PATH)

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

    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(
                f"Retrieval unit at index {index} must be a JSON object."
            )

    return items


def load_gold_queries() -> list[dict[str, Any]]:
    """
    Load the frozen retrieval gold benchmark.

    Expected structure:

        {
            ...
            "queries": [...]
        }
    """
    data = load_json(GOLD_BENCHMARK_PATH)

    if isinstance(data, dict):
        queries = data.get("queries")
    elif isinstance(data, list):
        queries = data
    else:
        queries = None

    if not isinstance(queries, list):
        raise ValueError(
            "Gold benchmark must contain a 'queries' list."
        )

    if not queries:
        raise ValueError(
            "Gold benchmark contains no queries."
        )

    required_fields = {
        "query_id",
        "query",
        "query_type",
        "difficulty",
        "required_sections",
        "supporting_sections",
    }

    for index, query in enumerate(queries):
        if not isinstance(query, dict):
            raise ValueError(
                f"Gold query at index {index} must be a JSON object."
            )

        missing = required_fields - set(query)

        if missing:
            raise ValueError(
                f"Gold query at index {index} is missing fields: "
                f"{sorted(missing)}"
            )

    return queries


# ============================================================================
# Embedding loading
# ============================================================================


def load_cached_embeddings(
    retrieval_units: list[dict[str, Any]],
) -> np.ndarray:
    """
    Load the frozen semantic embedding cache.

    The semantic retriever itself validates:
        - dimensionality
        - finite values
        - normalization

    This function additionally verifies that the embedding count matches
    the frozen retrieval-unit corpus.
    """
    if not EMBEDDINGS_PATH.exists():
        raise FileNotFoundError(
            "Cached semantic embeddings were not found:\n"
            f"  {EMBEDDINGS_PATH}\n\n"
            "Run the semantic baseline benchmark first."
        )

    with np.load(
        EMBEDDINGS_PATH,
        allow_pickle=False,
    ) as data:

        if "embeddings" not in data:
            raise ValueError(
                "Embedding cache does not contain an 'embeddings' array."
            )

        embeddings = np.asarray(
            data["embeddings"],
            dtype=np.float32,
        )

    if embeddings.ndim != 2:
        raise ValueError(
            "Cached embeddings must be a 2D matrix."
        )

    expected_count = len(retrieval_units)

    if embeddings.shape[0] != expected_count:
        raise ValueError(
            "Embedding count does not match retrieval-unit count.\n"
            f"  retrieval units : {expected_count}\n"
            f"  embeddings      : {embeddings.shape[0]}"
        )

    if embeddings.shape[1] != 384:
        raise ValueError(
            "Unexpected embedding dimension.\n"
            f"  expected : 384\n"
            f"  actual   : {embeddings.shape[1]}"
        )

    if not np.all(np.isfinite(embeddings)):
        raise ValueError(
            "Cached embeddings contain non-finite values."
        )

    return embeddings


# ============================================================================
# Retriever evaluation
# ============================================================================


def evaluate_method(
    retriever: Any,
    gold_queries: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Evaluate a retriever using the frozen M4.3.3 evaluation protocol.

    Each query:
        retriever.retrieve(...)
            ↓
        evaluate_query(...)

    The resulting query-level metrics are then macro-averaged.
    """
    query_results: list[dict[str, Any]] = []

    for query_record in gold_queries:
        query = query_record["query"]

        results = retriever.retrieve(
            query,
            top_k=MAX_K,
        )

        query_result = evaluate_query(
            results=results,
            query_record=query_record,
            max_k=MAX_K,
        )

        query_results.append(query_result)

    return {
        "overall": aggregate_results(query_results),
        "by_query_type": evaluate_by_dimension(
            query_results,
            "query_type",
        ),
        "by_difficulty": evaluate_by_dimension(
            query_results,
            "difficulty",
        ),
        "query_results": query_results,
    }


# ============================================================================
# Formatting helpers
# ============================================================================


OVERALL_METRICS = [
    "recall@1",
    "recall@3",
    "recall@5",
    "recall@10",
    "precision@1",
    "precision@3",
    "precision@5",
    "precision@10",
    "direct_recall@1",
    "direct_recall@3",
    "direct_recall@5",
    "direct_recall@10",
    "direct_precision@1",
    "direct_precision@3",
    "direct_precision@5",
    "direct_precision@10",
    "context_recall@1",
    "context_recall@3",
    "context_recall@5",
    "context_recall@10",
    "mrr",
    "direct_mrr",
]


def print_overall_comparison(
    lexical: dict[str, Any],
    semantic: dict[str, Any],
    hybrid: dict[str, Any],
) -> None:
    """Print overall lexical/semantic/hybrid comparison."""
    print()
    print("=" * 100)
    print("OVERALL RETRIEVAL COMPARISON")
    print("=" * 100)

    header = (
        f"{'Metric':<24}"
        f"{'Lexical':>14}"
        f"{'Semantic':>14}"
        f"{'Hybrid':>14}"
        f"{'Hybrid Δ vs Lex':>18}"
    )

    print(header)
    print("-" * len(header))

    for metric in OVERALL_METRICS:
        lexical_value = lexical["overall"].get(metric)
        semantic_value = semantic["overall"].get(metric)
        hybrid_value = hybrid["overall"].get(metric)

        if not all(
            isinstance(value, (float, int))
            for value in (
                lexical_value,
                semantic_value,
                hybrid_value,
            )
        ):
            continue

        delta = (
            float(hybrid_value)
            - float(lexical_value)
        )

        print(
            f"{metric:<24}"
            f"{float(lexical_value):>14.4f}"
            f"{float(semantic_value):>14.4f}"
            f"{float(hybrid_value):>14.4f}"
            f"{delta:>18.4f}"
        )


def print_grouped_comparison(
    title: str,
    lexical_groups: dict[str, dict[str, float]],
    semantic_groups: dict[str, dict[str, float]],
    hybrid_groups: dict[str, dict[str, float]],
) -> None:
    """Print grouped retrieval metrics."""
    groups = sorted(
        set(lexical_groups)
        | set(semantic_groups)
        | set(hybrid_groups)
    )

    if not groups:
        return

    print()
    print("=" * 100)
    print(title)
    print("=" * 100)

    selected_metrics = [
        "recall@1",
        "recall@3",
        "recall@5",
        "recall@10",
        "precision@10",
        "direct_recall@10",
        "direct_precision@10",
        "mrr",
        "direct_mrr",
    ]

    for group in groups:
        print()
        print(f"[{group}]")

        print(
            f"{'Metric':<24}"
            f"{'Lexical':>14}"
            f"{'Semantic':>14}"
            f"{'Hybrid':>14}"
        )

        print("-" * 66)

        lexical_metrics = lexical_groups.get(group, {})
        semantic_metrics = semantic_groups.get(group, {})
        hybrid_metrics = hybrid_groups.get(group, {})

        for metric in selected_metrics:
            lv = lexical_metrics.get(metric)
            sv = semantic_metrics.get(metric)
            hv = hybrid_metrics.get(metric)

            if not all(
                isinstance(value, (float, int))
                for value in (lv, sv, hv)
            ):
                continue

            print(
                f"{metric:<24}"
                f"{float(lv):>14.4f}"
                f"{float(sv):>14.4f}"
                f"{float(hv):>14.4f}"
            )


def print_hybrid_deltas(
    lexical: dict[str, Any],
    semantic: dict[str, Any],
    hybrid: dict[str, Any],
) -> None:
    """Print hybrid improvement/degradation against both baselines."""
    print()
    print("=" * 100)
    print("HYBRID DELTAS")
    print("=" * 100)

    metrics = [
        "recall@1",
        "recall@3",
        "recall@5",
        "recall@10",
        "precision@1",
        "precision@3",
        "precision@5",
        "precision@10",
        "direct_recall@10",
        "direct_precision@10",
        "context_recall@10",
        "mrr",
        "direct_mrr",
    ]

    for metric in metrics:
        lv = lexical["overall"].get(metric)
        sv = semantic["overall"].get(metric)
        hv = hybrid["overall"].get(metric)

        if not all(
            isinstance(value, (float, int))
            for value in (lv, sv, hv)
        ):
            continue

        delta_lexical = (
            float(hv)
            - float(lv)
        )

        delta_semantic = (
            float(hv)
            - float(sv)
        )

        print(
            f"{metric:<24}"
            f"hybrid-vs-lexical: {delta_lexical:+.4f}    "
            f"hybrid-vs-semantic: {delta_semantic:+.4f}"
        )


# ============================================================================
# JSON serialization
# ============================================================================


def make_json_safe(value: Any) -> Any:
    """Convert NumPy/scalar objects recursively to JSON-safe values."""
    if isinstance(value, dict):
        return {
            str(key): make_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, list):
        return [
            make_json_safe(item)
            for item in value
        ]

    if isinstance(value, tuple):
        return [
            make_json_safe(item)
            for item in value
        ]

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.generic):
        return value.item()

    return value


def save_results(
    lexical_result: dict[str, Any],
    semantic_result: dict[str, Any],
    hybrid_result: dict[str, Any],
    retrieval_units: list[dict[str, Any]],
    gold_queries: list[dict[str, Any]],
) -> None:
    """Save the complete benchmark result artifact."""
    RESULTS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    payload = {
        "benchmark": (
            "OIML R 76-1:2006 Hybrid Retrieval Benchmark"
        ),
        "benchmark_version": "v1",
        "document": "OIML R 76-1:2006",

        "retrieval_unit_count": len(
            retrieval_units
        ),

        "gold_query_count": len(
            gold_queries
        ),

        "configuration": {
            "semantic_model": SEMANTIC_MODEL_NAME,
            "lexical_weight": LEXICAL_WEIGHT,
            "semantic_weight": SEMANTIC_WEIGHT,
            "structural_weight": STRUCTURAL_WEIGHT,
            "candidate_k": CANDIDATE_K,
            "anchor_k": ANCHOR_K,
            "evaluation_k": list(K_VALUES),
        },

        "methodology": {
            "lexical": (
                "Deterministic TF-IDF-style cosine retrieval."
            ),
            "semantic": (
                "Local SentenceTransformer retrieval using "
                "sentence-transformers/all-MiniLM-L6-v2."
            ),
            "hybrid": (
                "Fixed weighted fusion of lexical, semantic, "
                "and relationship-based structural signals."
            ),
            "structural": (
                "Structural relationships are derived from "
                "section context, ancestry, parent/child, "
                "sibling/shared-parent and shared higher-level "
                "ancestor relationships."
            ),
            "evaluation": (
                "Frozen M4.3.3 retrieval evaluation semantics."
            ),
            "tuning": (
                "No benchmark tuning. Hybrid weights, candidate "
                "K and anchor K were fixed before benchmark evaluation."
            ),
        },

        "results": {
            "lexical": make_json_safe(
                lexical_result
            ),
            "semantic": make_json_safe(
                semantic_result
            ),
            "hybrid": make_json_safe(
                hybrid_result
            ),
        },
    }

    with RESULTS_PATH.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            payload,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print()
    print(
        f"Results saved to: {RESULTS_PATH}"
    )


# ============================================================================
# Main
# ============================================================================


def main() -> None:
    print("=" * 86)
    print("M4.5.4 — HYBRID RETRIEVAL BENCHMARK")
    print("=" * 86)

    # ------------------------------------------------------------------------
    # Load frozen artifacts
    # ------------------------------------------------------------------------

    print()
    print("Loading frozen retrieval units...")

    retrieval_units = load_retrieval_units()

    print(
        f"Retrieval units loaded : "
        f"{len(retrieval_units)}"
    )

    print()
    print("Loading frozen gold benchmark...")

    gold_queries = load_gold_queries()

    print(
        f"Gold queries loaded    : "
        f"{len(gold_queries)}"
    )

    print()
    print("Loading cached semantic embeddings...")

    embeddings = load_cached_embeddings(
        retrieval_units
    )

    print(
        f"Embedding matrix       : "
        f"{embeddings.shape}"
    )

    # ------------------------------------------------------------------------
    # Build lexical retriever
    # ------------------------------------------------------------------------

    print()
    print("Building lexical retriever...")

    lexical_retriever = LexicalRetriever(
        retrieval_units
    )

    print(
        f"Lexical documents      : "
        f"{lexical_retriever.document_count}"
    )

    # ------------------------------------------------------------------------
    # Build semantic retriever
    # ------------------------------------------------------------------------

    print()
    print("Building semantic retriever...")

    semantic_retriever = SemanticRetriever(
        retrieval_units,
        model_name=SEMANTIC_MODEL_NAME,
        embeddings=embeddings,
    )

    print(
        f"Semantic documents     : "
        f"{semantic_retriever.document_count}"
    )

    # ------------------------------------------------------------------------
    # Build hybrid retriever
    # ------------------------------------------------------------------------

    print()
    print("Building hybrid retriever...")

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
        f"Hybrid documents       : "
        f"{hybrid_retriever.document_count}"
    )

    # ------------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------------

    print()
    print("Frozen configuration")
    print("-" * 86)
    print(
        f"Semantic model         : "
        f"{SEMANTIC_MODEL_NAME}"
    )
    print(
        f"Lexical weight         : "
        f"{LEXICAL_WEIGHT:.2f}"
    )
    print(
        f"Semantic weight        : "
        f"{SEMANTIC_WEIGHT:.2f}"
    )
    print(
        f"Structural weight      : "
        f"{STRUCTURAL_WEIGHT:.2f}"
    )
    print(
        f"Candidate K            : "
        f"{CANDIDATE_K}"
    )
    print(
        f"Anchor K               : "
        f"{ANCHOR_K}"
    )
    print(
        f"Evaluation K           : "
        f"{list(K_VALUES)}"
    )

    # ------------------------------------------------------------------------
    # Evaluate lexical
    # ------------------------------------------------------------------------

    print()
    print(
        "Evaluating lexical baseline..."
    )

    lexical_result = evaluate_method(
        retriever=lexical_retriever,
        gold_queries=gold_queries,
    )

    # ------------------------------------------------------------------------
    # Evaluate semantic
    # ------------------------------------------------------------------------

    print()
    print(
        "Evaluating semantic baseline..."
    )

    semantic_result = evaluate_method(
        retriever=semantic_retriever,
        gold_queries=gold_queries,
    )

    # ------------------------------------------------------------------------
    # Evaluate hybrid
    # ------------------------------------------------------------------------

    print()
    print(
        "Evaluating hybrid baseline..."
    )

    hybrid_result = evaluate_method(
        retriever=hybrid_retriever,
        gold_queries=gold_queries,
    )

    # ------------------------------------------------------------------------
    # Overall comparison
    # ------------------------------------------------------------------------

    print_overall_comparison(
        lexical=lexical_result,
        semantic=semantic_result,
        hybrid=hybrid_result,
    )

    # ------------------------------------------------------------------------
    # Query-type comparison
    # ------------------------------------------------------------------------

    print_grouped_comparison(
        title="RESULTS BY QUERY TYPE",
        lexical_groups=lexical_result[
            "by_query_type"
        ],
        semantic_groups=semantic_result[
            "by_query_type"
        ],
        hybrid_groups=hybrid_result[
            "by_query_type"
        ],
    )

    # ------------------------------------------------------------------------
    # Difficulty comparison
    # ------------------------------------------------------------------------

    print_grouped_comparison(
        title="RESULTS BY DIFFICULTY",
        lexical_groups=lexical_result[
            "by_difficulty"
        ],
        semantic_groups=semantic_result[
            "by_difficulty"
        ],
        hybrid_groups=hybrid_result[
            "by_difficulty"
        ],
    )

    # ------------------------------------------------------------------------
    # Hybrid deltas
    # ------------------------------------------------------------------------

    print_hybrid_deltas(
        lexical=lexical_result,
        semantic=semantic_result,
        hybrid=hybrid_result,
    )

    # ------------------------------------------------------------------------
    # Save benchmark artifact
    # ------------------------------------------------------------------------

    save_results(
        lexical_result=lexical_result,
        semantic_result=semantic_result,
        hybrid_result=hybrid_result,
        retrieval_units=retrieval_units,
        gold_queries=gold_queries,
    )

    # ------------------------------------------------------------------------
    # Completion
    # ------------------------------------------------------------------------

    print()
    print("=" * 86)
    print("M4.5.4 BENCHMARK COMPLETE")
    print("=" * 86)


if __name__ == "__main__":
    main()