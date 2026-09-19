from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from evaluation.relationship_expansion_metrics import (
    aggregate_expansion_results,
    evaluate_expansion_query,
)
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.lexical_retriever import LexicalRetriever
from retrieval.relationship_expander import RelationshipExpander
from retrieval.semantic_retriever import SemanticRetriever


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RETRIEVAL_UNITS_PATH = (
    PROJECT_ROOT
    / "data"
    / "knowledge_base"
    / "retrieval_units_v1.json"
)

GOLD_PATH = (
    PROJECT_ROOT
    / "data"
    / "benchmarks"
    / "retrieval_gold_v1.json"
)

EMBEDDING_PATH = (
    PROJECT_ROOT
    / "data"
    / "embeddings"
    / "semantic_all-MiniLM-L6-v2_v1.npz"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "benchmarks"
    / "relationship_expansion_results_v1.json"
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

LEXICAL_WEIGHT = 0.35
SEMANTIC_WEIGHT = 0.35
STRUCTURAL_WEIGHT = 0.30

CANDIDATE_K = 50
ANCHOR_K = 5

EVALUATION_K = [1, 3, 5, 10]


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_retrieval_units() -> list[dict]:
    data = load_json(RETRIEVAL_UNITS_PATH)

    if isinstance(data, dict):
        items = data.get("items")

        if not isinstance(items, list):
            raise ValueError(
                "Retrieval-unit artifact is a dictionary but does not "
                "contain an 'items' list."
            )

        return items

    if isinstance(data, list):
        return data

    raise ValueError(
        "Unsupported retrieval-unit artifact format."
    )


def load_gold_queries() -> list[dict]:
    data = load_json(GOLD_PATH)

    if isinstance(data, dict):
        queries = data.get("queries")

        if not isinstance(queries, list):
            raise ValueError(
                "Gold benchmark does not contain a 'queries' list."
            )

        return queries

    if isinstance(data, list):
        return data

    raise ValueError(
        "Unsupported gold benchmark format."
    )


def load_embeddings() -> np.ndarray:
    if not EMBEDDING_PATH.exists():
        raise FileNotFoundError(
            "Semantic embedding cache was not found:\n"
            f"  {EMBEDDING_PATH}\n\n"
            "Run the frozen semantic benchmark first so the cached "
            "all-MiniLM-L6-v2 embeddings exist."
        )

    data = np.load(EMBEDDING_PATH)

    if "embeddings" not in data:
        raise ValueError(
            "Embedding cache does not contain an 'embeddings' array."
        )

    return np.asarray(
        data["embeddings"],
        dtype=np.float32,
    )


def build_hybrid_retriever(
    retrieval_units: list[dict],
    embeddings: np.ndarray,
) -> HybridRetriever:
    """
    Construct the exact frozen M4.5 hybrid configuration.

    M4.5 configuration:

        lexical weight    = 0.35
        semantic weight   = 0.35
        structural weight = 0.30

        candidate_k = 50
        anchor_k    = 5
    """

    lexical_retriever = LexicalRetriever(
        retrieval_units
    )

    semantic_retriever = SemanticRetriever(
        retrieval_units,
        model_name=MODEL_NAME,
        embeddings=embeddings,
    )

    return HybridRetriever(
        retrieval_units,
        lexical_retriever,
        semantic_retriever,
        lexical_weight=LEXICAL_WEIGHT,
        semantic_weight=SEMANTIC_WEIGHT,
        structural_weight=STRUCTURAL_WEIGHT,
        candidate_k=CANDIDATE_K,
        anchor_k=ANCHOR_K,
    )


def serialize_query_result(
    result,
) -> dict:
    return {
        "query_id": result.query_id,
        "baseline_primary_recall": result.baseline_primary_recall,
        "expanded_primary_recall": result.expanded_primary_recall,
        "baseline_direct_recall": result.baseline_direct_recall,
        "expanded_direct_recall": result.expanded_direct_recall,
        "baseline_context_recall": result.baseline_context_recall,
        "expanded_context_recall": result.expanded_context_recall,
        "baseline_mrr": result.baseline_mrr,
        "expanded_mrr": result.expanded_mrr,
        "baseline_result_count": result.baseline_result_count,
        "expanded_result_count": result.expanded_result_count,
        "added_result_count": result.added_result_count,
        "required_target_count": result.required_target_count,
        "status": result.status,
    }


def evaluate_for_k(
    hybrid_retriever: HybridRetriever,
    expander: RelationshipExpander,
    gold_queries: list[dict],
    k: int,
) -> tuple[list[Any], dict]:
    query_results = []

    for query_record in gold_queries:
        query = query_record.get("query")

        if not isinstance(query, str) or not query.strip():
            raise ValueError(
                f"Query {query_record.get('query_id')} has no valid query."
            )

        baseline = hybrid_retriever.retrieve(
            query,
            top_k=k,
        )

        # Only the baseline hybrid results are anchors.
        #
        # The gold benchmark is never passed into the expander.
        expanded = expander.expand(
            baseline,
            top_k=k,
        )

        result = evaluate_expansion_query(
            list(baseline),
            list(expanded),
            query_record,
        )

        query_results.append(result)

    aggregate = aggregate_expansion_results(
        query_results
    )

    return query_results, aggregate


def print_aggregate(
    k: int,
    aggregate: dict,
) -> None:
    print()
    print(f"Relationship expansion evaluation — K={k}")
    print("-" * 72)

    print(
        f"Primary Recall      : "
        f"{aggregate['baseline_primary_recall']:.4f}"
        f"  →  "
        f"{aggregate['expanded_primary_recall']:.4f}"
    )

    print(
        f"Direct Recall       : "
        f"{aggregate['baseline_direct_recall']:.4f}"
        f"  →  "
        f"{aggregate['expanded_direct_recall']:.4f}"
    )

    print(
        f"Context Recall      : "
        f"{aggregate['baseline_context_recall']:.4f}"
        f"  →  "
        f"{aggregate['expanded_context_recall']:.4f}"
    )

    print(
        f"MRR                 : "
        f"{aggregate['baseline_mrr']:.4f}"
        f"  →  "
        f"{aggregate['expanded_mrr']:.4f}"
    )

    print(
        f"Avg result count    : "
        f"{aggregate['average_baseline_result_count']:.2f}"
        f"  →  "
        f"{aggregate['average_expanded_result_count']:.2f}"
    )

    print(
        f"Avg added units     : "
        f"{aggregate['average_added_result_count']:.2f}"
    )

    print()
    print(
        f"Improved queries    : {aggregate['improved_queries']}"
    )
    print(
        f"Unchanged queries   : {aggregate['unchanged_queries']}"
    )
    print(
        f"Degraded queries    : {aggregate['degraded_queries']}"
    )


def main() -> int:
    print("Loading retrieval units...")
    retrieval_units = load_retrieval_units()

    print(
        f"Retrieval units loaded : {len(retrieval_units)}"
    )

    print("Loading gold benchmark...")
    gold_queries = load_gold_queries()

    print(
        f"Gold queries loaded    : {len(gold_queries)}"
    )

    print("Loading cached embeddings...")
    embeddings = load_embeddings()

    print(
        "Embedding matrix      : "
        f"{embeddings.shape}"
    )

    if embeddings.shape[0] != len(retrieval_units):
        raise ValueError(
            "Embedding count does not match retrieval-unit count: "
            f"{embeddings.shape[0]} != {len(retrieval_units)}"
        )

    print("Building frozen hybrid retriever...")

    hybrid_retriever = build_hybrid_retriever(
        retrieval_units,
        embeddings,
    )

    print("Building relationship expander...")

    expander = RelationshipExpander(
        retrieval_units
    )

    print()
    print("Configuration")
    print("-" * 72)
    print(
        f"Semantic model        : {MODEL_NAME}"
    )
    print(
        f"Lexical weight        : {LEXICAL_WEIGHT}"
    )
    print(
        f"Semantic weight       : {SEMANTIC_WEIGHT}"
    )
    print(
        f"Structural weight     : {STRUCTURAL_WEIGHT}"
    )
    print(
        f"Candidate K           : {CANDIDATE_K}"
    )
    print(
        f"Anchor K              : {ANCHOR_K}"
    )
    print(
        f"Evaluation K          : {EVALUATION_K}"
    )

    all_results: dict[str, Any] = {
        "benchmark": (
            "OIML R 76-1:2006 Relationship Expansion Evaluation"
        ),
        "benchmark_version": "v1",
        "document": "OIML R 76-1:2006",
        "methodology": {
            "baseline": "Frozen M4.5 Hybrid Retrieval",
            "expansion": (
                "One-hop relationship/context expansion from "
                "hybrid retrieval anchors"
            ),
            "relationships": [
                "section_context",
                "parent",
                "previous_sibling",
                "next_sibling",
            ],
            "gold_targets_used_for_expansion": False,
            "recursive_expansion": False,
            "cross_reference_expansion": False,
        },
        "configuration": {
            "semantic_model": MODEL_NAME,
            "lexical_weight": LEXICAL_WEIGHT,
            "semantic_weight": SEMANTIC_WEIGHT,
            "structural_weight": STRUCTURAL_WEIGHT,
            "candidate_k": CANDIDATE_K,
            "anchor_k": ANCHOR_K,
            "evaluation_k": EVALUATION_K,
        },
        "results": {},
    }

    for k in EVALUATION_K:
        query_results, aggregate = evaluate_for_k(
            hybrid_retriever,
            expander,
            gold_queries,
            k,
        )

        print_aggregate(
            k,
            aggregate,
        )

        all_results["results"][str(k)] = {
            "aggregate": aggregate,
            "queries": [
                serialize_query_result(result)
                for result in query_results
            ],
        }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            all_results,
            handle,
            indent=2,
            ensure_ascii=False,
        )

    print()
    print("=" * 72)
    print("RESULTS WRITTEN:")
    print(
        OUTPUT_PATH.relative_to(PROJECT_ROOT)
    )
    print("=" * 72)

    return 0


if __name__ == "__main__":
    sys.exit(main())