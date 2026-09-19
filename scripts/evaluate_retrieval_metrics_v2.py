"""
M4.3.3 — Evaluate retrieval using the formalized metric semantics.

Usage:

    python scripts/evaluate_retrieval_metrics_v2.py

The lexical retriever itself is unchanged from M4.3.2. This script changes
only the evaluation protocol so that one retrieval unit cannot contribute
multiple independent precision observations through section ancestry.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent

RETRIEVAL_DIR = PROJECT_ROOT / "retrieval"
EVALUATION_DIR = PROJECT_ROOT / "evaluation"
DATA_DIR = PROJECT_ROOT / "data"
KNOWLEDGE_BASE_DIR = DATA_DIR / "knowledge_base"
BENCHMARK_DIR = DATA_DIR / "benchmarks"

RETRIEVAL_UNITS_PATH = KNOWLEDGE_BASE_DIR / "retrieval_units_v1.json"
GOLD_PATH = BENCHMARK_DIR / "retrieval_gold_v1.json"

sys.path.insert(0, str(RETRIEVAL_DIR))
sys.path.insert(0, str(EVALUATION_DIR))

from lexical_retriever import LexicalRetriever
from retrieval_metrics import (
    K_VALUES,
    evaluate_query,
    aggregate_results,
    evaluate_by_dimension,
)


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def print_metric_table(
    title: str,
    metrics: dict[str, float],
) -> None:
    print()
    print(title)
    print("-" * 72)

    preferred = [
        *[f"recall@{k}" for k in K_VALUES],
        *[f"precision@{k}" for k in K_VALUES],
        *[f"direct_recall@{k}" for k in K_VALUES],
        *[f"direct_precision@{k}" for k in K_VALUES],
        *[f"context_recall@{k}" for k in K_VALUES],
        "mrr",
        "direct_mrr",
    ]

    for metric in preferred:
        if metric in metrics:
            print(f"{metric:<22}: {metrics[metric]:.4f}")


def print_dimension_table(
    title: str,
    dimension_results: dict[str, dict[str, float]],
) -> None:
    print()
    print(title)
    print("-" * 72)

    header = (
        f"{'Group':<22}"
        f"{'R@1':>8}"
        f"{'R@3':>8}"
        f"{'R@5':>8}"
        f"{'R@10':>8}"
        f"{'P@10':>8}"
        f"{'D-R@10':>10}"
        f"{'MRR':>8}"
    )

    print(header)

    for group, metrics in dimension_results.items():
        print(
            f"{group:<22}"
            f"{metrics.get('recall@1', 0.0):>8.4f}"
            f"{metrics.get('recall@3', 0.0):>8.4f}"
            f"{metrics.get('recall@5', 0.0):>8.4f}"
            f"{metrics.get('recall@10', 0.0):>8.4f}"
            f"{metrics.get('precision@10', 0.0):>8.4f}"
            f"{metrics.get('direct_recall@10', 0.0):>10.4f}"
            f"{metrics.get('mrr', 0.0):>8.4f}"
        )


def main() -> None:
    print("=" * 72)
    print("M4.3.3 — Formal Retrieval Evaluation")
    print("=" * 72)

    retrieval_data = load_json(RETRIEVAL_UNITS_PATH)
    gold_data = load_json(GOLD_PATH)

    retrieval_units = retrieval_data["items"]
    gold_queries = gold_data["queries"]

    print(f"Retrieval units loaded : {len(retrieval_units)}")
    print(f"Gold queries loaded    : {len(gold_queries)}")

    retriever = LexicalRetriever(retrieval_units)

    print(f"Vocabulary size        : {retriever.vocabulary_size}")
    print(f"Indexed documents      : {retriever.document_count}")

    query_results = []

    for query_record in gold_queries:
        results = retriever.retrieve(
            query=query_record["query"],
            top_k=max(K_VALUES),
        )

        query_results.append(
            evaluate_query(
                results=results,
                query_record=query_record,
            )
        )

    overall = aggregate_results(query_results)

    print_metric_table(
        "Overall metrics — formalized evaluation",
        overall,
    )

    by_type = evaluate_by_dimension(
        query_results,
        "query_type",
    )

    print_dimension_table(
        "Metrics by query type",
        by_type,
    )

    by_difficulty = evaluate_by_dimension(
        query_results,
        "difficulty",
    )

    print_dimension_table(
        "Metrics by difficulty",
        by_difficulty,
    )

    print()
    print("Evaluation protocol:")
    print("  Primary recall     = direct + contextual required-target coverage")
    print("  Primary precision  = relevant retrieval units / retrieved units")
    print("  Direct recall      = exact required-target coverage only")
    print("  Direct precision   = exact required-target relevance only")
    print("  Context recall     = section/ancestry coverage")
    print("  MRR                = first primary required-target hit")
    print("  Supporting targets = reported, never primary relevance")
    print()
    print("M4.3.3 evaluation complete.")
    print("=" * 72)


if __name__ == "__main__":
    main()
