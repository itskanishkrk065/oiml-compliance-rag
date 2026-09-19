"""
M4.3.2 — Evaluate the deterministic lexical retrieval baseline.

Usage:

    python scripts/evaluate_lexical_baseline.py

The script evaluates the lexical retriever against the frozen
OIML R 76-1:2006 gold retrieval benchmark.

Metrics:
    Recall@1
    Recall@3
    Recall@5
    Recall@10
    Precision@1
    Precision@3
    Precision@5
    Precision@10
    MRR

Important:
- Gold annotations are regulatory targets.
- Retrieval units are mapped to regulatory targets through their
  clause_id / requirement_id / section_context / section_ancestors.
- Supporting targets are NOT counted as required targets.
- This is a retrieval experiment, not compliance reasoning.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent

RETRIEVAL_DIR = PROJECT_ROOT / "retrieval"
DATA_DIR = PROJECT_ROOT / "data"
KNOWLEDGE_BASE_DIR = DATA_DIR / "knowledge_base"
BENCHMARK_DIR = DATA_DIR / "benchmarks"

RETRIEVAL_UNITS_PATH = (
    KNOWLEDGE_BASE_DIR / "retrieval_units_v1.json"
)

GOLD_PATH = BENCHMARK_DIR / "retrieval_gold_v1.json"

sys.path.insert(0, str(RETRIEVAL_DIR))

from lexical_retriever import LexicalRetriever


K_VALUES = (1, 3, 5, 10)


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def normalize_targets(values: Any) -> set[str]:
    if values is None:
        return set()

    if not isinstance(values, list):
        raise ValueError(
            f"Gold target field must be a list, got {type(values).__name__}."
        )

    return {
        str(value).strip()
        for value in values
        if str(value).strip()
    }


def result_target_sets(
    retriever: LexicalRetriever,
    query: str,
    max_k: int,
) -> list[set[str]]:
    results = retriever.retrieve(
        query=query,
        top_k=max_k,
    )

    return [
        retriever.result_targets(result)
        for result in results
    ]


def retrieved_targets_at_k(
    target_sets: list[set[str]],
    k: int,
) -> set[str]:
    targets: set[str] = set()

    for result_targets in target_sets[:k]:
        targets.update(result_targets)

    return targets


def recall_at_k(
    required_targets: set[str],
    retrieved_targets: set[str],
) -> float:
    if not required_targets:
        return 0.0

    return len(required_targets & retrieved_targets) / len(
        required_targets
    )


def precision_at_k(
    required_targets: set[str],
    retrieved_targets: set[str],
) -> float:
    if not retrieved_targets:
        return 0.0

    return len(required_targets & retrieved_targets) / len(
        retrieved_targets
    )


def reciprocal_rank(
    required_targets: set[str],
    ranked_target_sets: list[set[str]],
) -> float:
    """
    MRR uses the rank of the first result that contains at least
    one required target.

    This is appropriate for multi-target regulatory queries because
    a query may legitimately require multiple clauses.
    """
    if not required_targets:
        return 0.0

    for rank, target_set in enumerate(
        ranked_target_sets,
        start=1,
    ):
        if required_targets & target_set:
            return 1.0 / rank

    return 0.0


def evaluate_query(
    retriever: LexicalRetriever,
    query_record: dict[str, Any],
) -> dict[str, Any]:
    query = query_record["query"]

    required_targets = normalize_targets(
        query_record["required_sections"]
    )

    supporting_targets = normalize_targets(
        query_record["supporting_sections"]
    )

    target_sets = result_target_sets(
        retriever,
        query,
        max_k=max(K_VALUES),
    )

    metrics: dict[str, float] = {}

    for k in K_VALUES:
        retrieved = retrieved_targets_at_k(
            target_sets,
            k,
        )

        metrics[f"recall@{k}"] = recall_at_k(
            required_targets,
            retrieved,
        )

        metrics[f"precision@{k}"] = precision_at_k(
            required_targets,
            retrieved,
        )

    metrics["mrr"] = reciprocal_rank(
        required_targets,
        target_sets,
    )

    return {
        "query_id": query_record["query_id"],
        "query": query,
        "query_type": query_record["query_type"],
        "difficulty": query_record["difficulty"],
        "required_targets": sorted(required_targets),
        "supporting_targets": sorted(supporting_targets),
        "metrics": metrics,
    }


def mean(values: list[float]) -> float:
    if not values:
        return 0.0

    return sum(values) / len(values)


def aggregate_results(
    query_results: list[dict[str, Any]],
) -> dict[str, float]:
    metrics = [
        *[
            f"recall@{k}"
            for k in K_VALUES
        ],
        *[
            f"precision@{k}"
            for k in K_VALUES
        ],
        "mrr",
    ]

    return {
        metric: mean(
            [
                result["metrics"][metric]
                for result in query_results
            ]
        )
        for metric in metrics
    }


def evaluate_by_dimension(
    query_results: list[dict[str, Any]],
    dimension: str,
) -> dict[str, dict[str, float]]:
    groups: dict[str, list[dict[str, Any]]] = {}

    for result in query_results:
        value = result[dimension]
        groups.setdefault(value, []).append(result)

    return {
        value: aggregate_results(results)
        for value, results in sorted(groups.items())
    }


def print_metric_table(
    title: str,
    metrics: dict[str, float],
) -> None:
    print()
    print(title)
    print("-" * 72)

    for metric, value in metrics.items():
        print(f"{metric:<15}: {value:.4f}")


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
        f"{'MRR':>8}"
    )

    print(header)

    for group, metrics in dimension_results.items():
        print(
            f"{group:<22}"
            f"{metrics['recall@1']:>8.4f}"
            f"{metrics['recall@3']:>8.4f}"
            f"{metrics['recall@5']:>8.4f}"
            f"{metrics['recall@10']:>8.4f}"
            f"{metrics['mrr']:>8.4f}"
        )


def main() -> None:
    print("=" * 72)
    print("M4.3.2 — Deterministic Lexical Retrieval Baseline")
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

    query_results = [
        evaluate_query(
            retriever,
            query_record,
        )
        for query_record in gold_queries
    ]

    overall = aggregate_results(query_results)

    print_metric_table(
        "Overall baseline metrics",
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
    print("Top-level evaluation complete.")
    print("=" * 72)


if __name__ == "__main__":
    main()