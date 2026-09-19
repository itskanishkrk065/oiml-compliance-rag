"""
M4.4.3 — Semantic Retrieval Benchmark.

Evaluates the semantic retrieval baseline against the frozen
OIML R 76-1:2006 gold retrieval benchmark.

The benchmark is intentionally identical to M4.3.3 so that
lexical and semantic retrieval can be compared fairly.

Embedding model:
    sentence-transformers/all-MiniLM-L6-v2

Embedding dimension:
    384

The corpus embedding matrix is cached locally so repeated benchmark
runs do not recompute embeddings.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent

RETRIEVAL_DIR = PROJECT_ROOT / "retrieval"
EVALUATION_DIR = PROJECT_ROOT / "evaluation"
DATA_DIR = PROJECT_ROOT / "data"
KNOWLEDGE_BASE_DIR = DATA_DIR / "knowledge_base"
BENCHMARK_DIR = DATA_DIR / "benchmarks"
EMBEDDING_DIR = DATA_DIR / "embeddings"

RETRIEVAL_UNITS_PATH = (
    KNOWLEDGE_BASE_DIR / "retrieval_units_v1.json"
)

GOLD_PATH = (
    BENCHMARK_DIR / "retrieval_gold_v1.json"
)

CACHE_PATH = (
    EMBEDDING_DIR
    / "semantic_all-MiniLM-L6-v2_v1.npz"
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384

K_VALUES = (1, 3, 5, 10)


sys.path.insert(0, str(RETRIEVAL_DIR))
sys.path.insert(0, str(EVALUATION_DIR))


from semantic_retriever import SemanticRetriever
from retrieval_metrics import (
    evaluate_query,
    aggregate_results,
    evaluate_by_dimension,
)


def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON object from disk."""
    if not path.exists():
        raise FileNotFoundError(
            f"File not found: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as handle:
        return json.load(handle)


def retrieval_units_fingerprint(
    retrieval_units: list[dict[str, Any]],
) -> str:
    """
    Generate a stable fingerprint of the retrieval corpus.

    The fingerprint depends on:
    - retrieval ID
    - retrieval text

    If either changes, the embedding cache becomes invalid.
    """
    digest = hashlib.sha256()

    for unit in retrieval_units:
        retrieval_id = str(
            unit.get("retrieval_id", "")
        )

        retrieval_text = str(
            unit.get("retrieval_text", "")
        )

        digest.update(
            retrieval_id.encode("utf-8")
        )
        digest.update(b"\0")
        digest.update(
            retrieval_text.encode("utf-8")
        )
        digest.update(b"\0")

    return digest.hexdigest()


def build_embeddings(
    retrieval_units: list[dict[str, Any]],
) -> tuple[np.ndarray, str]:
    """
    Build corpus embeddings using the semantic retriever's model.

    The returned matrix is normalized and therefore directly usable
    for cosine-similarity retrieval.
    """
    print()
    print("Building semantic embedding cache...")
    print(f"Model                  : {MODEL_NAME}")
    print(f"Documents              : {len(retrieval_units)}")
    print(f"Expected dimension     : {EMBEDDING_DIMENSION}")

    retriever = SemanticRetriever(
        retrieval_units,
        model_name=MODEL_NAME,
    )

    embeddings = np.asarray(
        retriever.embedding_matrix,
        dtype=np.float32,
    )

    fingerprint = retrieval_units_fingerprint(
        retrieval_units
    )

    return embeddings, fingerprint


def save_cache(
    embeddings: np.ndarray,
    fingerprint: str,
) -> None:
    """Save embeddings and metadata to the local cache."""
    EMBEDDING_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.savez_compressed(
        CACHE_PATH,
        embeddings=embeddings,
        model_name=np.array(MODEL_NAME),
        embedding_dimension=np.array(
            EMBEDDING_DIMENSION,
            dtype=np.int64,
        ),
        corpus_fingerprint=np.array(
            fingerprint
        ),
    )

    print(
        f"Embedding cache saved   : {CACHE_PATH}"
    )


def load_cache(
    retrieval_units: list[dict[str, Any]],
) -> np.ndarray | None:
    """
    Load the cached embedding matrix if it is valid.

    Invalid or stale caches are ignored and rebuilt.
    """
    if not CACHE_PATH.exists():
        return None

    try:
        with np.load(
            CACHE_PATH,
            allow_pickle=False,
        ) as cache:
            embeddings = np.asarray(
                cache["embeddings"],
                dtype=np.float32,
            )

            cached_model = str(
                cache["model_name"].item()
            )

            cached_dimension = int(
                cache["embedding_dimension"].item()
            )

            cached_fingerprint = str(
                cache["corpus_fingerprint"].item()
            )

        current_fingerprint = (
            retrieval_units_fingerprint(
                retrieval_units
            )
        )

        expected_shape = (
            len(retrieval_units),
            EMBEDDING_DIMENSION,
        )

        if cached_model != MODEL_NAME:
            print(
                "Embedding cache model mismatch; "
                "rebuilding."
            )
            return None

        if cached_dimension != EMBEDDING_DIMENSION:
            print(
                "Embedding cache dimension mismatch; "
                "rebuilding."
            )
            return None

        if cached_fingerprint != current_fingerprint:
            print(
                "Embedding cache corpus mismatch; "
                "rebuilding."
            )
            return None

        if embeddings.shape != expected_shape:
            print(
                "Embedding cache shape mismatch; "
                "rebuilding."
            )
            return None

        if not np.isfinite(embeddings).all():
            print(
                "Embedding cache contains non-finite "
                "values; rebuilding."
            )
            return None

        print()
        print("Using cached semantic embeddings.")
        print(
            f"Cache                   : {CACHE_PATH}"
        )
        print(
            f"Matrix shape            : {embeddings.shape}"
        )

        return embeddings

    except (
        OSError,
        KeyError,
        ValueError,
        TypeError,
    ) as exc:
        print(
            "Could not load embedding cache; "
            f"rebuilding. Reason: {exc}"
        )
        return None


def get_embeddings(
    retrieval_units: list[dict[str, Any]],
) -> np.ndarray:
    """Load valid cached embeddings or build them."""
    embeddings = load_cache(
        retrieval_units
    )

    if embeddings is not None:
        return embeddings

    embeddings, fingerprint = build_embeddings(
        retrieval_units
    )

    save_cache(
        embeddings,
        fingerprint,
    )

    return embeddings


def print_metric_table(
    title: str,
    metrics: dict[str, float],
) -> None:
    """Print overall retrieval metrics."""
    print()
    print(title)
    print("-" * 72)

    preferred = [
        *[
            f"recall@{k}"
            for k in K_VALUES
        ],
        *[
            f"precision@{k}"
            for k in K_VALUES
        ],
        *[
            f"direct_recall@{k}"
            for k in K_VALUES
        ],
        *[
            f"direct_precision@{k}"
            for k in K_VALUES
        ],
        *[
            f"context_recall@{k}"
            for k in K_VALUES
        ],
        "mrr",
        "direct_mrr",
    ]

    for metric in preferred:
        if metric in metrics:
            print(
                f"{metric:<22}: "
                f"{metrics[metric]:.4f}"
            )


def print_dimension_table(
    title: str,
    dimension_results: dict[str, dict[str, float]],
) -> None:
    """Print metrics grouped by query dimension."""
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

    for group in sorted(
        dimension_results
    ):
        metrics = dimension_results[group]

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
    print("M4.4.3 — Semantic Retrieval Benchmark")
    print("=" * 72)

    retrieval_data = load_json(
        RETRIEVAL_UNITS_PATH
    )

    gold_data = load_json(
        GOLD_PATH
    )

    retrieval_units = retrieval_data["items"]
    gold_queries = gold_data["queries"]

    print(
        f"Retrieval units loaded : "
        f"{len(retrieval_units)}"
    )

    print(
        f"Gold queries loaded    : "
        f"{len(gold_queries)}"
    )

    embeddings = get_embeddings(
        retrieval_units
    )

    print()
    print(
        f"Embedding matrix       : "
        f"{embeddings.shape}"
    )

    # Load the model for query embeddings.
    # Corpus embeddings come from the validated cache.
    retriever = SemanticRetriever(
        retrieval_units,
        model_name=MODEL_NAME,
        embeddings=embeddings,
    )

    print(
        f"Retriever documents    : "
        f"{retriever.document_count}"
    )

    print(
        f"Embedding dimension    : "
        f"{retriever.embedding_dimension}"
    )

    query_results: list[dict[str, Any]] = []

    print()
    print("Evaluating gold queries...")
    print("-" * 72)

    for index, query_record in enumerate(
        gold_queries,
        start=1,
    ):
        results = retriever.retrieve(
            query=query_record["query"],
            top_k=max(K_VALUES),
        )

        evaluated = evaluate_query(
            results=results,
            query_record=query_record,
        )

        query_results.append(evaluated)

        print(
            f"[{index:02d}/{len(gold_queries):02d}] "
            f"{query_record['query']}"
        )

    overall = aggregate_results(
        query_results
    )

    print_metric_table(
        "Overall semantic retrieval metrics",
        overall,
    )

    by_type = evaluate_by_dimension(
        query_results,
        "query_type",
    )

    print_dimension_table(
        "Semantic metrics by query type",
        by_type,
    )

    by_difficulty = evaluate_by_dimension(
        query_results,
        "difficulty",
    )

    print_dimension_table(
        "Semantic metrics by difficulty",
        by_difficulty,
    )

    print()
    print("Evaluation protocol:")
    print(
        "  Primary recall     = direct + "
        "contextual required-target coverage"
    )
    print(
        "  Primary precision  = relevant retrieval "
        "units / retrieved units"
    )
    print(
        "  Direct recall      = exact required-target "
        "coverage only"
    )
    print(
        "  Direct precision   = exact-target relevance "
        "only"
    )
    print(
        "  Context recall     = section/ancestry "
        "coverage"
    )
    print(
        "  MRR                = first primary "
        "required-target hit"
    )
    print(
        "  Supporting targets = reported, never "
        "primary relevance"
    )

    print()
    print("M4.4.3 semantic benchmark complete.")
    print("=" * 72)


if __name__ == "__main__":
    main()