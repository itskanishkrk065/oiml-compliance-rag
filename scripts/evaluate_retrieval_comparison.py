"""
M4.7 — Consolidated Retrieval Evaluation

Consolidates the frozen M4 retrieval experiments into one reproducible
comparison artifact.

Compared methods:

    1. Lexical retrieval
    2. Semantic retrieval
    3. Hybrid retrieval
    4. Hybrid + relationship expansion

This script only consumes frozen benchmark artifacts. It does not rerun
retrieval, tune parameters, modify gold annotations, or modify retrieval
algorithms.

Output:

    data/benchmarks/retrieval_evaluation_v1.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]

BENCHMARK_DIR = ROOT / "data" / "benchmarks"

HYBRID_RESULTS_PATH = (
    BENCHMARK_DIR / "hybrid_baseline_results_v1.json"
)

EXPANSION_RESULTS_PATH = (
    BENCHMARK_DIR / "relationship_expansion_results_v1.json"
)

OUTPUT_PATH = (
    BENCHMARK_DIR / "retrieval_evaluation_v1.json"
)

K_VALUES = (1, 3, 5, 10)

REQUIRED_METHODS = (
    "lexical",
    "semantic",
    "hybrid",
)

EXPANSION_K_VALUES = (
    "1",
    "3",
    "5",
    "10",
)


# ============================================================================
# Loading
# ============================================================================


def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON object from disk."""
    if not path.exists():
        raise FileNotFoundError(
            f"Required benchmark artifact not found:\n  {path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as handle:
        data = json.load(handle)

    if not isinstance(data, dict):
        raise ValueError(
            f"Expected JSON object in:\n  {path}"
        )

    return data


def load_hybrid_results() -> dict[str, Any]:
    """Load and validate the frozen M4.5 benchmark artifact."""
    data = load_json(
        HYBRID_RESULTS_PATH
    )

    if data.get("benchmark_version") != "v1":
        raise ValueError(
            "Unexpected hybrid benchmark version: "
            f"{data.get('benchmark_version')!r}"
        )

    results = data.get("results")

    if not isinstance(results, dict):
        raise ValueError(
            "Hybrid benchmark does not contain a 'results' object."
        )

    for method in REQUIRED_METHODS:
        if method not in results:
            raise ValueError(
                "Hybrid benchmark is missing method results: "
                f"{method!r}"
            )

        method_result = results[method]

        if not isinstance(method_result, dict):
            raise ValueError(
                f"Results for {method!r} must be a JSON object."
            )

        if "overall" not in method_result:
            raise ValueError(
                f"Results for {method!r} do not contain 'overall'."
            )

    return data


def load_expansion_results() -> dict[str, Any]:
    """Load and validate the frozen M4.6 benchmark artifact."""
    data = load_json(
        EXPANSION_RESULTS_PATH
    )

    if data.get("benchmark_version") != "v1":
        raise ValueError(
            "Unexpected relationship-expansion benchmark version: "
            f"{data.get('benchmark_version')!r}"
        )

    results = data.get("results")

    if not isinstance(results, dict):
        raise ValueError(
            "Relationship-expansion benchmark does not contain "
            "a 'results' object."
        )

    for k in EXPANSION_K_VALUES:
        if k not in results:
            raise ValueError(
                "Relationship-expansion benchmark is missing "
                f"K={k} results."
            )

        entry = results[k]

        if not isinstance(entry, dict):
            raise ValueError(
                f"Relationship-expansion K={k} result must be an object."
            )

        if "aggregate" not in entry:
            raise ValueError(
                f"Relationship-expansion K={k} has no aggregate results."
            )

    return data


# ============================================================================
# Validation
# ============================================================================


def validate_shared_configuration(
    hybrid_data: dict[str, Any],
    expansion_data: dict[str, Any],
) -> None:
    """Verify that frozen retrieval configurations match."""
    hybrid_config = hybrid_data.get(
        "configuration",
        {},
    )

    expansion_config = expansion_data.get(
        "configuration",
        {},
    )

    fields = (
        "semantic_model",
        "lexical_weight",
        "semantic_weight",
        "structural_weight",
        "candidate_k",
        "anchor_k",
    )

    mismatches: list[str] = []

    for field in fields:
        hybrid_value = hybrid_config.get(field)
        expansion_value = expansion_config.get(field)

        if hybrid_value != expansion_value:
            mismatches.append(
                f"{field}: "
                f"hybrid={hybrid_value!r}, "
                f"expansion={expansion_value!r}"
            )

    if mismatches:
        raise ValueError(
            "Frozen retrieval configurations do not match:\n"
            + "\n".join(
                f"  - {item}"
                for item in mismatches
            )
        )


def validate_evaluation_k(
    hybrid_data: dict[str, Any],
    expansion_data: dict[str, Any],
) -> None:
    """Verify that both artifacts cover K=1,3,5,10."""
    hybrid_config = hybrid_data.get(
        "configuration",
        {},
    )

    expansion_config = expansion_data.get(
        "configuration",
        {},
    )

    hybrid_k = tuple(
        hybrid_config.get(
            "evaluation_k",
            [],
        )
    )

    expansion_k = tuple(
        expansion_config.get(
            "evaluation_k",
            [],
        )
    )

    expected = tuple(K_VALUES)

    if hybrid_k != expected:
        raise ValueError(
            "Hybrid benchmark K configuration mismatch:\n"
            f"  expected: {expected}\n"
            f"  actual:   {hybrid_k}"
        )

    if expansion_k != expected:
        raise ValueError(
            "Relationship-expansion benchmark K configuration mismatch:\n"
            f"  expected: {expected}\n"
            f"  actual:   {expansion_k}"
        )


# ============================================================================
# Numeric helpers
# ============================================================================


def metric(
    metrics: dict[str, Any],
    name: str,
) -> float:
    """Read a numeric metric."""
    value = metrics.get(name)

    if not isinstance(value, (int, float)):
        raise ValueError(
            f"Expected numeric metric {name!r}, got {value!r}."
        )

    return float(value)


def delta(
    new_value: float,
    baseline_value: float,
) -> float:
    """Return an absolute metric difference."""
    return new_value - baseline_value


# ============================================================================
# Main lexical / semantic / hybrid comparison
# ============================================================================


def build_overall_comparison(
    hybrid_data: dict[str, Any],
) -> dict[str, Any]:
    """Build the frozen lexical/semantic/hybrid comparison."""
    results = hybrid_data["results"]

    lexical = results["lexical"]["overall"]
    semantic = results["semantic"]["overall"]
    hybrid = results["hybrid"]["overall"]

    comparison: dict[str, Any] = {}

    metrics = [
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

    for name in metrics:
        lexical_value = metric(
            lexical,
            name,
        )

        semantic_value = metric(
            semantic,
            name,
        )

        hybrid_value = metric(
            hybrid,
            name,
        )

        comparison[name] = {
            "lexical": lexical_value,
            "semantic": semantic_value,
            "hybrid": hybrid_value,
            "hybrid_delta_vs_lexical": delta(
                hybrid_value,
                lexical_value,
            ),
            "hybrid_delta_vs_semantic": delta(
                hybrid_value,
                semantic_value,
            ),
        }

    return comparison


# ============================================================================
# Relationship expansion comparison
# ============================================================================


def build_expansion_comparison(
    hybrid_data: dict[str, Any],
    expansion_data: dict[str, Any],
) -> dict[str, Any]:
    """
    Compare frozen hybrid retrieval with relationship-expanded context.
    """
    hybrid_overall = (
        hybrid_data["results"]["hybrid"]["overall"]
    )

    comparison: dict[str, Any] = {}

    for k in K_VALUES:
        k_string = str(k)

        aggregate = expansion_data[
            "results"
        ][
            k_string
        ][
            "aggregate"
        ]

        expanded_primary = metric(
            aggregate,
            "expanded_primary_recall",
        )

        baseline_primary = metric(
            aggregate,
            "baseline_primary_recall",
        )

        expanded_direct = metric(
            aggregate,
            "expanded_direct_recall",
        )

        baseline_direct = metric(
            aggregate,
            "baseline_direct_recall",
        )

        expanded_context = metric(
            aggregate,
            "expanded_context_recall",
        )

        baseline_context = metric(
            aggregate,
            "baseline_context_recall",
        )

        expanded_mrr = metric(
            aggregate,
            "expanded_mrr",
        )

        baseline_mrr = metric(
            aggregate,
            "baseline_mrr",
        )

        expanded_count = metric(
            aggregate,
            "average_expanded_result_count",
        )

        baseline_count = metric(
            aggregate,
            "average_baseline_result_count",
        )

        comparison[k_string] = {
            "primary_recall": {
                "hybrid": baseline_primary,
                "expanded": expanded_primary,
                "delta": delta(
                    expanded_primary,
                    baseline_primary,
                ),
            },

            "direct_recall": {
                "hybrid": baseline_direct,
                "expanded": expanded_direct,
                "delta": delta(
                    expanded_direct,
                    baseline_direct,
                ),
            },

            "context_recall": {
                "hybrid": baseline_context,
                "expanded": expanded_context,
                "delta": delta(
                    expanded_context,
                    baseline_context,
                ),
            },

            "mrr": {
                "hybrid": baseline_mrr,
                "expanded": expanded_mrr,
                "delta": delta(
                    expanded_mrr,
                    baseline_mrr,
                ),
            },

            "average_result_count": {
                "hybrid": baseline_count,
                "expanded": expanded_count,
                "delta": delta(
                    expanded_count,
                    baseline_count,
                ),
            },

            "average_added_units": metric(
                aggregate,
                "average_added_result_count",
            ),

            "improved_queries": int(
                aggregate.get(
                    "improved_queries",
                    0,
                )
            ),

            "unchanged_queries": int(
                aggregate.get(
                    "unchanged_queries",
                    0,
                )
            ),

            "degraded_queries": int(
                aggregate.get(
                    "degraded_queries",
                    0,
                )
            ),
        }

        # The relationship-expansion experiment must reproduce the
        # independently stored hybrid baseline.
        expected_primary = metric(
            hybrid_overall,
            f"recall@{k}",
        )

        if abs(
            expected_primary
            - baseline_primary
        ) > 1e-12:
            raise ValueError(
                f"Hybrid baseline mismatch at K={k}:\n"
                f"  hybrid benchmark    : {expected_primary:.12f}\n"
                f"  expansion benchmark : {baseline_primary:.12f}"
            )

    return comparison


# ============================================================================
# Findings
# ============================================================================


def determine_best_method(
    overall_comparison: dict[str, Any],
    metric_name: str,
) -> str:
    """Return the highest-performing method for a metric."""
    row = overall_comparison[metric_name]

    values = {
        "lexical": row["lexical"],
        "semantic": row["semantic"],
        "hybrid": row["hybrid"],
    }

    return max(
        values,
        key=values.get,
    )


def build_findings(
    overall_comparison: dict[str, Any],
    expansion_comparison: dict[str, Any],
) -> dict[str, Any]:
    """
    Generate descriptive findings from the measured results.

    These findings do not claim statistical significance.
    """
    expansion_r5 = expansion_comparison["5"]
    expansion_r10 = expansion_comparison["10"]

    semantic_recall_at_10 = overall_comparison[
        "recall@10"
    ]["semantic"]

    hybrid_recall_at_10 = overall_comparison[
        "recall@10"
    ]["hybrid"]

    return {
        "best_primary_recall@5": (
            determine_best_method(
                overall_comparison,
                "recall@5",
            )
        ),

        "best_primary_recall@10": (
            determine_best_method(
                overall_comparison,
                "recall@10",
            )
        ),

        "hybrid_primary_recall@3_delta_vs_lexical": (
            overall_comparison[
                "recall@3"
            ][
                "hybrid_delta_vs_lexical"
            ]
        ),

        "hybrid_precision@10_delta_vs_lexical": (
            overall_comparison[
                "precision@10"
            ][
                "hybrid_delta_vs_lexical"
            ]
        ),

        "hybrid_mrr_delta_vs_lexical": (
            overall_comparison[
                "mrr"
            ][
                "hybrid_delta_vs_lexical"
            ]
        ),

        "relationship_expansion_primary_recall@5_delta": (
            expansion_r5[
                "primary_recall"
            ][
                "delta"
            ]
        ),

        "relationship_expansion_direct_recall@5_delta": (
            expansion_r5[
                "direct_recall"
            ][
                "delta"
            ]
        ),

        "relationship_expansion_primary_recall@10_delta": (
            expansion_r10[
                "primary_recall"
            ][
                "delta"
            ]
        ),

        "relationship_expansion_improved_queries@5": (
            expansion_r5[
                "improved_queries"
            ]
        ),

        "relationship_expansion_degraded_queries@5": (
            expansion_r5[
                "degraded_queries"
            ]
        ),

        "semantic_recall@10_exceeds_hybrid": (
            semantic_recall_at_10
            > hybrid_recall_at_10
        ),

        "relationship_expansion_effect_is_budget_sensitive": (
            expansion_r5[
                "primary_recall"
            ][
                "delta"
            ]
            > expansion_r10[
                "primary_recall"
            ][
                "delta"
            ]
        ),
    }


# ============================================================================
# Artifact
# ============================================================================


def build_output(
    hybrid_data: dict[str, Any],
    expansion_data: dict[str, Any],
) -> dict[str, Any]:
    """Build the final M4.7 artifact."""
    validate_shared_configuration(
        hybrid_data,
        expansion_data,
    )

    validate_evaluation_k(
        hybrid_data,
        expansion_data,
    )

    overall_comparison = build_overall_comparison(
        hybrid_data
    )

    expansion_comparison = build_expansion_comparison(
        hybrid_data,
        expansion_data,
    )

    findings = build_findings(
        overall_comparison,
        expansion_comparison,
    )

    configuration = hybrid_data[
        "configuration"
    ]

    return {
        "benchmark": (
            "OIML R 76-1:2006 Consolidated Retrieval Evaluation"
        ),
        "benchmark_version": "v1",
        "document": "OIML R 76-1:2006",

        "purpose": (
            "Consolidate the frozen M4 retrieval experiments into "
            "a reproducible comparison of lexical, semantic, hybrid "
            "and relationship-expanded regulatory retrieval."
        ),

        "evaluation_protocol": {
            "gold_benchmark": (
                "data/benchmarks/retrieval_gold_v1.json"
            ),
            "query_count": 40,
            "evaluation_k": list(K_VALUES),
            "primary_recall": (
                "Required target coverage through direct or "
                "contextual retrieval."
            ),
            "direct_recall": (
                "Exact required-target identity coverage."
            ),
            "context_recall": (
                "Section-context and ancestry coverage."
            ),
            "primary_precision": (
                "Relevant retrieval units divided by retrieved units."
            ),
            "mrr": (
                "Mean reciprocal rank of the first primary "
                "required-target hit."
            ),
            "supporting_targets": (
                "Reported but never counted as required relevance."
            ),
        },

        "frozen_configuration": {
            "semantic_model": configuration[
                "semantic_model"
            ],
            "lexical_weight": configuration[
                "lexical_weight"
            ],
            "semantic_weight": configuration[
                "semantic_weight"
            ],
            "structural_weight": configuration[
                "structural_weight"
            ],
            "candidate_k": configuration[
                "candidate_k"
            ],
            "anchor_k": configuration[
                "anchor_k"
            ],
        },

        "methods": {
            "lexical": {
                "description": (
                    "Deterministic TF-IDF-style cosine retrieval."
                ),
                "source_artifact": (
                    "hybrid_baseline_results_v1.json"
                ),
            },

            "semantic": {
                "description": (
                    "Local SentenceTransformer retrieval using "
                    "sentence-transformers/all-MiniLM-L6-v2."
                ),
                "source_artifact": (
                    "hybrid_baseline_results_v1.json"
                ),
            },

            "hybrid": {
                "description": (
                    "Fixed weighted fusion of lexical, semantic "
                    "and regulatory structural signals."
                ),
                "source_artifact": (
                    "hybrid_baseline_results_v1.json"
                ),
            },

            "hybrid_relationship_expansion": {
                "description": (
                    "One-hop relationship/context expansion applied "
                    "after hybrid retrieval."
                ),
                "relationships": [
                    "section_context",
                    "parent",
                    "previous_sibling",
                    "next_sibling",
                ],
                "recursive_expansion": False,
                "gold_targets_used_for_expansion": False,
                "cross_reference_expansion": False,
                "source_artifact": (
                    "relationship_expansion_results_v1.json"
                ),
            },
        },

        "comparison": {
            "lexical_semantic_hybrid": overall_comparison,
            "hybrid_vs_relationship_expansion": expansion_comparison,
        },

        "findings": findings,

        "source_artifacts": {
            "hybrid_benchmark": (
                "data/benchmarks/hybrid_baseline_results_v1.json"
            ),
            "relationship_expansion_benchmark": (
                "data/benchmarks/"
                "relationship_expansion_results_v1.json"
            ),
        },
    }


def save_output(
    output: dict[str, Any],
) -> None:
    """Write the consolidated artifact."""
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            output,
            handle,
            indent=2,
            ensure_ascii=False,
        )

    print()
    print(
        f"Results written to: {OUTPUT_PATH}"
    )


# ============================================================================
# Console output
# ============================================================================


def print_main_comparison(
    comparison: dict[str, Any],
) -> None:
    """Print lexical/semantic/hybrid comparison."""
    print()
    print("=" * 100)
    print("M4.7 — CONSOLIDATED RETRIEVAL COMPARISON")
    print("=" * 100)

    header = (
        f"{'Metric':<24}"
        f"{'Lexical':>14}"
        f"{'Semantic':>14}"
        f"{'Hybrid':>14}"
        f"{'H-Lex':>12}"
        f"{'H-Sem':>12}"
    )

    print(header)
    print("-" * len(header))

    metrics = [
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
        "context_recall@1",
        "context_recall@3",
        "context_recall@5",
        "context_recall@10",
        "mrr",
        "direct_mrr",
    ]

    for name in metrics:
        row = comparison[name]

        print(
            f"{name:<24}"
            f"{row['lexical']:>14.4f}"
            f"{row['semantic']:>14.4f}"
            f"{row['hybrid']:>14.4f}"
            f"{row['hybrid_delta_vs_lexical']:>12.4f}"
            f"{row['hybrid_delta_vs_semantic']:>12.4f}"
        )


def print_expansion_comparison(
    comparison: dict[str, Any],
) -> None:
    """Print hybrid versus relationship expansion."""
    print()
    print("=" * 100)
    print("RELATIONSHIP EXPANSION COMPARISON")
    print("=" * 100)

    header = (
        f"{'K':<8}"
        f"{'Primary Recall':>24}"
        f"{'Direct Recall':>24}"
        f"{'Context Recall':>24}"
        f"{'MRR':>20}"
        f"{'Added Units':>14}"
    )

    print(header)
    print("-" * len(header))

    for k in K_VALUES:
        row = comparison[str(k)]

        primary = row["primary_recall"]
        direct = row["direct_recall"]
        context = row["context_recall"]
        mrr = row["mrr"]

        print(
            f"{k:<8}"
            f"{primary['hybrid']:.4f} → "
            f"{primary['expanded']:.4f}"
            f"{direct['hybrid']:>10.4f} → "
            f"{direct['expanded']:.4f}"
            f"{context['hybrid']:>10.4f} → "
            f"{context['expanded']:.4f}"
            f"{mrr['hybrid']:>8.4f} → "
            f"{mrr['expanded']:.4f}"
            f"{row['average_added_units']:>14.2f}"
        )

    print()
    print(
        "Positive delta means relationship expansion increased "
        "the corresponding metric."
    )


def print_findings(
    findings: dict[str, Any],
) -> None:
    """Print the measured M4.7 findings."""
    print()
    print("=" * 100)
    print("M4.7 FINDINGS")
    print("=" * 100)

    print(
        "Best primary Recall@5 method : "
        f"{findings['best_primary_recall@5']}"
    )

    print(
        "Best primary Recall@10 method: "
        f"{findings['best_primary_recall@10']}"
    )

    print(
        "Hybrid Recall@3 Δ vs lexical : "
        f"{findings['hybrid_primary_recall@3_delta_vs_lexical']:+.4f}"
    )

    print(
        "Hybrid Precision@10 Δ vs lexical: "
        f"{findings['hybrid_precision@10_delta_vs_lexical']:+.4f}"
    )

    print(
        "Hybrid MRR Δ vs lexical       : "
        f"{findings['hybrid_mrr_delta_vs_lexical']:+.4f}"
    )

    print(
        "Expansion Primary Recall@5 Δ : "
        f"{findings['relationship_expansion_primary_recall@5_delta']:+.4f}"
    )

    print(
        "Expansion Direct Recall@5 Δ  : "
        f"{findings['relationship_expansion_direct_recall@5_delta']:+.4f}"
    )

    print(
        "Expansion Primary Recall@10 Δ: "
        f"{findings['relationship_expansion_primary_recall@10_delta']:+.4f}"
    )

    print(
        "Expansion improved queries @5: "
        f"{findings['relationship_expansion_improved_queries@5']}"
    )

    print(
        "Expansion degraded queries @5: "
        f"{findings['relationship_expansion_degraded_queries@5']}"
    )

    print(
        "Expansion budget-sensitive   : "
        f"{findings['relationship_expansion_effect_is_budget_sensitive']}"
    )


# ============================================================================
# Main
# ============================================================================


def main() -> int:
    print("=" * 100)
    print("M4.7 — CONSOLIDATED RETRIEVAL EVALUATION")
    print("=" * 100)

    print()
    print("Loading frozen hybrid benchmark...")
    hybrid_data = load_hybrid_results()

    print(
        "Hybrid benchmark loaded: "
        f"{HYBRID_RESULTS_PATH.relative_to(ROOT)}"
    )

    print()
    print("Loading frozen relationship-expansion benchmark...")
    expansion_data = load_expansion_results()

    print(
        "Relationship-expansion benchmark loaded: "
        f"{EXPANSION_RESULTS_PATH.relative_to(ROOT)}"
    )

    print()
    print("Validating frozen configurations...")

    validate_shared_configuration(
        hybrid_data,
        expansion_data,
    )

    validate_evaluation_k(
        hybrid_data,
        expansion_data,
    )

    print(
        "Configuration validation: PASS"
    )

    output = build_output(
        hybrid_data,
        expansion_data,
    )

    print_main_comparison(
        output[
            "comparison"
        ][
            "lexical_semantic_hybrid"
        ]
    )

    print_expansion_comparison(
        output[
            "comparison"
        ][
            "hybrid_vs_relationship_expansion"
        ]
    )

    print_findings(
        output["findings"]
    )

    save_output(
        output
    )

    print()
    print("=" * 100)
    print("M4.7 CONSOLIDATED EVALUATION COMPLETE")
    print("=" * 100)

    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )