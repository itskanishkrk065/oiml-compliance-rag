from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Iterable, Mapping

from evaluation.retrieval_metrics import evaluate_query


@dataclass(frozen=True)
class ExpansionQueryResult:
    query_id: str

    baseline_primary_recall: float
    expanded_primary_recall: float

    baseline_direct_recall: float
    expanded_direct_recall: float

    baseline_context_recall: float
    expanded_context_recall: float

    baseline_mrr: float
    expanded_mrr: float

    baseline_result_count: int
    expanded_result_count: int
    added_result_count: int

    required_target_count: int

    status: str


def _get(result: Any, field: str) -> Any:
    """
    Read a field from either a mapping-like result or an object result.
    """
    if isinstance(result, Mapping):
        return result.get(field)

    return getattr(result, field, None)


def _adapt_result_for_frozen_metrics(result: Any) -> Any:
    """
    Adapt mapping-like retrieval results to the attribute-based interface
    expected by evaluation.retrieval_metrics.evaluate_query().

    The frozen retrieval metrics implementation intentionally consumes
    retriever result objects through attributes such as:

        result.retrieval_id
        result.clause_id
        result.requirement_id
        result.section_context
        result.section_ancestors
        result.unit_type

    Unit tests for this module use dictionaries because they are lightweight
    test fixtures. This adapter lets both representations use exactly the
    same frozen evaluation semantics.

    Existing result objects are returned unchanged.
    """
    if not isinstance(result, Mapping):
        return result

    return SimpleNamespace(**dict(result))


def _adapt_results_for_frozen_metrics(
    results: Iterable[Any],
) -> list[Any]:
    """
    Convert mapping-like results into attribute-compatible result objects.
    """
    return [
        _adapt_result_for_frozen_metrics(result)
        for result in results
    ]


def _validate_query_record(
    query_record: Mapping[str, Any],
) -> tuple[list[Any], list[Any]]:
    """
    Validate the frozen gold benchmark fields used by retrieval evaluation.

    The authoritative benchmark schema uses:

        required_sections
        supporting_sections

    These names must not be changed to required_targets/supporting_targets.
    """
    query_id = query_record.get("query_id", "<unknown>")

    required_sections = query_record.get("required_sections")
    supporting_sections = query_record.get("supporting_sections")

    if required_sections is None:
        raise ValueError(
            f"Query {query_id} does not contain 'required_sections'."
        )

    if supporting_sections is None:
        raise ValueError(
            f"Query {query_id} does not contain 'supporting_sections'."
        )

    if not isinstance(required_sections, list):
        raise ValueError(
            f"Query {query_id} 'required_sections' must be a list."
        )

    if not isinstance(supporting_sections, list):
        raise ValueError(
            f"Query {query_id} 'supporting_sections' must be a list."
        )

    if not required_sections:
        raise ValueError(
            f"Query {query_id} contains no required sections."
        )

    return required_sections, supporting_sections


def _metric_at_10(
    metrics: Mapping[str, Any],
    metric_name: str,
) -> float:
    """
    Safely read an @10 metric.

    The frozen evaluator normally provides the requested @K metrics up to
    max_k. Returning 0.0 here is only a defensive fallback for malformed or
    unusually small synthetic fixtures.
    """
    value = metrics.get(f"{metric_name}@10", 0.0)

    return float(value)


def evaluate_expansion_query(
    baseline_results: list[Any],
    expanded_results: list[Any],
    query_record: Mapping[str, Any],
) -> ExpansionQueryResult:
    """
    Compare baseline hybrid retrieval against relationship-expanded context.

    Evaluation semantics are delegated to the frozen M4.3.3
    retrieval_metrics.evaluate_query() implementation.

    Relationship expansion itself is NOT performed here.

    Gold targets are used only for evaluation. They are never supplied to the
    relationship expander.
    """

    required_sections, _ = _validate_query_record(query_record)

    # ------------------------------------------------------------------
    # Adapt lightweight mapping fixtures to the attribute interface
    # expected by the frozen retrieval evaluator.
    # ------------------------------------------------------------------

    adapted_baseline_results = _adapt_results_for_frozen_metrics(
        baseline_results
    )

    adapted_expanded_results = _adapt_results_for_frozen_metrics(
        expanded_results
    )

    # ------------------------------------------------------------------
    # Use the frozen M4.3.3 evaluation implementation.
    #
    # max_k must be at least 10 because this module compares @10 metrics.
    # This does not change the retrieval ranking; it only asks the evaluator
    # to calculate metrics through rank 10.
    # ------------------------------------------------------------------

    baseline_evaluation = evaluate_query(
        results=adapted_baseline_results,
        query_record=dict(query_record),
        max_k=max(
            len(adapted_baseline_results),
            10,
        ),
    )

    expanded_evaluation = evaluate_query(
        results=adapted_expanded_results,
        query_record=dict(query_record),
        max_k=max(
            len(adapted_expanded_results),
            10,
        ),
    )

    baseline_metrics = baseline_evaluation["metrics"]
    expanded_metrics = expanded_evaluation["metrics"]

    # ------------------------------------------------------------------
    # Expansion statistics.
    # ------------------------------------------------------------------

    baseline_ids = {
        _get(result, "retrieval_id")
        for result in baseline_results
    }

    expanded_ids = {
        _get(result, "retrieval_id")
        for result in expanded_results
    }

    # Ignore malformed results without retrieval IDs when determining the
    # number of genuinely added retrieval units.
    baseline_ids.discard(None)
    expanded_ids.discard(None)

    added_ids = expanded_ids - baseline_ids

    # ------------------------------------------------------------------
    # Primary retrieval quality.
    # ------------------------------------------------------------------

    baseline_primary_recall = _metric_at_10(
        baseline_metrics,
        "recall",
    )

    expanded_primary_recall = _metric_at_10(
        expanded_metrics,
        "recall",
    )

    # ------------------------------------------------------------------
    # Determine whether relationship expansion improved the required-target
    # coverage at the evaluation horizon.
    # ------------------------------------------------------------------

    if expanded_primary_recall > baseline_primary_recall:
        status = "improved"
    elif expanded_primary_recall < baseline_primary_recall:
        status = "degraded"
    else:
        status = "unchanged"

    return ExpansionQueryResult(
        query_id=str(
            query_record["query_id"]
        ),

        baseline_primary_recall=baseline_primary_recall,
        expanded_primary_recall=expanded_primary_recall,

        baseline_direct_recall=_metric_at_10(
            baseline_metrics,
            "direct_recall",
        ),
        expanded_direct_recall=_metric_at_10(
            expanded_metrics,
            "direct_recall",
        ),

        baseline_context_recall=_metric_at_10(
            baseline_metrics,
            "context_recall",
        ),
        expanded_context_recall=_metric_at_10(
            expanded_metrics,
            "context_recall",
        ),

        baseline_mrr=float(
            baseline_metrics.get("mrr", 0.0)
        ),
        expanded_mrr=float(
            expanded_metrics.get("mrr", 0.0)
        ),

        baseline_result_count=len(
            baseline_results
        ),
        expanded_result_count=len(
            expanded_results
        ),
        added_result_count=len(
            added_ids
        ),

        required_target_count=len(
            required_sections
        ),

        status=status,
    )


def aggregate_expansion_results(
    results: Iterable[ExpansionQueryResult],
) -> dict[str, float]:
    """
    Macro-average expansion results across benchmark queries.
    """

    rows = list(results)

    if not rows:
        return {
            "query_count": 0,
            "baseline_primary_recall": 0.0,
            "expanded_primary_recall": 0.0,
            "baseline_direct_recall": 0.0,
            "expanded_direct_recall": 0.0,
            "baseline_context_recall": 0.0,
            "expanded_context_recall": 0.0,
            "baseline_mrr": 0.0,
            "expanded_mrr": 0.0,
            "average_baseline_result_count": 0.0,
            "average_expanded_result_count": 0.0,
            "average_added_result_count": 0.0,
            "improved_queries": 0,
            "unchanged_queries": 0,
            "degraded_queries": 0,
        }

    count = len(rows)

    return {
        "query_count": count,

        "baseline_primary_recall": sum(
            row.baseline_primary_recall
            for row in rows
        ) / count,

        "expanded_primary_recall": sum(
            row.expanded_primary_recall
            for row in rows
        ) / count,

        "baseline_direct_recall": sum(
            row.baseline_direct_recall
            for row in rows
        ) / count,

        "expanded_direct_recall": sum(
            row.expanded_direct_recall
            for row in rows
        ) / count,

        "baseline_context_recall": sum(
            row.baseline_context_recall
            for row in rows
        ) / count,

        "expanded_context_recall": sum(
            row.expanded_context_recall
            for row in rows
        ) / count,

        "baseline_mrr": sum(
            row.baseline_mrr
            for row in rows
        ) / count,

        "expanded_mrr": sum(
            row.expanded_mrr
            for row in rows
        ) / count,

        "average_baseline_result_count": sum(
            row.baseline_result_count
            for row in rows
        ) / count,

        "average_expanded_result_count": sum(
            row.expanded_result_count
            for row in rows
        ) / count,

        "average_added_result_count": sum(
            row.added_result_count
            for row in rows
        ) / count,

        "improved_queries": sum(
            row.status == "improved"
            for row in rows
        ),

        "unchanged_queries": sum(
            row.status == "unchanged"
            for row in rows
        ),

        "degraded_queries": sum(
            row.status == "degraded"
            for row in rows
        ),
    }


__all__ = [
    "ExpansionQueryResult",
    "evaluate_expansion_query",
    "aggregate_expansion_results",
]