"""
M4.3.3 — Retrieval evaluation semantics.

This module defines the frozen evaluation protocol for the OIML R 76-1:2006
retrieval benchmark.

Important distinction:
- A retrieval result is one ranked retrieval unit.
- A regulatory target is the gold section/requirement that the query requires.
- Section ancestry provides contextual coverage, but does not create multiple
  independent retrieved results.
- Supporting targets are reported separately and do not count toward primary
  recall/precision.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable


K_VALUES = (1, 3, 5, 10)


@dataclass(frozen=True)
class TargetMatch:
    """Classification of one ranked result against gold targets."""

    rank: int
    retrieval_id: str
    direct_targets: tuple[str, ...]
    contextual_targets: tuple[str, ...]
    required_direct_hits: tuple[str, ...]
    required_context_hits: tuple[str, ...]
    supporting_hits: tuple[str, ...]

    @property
    def is_primary_hit(self) -> bool:
        return bool(
            self.required_direct_hits
            or self.required_context_hits
        )


def normalize_targets(values: Any) -> set[str]:
    """Normalize a gold target list into a clean string set."""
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


def direct_targets_from_result(result: Any) -> set[str]:
    """
    Return targets explicitly represented by the retrieval unit.

    A clause_id and requirement_id are direct regulatory identities.
    section_context is also direct when the retrieval unit is itself a
    section/context unit for that section.

    Ancestors are deliberately excluded here.
    """
    targets: set[str] = set()

    clause_id = getattr(result, "clause_id", None)
    requirement_id = getattr(result, "requirement_id", None)
    section_context = getattr(result, "section_context", None)
    unit_type = getattr(result, "unit_type", None)

    if requirement_id:
        targets.add(str(requirement_id))

    if clause_id:
        targets.add(str(clause_id))

    # A context/procedure/table/note unit directly represents its section
    # context. For an explicit requirement result, section_context is its
    # containing parent and therefore remains contextual.
    if section_context and unit_type != "requirement":
        targets.add(str(section_context))

    return targets


def contextual_targets_from_result(result: Any) -> set[str]:
    """
    Return structural section targets represented by ancestry.

    This includes section_context for explicit requirement units and all
    section ancestors. It is used for context-coverage reporting and does
    not turn one result into multiple precision observations.
    """
    targets: set[str] = set()

    section_context = getattr(result, "section_context", None)
    if section_context:
        targets.add(str(section_context))

    for ancestor in getattr(result, "section_ancestors", ()) or ():
        if ancestor:
            targets.add(str(ancestor))

    return targets


def classify_result(
    result: Any,
    rank: int,
    required_targets: set[str],
    supporting_targets: set[str],
) -> TargetMatch:
    """Classify one ranked retrieval result."""
    direct = direct_targets_from_result(result)
    contextual = contextual_targets_from_result(result)

    required_direct = direct & required_targets
    required_context = (contextual - direct) & required_targets
    supporting = (direct | contextual) & supporting_targets

    return TargetMatch(
        rank=rank,
        retrieval_id=str(getattr(result, "retrieval_id", "")),
        direct_targets=tuple(sorted(direct)),
        contextual_targets=tuple(sorted(contextual)),
        required_direct_hits=tuple(sorted(required_direct)),
        required_context_hits=tuple(sorted(required_context)),
        supporting_hits=tuple(sorted(supporting)),
    )


def classify_ranked_results(
    results: Iterable[Any],
    required_targets: set[str],
    supporting_targets: set[str],
) -> list[TargetMatch]:
    """Classify an ordered retrieval result list."""
    return [
        classify_result(
            result=result,
            rank=rank,
            required_targets=required_targets,
            supporting_targets=supporting_targets,
        )
        for rank, result in enumerate(results, start=1)
    ]


def _required_hits_at_k(
    matches: list[TargetMatch],
    k: int,
) -> set[str]:
    hits: set[str] = set()

    for match in matches[:k]:
        hits.update(match.required_direct_hits)
        hits.update(match.required_context_hits)

    return hits


def _direct_required_hits_at_k(
    matches: list[TargetMatch],
    k: int,
) -> set[str]:
    hits: set[str] = set()

    for match in matches[:k]:
        hits.update(match.required_direct_hits)

    return hits


def recall_at_k(
    required_targets: set[str],
    matches: list[TargetMatch],
    k: int,
) -> float:
    """Primary recall: required targets covered directly or contextually."""
    if not required_targets:
        return 0.0

    hits = _required_hits_at_k(matches, k)
    return len(hits & required_targets) / len(required_targets)


def direct_recall_at_k(
    required_targets: set[str],
    matches: list[TargetMatch],
    k: int,
) -> float:
    """Strict recall: required targets must be directly represented."""
    if not required_targets:
        return 0.0

    hits = _direct_required_hits_at_k(matches, k)
    return len(hits & required_targets) / len(required_targets)


def precision_at_k(
    required_targets: set[str],
    matches: list[TargetMatch],
    k: int,
) -> float:
    """
    Primary precision over ranked retrieval units.

    Each result contributes at most one binary observation:
    relevant or not relevant.

    This prevents a single result with several ancestor IDs from inflating
    or distorting precision.
    """
    if not matches:
        return 0.0

    top_k = matches[:k]

    relevant_count = sum(
        1
        for match in top_k
        if match.is_primary_hit
    )

    return relevant_count / len(top_k)


def direct_precision_at_k(
    required_targets: set[str],
    matches: list[TargetMatch],
    k: int,
) -> float:
    """Strict precision where only direct target representation is relevant."""
    if not matches:
        return 0.0

    top_k = matches[:k]

    relevant_count = sum(
        1
        for match in top_k
        if bool(match.required_direct_hits)
    )

    return relevant_count / len(top_k)


def reciprocal_rank(
    required_targets: set[str],
    matches: list[TargetMatch],
) -> float:
    """
    Reciprocal rank of the first primary required-target hit.

    A contextual hit qualifies because a section-context retrieval can be
    legitimately useful before relationship expansion in later RAG stages.
    """
    if not required_targets:
        return 0.0

    for match in matches:
        if match.is_primary_hit:
            return 1.0 / match.rank

    return 0.0


def direct_reciprocal_rank(
    required_targets: set[str],
    matches: list[TargetMatch],
) -> float:
    """Reciprocal rank using only direct target hits."""
    if not required_targets:
        return 0.0

    for match in matches:
        if match.required_direct_hits:
            return 1.0 / match.rank

    return 0.0


def context_recall_at_k(
    required_targets: set[str],
    matches: list[TargetMatch],
    k: int,
) -> float:
    """
    Context recall.

    Measures whether the required regulatory sections are represented by
    section context or ancestry, independent of whether the exact target
    was directly retrieved.
    """
    if not required_targets:
        return 0.0

    hits: set[str] = set()

    for match in matches[:k]:
        hits.update(match.contextual_targets)

    return len(hits & required_targets) / len(required_targets)


def evaluate_query(
    results: Iterable[Any],
    query_record: dict[str, Any],
    max_k: int = max(K_VALUES),
) -> dict[str, Any]:
    """Evaluate one benchmark query using the frozen metric semantics."""
    if max_k <= 0:
        raise ValueError("max_k must be positive.")

    required_targets = normalize_targets(
        query_record["required_sections"]
    )
    supporting_targets = normalize_targets(
        query_record["supporting_sections"]
    )

    ranked_results = list(results)[:max_k]

    matches = classify_ranked_results(
        results=ranked_results,
        required_targets=required_targets,
        supporting_targets=supporting_targets,
    )

    metrics: dict[str, float] = {}

    for k in K_VALUES:
        metrics[f"recall@{k}"] = recall_at_k(
            required_targets,
            matches,
            k,
        )
        metrics[f"precision@{k}"] = precision_at_k(
            required_targets,
            matches,
            k,
        )
        metrics[f"direct_recall@{k}"] = direct_recall_at_k(
            required_targets,
            matches,
            k,
        )
        metrics[f"direct_precision@{k}"] = direct_precision_at_k(
            required_targets,
            matches,
            k,
        )
        metrics[f"context_recall@{k}"] = context_recall_at_k(
            required_targets,
            matches,
            k,
        )

    metrics["mrr"] = reciprocal_rank(
        required_targets,
        matches,
    )
    metrics["direct_mrr"] = direct_reciprocal_rank(
        required_targets,
        matches,
    )

    return {
        "query_id": query_record["query_id"],
        "query": query_record["query"],
        "query_type": query_record["query_type"],
        "difficulty": query_record["difficulty"],
        "required_targets": sorted(required_targets),
        "supporting_targets": sorted(supporting_targets),
        "metrics": metrics,
        "ranked_matches": [
            {
                "rank": match.rank,
                "retrieval_id": match.retrieval_id,
                "direct_targets": list(match.direct_targets),
                "contextual_targets": list(match.contextual_targets),
                "required_direct_hits": list(match.required_direct_hits),
                "required_context_hits": list(match.required_context_hits),
                "supporting_hits": list(match.supporting_hits),
            }
            for match in matches
        ],
    }


def mean(values: Iterable[float]) -> float:
    values = list(values)

    if not values:
        return 0.0

    return sum(values) / len(values)


def aggregate_results(
    query_results: Iterable[dict[str, Any]],
) -> dict[str, float]:
    """Macro-average metrics across benchmark queries."""
    query_results = list(query_results)

    if not query_results:
        return {}

    metric_names = list(query_results[0]["metrics"].keys())

    return {
        metric: mean(
            result["metrics"][metric]
            for result in query_results
        )
        for metric in metric_names
    }


def evaluate_by_dimension(
    query_results: Iterable[dict[str, Any]],
    dimension: str,
) -> dict[str, dict[str, float]]:
    """Macro-average metrics grouped by query type or difficulty."""
    groups: dict[str, list[dict[str, Any]]] = {}

    for result in query_results:
        value = str(result[dimension])
        groups.setdefault(value, []).append(result)

    return {
        value: aggregate_results(results)
        for value, results in sorted(groups.items())
    }
