from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping


@dataclass(frozen=True)
class ExpansionRecord:
    """
    Records why a retrieval unit was added during relationship expansion.
    """

    source_retrieval_id: str
    target_retrieval_id: str
    relationship: str
    hop: int = 1


@dataclass
class ExpandedRetrievalResult:
    """
    A retrieval result after relationship/context expansion.

    Original hybrid results retain their original ranking and scores.
    Expanded units receive zero retrieval scores and are marked explicitly
    as expansion results.
    """

    retrieval_id: str
    unit_type: str
    clause_id: str | None
    requirement_id: str | None
    section_context: str | None
    section_ancestors: list[str]

    text: str
    retrieval_text: str
    provenance: Mapping[str, Any]

    final_score: float
    lexical_score: float
    semantic_score: float
    lexical_normalized: float
    semantic_normalized: float
    structural_score: float

    lexical_rank: int | None
    semantic_rank: int | None
    structural_reasons: list[str]

    rank: int
    is_expansion: bool = False
    expansion_score: float = 0.0
    expansion_reasons: list[ExpansionRecord] = field(default_factory=list)


class RelationshipExpander:
    """
    Expand hybrid retrieval results through one-hop regulatory relationships.

    Supported relationships:
        - section_context
        - parent
        - previous_sibling
        - next_sibling

    The expander deliberately does NOT:
        - use gold benchmark targets
        - perform recursive expansion
        - invent cross-clause references
        - run semantic or lexical retrieval
        - modify the original hybrid scores

    Relationship namespaces in the frozen retrieval artifact differ:

        parent / section_context
            -> structural clause IDs such as "3.6.2"

        previous_sibling / next_sibling
            -> source item IDs such as "item_000174"

    Therefore the expander builds both indexes and resolves each namespace
    correctly.
    """

    RELATIONSHIPS = (
        "section_context",
        "parent",
        "previous_sibling",
        "next_sibling",
    )

    def __init__(
        self,
        retrieval_units: Iterable[Mapping[str, Any]],
    ) -> None:
        units = list(retrieval_units)

        self._units_by_id: dict[str, Mapping[str, Any]] = {}
        self._source_item_to_retrieval_id: dict[str, str] = {}
        self._clause_to_retrieval_ids: dict[str, list[str]] = {}

        for unit in units:
            retrieval_id = unit.get("retrieval_id")

            if not retrieval_id:
                raise ValueError(
                    "Every retrieval unit must contain a non-empty "
                    "'retrieval_id'."
                )

            if retrieval_id in self._units_by_id:
                raise ValueError(
                    f"Duplicate retrieval_id detected: {retrieval_id}"
                )

            self._units_by_id[retrieval_id] = unit

            provenance = unit.get("provenance") or {}
            source_item_ids = provenance.get("source_item_ids") or []

            for source_item_id in source_item_ids:
                if source_item_id in self._source_item_to_retrieval_id:
                    existing = self._source_item_to_retrieval_id[
                        source_item_id
                    ]
                    raise ValueError(
                        "Source item ID maps to multiple retrieval units: "
                        f"{source_item_id!r} -> {existing!r}, "
                        f"{retrieval_id!r}"
                    )

                self._source_item_to_retrieval_id[
                    source_item_id
                ] = retrieval_id

            clause_id = unit.get("clause_id")

            if clause_id:
                self._clause_to_retrieval_ids.setdefault(
                    clause_id, []
                ).append(retrieval_id)

    @property
    def document_count(self) -> int:
        return len(self._units_by_id)

    def _resolve_relationship(
        self,
        unit: Mapping[str, Any],
        relationship: str,
    ) -> list[str]:
        """
        Resolve a relationship from one retrieval unit into retrieval IDs.

        The frozen artifact contains two relationship namespaces:

        - structural clause IDs
        - source-item IDs

        Both are resolved here.
        """

        relationships = unit.get("relationships") or {}

        target = relationships.get(relationship)

        if target is None or target == "":
            return []

        targets: list[Any]

        if isinstance(target, list):
            targets = target
        else:
            targets = [target]

        resolved: list[str] = []

        for raw_target in targets:
            if not isinstance(raw_target, str):
                continue

            if relationship in {"previous_sibling", "next_sibling"}:
                retrieval_id = self._source_item_to_retrieval_id.get(
                    raw_target
                )

                if retrieval_id is not None:
                    resolved.append(retrieval_id)

            elif relationship in {"parent", "section_context"}:
                # Structural relationship values refer to structural clause
                # IDs rather than retrieval IDs.
                #
                # A structural clause can have multiple retrieval units
                # because ordinary section/context/table content can exist
                # alongside explicit requirements.
                resolved.extend(
                    self._clause_to_retrieval_ids.get(
                        raw_target,
                        [],
                    )
                )

                # Some relationship values may already be retrieval IDs.
                if raw_target in self._units_by_id:
                    resolved.append(raw_target)

        # Preserve deterministic order while removing duplicates.
        seen: set[str] = set()
        result: list[str] = []

        for retrieval_id in resolved:
            if retrieval_id not in seen:
                seen.add(retrieval_id)
                result.append(retrieval_id)

        return result

    def _direct_relationships(
        self,
        retrieval_id: str,
    ) -> list[tuple[str, str]]:
        """
        Return all valid one-hop relationship targets.

        Ordering is fixed so expansion is deterministic.
        """

        unit = self._units_by_id[retrieval_id]
        results: list[tuple[str, str]] = []

        for relationship in self.RELATIONSHIPS:
            for target_id in self._resolve_relationship(
                unit,
                relationship,
            ):
                if target_id == retrieval_id:
                    continue

                results.append((relationship, target_id))

        return results

    def expand(
        self,
        hybrid_results: Iterable[Any],
        *,
        top_k: int | None = None,
    ) -> list[ExpandedRetrievalResult]:
        """
        Expand the supplied hybrid results by exactly one relationship hop.

        `hybrid_results` may contain HybridResult objects or mapping-like
        records with the same field names.

        The supplied results are treated as anchors.

        Returns:
            Original hybrid results first, followed by newly expanded units.

        Original results retain their exact hybrid scores and ranks.

        Expanded units:
            - have zero lexical/semantic/structural scores
            - have final_score = 0
            - are explicitly marked `is_expansion=True`
            - contain expansion provenance
        """

        anchors = list(hybrid_results)

        if top_k is not None:
            if not isinstance(top_k, int):
                raise TypeError("top_k must be an integer or None.")

            if top_k <= 0:
                raise ValueError("top_k must be greater than zero.")

            anchors = anchors[:top_k]

        if not anchors:
            return []

        anchor_ids: list[str] = []
        anchor_objects: dict[str, Any] = {}

        for result in anchors:
            retrieval_id = self._get(result, "retrieval_id")

            if not retrieval_id:
                raise ValueError(
                    "Every hybrid result must contain a non-empty "
                    "'retrieval_id'."
                )

            if retrieval_id not in self._units_by_id:
                raise ValueError(
                    "Hybrid result references an unknown retrieval unit: "
                    f"{retrieval_id}"
                )

            if retrieval_id not in anchor_objects:
                anchor_ids.append(retrieval_id)
                anchor_objects[retrieval_id] = result

        # Start with the original ranked hybrid results.
        expanded_by_id: dict[str, ExpandedRetrievalResult] = {}

        for result in anchors:
            retrieval_id = self._get(result, "retrieval_id")

            if retrieval_id in expanded_by_id:
                continue

            expanded_by_id[retrieval_id] = self._from_hybrid_result(
                result
            )

        # One-hop expansion only.
        #
        # Crucially, we iterate only over the original anchor IDs.
        # Newly discovered units are NEVER used as anchors.
        expansion_records: dict[str, list[ExpansionRecord]] = {}

        for anchor_id in anchor_ids:
            for relationship, target_id in self._direct_relationships(
                anchor_id
            ):
                # Never duplicate an original hybrid result.
                if target_id in anchor_objects:
                    continue

                record = ExpansionRecord(
                    source_retrieval_id=anchor_id,
                    target_retrieval_id=target_id,
                    relationship=relationship,
                    hop=1,
                )

                expansion_records.setdefault(
                    target_id,
                    [],
                ).append(record)

        # Add expanded units deterministically.
        #
        # The target retrieval ID is used as the final tie-break, ensuring
        # repeated executions produce identical output.
        for target_id in sorted(expansion_records):
            if target_id in expanded_by_id:
                continue

            target_unit = self._units_by_id[target_id]
            records = sorted(
                expansion_records[target_id],
                key=lambda record: (
                    anchor_ids.index(record.source_retrieval_id),
                    self.RELATIONSHIPS.index(record.relationship),
                    record.target_retrieval_id,
                ),
            )

            expanded_by_id[target_id] = self._from_unit(
                target_unit,
                expansion_records=records,
            )

        # Preserve original hybrid ranking exactly.
        original_results = [
            expanded_by_id[retrieval_id]
            for retrieval_id in anchor_ids
        ]

        # Expanded results are ordered deterministically by:
        #   1. strongest relationship priority
        #   2. originating anchor rank
        #   3. retrieval ID
        expansion_results = [
            result
            for retrieval_id, result in expanded_by_id.items()
            if retrieval_id not in anchor_objects
        ]

        relationship_priority = {
            "section_context": 0,
            "parent": 1,
            "previous_sibling": 2,
            "next_sibling": 3,
        }

        def expansion_sort_key(
            result: ExpandedRetrievalResult,
        ) -> tuple[int, int, str]:
            best_record = min(
                result.expansion_reasons,
                key=lambda record: (
                    anchor_ids.index(record.source_retrieval_id),
                    relationship_priority[record.relationship],
                    record.target_retrieval_id,
                ),
            )

            return (
                relationship_priority[best_record.relationship],
                anchor_ids.index(best_record.source_retrieval_id),
                result.retrieval_id,
            )

        expansion_results.sort(key=expansion_sort_key)

        # Assign a deterministic overall rank.
        final_results = original_results + expansion_results

        for index, result in enumerate(final_results, start=1):
            result.rank = index

        return final_results

    @staticmethod
    def _get(result: Any, field_name: str) -> Any:
        if isinstance(result, Mapping):
            return result.get(field_name)

        return getattr(result, field_name, None)

    def _from_hybrid_result(
        self,
        result: Any,
    ) -> ExpandedRetrievalResult:
        return ExpandedRetrievalResult(
            retrieval_id=self._get(result, "retrieval_id"),
            unit_type=self._get(result, "unit_type") or "",
            clause_id=self._get(result, "clause_id"),
            requirement_id=self._get(result, "requirement_id"),
            section_context=self._get(result, "section_context"),
            section_ancestors=list(
                self._get(result, "section_ancestors") or []
            ),
            text=self._get(result, "text") or "",
            retrieval_text=self._get(result, "retrieval_text") or "",
            provenance=self._get(result, "provenance") or {},
            final_score=float(self._get(result, "final_score") or 0.0),
            lexical_score=float(
                self._get(result, "lexical_score") or 0.0
            ),
            semantic_score=float(
                self._get(result, "semantic_score") or 0.0
            ),
            lexical_normalized=float(
                self._get(result, "lexical_normalized") or 0.0
            ),
            semantic_normalized=float(
                self._get(result, "semantic_normalized") or 0.0
            ),
            structural_score=float(
                self._get(result, "structural_score") or 0.0
            ),
            lexical_rank=self._get(result, "lexical_rank"),
            semantic_rank=self._get(result, "semantic_rank"),
            structural_reasons=list(
                self._get(result, "structural_reasons") or []
            ),
            rank=int(self._get(result, "rank") or 0),
            is_expansion=False,
            expansion_score=0.0,
            expansion_reasons=[],
        )

    @staticmethod
    def _from_unit(
        unit: Mapping[str, Any],
        *,
        expansion_records: list[ExpansionRecord],
    ) -> ExpandedRetrievalResult:
        """
        Construct an expansion result without manufacturing retrieval scores.
        """

        return ExpandedRetrievalResult(
            retrieval_id=unit["retrieval_id"],
            unit_type=unit.get("unit_type") or "",
            clause_id=unit.get("clause_id"),
            requirement_id=unit.get("requirement_id"),
            section_context=(
                unit.get("context", {}).get("section_context")
                if isinstance(unit.get("context"), Mapping)
                else None
            ),
            section_ancestors=list(
                (
                    unit.get("context", {}).get("section_ancestors")
                    if isinstance(unit.get("context"), Mapping)
                    else []
                )
                or []
            ),
            text=unit.get("text") or "",
            retrieval_text=unit.get("retrieval_text") or "",
            provenance=unit.get("provenance") or {},
            final_score=0.0,
            lexical_score=0.0,
            semantic_score=0.0,
            lexical_normalized=0.0,
            semantic_normalized=0.0,
            structural_score=0.0,
            lexical_rank=None,
            semantic_rank=None,
            structural_reasons=[],
            rank=0,
            is_expansion=True,
            expansion_score=1.0,
            expansion_reasons=expansion_records,
        )

    def expanded_context_ids(
        self,
        hybrid_results: Iterable[Any],
        *,
        top_k: int | None = None,
    ) -> list[str]:
        """
        Convenience method returning only retrieval IDs in expanded order.
        """

        return [
            result.retrieval_id
            for result in self.expand(
                hybrid_results,
                top_k=top_k,
            )
        ]


__all__ = [
    "ExpansionRecord",
    "ExpandedRetrievalResult",
    "RelationshipExpander",
]