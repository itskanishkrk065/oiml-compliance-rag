"""
M4.5.2 — Deterministic hybrid retrieval.

Combines:
    1. lexical retrieval
    2. semantic retrieval
    3. regulatory structural relationships

Pipeline:

    query
      |
      +--> lexical top-N
      |
      +--> semantic top-N
      |
      v
    candidate union / corpus eligibility
      |
      v
    structural anchor selection
      |
      v
    structural relationship analysis
      |
      v
    score normalization
      |
      v
    weighted fusion
      |
      v
    deterministic ranking
      |
      v
    top-k

This module does NOT:
    - use an LLM
    - use a vector database
    - use benchmark ground truth
    - modify the lexical retriever
    - modify the semantic retriever

The gold benchmark is only used by the evaluation layer.

Fixed baseline weights:

    lexical    = 0.35
    semantic   = 0.35
    structural = 0.30
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from retrieval.lexical_retriever import LexicalRetriever
from retrieval.semantic_retriever import SemanticRetriever


DEFAULT_LEXICAL_WEIGHT = 0.35
DEFAULT_SEMANTIC_WEIGHT = 0.35
DEFAULT_STRUCTURAL_WEIGHT = 0.30

DEFAULT_CANDIDATE_K = 50
DEFAULT_ANCHOR_K = 5


@dataclass(frozen=True)
class HybridResult:
    """
    A single ranked hybrid retrieval result.
    """

    final_score: float

    lexical_score: float
    semantic_score: float

    lexical_normalized: float
    semantic_normalized: float

    structural_score: float

    lexical_rank: int | None
    semantic_rank: int | None

    structural_reasons: tuple[str, ...]

    rank: int

    retrieval_id: str
    unit_type: str
    clause_id: str | None
    requirement_id: str | None
    section_context: str | None
    section_ancestors: tuple[str, ...]

    text: str
    retrieval_text: str
    provenance: dict[str, Any]


@dataclass
class _Candidate:
    """
    Internal mutable candidate representation.
    """

    retrieval_id: str
    unit: dict[str, Any]

    lexical_score: float = 0.0
    semantic_score: float = 0.0

    lexical_rank: int | None = None
    semantic_rank: int | None = None

    structural_score: float = 0.0
    structural_reasons: list[str] | None = None

    lexical_present: bool = False
    semantic_present: bool = False

    lexical_normalized: float = 0.0
    semantic_normalized: float = 0.0

    final_score: float = 0.0

    def __post_init__(self) -> None:
        if self.structural_reasons is None:
            self.structural_reasons = []


class HybridRetriever:
    """
    Deterministic hybrid retriever over M4.2 retrieval units.

    The lexical and semantic retrievers remain independent frozen
    baselines. This class consumes their ranked outputs and combines
    them without changing either underlying retrieval algorithm.

    Structural evidence is derived only from regulatory structure:

        - section context
        - section ancestry
        - parent/child relationships
        - shared immediate parent
        - shared higher-level ancestor

    Structural relationships are evaluated against the indexed
    regulatory corpus using anchors selected from the lexical and
    semantic retrieval outputs.

    No gold labels are consulted.
    """

    def __init__(
        self,
        retrieval_units: Iterable[dict[str, Any]],
        lexical_retriever: LexicalRetriever,
        semantic_retriever: SemanticRetriever,
        lexical_weight: float = DEFAULT_LEXICAL_WEIGHT,
        semantic_weight: float = DEFAULT_SEMANTIC_WEIGHT,
        structural_weight: float = DEFAULT_STRUCTURAL_WEIGHT,
        candidate_k: int = DEFAULT_CANDIDATE_K,
        anchor_k: int = DEFAULT_ANCHOR_K,
    ) -> None:
        self.units = list(retrieval_units)

        if not self.units:
            raise ValueError(
                "retrieval_units must contain at least one unit."
            )

        self._validate_weights(
            lexical_weight=lexical_weight,
            semantic_weight=semantic_weight,
            structural_weight=structural_weight,
        )

        if not isinstance(candidate_k, int) or candidate_k <= 0:
            raise ValueError(
                "candidate_k must be a positive integer."
            )

        if not isinstance(anchor_k, int) or anchor_k <= 0:
            raise ValueError(
                "anchor_k must be a positive integer."
            )

        if anchor_k > candidate_k:
            raise ValueError(
                "anchor_k cannot be greater than candidate_k."
            )

        self.lexical_weight = float(lexical_weight)
        self.semantic_weight = float(semantic_weight)
        self.structural_weight = float(structural_weight)

        self.candidate_k = candidate_k
        self.anchor_k = anchor_k

        self.lexical_retriever = lexical_retriever
        self.semantic_retriever = semantic_retriever

        self._unit_by_id: dict[str, dict[str, Any]] = {}

        for unit in self.units:
            retrieval_id = unit.get("retrieval_id")

            if not retrieval_id:
                raise ValueError(
                    "Every retrieval unit must contain a non-empty "
                    "'retrieval_id'."
                )

            if retrieval_id in self._unit_by_id:
                raise ValueError(
                    f"Duplicate retrieval_id: {retrieval_id}"
                )

            self._unit_by_id[retrieval_id] = unit

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_weights(
        lexical_weight: float,
        semantic_weight: float,
        structural_weight: float,
    ) -> None:
        weights = (
            lexical_weight,
            semantic_weight,
            structural_weight,
        )

        if any(
            not isinstance(weight, (int, float))
            for weight in weights
        ):
            raise ValueError(
                "All retrieval weights must be numeric."
            )

        if any(weight < 0.0 for weight in weights):
            raise ValueError(
                "Retrieval weights cannot be negative."
            )

        total = sum(float(weight) for weight in weights)

        if total <= 0.0:
            raise ValueError(
                "At least one retrieval weight must be positive."
            )

        if abs(total - 1.0) > 1e-9:
            raise ValueError(
                "Lexical, semantic, and structural weights must sum to 1.0."
            )

    # ------------------------------------------------------------------
    # Structural metadata
    # ------------------------------------------------------------------

    @staticmethod
    def _context(
        unit: dict[str, Any],
    ) -> str | None:
        context = unit.get("context") or {}

        value = context.get("section_context")

        if value is None:
            return None

        return str(value)

    @staticmethod
    def _ancestors(
        unit: dict[str, Any],
    ) -> tuple[str, ...]:
        context = unit.get("context") or {}

        ancestors = context.get("section_ancestors") or []

        return tuple(
            str(value)
            for value in ancestors
        )

    @classmethod
    def _structural_chain(
        cls,
        unit: dict[str, Any],
    ) -> tuple[str, ...]:
        """
        Return the structural chain for a retrieval unit.

        The first element is the unit's section context, followed by
        ancestry entries without duplicates.
        """

        context = cls._context(unit)
        ancestors = cls._ancestors(unit)

        chain: list[str] = []

        if context is not None:
            chain.append(context)

        for ancestor in ancestors:
            if ancestor not in chain:
                chain.append(ancestor)

        return tuple(chain)

    @classmethod
    def _immediate_parent(
        cls,
        unit: dict[str, Any],
    ) -> str | None:
        chain = cls._structural_chain(unit)

        if len(chain) < 2:
            return None

        return chain[1]

    @classmethod
    def _nearest_shared_ancestor(
        cls,
        first: Sequence[str],
        second: Sequence[str],
    ) -> str | None:
        second_set = set(second)

        for value in first:
            if value in second_set:
                return value

        return None

    @classmethod
    def _structural_relationship(
        cls,
        candidate: dict[str, Any],
        anchor: dict[str, Any],
    ) -> tuple[float, str | None]:
        """
        Determine the strongest structural relationship between two
        different retrieval units.

        Relationship strengths:

            0.95  same section context
            0.90  direct parent/child section relationship
            0.70  shared immediate structural parent
            0.55  shared higher-level ancestor

        These scores represent structural support only. They are not
        relevance labels.
        """

        candidate_id = candidate.get("retrieval_id")
        anchor_id = anchor.get("retrieval_id")

        if candidate_id == anchor_id:
            return 0.0, None

        candidate_context = cls._context(candidate)
        anchor_context = cls._context(anchor)

        candidate_chain = cls._structural_chain(candidate)
        anchor_chain = cls._structural_chain(anchor)

        # Same section is the strongest useful relationship between
        # different retrieval units.
        if (
            candidate_context is not None
            and candidate_context == anchor_context
        ):
            return (
                0.95,
                f"same section context ({candidate_context})",
            )

        # Candidate is inside the anchor's section hierarchy.
        if (
            candidate_context is not None
            and candidate_context in anchor_chain
        ):
            return (
                0.90,
                "candidate section is an ancestor of anchor section",
            )

        # Anchor is inside the candidate's section hierarchy.
        if (
            anchor_context is not None
            and anchor_context in candidate_chain
        ):
            return (
                0.90,
                "anchor section is an ancestor of candidate section",
            )

        candidate_parent = cls._immediate_parent(candidate)
        anchor_parent = cls._immediate_parent(anchor)

        if (
            candidate_parent is not None
            and candidate_parent == anchor_parent
        ):
            return (
                0.70,
                f"shared immediate structural parent ({candidate_parent})",
            )

        shared = cls._nearest_shared_ancestor(
            candidate_chain,
            anchor_chain,
        )

        if shared is not None:
            return (
                0.55,
                f"shared structural ancestor ({shared})",
            )

        return 0.0, None

    # ------------------------------------------------------------------
    # Score normalization
    # ------------------------------------------------------------------

    @staticmethod
    def _min_max_normalize(
        values: Sequence[float],
    ) -> list[float]:
        """
        Normalize scores to [0, 1].

        If every value is equal and positive, every value becomes 1.0.

        If every value is zero, every value remains 0.0.
        """

        if not values:
            return []

        minimum = min(values)
        maximum = max(values)

        if maximum == minimum:
            if maximum > 0.0:
                return [1.0] * len(values)

            return [0.0] * len(values)

        denominator = maximum - minimum

        return [
            (value - minimum) / denominator
            for value in values
        ]

    # ------------------------------------------------------------------
    # Candidate construction
    # ------------------------------------------------------------------

    def _build_candidates(
        self,
        lexical_results: Sequence[Any],
        semantic_results: Sequence[Any],
    ) -> dict[str, _Candidate]:
        """
        Construct the initial candidate map from the lexical and
        semantic retrieval outputs.

        The initial candidate set contains the union of both ranked
        retrieval outputs.
        """

        candidates: dict[str, _Candidate] = {}

        for result in lexical_results:
            retrieval_id = result.retrieval_id

            unit = self._unit_by_id.get(retrieval_id)

            if unit is None:
                raise ValueError(
                    "Lexical retriever returned unknown retrieval_id: "
                    f"{retrieval_id}"
                )

            candidate = candidates.get(retrieval_id)

            if candidate is None:
                candidate = _Candidate(
                    retrieval_id=retrieval_id,
                    unit=unit,
                )
                candidates[retrieval_id] = candidate

            candidate.lexical_score = float(result.score)
            candidate.lexical_rank = int(result.rank)
            candidate.lexical_present = True

        for result in semantic_results:
            retrieval_id = result.retrieval_id

            unit = self._unit_by_id.get(retrieval_id)

            if unit is None:
                raise ValueError(
                    "Semantic retriever returned unknown retrieval_id: "
                    f"{retrieval_id}"
                )

            candidate = candidates.get(retrieval_id)

            if candidate is None:
                candidate = _Candidate(
                    retrieval_id=retrieval_id,
                    unit=unit,
                )
                candidates[retrieval_id] = candidate

            candidate.semantic_score = float(result.score)
            candidate.semantic_rank = int(result.rank)
            candidate.semantic_present = True

        return candidates

    # ------------------------------------------------------------------
    # Structural anchor selection
    # ------------------------------------------------------------------

    def _select_anchor_ids(
        self,
        lexical_results: Sequence[Any],
        semantic_results: Sequence[Any],
    ) -> list[str]:
        """
        Select structural anchors from the strongest lexical and
        semantic results.

        At most anchor_k results are taken from each retriever.

        Duplicate IDs are retained only once.
        """

        anchor_ids: list[str] = []

        for result in list(
            lexical_results[: self.anchor_k]
        ) + list(
            semantic_results[: self.anchor_k]
        ):
            retrieval_id = result.retrieval_id

            if retrieval_id not in anchor_ids:
                anchor_ids.append(retrieval_id)

        return anchor_ids

    # ------------------------------------------------------------------
    # Structural corpus expansion
    # ------------------------------------------------------------------

    def _expand_structural_candidates(
        self,
        candidates: dict[str, _Candidate],
        anchor_ids: Sequence[str],
    ) -> None:
        """
        Make the complete indexed regulatory corpus eligible for final
        structural scoring.

        This is deliberately a corpus-wide scoring stage rather than a
        recursive graph traversal.

        The lexical and semantic signals remain sparse: units not
        returned by either underlying retriever retain zero lexical and
        semantic scores.

        Structural relevance is then determined independently from the
        selected lexical/semantic anchors.

        This design ensures that a structurally unrelated unit can
        remain in the ranking with structural_score == 0.0, rather than
        disappearing before structural evaluation.
        """

        if not anchor_ids:
            return

        for retrieval_id, unit in self._unit_by_id.items():
            candidate = candidates.get(retrieval_id)

            if candidate is None:
                candidate = _Candidate(
                    retrieval_id=retrieval_id,
                    unit=unit,
                )
                candidates[retrieval_id] = candidate

    # ------------------------------------------------------------------
    # Structural scoring
    # ------------------------------------------------------------------

    def _score_structural_relationships(
        self,
        candidates: dict[str, _Candidate],
        anchor_ids: Sequence[str],
    ) -> None:
        """
        Score every candidate against the strongest lexical/semantic
        anchor.

        Structural scores are independent of lexical and semantic
        scores.
        """

        anchor_units: list[dict[str, Any]] = []

        for anchor_id in anchor_ids:
            anchor = self._unit_by_id.get(anchor_id)

            if anchor is not None:
                anchor_units.append(anchor)

        for candidate_id, candidate in candidates.items():
            best_score = 0.0
            reasons: list[str] = []

            for anchor in anchor_units:
                anchor_id = anchor.get("retrieval_id")

                if anchor_id == candidate_id:
                    continue

                score, reason = self._structural_relationship(
                    candidate.unit,
                    anchor,
                )

                if score > best_score:
                    best_score = score
                    reasons = []

                    if reason is not None:
                        reasons.append(reason)

                elif (
                    score > 0.0
                    and score == best_score
                    and reason is not None
                    and reason not in reasons
                ):
                    reasons.append(reason)

            candidate.structural_score = best_score
            candidate.structural_reasons = reasons

    # ------------------------------------------------------------------
    # Final scoring
    # ------------------------------------------------------------------

    def _calculate_final_scores(
        self,
        candidates: Sequence[_Candidate],
    ) -> None:
        """
        Calculate normalized component scores and weighted hybrid
        scores.
        """

        lexical_values = [
            candidate.lexical_score
            for candidate in candidates
        ]

        semantic_values = [
            candidate.semantic_score
            for candidate in candidates
        ]

        lexical_normalized = self._min_max_normalize(
            lexical_values
        )

        semantic_normalized = self._min_max_normalize(
            semantic_values
        )

        for candidate, lexical_norm, semantic_norm in zip(
            candidates,
            lexical_normalized,
            semantic_normalized,
        ):
            candidate.lexical_normalized = lexical_norm
            candidate.semantic_normalized = semantic_norm

            candidate.final_score = (
                self.lexical_weight * lexical_norm
                + self.semantic_weight * semantic_norm
                + self.structural_weight * candidate.structural_score
            )

    # ------------------------------------------------------------------
    # Public retrieval API
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        candidate_k: int | None = None,
    ) -> list[HybridResult]:
        """
        Retrieve the top-k regulatory units using hybrid retrieval.

        Parameters
        ----------
        query:
            User/query text.

        top_k:
            Maximum number of final results.

        candidate_k:
            Number of candidates requested from each underlying
            retriever. Defaults to the configured candidate_k.

        Returns
        -------
        list[HybridResult]
            Deterministically ranked hybrid results.
        """

        if not isinstance(query, str) or not query.strip():
            raise ValueError(
                "query must be a non-empty string."
            )

        if not isinstance(top_k, int) or top_k <= 0:
            raise ValueError(
                "top_k must be a positive integer."
            )

        if candidate_k is None:
            candidate_k = self.candidate_k

        if not isinstance(candidate_k, int) or candidate_k <= 0:
            raise ValueError(
                "candidate_k must be a positive integer."
            )

        if candidate_k < self.anchor_k:
            raise ValueError(
                "candidate_k cannot be smaller than anchor_k."
            )

        lexical_results = self.lexical_retriever.retrieve(
            query=query,
            top_k=candidate_k,
        )

        semantic_results = self.semantic_retriever.retrieve(
            query=query,
            top_k=candidate_k,
        )

        candidates = self._build_candidates(
            lexical_results=lexical_results,
            semantic_results=semantic_results,
        )

        anchor_ids = self._select_anchor_ids(
            lexical_results=lexical_results,
            semantic_results=semantic_results,
        )

        if not candidates and not anchor_ids:
            return []

        # --------------------------------------------------------------
        # Structural corpus eligibility
        # --------------------------------------------------------------

        self._expand_structural_candidates(
            candidates=candidates,
            anchor_ids=anchor_ids,
        )

        if not candidates:
            return []

        # --------------------------------------------------------------
        # Structural scoring
        # --------------------------------------------------------------

        self._score_structural_relationships(
            candidates=candidates,
            anchor_ids=anchor_ids,
        )

        candidate_list = list(candidates.values())

        self._calculate_final_scores(
            candidate_list
        )

        # Deterministic ranking:
        #
        #   1. final hybrid score descending
        #   2. lexical score descending
        #   3. semantic score descending
        #   4. retrieval ID ascending
        ranked = sorted(
            candidate_list,
            key=lambda candidate: (
                -candidate.final_score,
                -candidate.lexical_score,
                -candidate.semantic_score,
                candidate.retrieval_id,
            ),
        )

        selected = ranked[:top_k]

        return [
            self._make_result(
                candidate=candidate,
                rank=rank,
            )
            for rank, candidate in enumerate(
                selected,
                start=1,
            )
        ]

    # ------------------------------------------------------------------
    # Result construction
    # ------------------------------------------------------------------

    @staticmethod
    def _make_result(
        candidate: _Candidate,
        rank: int,
    ) -> HybridResult:
        unit = candidate.unit
        context = unit.get("context") or {}

        ancestors = context.get(
            "section_ancestors"
        ) or []

        return HybridResult(
            final_score=float(
                candidate.final_score
            ),

            lexical_score=float(
                candidate.lexical_score
            ),

            semantic_score=float(
                candidate.semantic_score
            ),

            lexical_normalized=float(
                candidate.lexical_normalized
            ),

            semantic_normalized=float(
                candidate.semantic_normalized
            ),

            structural_score=float(
                candidate.structural_score
            ),

            lexical_rank=candidate.lexical_rank,
            semantic_rank=candidate.semantic_rank,

            structural_reasons=tuple(
                candidate.structural_reasons or []
            ),

            rank=rank,

            retrieval_id=unit["retrieval_id"],
            unit_type=unit.get("unit_type", ""),
            clause_id=unit.get("clause_id"),
            requirement_id=unit.get("requirement_id"),

            section_context=context.get(
                "section_context"
            ),

            section_ancestors=tuple(
                ancestors
            ),

            text=unit.get(
                "text",
                "",
            ),

            retrieval_text=unit.get(
                "retrieval_text",
                "",
            ),

            provenance=unit.get(
                "provenance"
            ) or {},
        )

    # ------------------------------------------------------------------
    # Evaluation helpers
    # ------------------------------------------------------------------

    @staticmethod
    def result_targets(
        result: HybridResult,
    ) -> set[str]:
        """
        Return regulatory targets represented by a hybrid result.

        This mirrors the lexical and semantic retriever contracts.
        """

        targets: set[str] = set()

        if result.clause_id:
            targets.add(result.clause_id)

        if result.requirement_id:
            targets.add(result.requirement_id)

        if result.section_context:
            targets.add(result.section_context)

        targets.update(
            result.section_ancestors
        )

        return targets

    def retrieve_target_sets(
        self,
        query: str,
        top_k: int = 10,
    ) -> list[set[str]]:
        """
        Retrieve units and map each result to regulatory targets.
        """

        results = self.retrieve(
            query=query,
            top_k=top_k,
        )

        return [
            self.result_targets(result)
            for result in results
        ]

    # ------------------------------------------------------------------
    # Corpus accessors
    # ------------------------------------------------------------------

    @property
    def document_count(self) -> int:
        """Number of indexed retrieval units."""

        return len(self.units)


__all__ = [
    "DEFAULT_LEXICAL_WEIGHT",
    "DEFAULT_SEMANTIC_WEIGHT",
    "DEFAULT_STRUCTURAL_WEIGHT",
    "DEFAULT_CANDIDATE_K",
    "DEFAULT_ANCHOR_K",
    "HybridResult",
    "HybridRetriever",
]