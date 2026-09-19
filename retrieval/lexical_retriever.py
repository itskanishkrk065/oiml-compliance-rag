"""
M4.3.2 — Deterministic Lexical Retrieval Baseline

A dependency-free lexical retriever for OIML R 76-1:2006 retrieval units.

Design goals:
- deterministic
- transparent scoring
- no LLM
- no embeddings
- no vector database
- searches retrieval_text
- preserves authoritative text and provenance
- supports deterministic ranking and top-k retrieval

The implementation uses a TF-IDF-style cosine similarity score.

This is a RETRIEVAL BASELINE, not the final RAG retriever.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable


TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+(?:[-./][A-Za-z0-9]+)*")


# Common English words that carry little retrieval meaning.
# Regulatory/domain terms are deliberately NOT removed.
STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "for",
        "from",
        "how",
        "if",
        "in",
        "is",
        "it",
        "may",
        "must",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "used",
        "what",
        "when",
        "which",
        "with",
    }
)


@dataclass(frozen=True)
class LexicalResult:
    """
    A single ranked retrieval result.

    score:
        TF-IDF-style cosine similarity.

    rank:
        1-based rank within the returned result set.

    retrieval_id:
        Stable ID of the retrieval unit.

    unit_type:
        context / requirement / table / procedure / note.

    clause_id:
        Explicit clause ID when present.

    requirement_id:
        Explicit requirement ID when present.

    section_context:
        Section in which the retrieval unit occurs.

    section_ancestors:
        Structural ancestry from M4.2.

    text:
        Authoritative regulatory text.

    retrieval_text:
        Search-oriented text representation.

    provenance:
        Original source provenance from M4.2.
    """

    score: float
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


@dataclass(frozen=True)
class _IndexedUnit:
    """Internal TF-IDF representation of one retrieval unit."""

    retrieval_id: str
    unit: dict[str, Any]
    term_counts: Counter[str]
    tf_vector: dict[str, float]


class LexicalRetriever:
    """
    Deterministic lexical retriever over M4.2 retrieval units.

    The retriever builds an IDF vocabulary once from the supplied corpus.

    Query processing:
        query
          ↓
        tokenize
          ↓
        remove stopwords
          ↓
        TF-IDF vector
          ↓
        cosine similarity
          ↓
        deterministic ranking
    """

    def __init__(
        self,
        retrieval_units: Iterable[dict[str, Any]],
    ) -> None:
        self.units = list(retrieval_units)

        if not self.units:
            raise ValueError("retrieval_units must contain at least one unit.")

        self._document_frequency: Counter[str] = Counter()
        self._idf: dict[str, float] = {}
        self._indexed_units: list[_IndexedUnit] = []

        self._build_index()

    # ------------------------------------------------------------------
    # Tokenization
    # ------------------------------------------------------------------

    @staticmethod
    def tokenize(text: str) -> list[str]:
        """
        Tokenize text deterministically.

        Clause identifiers such as:
            3.6.2.2
            5.3.6.1

        remain meaningful tokens.

        Hyphenated terms are retained as single tokens where possible.
        """
        if not isinstance(text, str):
            return []

        tokens = []

        for match in TOKEN_PATTERN.finditer(text.lower()):
            token = match.group(0)

            if token in STOPWORDS:
                continue

            tokens.append(token)

        return tokens

    # ------------------------------------------------------------------
    # Index construction
    # ------------------------------------------------------------------

    def _build_index(self) -> None:
        document_count = len(self.units)

        raw_counts: list[tuple[dict[str, Any], Counter[str]]] = []

        for unit in self.units:
            retrieval_id = unit.get("retrieval_id")

            if not retrieval_id:
                raise ValueError(
                    "Every retrieval unit must contain a non-empty "
                    "'retrieval_id'."
                )

            retrieval_text = unit.get("retrieval_text", "")

            if not isinstance(retrieval_text, str):
                retrieval_text = str(retrieval_text)

            tokens = self.tokenize(retrieval_text)
            counts = Counter(tokens)

            raw_counts.append((unit, counts))

            for term in counts:
                self._document_frequency[term] += 1

        # Smoothed IDF.
        #
        # IDF(t) = log((N + 1)/(df + 1)) + 1
        #
        # Smoothing prevents zero/undefined values and keeps the
        # implementation stable for terms appearing in every document.
        self._idf = {
            term: math.log(
                (document_count + 1) / (document_frequency + 1)
            )
            + 1.0
            for term, document_frequency in self._document_frequency.items()
        }

        self._indexed_units = []

        for unit, counts in raw_counts:
            tf_vector = self._tf_idf_vector(counts)

            self._indexed_units.append(
                _IndexedUnit(
                    retrieval_id=unit["retrieval_id"],
                    unit=unit,
                    term_counts=counts,
                    tf_vector=tf_vector,
                )
            )

    def _tf_idf_vector(
        self,
        term_counts: Counter[str],
    ) -> dict[str, float]:
        """
        Build a normalized TF-IDF vector.

        TF:
            count / total_terms

        TF-IDF:
            TF * IDF

        The final vector is L2-normalized.
        """
        if not term_counts:
            return {}

        total_terms = sum(term_counts.values())

        vector = {
            term: (count / total_terms) * self._idf[term]
            for term, count in term_counts.items()
        }

        return self._normalize(vector)

    @staticmethod
    def _normalize(vector: dict[str, float]) -> dict[str, float]:
        norm = math.sqrt(sum(value * value for value in vector.values()))

        if norm == 0.0:
            return {}

        return {
            term: value / norm
            for term, value in vector.items()
        }

    # ------------------------------------------------------------------
    # Query scoring
    # ------------------------------------------------------------------

    def _query_vector(self, query: str) -> dict[str, float]:
        counts = Counter(self.tokenize(query))

        # Ignore terms that never occur in the corpus.
        counts = Counter(
            {
                term: count
                for term, count in counts.items()
                if term in self._idf
            }
        )

        return self._tf_idf_vector(counts)

    @staticmethod
    def _cosine_similarity(
        query_vector: dict[str, float],
        document_vector: dict[str, float],
    ) -> float:
        if not query_vector or not document_vector:
            return 0.0

        # Iterate through the smaller dictionary for efficiency.
        if len(query_vector) > len(document_vector):
            query_vector, document_vector = (
                document_vector,
                query_vector,
            )

        return sum(
            value * document_vector.get(term, 0.0)
            for term, value in query_vector.items()
        )

    # ------------------------------------------------------------------
    # Public retrieval API
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        include_zero_scores: bool = False,
    ) -> list[LexicalResult]:
        """
        Retrieve the top-k most lexically similar units.

        Ranking is deterministic.

        Primary sort:
            descending similarity score

        Tie breakers:
            retrieval_id ascending

        Parameters
        ----------
        query:
            User/query text.

        top_k:
            Maximum number of results.

        include_zero_scores:
            If False, zero-score documents are omitted.

        Returns
        -------
        list[LexicalResult]
            Ranked retrieval results.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")

        if not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        query_vector = self._query_vector(query)

        scored: list[tuple[float, _IndexedUnit]] = []

        for indexed_unit in self._indexed_units:
            score = self._cosine_similarity(
                query_vector,
                indexed_unit.tf_vector,
            )

            if include_zero_scores or score > 0.0:
                scored.append((score, indexed_unit))

        # Deterministic ordering.
        scored.sort(
            key=lambda item: (
                -item[0],
                item[1].retrieval_id,
            )
        )

        selected = scored[:top_k]

        return [
            self._make_result(
                indexed_unit=indexed_unit,
                score=score,
                rank=rank,
            )
            for rank, (score, indexed_unit) in enumerate(selected, start=1)
        ]

    def _make_result(
        self,
        indexed_unit: _IndexedUnit,
        score: float,
        rank: int,
    ) -> LexicalResult:
        unit = indexed_unit.unit

        context = unit.get("context") or {}

        section_ancestors = context.get("section_ancestors") or []

        return LexicalResult(
            score=float(score),
            rank=rank,
            retrieval_id=unit["retrieval_id"],
            unit_type=unit.get("unit_type", ""),
            clause_id=unit.get("clause_id"),
            requirement_id=unit.get("requirement_id"),
            section_context=context.get("section_context"),
            section_ancestors=tuple(section_ancestors),
            text=unit.get("text", ""),
            retrieval_text=unit.get("retrieval_text", ""),
            provenance=unit.get("provenance") or {},
        )

    # ------------------------------------------------------------------
    # Evaluation helpers
    # ------------------------------------------------------------------

    @staticmethod
    def result_targets(result: LexicalResult) -> set[str]:
        """
        Map a retrieval result to regulatory targets.

        A result can represent:
        - an explicit requirement clause
        - a section/context
        - a procedure or table within a section

        The target mapping follows the M4.3 benchmark principle:
        retrieval units are mapped to their regulatory section ancestry.

        For explicit requirement units, the requirement/clause ID is
        included directly.
        """
        targets: set[str] = set()

        if result.clause_id:
            targets.add(result.clause_id)

        if result.requirement_id:
            targets.add(result.requirement_id)

        if result.section_context:
            targets.add(result.section_context)

        targets.update(result.section_ancestors)

        return targets

    def retrieve_target_sets(
        self,
        query: str,
        top_k: int = 10,
    ) -> list[set[str]]:
        """
        Retrieve units and convert each result to its regulatory
        target representation.
        """
        results = self.retrieve(query=query, top_k=top_k)

        return [self.result_targets(result) for result in results]

    @property
    def vocabulary_size(self) -> int:
        """Number of unique searchable terms in the corpus."""
        return len(self._idf)

    @property
    def document_count(self) -> int:
        """Number of indexed retrieval units."""
        return len(self._indexed_units)