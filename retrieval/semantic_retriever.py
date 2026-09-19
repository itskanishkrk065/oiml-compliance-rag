"""
M4.4.2 — Deterministic semantic retrieval baseline.

A local embedding-based retriever for OIML R 76-1:2006 retrieval units.

Design goals:
- local execution
- deterministic retrieval
- no vector database
- no LLM
- searches retrieval_text
- preserves authoritative text and provenance
- exposes the same retrieval-result shape as the lexical baseline
- uses cosine similarity over normalized sentence embeddings
- supports loading a validated precomputed embedding matrix

Embedding model:
    sentence-transformers/all-MiniLM-L6-v2

Expected embedding dimension:
    384

This is a SEMANTIC RETRIEVAL BASELINE, not the final RAG retriever.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
from sentence_transformers import SentenceTransformer


DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EXPECTED_EMBEDDING_DIMENSION = 384


@dataclass(frozen=True)
class SemanticResult:
    """
    A single ranked semantic retrieval result.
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


class SemanticRetriever:
    """
    Semantic retriever over M4.2 retrieval units.

    The model is loaded once and corpus embeddings are generated once,
    unless a validated precomputed embedding matrix is supplied.

    Retrieval:
        query
          ↓
        sentence embedding
          ↓
        cosine similarity
          ↓
        deterministic ranking
          ↓
        top-k SemanticResult objects
    """

    def __init__(
        self,
        retrieval_units: Iterable[dict[str, Any]],
        model_name: str = DEFAULT_MODEL_NAME,
        model: SentenceTransformer | None = None,
        batch_size: int = 32,
        embeddings: np.ndarray | None = None,
    ) -> None:
        self.units = list(retrieval_units)

        if not self.units:
            raise ValueError(
                "retrieval_units must contain at least one unit."
            )

        if not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError(
                "batch_size must be a positive integer."
            )

        self.model_name = model_name
        self.batch_size = batch_size

        self.model = (
            model
            if model is not None
            else SentenceTransformer(model_name)
        )

        self.embedding_dimension = self.model.get_embedding_dimension()

        if self.embedding_dimension != EXPECTED_EMBEDDING_DIMENSION:
            raise ValueError(
                "Unexpected embedding dimension: "
                f"{self.embedding_dimension}. "
                f"Expected {EXPECTED_EMBEDDING_DIMENSION} for "
                f"{DEFAULT_MODEL_NAME}."
            )

        if embeddings is None:
            self._embeddings = self._build_embeddings()
        else:
            self._embeddings = self._validate_embeddings(embeddings)

    # ------------------------------------------------------------------
    # Embedding construction
    # ------------------------------------------------------------------

    def _build_embeddings(self) -> np.ndarray:
        texts: list[str] = []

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

            if not retrieval_text.strip():
                raise ValueError(
                    f"Retrieval unit '{retrieval_id}' has empty "
                    "'retrieval_text'."
                )

            texts.append(retrieval_text)

        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        return self._validate_embeddings(embeddings)

    def _validate_embeddings(
        self,
        embeddings: np.ndarray,
    ) -> np.ndarray:
        embeddings = np.asarray(
            embeddings,
            dtype=np.float32,
        )

        expected_shape = (
            len(self.units),
            self.embedding_dimension,
        )

        if embeddings.shape != expected_shape:
            raise ValueError(
                "Unexpected embedding matrix shape: "
                f"{embeddings.shape}. "
                f"Expected {expected_shape}."
            )

        if not np.isfinite(embeddings).all():
            raise ValueError(
                "Embedding matrix contains non-finite values."
            )

        # Corpus embeddings must be normalized because retrieval uses
        # the dot product as cosine similarity.
        norms = np.linalg.norm(
            embeddings,
            axis=1,
        )

        if not np.allclose(
            norms,
            1.0,
            rtol=1e-4,
            atol=1e-4,
        ):
            raise ValueError(
                "Embedding matrix must contain L2-normalized "
                "embeddings."
            )

        return embeddings

    # ------------------------------------------------------------------
    # Query embedding
    # ------------------------------------------------------------------

    def _query_embedding(self, query: str) -> np.ndarray:
        if not isinstance(query, str) or not query.strip():
            raise ValueError(
                "query must be a non-empty string."
            )

        embedding = self.model.encode(
            query,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        embedding = np.asarray(
            embedding,
            dtype=np.float32,
        )

        if embedding.ndim != 1:
            raise ValueError(
                "Query embedding must be one-dimensional."
            )

        if embedding.shape[0] != self.embedding_dimension:
            raise ValueError(
                "Unexpected query embedding dimension: "
                f"{embedding.shape[0]}."
            )

        if not np.isfinite(embedding).all():
            raise ValueError(
                "Query embedding contains non-finite values."
            )

        return embedding

    # ------------------------------------------------------------------
    # Public retrieval API
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        include_zero_scores: bool = False,
    ) -> list[SemanticResult]:
        """
        Retrieve the top-k semantically similar units.

        Because both corpus and query embeddings are L2-normalized,
        their dot product is cosine similarity.

        Ranking is deterministic:
            1. descending cosine similarity
            2. retrieval_id ascending

        Parameters
        ----------
        query:
            User/query text.

        top_k:
            Maximum number of results.

        include_zero_scores:
            If False, zero-score documents are omitted.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError(
                "query must be a non-empty string."
            )

        if not isinstance(top_k, int) or top_k <= 0:
            raise ValueError(
                "top_k must be a positive integer."
            )

        query_embedding = self._query_embedding(query)

        scores = self._embeddings @ query_embedding

        if not np.isfinite(scores).all():
            raise ValueError(
                "Similarity scores contain non-finite values."
            )

        scored: list[tuple[float, int]] = []

        for index, score in enumerate(scores):
            score_float = float(score)

            if include_zero_scores or score_float > 0.0:
                scored.append((score_float, index))

        scored.sort(
            key=lambda item: (
                -item[0],
                self.units[item[1]]["retrieval_id"],
            )
        )

        selected = scored[:top_k]

        return [
            self._make_result(
                unit_index=index,
                score=score,
                rank=rank,
            )
            for rank, (score, index) in enumerate(
                selected,
                start=1,
            )
        ]

    def _make_result(
        self,
        unit_index: int,
        score: float,
        rank: int,
    ) -> SemanticResult:
        unit = self.units[unit_index]

        context = unit.get("context") or {}

        section_ancestors = context.get(
            "section_ancestors"
        ) or []

        score = max(
            -1.0,
            min(1.0, float(score)),
        )

        return SemanticResult(
            score=score,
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
    def result_targets(
        result: SemanticResult,
    ) -> set[str]:
        """
        Return the regulatory targets represented by a result.

        This helper is retained for compatibility with the retrieval
        evaluation layer.

        M4.3.3 separately distinguishes direct representation from
        contextual ancestry.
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
        """Retrieve units and map each result to regulatory targets."""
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

    @property
    def embedding_matrix(self) -> np.ndarray:
        """
        Return a read-only view of the normalized corpus embeddings.

        The underlying values are not copied.
        """
        embeddings = self._embeddings.view()
        embeddings.setflags(write=False)
        return embeddings