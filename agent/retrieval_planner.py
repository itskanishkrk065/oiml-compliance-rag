from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Optional

from agent.agent_state import AgentState


class RetrievalStrategy(str, Enum):
    """
    Deterministic strategies available to M6 for acquiring information.
    """

    DIRECT_CLAUSE = "direct_clause"
    RELATIONSHIP_EXPANSION = "relationship_expansion"
    HYBRID_SEARCH = "hybrid_search"
    DATA_INSPECTION = "data_inspection"
    NO_RETRIEVAL = "no_retrieval"


class RetrievalPriority(str, Enum):
    """
    Priority assigned to a retrieval/data-acquisition request.
    """

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


@dataclass(frozen=True)
class RetrievalPlan:
    """
    Deterministic plan for acquiring missing information.
    """

    strategy: RetrievalStrategy
    reason: str

    query: str = ""

    clause_ids: tuple[str, ...] = ()
    parameter_ids: tuple[str, ...] = ()
    evidence_ids: tuple[str, ...] = ()

    priority: RetrievalPriority = RetrievalPriority.MEDIUM

    def __post_init__(self) -> None:
        if not isinstance(self.strategy, RetrievalStrategy):
            raise TypeError(
                "strategy must be a RetrievalStrategy."
            )

        if not isinstance(self.reason, str):
            raise TypeError(
                "reason must be a string."
            )

        if not self.reason.strip():
            raise ValueError(
                "reason must not be empty."
            )

        object.__setattr__(
            self,
            "query",
            self.query.strip(),
        )

        object.__setattr__(
            self,
            "clause_ids",
            tuple(
                clause_id.strip()
                for clause_id in self.clause_ids
            ),
        )

        object.__setattr__(
            self,
            "parameter_ids",
            tuple(
                parameter_id.strip()
                for parameter_id in self.parameter_ids
            ),
        )

        object.__setattr__(
            self,
            "evidence_ids",
            tuple(
                evidence_id.strip()
                for evidence_id in self.evidence_ids
            ),
        )

        for collection_name, values in (
            ("clause_ids", self.clause_ids),
            ("parameter_ids", self.parameter_ids),
            ("evidence_ids", self.evidence_ids),
        ):
            if any(not value for value in values):
                raise ValueError(
                    f"{collection_name} cannot contain empty identifiers."
                )

        if not isinstance(
            self.priority,
            RetrievalPriority,
        ):
            raise TypeError(
                "priority must be a RetrievalPriority."
            )

    def fingerprint(self) -> str:
        """
        Deterministic request fingerprint.
        """

        normalized_query = " ".join(
            self.query.lower().split()
        )

        clauses = ",".join(
            sorted(set(self.clause_ids))
        )

        return (
            f"{self.strategy.value}|"
            f"{normalized_query}|"
            f"{clauses}"
        )


class RetrievalPlanner:
    """
    Deterministic M6 retrieval planner.

    The planner determines HOW to acquire information based on what
    the reasoning/validation layer identified as unresolved.

    The LLM does not directly choose the retrieval strategy.
    """

    DATA_KEYWORDS = (
        "missing data",
        "missing test data",
        "missing parameter",
        "missing evidence",
        "test case",
        "test data",
        "evidence",
    )

    CONTEXT_KEYWORDS = (
        "missing context",
        "regulatory context",
        "regulatory information",
        "missing clause",
        "missing requirement",
        "missing rule",
        "unsupported regulatory",
        "unresolved dependency",
    )

    def plan(
        self,
        unresolved_items: Iterable[Any],
        state: AgentState,
    ) -> Optional[RetrievalPlan]:
        """
        Produce the highest-priority legal retrieval plan.

        Returns None when no actionable retrieval plan can be
        deterministically derived.
        """

        available = self._available_parameter_ids(state)

        candidates: list[RetrievalPlan] = []

        for item in unresolved_items:
            plan = self._plan_for_item(item, available)

            if plan is not None:
                candidates.append(plan)

        candidates = self._deduplicate_candidates(candidates)

        candidates = [
            candidate
            for candidate in candidates
            if not state.has_retrieval_fingerprint(
                candidate.fingerprint()
            )
        ]

        if not candidates:
            return None

        candidates.sort(
            key=self._priority_key
        )

        return candidates[0]

    def plan_all(
        self,
        unresolved_items: Iterable[Any],
        state: AgentState,
    ) -> list[RetrievalPlan]:
        """
        Return all currently legal, non-duplicate plans ordered by
        deterministic priority.
        """

        available = self._available_parameter_ids(state)

        candidates: list[RetrievalPlan] = []

        for item in unresolved_items:
            plan = self._plan_for_item(item, available)

            if plan is not None:
                candidates.append(plan)

        candidates = self._deduplicate_candidates(candidates)

        candidates = [
            candidate
            for candidate in candidates
            if not state.has_retrieval_fingerprint(
                candidate.fingerprint()
            )
        ]

        candidates.sort(
            key=self._priority_key
        )

        return candidates

    def _plan_for_item(
        self,
        item: Any,
        available_parameter_ids: Optional[set[str]] = None,
    ) -> Optional[RetrievalPlan]:
        """
        Determine a plan for one unresolved item.

        M9: when the test-case parameter universe is supplied, missing-
        data items whose referenced parameters are ALL already
        available produce no data-inspection plan (the claim is
        spurious; inspecting existing data cannot resolve it).
        """

        category = self._get_value(
            item,
            "category",
        )

        description = self._get_value(
            item,
            "description",
        )

        message = self._get_value(
            item,
            "message",
        )

        clause_id = self._get_value(
            item,
            "clause_id",
        )

        clause_ids = self._get_sequence(
            item,
            "clause_ids",
        )

        parameter_ids = self._get_sequence(
            item,
            "parameter_ids",
        )

        # M9: canonical unresolved items carry a singular parameter_id
        # and a required_for list; consume the structured fields so a
        # missing-data claim produces a parameter-targeted plan without
        # depending on prose keyword matching.
        singular_parameter_id = self._get_value(
            item,
            "parameter_id",
        )
        if isinstance(singular_parameter_id, str) and singular_parameter_id.strip():
            if singular_parameter_id.strip() not in parameter_ids:
                parameter_ids = parameter_ids + (singular_parameter_id.strip(),)

        required_for = self._get_sequence(
            item,
            "required_for",
        )
        for pid in required_for:
            if pid not in parameter_ids:
                parameter_ids = parameter_ids + (pid,)

        evidence_ids = self._get_sequence(
            item,
            "evidence_ids",
        )

        query = self._get_value(
            item,
            "query",
        )

        dependency_clause_ids = self._get_sequence(
            item,
            "dependency_clause_ids",
        )

        text_parts = [
            str(value)
            for value in (
                category,
                description,
                message,
            )
            if value
        ]

        text = " ".join(text_parts).lower()

        # ---------------------------------------------------------
        # 1. Missing test data/evidence
        #
        # This receives the highest effective priority because
        # missing test data/evidence directly blocks deterministic
        # verification and cannot be solved by regulatory retrieval.
        #
        # M9 spurious-claim suppression: if every referenced parameter
        # is already available in the test case, the claim is spurious
        # and no inspection plan is produced.
        # ---------------------------------------------------------

        if (
            parameter_ids
            or evidence_ids
            or self._contains_any(
                text,
                self.DATA_KEYWORDS,
            )
        ):
            if (
                available_parameter_ids is not None
                and parameter_ids
                and all(
                    self._parameter_available(pid, available_parameter_ids)
                    for pid in parameter_ids
                )
            ):
                return None

            return RetrievalPlan(
                strategy=RetrievalStrategy.DATA_INSPECTION,
                reason=(
                    "The unresolved item indicates that required "
                    "test-case data or evidence must be inspected."
                ),
                parameter_ids=tuple(parameter_ids),
                evidence_ids=tuple(evidence_ids),
                priority=RetrievalPriority.HIGH,
            )

        # ---------------------------------------------------------
        # 2. Known dependency
        # ---------------------------------------------------------

        if dependency_clause_ids:
            return RetrievalPlan(
                strategy=RetrievalStrategy.RELATIONSHIP_EXPANSION,
                reason=(
                    "The unresolved item identifies regulatory "
                    "dependencies that require relationship expansion."
                ),
                clause_ids=tuple(
                    sorted(set(dependency_clause_ids))
                ),
                priority=RetrievalPriority.HIGH,
            )

        # ---------------------------------------------------------
        # 3. Exact clause known
        # ---------------------------------------------------------

        if clause_id:
            return RetrievalPlan(
                strategy=RetrievalStrategy.DIRECT_CLAUSE,
                reason=(
                    "The unresolved item identifies an exact "
                    "regulatory clause that should be retrieved directly."
                ),
                query=query or str(
                    description or message or clause_id
                ),
                clause_ids=(str(clause_id),),
                priority=RetrievalPriority.HIGH,
            )

        if clause_ids:
            return RetrievalPlan(
                strategy=RetrievalStrategy.DIRECT_CLAUSE,
                reason=(
                    "The unresolved item identifies specific "
                    "regulatory clauses that should be retrieved directly."
                ),
                query=query or str(
                    description or message
                ),
                clause_ids=tuple(
                    sorted(set(clause_ids))
                ),
                priority=RetrievalPriority.HIGH,
            )

        # ---------------------------------------------------------
        # 4. Generic regulatory context missing
        # ---------------------------------------------------------

        if self._contains_any(
            text,
            self.CONTEXT_KEYWORDS,
        ):
            return RetrievalPlan(
                strategy=RetrievalStrategy.HYBRID_SEARCH,
                reason=(
                    "The unresolved regulatory information does not "
                    "identify a specific clause, so hybrid retrieval "
                    "is required."
                ),
                query=query or str(
                    description or message or text
                ),
                priority=RetrievalPriority.MEDIUM,
            )

        return None

    @staticmethod
    def _available_parameter_ids(state: AgentState) -> set[str]:
        """
        M9: parameter universe from the agent's test case (instrument,
        test data, evidence payloads), expanded with known synonyms.
        """

        from evidence.parameter_necessity import available_parameter_ids

        case = getattr(state, "case", None)
        if case is None:
            return set()

        return available_parameter_ids(case)

    @staticmethod
    def _parameter_available(parameter_id: str, available: set[str]) -> bool:
        from evidence.parameter_necessity import parameter_is_available

        return parameter_is_available(parameter_id, available)

    @staticmethod
    def _deduplicate_candidates(
        candidates: list[RetrievalPlan],
    ) -> list[RetrievalPlan]:
        """
        Remove duplicate plans while preserving deterministic order.
        """

        seen: set[str] = set()
        result: list[RetrievalPlan] = []

        for candidate in candidates:
            fingerprint = candidate.fingerprint()

            if fingerprint in seen:
                continue

            seen.add(fingerprint)
            result.append(candidate)

        return result

    @staticmethod
    def _priority_key(
        plan: RetrievalPlan,
    ) -> tuple[int, int]:
        """
        Deterministic priority ordering.

        General priority:
            HIGH < MEDIUM < LOW

        Within HIGH priority:
            DATA_INSPECTION
                >
            RELATIONSHIP_EXPANSION
                >
            DIRECT_CLAUSE

        Missing test data/evidence is handled first because it
        directly blocks deterministic verification and cannot be
        resolved through regulatory retrieval.
        """

        priority_rank = {
            RetrievalPriority.HIGH: 0,
            RetrievalPriority.MEDIUM: 1,
            RetrievalPriority.LOW: 2,
        }

        strategy_rank = {
            RetrievalStrategy.DATA_INSPECTION: 0,
            RetrievalStrategy.RELATIONSHIP_EXPANSION: 1,
            RetrievalStrategy.DIRECT_CLAUSE: 2,
            RetrievalStrategy.HYBRID_SEARCH: 3,
            RetrievalStrategy.NO_RETRIEVAL: 4,
        }

        return (
            priority_rank[plan.priority],
            strategy_rank[plan.strategy],
        )

    @staticmethod
    def _contains_any(
        text: str,
        keywords: tuple[str, ...],
    ) -> bool:
        return any(
            keyword in text
            for keyword in keywords
        )

    @staticmethod
    def _get_value(
        item: Any,
        field_name: str,
    ) -> Any:
        if isinstance(item, dict):
            return item.get(field_name)

        return getattr(
            item,
            field_name,
            None,
        )

    @staticmethod
    def _get_sequence(
        item: Any,
        field_name: str,
    ) -> tuple[str, ...]:
        value = RetrievalPlanner._get_value(
            item,
            field_name,
        )

        if value is None:
            return ()

        if isinstance(value, str):
            stripped = value.strip()

            return (stripped,) if stripped else ()

        try:
            return tuple(
                str(value_item).strip()
                for value_item in value
                if str(value_item).strip()
            )
        except TypeError:
            stripped = str(value).strip()

            return (stripped,) if stripped else ()