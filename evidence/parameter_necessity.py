from __future__ import annotations

"""
M9 — Deterministic Parameter-Necessity Classification
(Minimal Evidence Principle, architectural control).

Purpose
-------
Classify every parameter and evidence requirement produced by M5 into
exactly one of three necessity classes:

    base_regulatory_required
        The parameter (or evidence item) is necessary to evaluate the
        applicable regulatory criterion: it appears in the transitive
        closure of a criterion expression through the requirement's
        calculation graph (including applicability conditions).
        Only missing items of this class may block a compliance
        decision.

    supporting_evidence
        The item is useful for supporting or validating the test but
        is not itself required by the executable criterion (for
        example, it is referenced somewhere in the requirement outside
        the criterion closure, or an evidence item explicitly supports
        only non-blocking parameters).

    optional_diagnostic
        Useful for diagnosis only. Items of this class must never
        block a compliance decision.

Design rules
------------
- Fully deterministic: no LLM calls, no heuristics about clause text.
- The LLM may PROPOSE a necessity class on its output schema, but the
  deterministic classification computed here always overrides the
  proposal. Enforcement happens in M5.7 and M7 through this module.
- When a requirement has no executable criteria, the legacy
  conservative behavior is preserved: all referenced/required items
  remain blocking, because no criterion exists to narrow the set.
- This module deliberately contains no case-specific logic.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Any


class ParameterNecessity(str, Enum):
    BASE_REGULATORY_REQUIRED = "base_regulatory_required"
    SUPPORTING_EVIDENCE = "supporting_evidence"
    OPTIONAL_DIAGNOSTIC = "optional_diagnostic"


def _synonym_map() -> dict[str, tuple[str, ...]]:
    # Lazy import avoids a module cycle with evidence.evidence_verifier
    # (which imports this module at the top level).
    from evidence.evidence_verifier import PARAM_SYNONYM_MAP

    return PARAM_SYNONYM_MAP


def _extract_referenced_parameters(obj: Any) -> set[str]:
    # Lazy import avoids a module cycle with evaluation.reasoning_validator.
    from evaluation.reasoning_validator import extract_referenced_parameters

    return extract_referenced_parameters(obj)


def available_parameter_ids(test_case: Any) -> set[str]:
    """
    Deterministically compute the set of parameter IDs available in the
    test case universe (instrument + test data + evidence payloads),
    expanded with known synonyms.
    """

    available: set[str] = set()
    synonyms = _synonym_map()

    for source in (
        getattr(test_case, "instrument", None),
        getattr(test_case, "test_data", None),
    ):
        if isinstance(source, dict):
            available.update(str(k) for k in source.keys())
            for key in source.keys():
                available.update(synonyms.get(str(key), ()))

    for evidence in getattr(test_case, "evidence", []) or []:
        data = getattr(evidence, "data", None)
        if isinstance(data, dict):
            available.update(str(k) for k in data.keys())
            for key in data.keys():
                available.update(synonyms.get(str(key), ()))

    return available


def parameter_is_available(parameter_id: str, available: set[str]) -> bool:
    """
    Check parameter availability including known synonyms.
    """

    if parameter_id in available:
        return True

    return any(
        synonym in available
        for synonym in _synonym_map().get(parameter_id, ())
    )


def _expand_synonyms(parameter_ids: set[str]) -> set[str]:
    synonyms = _synonym_map()
    expanded = set(parameter_ids)
    for pid in parameter_ids:
        expanded.update(synonyms.get(pid, ()))
    return expanded


@dataclass(frozen=True)
class RequirementNecessity:
    """
    Deterministic necessity classification for one requirement.
    """

    clause_id: str

    has_criteria: bool

    # Transitive closure of parameter IDs needed to evaluate the
    # criteria (through calculations and applicability conditions).
    criterion_parameter_ids: frozenset[str]

    # Parameter IDs produced by the requirement's calculations.
    derived_parameter_ids: frozenset[str]

    # Inputs that must be supplied by the test case for the criteria
    # to be executable.
    blocking_parameter_ids: frozenset[str]

    # Evidence IDs whose absence blocks the decision.
    blocking_evidence_ids: frozenset[str]

    # Per declared parameter requirement (parameter_id -> class).
    parameter_necessity: dict[str, ParameterNecessity]

    # Per declared evidence requirement (evidence_id -> class).
    evidence_necessity: dict[str, ParameterNecessity]

    # True when the calculation graph contains a cross-calculation
    # cycle (in addition to direct self-references detected by M5.7).
    has_calculation_cycle: bool

    # Output parameter IDs in a valid evaluation order.
    calculation_order: tuple[str, ...]

    # LLM-proposed necessity values that were overridden by this
    # deterministic classification (diagnostic only, non-blocking).
    overridden_proposals: tuple[str, ...]

    def parameter_class(self, parameter_id: str) -> ParameterNecessity:
        return self.parameter_necessity.get(
            parameter_id,
            ParameterNecessity.OPTIONAL_DIAGNOSTIC,
        )

    def evidence_class(self, evidence_id: str) -> ParameterNecessity:
        return self.evidence_necessity.get(
            evidence_id,
            ParameterNecessity.OPTIONAL_DIAGNOSTIC,
        )

    def is_blocking_parameter(self, parameter_id: str) -> bool:
        if parameter_id in self.blocking_parameter_ids:
            return True
        return parameter_id in _expand_synonyms(set(self.blocking_parameter_ids))

    def is_blocking_evidence(self, evidence_id: str) -> bool:
        return evidence_id in self.blocking_evidence_ids


def _calculation_graph(requirement: Any) -> tuple[dict[str, set[str]], bool, tuple[str, ...]]:
    """
    Build the calculation dependency graph for a requirement.

    Returns:
        (inputs_by_output, has_cycle, topological_order)

    The graph detects cycles ACROSS calculations (A uses B's output
    while B uses A's output), which complements the direct
    self-reference check in M5.7.
    """

    inputs_by_output: dict[str, set[str]] = {}

    for calc_reasoning in getattr(requirement, "calculations", []) or []:
        calc = getattr(calc_reasoning, "calculation", calc_reasoning)
        out_pid = getattr(calc, "output_parameter_id", None)
        if not out_pid:
            continue
        inputs_by_output[str(out_pid)] = _extract_referenced_parameters(
            getattr(calc, "expression", None)
        )

    if not inputs_by_output:
        return {}, False, ()

    # Kahn's algorithm over calculation outputs.
    outputs = set(inputs_by_output)
    dependents: dict[str, set[str]] = {out: set() for out in outputs}
    indegree: dict[str, int] = {out: 0 for out in outputs}

    for out_pid, inputs in inputs_by_output.items():
        for inp in inputs:
            if inp in outputs and inp != out_pid:
                dependents[inp].add(out_pid)
                indegree[out_pid] += 1

    ready = sorted(out for out, deg in indegree.items() if deg == 0)
    order: list[str] = []

    while ready:
        current = ready.pop(0)
        order.append(current)
        for dependent in sorted(dependents[current]):
            indegree[dependent] -= 1
            if indegree[dependent] == 0:
                ready.append(dependent)
        ready.sort()

    has_cycle = len(order) < len(outputs)
    return inputs_by_output, has_cycle, tuple(order)


def _criterion_closure(
    requirement: Any,
    inputs_by_output: dict[str, set[str]],
) -> set[str]:
    """
    Compute the transitive closure of parameter IDs referenced by the
    criteria (plus applicability conditions), expanding through the
    calculation graph.
    """

    closure: set[str] = set()

    for crit_reasoning in getattr(requirement, "criteria", []) or []:
        crit = getattr(crit_reasoning, "criterion", crit_reasoning)
        closure.update(_extract_referenced_parameters(getattr(crit, "expression", None)))

    applicability = getattr(requirement, "applicability", None)
    if applicability is not None:
        closure.update(
            _extract_referenced_parameters(
                getattr(applicability, "condition", None)
            )
        )
        closure.update(_extract_referenced_parameters(applicability))

    changed = True
    while changed:
        changed = False
        for out_pid, inputs in inputs_by_output.items():
            if out_pid in closure and not inputs.issubset(closure):
                closure.update(inputs)
                changed = True

    return closure


def classify_requirement_necessity(requirement: Any) -> RequirementNecessity:
    """
    Deterministically classify one requirement's parameter and evidence
    requirements into the three necessity classes.
    """

    clause_id = str(getattr(requirement, "clause_id", "unknown"))
    criteria = list(getattr(requirement, "criteria", []) or [])
    has_criteria = bool(criteria)

    inputs_by_output, has_cycle, order = _calculation_graph(requirement)
    derived = set(inputs_by_output.keys())

    if has_criteria:
        closure = _criterion_closure(requirement, inputs_by_output)
    else:
        # Legacy conservative behavior: without executable criteria
        # there is nothing to narrow against, so every referenced
        # parameter (including calculation inputs) remains required.
        closure = _extract_referenced_parameters(requirement)
        # Declared required parameters are also blocking when no
        # criteria exist (preserves the pre-M9 contract that a
        # required parameter with no criterion context blocks).
        closure = closure | {
            str(getattr(param, "parameter_id", ""))
            for param in (getattr(requirement, "required_parameters", []) or [])
            if getattr(param, "required", True)
            and str(getattr(param, "parameter_id", "")).strip()
        }

    blocking_inputs = closure - derived
    blocking_expanded = _expand_synonyms(blocking_inputs)

    # ---------------------------------------------------------------
    # Parameter classification
    # ---------------------------------------------------------------

    referenced_anywhere = _extract_referenced_parameters(requirement)

    parameter_necessity: dict[str, ParameterNecessity] = {}
    overridden: list[str] = []

    for param in getattr(requirement, "required_parameters", []) or []:
        pid = str(getattr(param, "parameter_id", ""))
        param_required = bool(getattr(param, "required", True))

        if pid in blocking_inputs or pid in blocking_expanded:
            deterministic = ParameterNecessity.BASE_REGULATORY_REQUIRED
        elif not param_required:
            # Explicitly non-required parameters are diagnostic only.
            deterministic = ParameterNecessity.OPTIONAL_DIAGNOSTIC
        elif pid in referenced_anywhere or pid in closure:
            deterministic = ParameterNecessity.SUPPORTING_EVIDENCE
        else:
            # Declared as required by the model but consumed by no
            # criterion expression: model-requested auxiliary support.
            deterministic = ParameterNecessity.SUPPORTING_EVIDENCE

        proposed = getattr(param, "necessity", None)
        if proposed is not None and str(proposed) != deterministic.value:
            overridden.append(f"{pid}:{proposed}->{deterministic.value}")

        parameter_necessity[pid] = deterministic

    # ---------------------------------------------------------------
    # Evidence classification
    #
    # An evidence item is blocking when it demonstrably supports a
    # blocking parameter of the executable criterion, or when no
    # criteria exist (legacy conservative behavior).
    #
    # When criteria exist, an evidence item whose supports list is
    # empty cannot demonstrate that it supplies a criterion parameter;
    # per the Minimal Evidence Principle ("the decision must only be
    # blocked by missing parameters actually necessary for the
    # executable criterion") such an item does not block, provided the
    # criterion parameters are otherwise available. Missing parameters
    # still block through the parameter checks.
    # ---------------------------------------------------------------

    evidence_necessity: dict[str, ParameterNecessity] = {}
    blocking_evidence: set[str] = set()

    for evidence in getattr(requirement, "required_evidence", []) or []:
        ev_id = str(getattr(evidence, "evidence_id", ""))
        supports = {
            str(s)
            for s in (getattr(evidence, "supports", None) or [])
            if str(s).strip()
        }

        if not has_criteria:
            deterministic = ParameterNecessity.BASE_REGULATORY_REQUIRED
        elif supports & blocking_inputs or supports & blocking_expanded:
            deterministic = ParameterNecessity.BASE_REGULATORY_REQUIRED
        elif supports:
            deterministic = ParameterNecessity.SUPPORTING_EVIDENCE
        else:
            deterministic = ParameterNecessity.SUPPORTING_EVIDENCE

        if not getattr(evidence, "required", True):
            # Explicitly non-required evidence never blocks.
            deterministic = ParameterNecessity.OPTIONAL_DIAGNOSTIC

        proposed = getattr(evidence, "necessity", None)
        if proposed is not None and str(proposed) != deterministic.value:
            overridden.append(f"evidence:{ev_id}:{proposed}->{deterministic.value}")

        evidence_necessity[ev_id] = deterministic

        if (
            deterministic == ParameterNecessity.BASE_REGULATORY_REQUIRED
            and getattr(evidence, "required", True)
        ):
            blocking_evidence.add(ev_id)

    return RequirementNecessity(
        clause_id=clause_id,
        has_criteria=has_criteria,
        criterion_parameter_ids=frozenset(closure),
        derived_parameter_ids=frozenset(derived),
        blocking_parameter_ids=frozenset(blocking_inputs),
        blocking_evidence_ids=frozenset(blocking_evidence),
        parameter_necessity=parameter_necessity,
        evidence_necessity=evidence_necessity,
        has_calculation_cycle=has_cycle,
        calculation_order=order,
        overridden_proposals=tuple(overridden),
    )


def classify_reasoning_necessity(reasoning_output: Any) -> list[RequirementNecessity]:
    """
    Classify every requirement in a canonical ReasoningOutput.
    """

    return [
        classify_requirement_necessity(requirement)
        for requirement in getattr(reasoning_output, "requirements", []) or []
    ]


def is_spurious_unresolved_item(item: Any, available: set[str]) -> bool:
    """
    Detect a missing-data claim that references only parameters that
    are already available in the test-case universe.

    Such an unresolved item is inconsistent with the supplied case and
    must not trigger further data inspection or block a decision.

    Items without any parameter reference cannot be verified and are
    conservatively treated as genuine (never spurious).
    """

    category = getattr(getattr(item, "category", None), "value", None)
    if category != "missing_data":
        return False

    parameter_ids = [
        pid
        for pid in (
            getattr(item, "parameter_id", None),
            *(getattr(item, "required_for", None) or []),
        )
        if isinstance(pid, str) and pid.strip()
    ]

    if not parameter_ids:
        return False

    return all(parameter_is_available(pid, available) for pid in parameter_ids)


def filter_actionable_unresolved_items(
    unresolved_items: list[Any],
    test_case: Any,
) -> tuple[list[Any], list[Any]]:
    """
    Split unresolved items into (actionable, spurious) relative to the
    test-case parameter universe.
    """

    available = available_parameter_ids(test_case)

    actionable: list[Any] = []
    spurious: list[Any] = []

    for item in unresolved_items:
        if is_spurious_unresolved_item(item, available):
            spurious.append(item)
        else:
            actionable.append(item)

    return actionable, spurious


__all__ = [
    "ParameterNecessity",
    "RequirementNecessity",
    "available_parameter_ids",
    "parameter_is_available",
    "classify_requirement_necessity",
    "classify_reasoning_necessity",
    "is_spurious_unresolved_item",
    "filter_actionable_unresolved_items",
]
