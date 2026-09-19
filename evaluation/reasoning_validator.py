from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from evidence.evidence_verifier import PARAM_SYNONYM_MAP, _values_are_conflicting
from evidence.parameter_necessity import (
    RequirementNecessity,
    classify_reasoning_necessity,
    filter_actionable_unresolved_items,
    parameter_is_available,
)
from scripts.reasoning_schema import (
    ReasoningOutput,
    ReasoningStatus,
)


class ValidationStatus(str, Enum):
    VALID = "valid"
    INVALID = "invalid"
    INSUFFICIENT_CONTEXT = "insufficient_context"
    INSUFFICIENT_DATA = "insufficient_data"


class ValidationCategory(str, Enum):
    SCHEMA = "schema"
    GROUNDING = "grounding"
    EXPRESSION = "expression"
    DEPENDENCY = "dependency"
    DATA = "data"
    CONSISTENCY = "consistency"


@dataclass(frozen=True)
class ValidationIssue:
    category: ValidationCategory
    message: str
    clause_id: str | None = None
    parameter_id: str | None = None
    requirement_id: str | None = None


@dataclass
class ValidationResult:
    status: ValidationStatus
    issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return self.status == ValidationStatus.VALID

    @property
    def has_errors(self) -> bool:
        return self.status == ValidationStatus.INVALID


def extract_referenced_parameters(obj: Any) -> set[str]:
    """
    Deterministically extract all parameter IDs referenced in an expression,
    calculation, criterion, applicability, or requirement.
    """
    params: set[str] = set()
    if obj is None:
        return params

    # ParameterReferenceExpression or object with parameter_id
    if hasattr(obj, "parameter_id") and isinstance(getattr(obj, "parameter_id"), str):
        expr_type = getattr(obj, "expression_type", None)
        if expr_type == "parameter_reference" or type(obj).__name__ == "ParameterReferenceExpression":
            params.add(obj.parameter_id)

    # Expression with left/right (ComparisonExpression)
    if hasattr(obj, "left") and hasattr(obj, "right"):
        params.update(extract_referenced_parameters(obj.left))
        params.update(extract_referenced_parameters(obj.right))

    # Expression with operands (ArithmeticExpression, LogicalExpression)
    if hasattr(obj, "operands") and isinstance(obj.operands, (list, tuple)):
        for operand in obj.operands:
            params.update(extract_referenced_parameters(operand))

    # Expression with arguments (FunctionExpression)
    if hasattr(obj, "arguments") and isinstance(obj.arguments, (list, tuple)):
        for arg in obj.arguments:
            params.update(extract_referenced_parameters(arg))

    # MembershipExpression
    if hasattr(obj, "value") and hasattr(obj, "reference"):
        params.update(extract_referenced_parameters(obj.value))
        params.update(extract_referenced_parameters(obj.reference))

    # Calculation / CalculationReasoning
    if hasattr(obj, "calculation"):
        params.update(extract_referenced_parameters(obj.calculation))
    if hasattr(obj, "expression"):
        params.update(extract_referenced_parameters(obj.expression))

    # Criterion / CriterionReasoning
    if hasattr(obj, "criterion"):
        params.update(extract_referenced_parameters(obj.criterion))

    # RequirementReasoning
    if hasattr(obj, "calculations") and isinstance(obj.calculations, (list, tuple)):
        for calc in obj.calculations:
            params.update(extract_referenced_parameters(calc))
    if hasattr(obj, "criteria") and isinstance(obj.criteria, (list, tuple)):
        for crit in obj.criteria:
            params.update(extract_referenced_parameters(crit))
    if hasattr(obj, "applicability"):
        params.update(extract_referenced_parameters(obj.applicability))

    # List / tuple / dict recursion
    if isinstance(obj, (list, tuple)):
        for item in obj:
            params.update(extract_referenced_parameters(item))
    elif isinstance(obj, dict):
        if obj.get("expression_type") == "parameter_reference" and "parameter_id" in obj:
            params.add(obj["parameter_id"])
        else:
            for k, v in obj.items():
                if k in {"left", "right", "operands", "arguments", "value", "reference", "expression"}:
                    params.update(extract_referenced_parameters(v))

    return params


VALID_M3_OPERATORS = {
    "add", "subtract", "multiply", "divide",
    "eq", "neq", "ne", "lt", "lte", "le", "gt", "gte", "ge",
    "and", "or", "not",
    "abs", "min", "max", "round",
    "in", "not_in", "contains", "contains_all", "multiple_of",
}


class ReasoningValidator:
    """
    Deterministic validation gate for M5 reasoning output.

    The validator does NOT decide regulatory compliance.

    Its job is to determine whether the reasoning plan is:
        - structurally valid
        - grounded in retrieved regulatory context
        - executable
        - supported by available data
        - internally consistent

    M3 remains responsible for deterministic evaluation of expressions.
    """

    def __init__(
        self,
        reasoning_output: ReasoningOutput,
        retrieved_context: list[Any],
        test_case: Any,
        use_necessity_classification: bool = True,
    ) -> None:
        self.reasoning_output = reasoning_output
        self.retrieved_context = retrieved_context
        self.test_case = test_case
        self.use_necessity_classification = use_necessity_classification

        self.issues: list[ValidationIssue] = []

        # M9: deterministic necessity classification computed once and
        # enforced below. This classification OVERRIDES any necessity
        # proposed by the LLM on the output schema.
        #
        # Ablation support: when use_necessity_classification is False
        # (M9 component ablation), blocking falls back to the
        # conservative pre-M9 semantics — every declared required
        # parameter/evidence item blocks.
        self.necessity_by_clause: dict[str, RequirementNecessity] = {
            necessity.clause_id: necessity
            for necessity in classify_reasoning_necessity(reasoning_output)
        }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def validate(self) -> ValidationResult:
        self.issues = []

        self._validate_grounding()
        self._validate_dependencies()
        self._validate_calculations_and_criteria()
        self._validate_parameters()
        self._validate_evidence()
        self._validate_consistency()

        status = self._determine_status()

        return ValidationResult(
            status=status,
            issues=list(self.issues),
        )

    def _necessity_for(self, requirement: Any) -> RequirementNecessity:
        necessity = self.necessity_by_clause.get(str(requirement.clause_id))
        if necessity is None:
            from evidence.parameter_necessity import (
                classify_requirement_necessity,
            )

            necessity = classify_requirement_necessity(requirement)
            self.necessity_by_clause[necessity.clause_id] = necessity
        return necessity

    def _actionable_unresolved_items(self) -> list[Any]:
        """
        M9: unresolved missing-data items whose referenced parameters
        are already available in the test case are spurious. They are
        excluded from consistency/status reasoning here and from
        retrieval planning in System D.
        """

        actionable, _spurious = filter_actionable_unresolved_items(
            list(self.reasoning_output.unresolved_items),
            self.test_case,
        )
        return actionable

    # ------------------------------------------------------------------
    # Context indexing
    # ------------------------------------------------------------------

    def _retrieved_clause_ids(self) -> set[str]:
        clauses: set[str] = set()

        for context in self.retrieved_context:
            clause_id = getattr(context, "clause_id", None)

            if clause_id:
                clauses.add(clause_id)

            section_context = getattr(
                context,
                "section_context",
                None,
            )

            if section_context:
                clauses.add(section_context)

            for ancestor in getattr(
                context,
                "section_ancestors",
                [],
            ):
                clauses.add(ancestor)

        return clauses

    # ------------------------------------------------------------------
    # Grounding
    # ------------------------------------------------------------------

    def _validate_grounding(self) -> None:
        retrieved_clauses = self._retrieved_clause_ids()

        for requirement in self.reasoning_output.requirements:
            clause_id = requirement.clause_id

            if clause_id not in retrieved_clauses:
                self.issues.append(
                    ValidationIssue(
                        category=ValidationCategory.GROUNDING,
                        message=(
                            f"Requirement {clause_id} is not "
                            "supported by retrieved context."
                        ),
                        clause_id=clause_id,
                        requirement_id=clause_id,
                    )
                )

            for provenance in requirement.provenance:
                if (
                    provenance.clause_id
                    and provenance.clause_id not in retrieved_clauses
                ):
                    self.issues.append(
                        ValidationIssue(
                            category=ValidationCategory.GROUNDING,
                            message=(
                                f"Provenance references clause "
                                f"{provenance.clause_id}, which is not "
                                "present in retrieved context."
                            ),
                            clause_id=provenance.clause_id,
                            requirement_id=clause_id,
                        )
                    )

    # ------------------------------------------------------------------
    # Dependencies
    # ------------------------------------------------------------------

    def _validate_dependencies(self) -> None:
        retrieved_clauses = self._retrieved_clause_ids()

        for requirement in self.reasoning_output.requirements:
            for dependency in requirement.dependencies:
                if dependency.clause_id not in retrieved_clauses:
                    self.issues.append(
                        ValidationIssue(
                            category=ValidationCategory.DEPENDENCY,
                            message=(
                                f"Dependency clause "
                                f"{dependency.clause_id} is not "
                                "present in retrieved context."
                            ),
                            clause_id=dependency.clause_id,
                            requirement_id=requirement.clause_id,
                        )
                    )

    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------

    def _available_parameter_ids(self) -> set[str]:
        parameter_ids: set[str] = set()

        instrument = getattr(
            self.test_case,
            "instrument",
            {},
        )

        test_data = getattr(
            self.test_case,
            "test_data",
            {},
        )

        if isinstance(instrument, dict):
            parameter_ids.update(instrument.keys())
            for k in instrument.keys():
                parameter_ids.update(PARAM_SYNONYM_MAP.get(k, ()))

        if isinstance(test_data, dict):
            parameter_ids.update(test_data.keys())
            for k in test_data.keys():
                parameter_ids.update(PARAM_SYNONYM_MAP.get(k, ()))

        for evidence in getattr(
            self.test_case,
            "evidence",
            [],
        ):
            data = getattr(evidence, "data", {})

            if isinstance(data, dict):
                parameter_ids.update(data.keys())
                for k in data.keys():
                    parameter_ids.update(PARAM_SYNONYM_MAP.get(k, ()))

        return parameter_ids

    def _validate_calculations_and_criteria(self) -> None:
        """
        Criterion and Calculation Sanity Checking:
        - Check that calculation dependencies form an acyclic graph and are topologically sound.
        - Check that operators are valid in M3.
        - Check that criteria reference domain parameters and are not contradictory.
        """
        for requirement in self.reasoning_output.requirements:
            clause_id = requirement.clause_id
            defined_in_calcs: set[str] = set()

            # M9: cross-calculation cycle detection (DAG check).
            necessity = self._necessity_for(requirement)
            if necessity.has_calculation_cycle:
                self.issues.append(
                    ValidationIssue(
                        category=ValidationCategory.DEPENDENCY,
                        message=(
                            f"Circular dependency across calculations in clause "
                            f"{clause_id}: the calculation graph contains a cycle."
                        ),
                        clause_id=clause_id,
                        requirement_id=clause_id,
                    )
                )

            for calc_reasoning in requirement.calculations:
                calc = getattr(calc_reasoning, "calculation", calc_reasoning)
                out_pid = getattr(calc, "output_parameter_id", None)
                if not out_pid:
                    self.issues.append(
                        ValidationIssue(
                            category=ValidationCategory.EXPRESSION,
                            message=f"Calculation in clause {clause_id} missing output_parameter_id.",
                            clause_id=clause_id,
                            requirement_id=clause_id,
                        )
                    )
                    continue

                # Check expression operator
                expr = getattr(calc, "expression", None)
                op = getattr(expr, "operator", None) or getattr(expr, "function", None)
                if op and op not in VALID_M3_OPERATORS:
                    self.issues.append(
                        ValidationIssue(
                            category=ValidationCategory.EXPRESSION,
                            message=f"Unsupported operator '{op}' in calculation '{getattr(calc, 'calculation_id', out_pid)}'.",
                            clause_id=clause_id,
                            requirement_id=clause_id,
                        )
                    )

                # Check self-dependency / cycle
                input_params = extract_referenced_parameters(expr)
                if out_pid in input_params:
                    self.issues.append(
                        ValidationIssue(
                            category=ValidationCategory.DEPENDENCY,
                            message=f"Circular calculation dependency: parameter '{out_pid}' references itself.",
                            clause_id=clause_id,
                            requirement_id=clause_id,
                            parameter_id=out_pid,
                        )
                    )

                defined_in_calcs.add(out_pid)

            for crit_reasoning in requirement.criteria:
                crit = getattr(crit_reasoning, "criterion", crit_reasoning)
                expr = getattr(crit, "expression", None)
                op = getattr(expr, "operator", None) or getattr(expr, "function", None)
                if op and op not in VALID_M3_OPERATORS:
                    self.issues.append(
                        ValidationIssue(
                            category=ValidationCategory.EXPRESSION,
                            message=f"Unsupported operator '{op}' in criterion '{getattr(crit, 'criterion_id', 'unknown')}'.",
                            clause_id=clause_id,
                            requirement_id=clause_id,
                        )
                    )

                # Check that criterion references parameters or is an explicit check
                crit_params = extract_referenced_parameters(expr)
                if not crit_params and getattr(expr, "expression_type", None) == "comparison":
                    # E.g. 1 == 2 or True == False
                    left_val = getattr(getattr(expr, "left", None), "value", None)
                    right_val = getattr(getattr(expr, "right", None), "value", None)
                    if left_val is not None and right_val is not None and left_val != right_val:
                        self.issues.append(
                            ValidationIssue(
                                category=ValidationCategory.CONSISTENCY,
                                message=f"Contradictory constant criterion in clause {clause_id}: {left_val!r} {op} {right_val!r}.",
                                clause_id=clause_id,
                                requirement_id=clause_id,
                            )
                        )

    def _validate_parameters(self) -> None:
        available = self._available_parameter_ids()

        instrument = getattr(self.test_case, "instrument", {})
        test_data = getattr(self.test_case, "test_data", {})
        evidence_list = getattr(self.test_case, "evidence", [])

        for requirement in self.reasoning_output.requirements:
            # M9 Minimal Evidence Principle: the blocking set is the
            # deterministic necessity classification (criterion closure
            # through the calculation graph), which overrides any
            # LLM-proposed necessity classes.
            necessity = self._necessity_for(requirement)
            referenced_params = extract_referenced_parameters(requirement)

            for parameter in requirement.required_parameters:
                pid = parameter.parameter_id
                # A missing parameter is only a blocking DATA issue if it
                # is necessary to evaluate the applicable regulatory
                # criterion (or if no criteria exist — legacy fallback).
                # Ablation: necessity classification off -> conservative
                # pre-M9 semantics (every declared required param blocks).
                if self.use_necessity_classification:
                    is_needed = necessity.is_blocking_parameter(pid)
                else:
                    is_needed = True

                if (
                    parameter.required
                    and parameter.source == "test_case"
                    and not parameter_is_available(pid, available)
                    and is_needed
                ):
                    self.issues.append(
                        ValidationIssue(
                            category=ValidationCategory.DATA,
                            message=(
                                f"Required parameter "
                                f"{pid} is missing "
                                "from the test case."
                            ),
                            parameter_id=pid,
                            requirement_id=requirement.clause_id,
                        )
                    )
                elif parameter.source == "test_case" or pid in referenced_params:
                    # Check for conflicting values under aliases across sources
                    synonyms = (pid,) + PARAM_SYNONYM_MAP.get(pid, ())
                    found: list[tuple[str, Any]] = []
                    if isinstance(instrument, dict):
                        for s in synonyms:
                            if s in instrument:
                                found.append((f"instrument.{s}", instrument[s]))
                    if isinstance(test_data, dict):
                        for s in synonyms:
                            if s in test_data:
                                found.append((f"test_data.{s}", test_data[s]))
                    for ev in evidence_list:
                        ev_data = getattr(ev, "data", {})
                        ev_id = getattr(ev, "evidence_id", "unknown")
                        if isinstance(ev_data, dict):
                            for s in synonyms:
                                if s in ev_data:
                                    found.append((f"evidence:{ev_id}.{s}", ev_data[s]))

                    if len(found) > 1:
                        first_src, first_val = found[0]
                        for other_src, other_val in found[1:]:
                            if _values_are_conflicting(first_val, other_val):
                                self.issues.append(
                                    ValidationIssue(
                                        category=ValidationCategory.DATA,
                                        message=(
                                            f"Conflicting values detected for parameter '{pid}' "
                                            f"between {first_src} ({first_val!r}) and {other_src} ({other_val!r})."
                                        ),
                                        parameter_id=pid,
                                        requirement_id=requirement.clause_id,
                                    )
                                )
                                break

    # ------------------------------------------------------------------
    # Evidence
    # ------------------------------------------------------------------

    def _available_evidence_ids(self) -> set[str]:
        return {
            evidence.evidence_id
            for evidence in getattr(
                self.test_case,
                "evidence",
                [],
            )
        }

    def _validate_evidence(self) -> None:
        available = self._available_evidence_ids()

        for requirement in self.reasoning_output.requirements:
            # M9 Minimal Evidence Principle: only evidence that is
            # deterministically classified as base_regulatory_required
            # (or conservatively all required evidence when no criteria
            # exist) may block. This replaces the previous
            # required_for attribute lookup, which never resolved
            # because EvidenceRequirement has no such field.
            necessity = self._necessity_for(requirement)

            for evidence in requirement.required_evidence:
                if self.use_necessity_classification:
                    evidence_blocks = necessity.is_blocking_evidence(
                        evidence.evidence_id
                    )
                else:
                    # Ablation: conservative pre-M9 semantics.
                    evidence_blocks = True
                if (
                    evidence.required
                    and evidence.evidence_id not in available
                    and evidence_blocks
                ):
                    self.issues.append(
                        ValidationIssue(
                            category=ValidationCategory.DATA,
                            message=(
                                f"Required evidence "
                                f"{evidence.evidence_id} is missing."
                            ),
                            requirement_id=requirement.clause_id,
                        )
                    )

    # ------------------------------------------------------------------
    # Consistency
    # ------------------------------------------------------------------

    def _validate_consistency(self) -> None:
        actionable_unresolved = self._actionable_unresolved_items()

        if (
            self.reasoning_output.status
            == ReasoningStatus.READY
            and not self.reasoning_output.requirements
            and not actionable_unresolved
        ):
            # M9 structural completeness: a READY output that contains
            # neither requirements nor actionable unresolved items has
            # expressed nothing the pipeline can act on. Valid JSON
            # does not by itself guarantee semantic completeness.
            self.issues.append(
                ValidationIssue(
                    category=ValidationCategory.CONSISTENCY,
                    message=(
                        "Reasoning status is READY but the structured "
                        "output is empty: no requirements and no "
                        "actionable unresolved items were provided."
                    ),
                )
            )

        if (
            self.reasoning_output.status
            == ReasoningStatus.READY
            and actionable_unresolved
        ):
            self.issues.append(
                ValidationIssue(
                    category=ValidationCategory.CONSISTENCY,
                    message=(
                        "Reasoning status is READY but unresolved "
                        "items are present."
                    )
                )
            )

        if (
            self.reasoning_output.status
            == ReasoningStatus.INSUFFICIENT_DATA
        ):
            has_data_issue = any(
                issue.category == ValidationCategory.DATA
                for issue in self.issues
            )

            if not has_data_issue:
                unresolved_data = any(
                    item.category.value == "missing_data"
                    for item in self._actionable_unresolved_items()
                )

                if not unresolved_data:
                    self.issues.append(
                        ValidationIssue(
                            category=ValidationCategory.CONSISTENCY,
                            message=(
                                "Reasoning is marked "
                                "INSUFFICIENT_DATA but no missing "
                                "data condition was identified."
                            )
                        )
                    )

    # ------------------------------------------------------------------
    # Final status
    # ------------------------------------------------------------------

    def _determine_status(self) -> ValidationStatus:
        """
        Determine the validation status using deterministic precedence.

        Priority:

            1. INSUFFICIENT_CONTEXT
            2. INSUFFICIENT_DATA
            3. INVALID
            4. VALID

        Context takes precedence over missing data because without
        sufficient regulatory context we cannot safely establish the
        applicable regulatory interpretation.

        A READY output containing unresolved missing-data items is
        therefore treated as INSUFFICIENT_DATA rather than merely
        INVALID.
        """

        if not self.issues:
            return ValidationStatus.VALID

        categories = {
            issue.category
            for issue in self.issues
        }

        # --------------------------------------------------------------
        # 1. Regulatory context has highest priority.
        # --------------------------------------------------------------

        if (
            ValidationCategory.GROUNDING in categories
            or ValidationCategory.DEPENDENCY in categories
        ):
            return ValidationStatus.INSUFFICIENT_CONTEXT

        # --------------------------------------------------------------
        # 2. Missing test data/evidence has second priority.
        # --------------------------------------------------------------

        if ValidationCategory.DATA in categories:
            return ValidationStatus.INSUFFICIENT_DATA

        # A READY reasoning output containing an unresolved item is
        # inconsistent. If the unresolved item itself identifies
        # missing data, classify the result as INSUFFICIENT_DATA.
        # M9: spurious items (claimed missing but actually available)
        # are excluded from this determination.
        actionable_unresolved = self._actionable_unresolved_items()
        if (
            self.reasoning_output.status == ReasoningStatus.READY
            and actionable_unresolved
        ):
            has_missing_data = any(
                item.category.value == "missing_data"
                for item in actionable_unresolved
            )

            if has_missing_data:
                return ValidationStatus.INSUFFICIENT_DATA

        # --------------------------------------------------------------
        # 3. Remaining issues are reasoning/consistency failures.
        # --------------------------------------------------------------

        return ValidationStatus.INVALID


def validate_reasoning(
    reasoning_output: ReasoningOutput,
    retrieved_context: list[Any],
    test_case: Any,
) -> ValidationResult:
    """
    Convenience wrapper around ReasoningValidator.
    """

    validator = ReasoningValidator(
        reasoning_output=reasoning_output,
        retrieved_context=retrieved_context,
        test_case=test_case,
    )

    return validator.validate()


__all__ = [
    "ValidationStatus",
    "ValidationCategory",
    "ValidationIssue",
    "ValidationResult",
    "ReasoningValidator",
    "validate_reasoning",
]