from __future__ import annotations

import ast
from typing import Any

from llm.llm_reasoning_schema import (
    LLMApplicability,
    LLMCalculation,
    LLMCriterion,
    LLMDependency,
    LLMEvidenceRequirement,
    LLMExpression,
    LLMObligation,
    LLMObligationType,
    LLMParameter,
    LLMReasoningOutput,
    LLMReasoningStatus,
    LLMRequirement,
    LLMUnresolvedItem,
)
from scripts.reasoning_schema import (
    ApplicabilityReasoning,
    CalculationReasoning,
    CriterionReasoning,
    Dependency,
    EvidenceRequirement,
    EvidenceType,
    ObligationReasoning,
    ObligationType,
    ParameterRequirement,
    ReasoningOutput,
    ReasoningProvenance,
    ReasoningStatus,
    RequirementReasoning,
    SourceType,
    UnresolvedItem,
)
from scripts.schema_v1 import (
    ArithmeticExpression,
    ComparisonExpression,
    FunctionExpression,
    LiteralExpression,
    MembershipExpression,
    ParameterReferenceExpression,
)


class CanonicalizationError(ValueError):
    """
    Raised when an LLM-facing reasoning object cannot be safely converted
    into the canonical M5/M2 representation.
    """


# ---------------------------------------------------------------------------
# Enum mappings
# ---------------------------------------------------------------------------

_STATUS_MAP: dict[LLMReasoningStatus, ReasoningStatus] = {
    LLMReasoningStatus.READY: ReasoningStatus.READY,
    LLMReasoningStatus.INSUFFICIENT_CONTEXT: (
        ReasoningStatus.INSUFFICIENT_CONTEXT
    ),
    LLMReasoningStatus.INSUFFICIENT_DATA: (
        ReasoningStatus.INSUFFICIENT_DATA
    ),
    LLMReasoningStatus.INVALID_REASONING: (
        ReasoningStatus.INVALID_REASONING
    ),
    LLMReasoningStatus.UNSUPPORTED: ReasoningStatus.UNSUPPORTED,
}


_OBLIGATION_TYPE_MAP: dict[LLMObligationType, ObligationType] = {
    LLMObligationType.NUMERICAL: ObligationType.NUMERICAL,
    LLMObligationType.QUALITATIVE: ObligationType.QUALITATIVE,
    LLMObligationType.BEHAVIORAL: ObligationType.BEHAVIORAL,
    LLMObligationType.STRUCTURAL: ObligationType.STRUCTURAL,
    LLMObligationType.INFORMATION: ObligationType.INFORMATION,
    LLMObligationType.PROHIBITION: ObligationType.BEHAVIORAL,
    LLMObligationType.CAPABILITY: ObligationType.NUMERICAL,
}


_EVIDENCE_TYPE_MAP = {
    "test_record": EvidenceType.TEST_RECORD,
    "inspection": EvidenceType.INSPECTION,
    "documentation": EvidenceType.DOCUMENTATION,
    "certificate": EvidenceType.CERTIFICATE,
    "software_record": EvidenceType.SOFTWARE_RECORD,
    "data_record": EvidenceType.DATA_RECORD,
    "physical_examination": EvidenceType.PHYSICAL_EXAMINATION,
    "other": EvidenceType.OTHER,
}


# ---------------------------------------------------------------------------
# LLM-facing parameter source normalization
# ---------------------------------------------------------------------------
#
# The LLM may use more specific descriptions of where a parameter comes
# from. The canonical M5 representation intentionally keeps a smaller,
# controlled vocabulary.
#
# Therefore:
#
#     instrument_specification -> test_case
#     instrument_specification is NOT introduced as a new canonical source.
#
# This preserves the canonical schema while allowing the LLM to describe
# the provenance of instrument-specific data naturally.
#
# Additional LLM-facing aliases can be added here deliberately rather than
# allowing arbitrary source strings into the canonical representation.
# ---------------------------------------------------------------------------

_PARAMETER_SOURCE_MAP = {
    "test_case": "test_case",
    "test_data": "test_case",
    "instrument_data": "test_case",
    "instrument_specification": "test_case",
    "instrument specification": "test_case",
    "instrument_spec": "test_case",
    "test_record": "test_case",
    "test record": "test_case",
    "instrument": "test_case",
    "evidence": "test_case",
    "test_evidence": "test_case",
    "test evidence": "test_case",
    "regulatory_context": "regulatory_context",
    "regulation": "regulatory_context",
    "regulatory": "regulatory_context",
    "derived": "derived",
    "calculation": "derived",
    "calculated": "derived",
}


class ReasoningCanonicalizer:
    """
    Convert the compact LLM reasoning representation into the canonical
    M5/M2 representation.

    This class does not perform compliance evaluation.

    Its responsibility is:

        LLM representation
            ->
        canonical semantic representation

    Numerical/logical evaluation remains the responsibility of M3.

    Conditional applicability is represented canonically as:

        status="true"
        condition=<boolean expression>

    The LLM-facing schema may use:

        status="conditional"

    but the canonical M2/M5 representation intentionally does not
    introduce a separate conditional status.
    """

    ALLOWED_FUNCTIONS = frozenset({"abs", "min", "max"})

    def canonicalize(
        self,
        output: LLMReasoningOutput,
    ) -> ReasoningOutput:
        if not isinstance(output, LLMReasoningOutput):
            raise TypeError(
                "output must be an LLMReasoningOutput"
            )

        return ReasoningOutput(
            reasoning_id=output.reasoning_id,
            status=_STATUS_MAP[output.status],
            requirements=[
                self._canonicalize_requirement(requirement)
                for requirement in output.requirements
            ],
            unresolved_items=[
                self._canonicalize_unresolved_item(item)
                for item in output.unresolved_items
            ],
            overall_interpretation=output.overall_interpretation,
            provenance=self._top_level_provenance(output),
        )

    # ------------------------------------------------------------------
    # Requirements
    # ------------------------------------------------------------------

    def _canonicalize_requirement(
        self,
        requirement: LLMRequirement,
    ) -> RequirementReasoning:
        provenance = self._requirement_provenance(
            requirement.clause_id
        )

        return RequirementReasoning(
            clause_id=requirement.clause_id,
            interpretation=requirement.interpretation,
            applicability=self._canonicalize_applicability(
                requirement.applicability,
                requirement.clause_id,
            ),
            obligations=[
                self._canonicalize_obligation(
                    obligation,
                    requirement.clause_id,
                )
                for obligation in requirement.obligations
            ],
            required_parameters=[
                self._canonicalize_parameter(
                    parameter,
                    requirement.clause_id,
                )
                for parameter in requirement.required_parameters
            ],
            calculations=[
                self._canonicalize_calculation(
                    calculation,
                    requirement.clause_id,
                )
                for calculation in requirement.calculations
            ],
            criteria=[
                self._canonicalize_criterion(
                    criterion,
                    requirement.clause_id,
                )
                for criterion in requirement.criteria
            ],
            required_evidence=[
                self._canonicalize_evidence(
                    evidence,
                    requirement.clause_id,
                )
                for evidence in requirement.required_evidence
            ],
            dependencies=[
                self._canonicalize_dependency(
                    dependency,
                    requirement.clause_id,
                )
                for dependency in requirement.dependencies
            ],
            provenance=provenance,
        )

    # ------------------------------------------------------------------
    # Applicability
    # ------------------------------------------------------------------

    def _canonicalize_applicability(
        self,
        applicability: LLMApplicability,
        clause_id: str,
    ) -> ApplicabilityReasoning:
        status = applicability.status.strip().lower()

        if status not in {
            "true",
            "false",
            "conditional",
            "unresolved",
        }:
            raise CanonicalizationError(
                f"{clause_id}: unsupported applicability status "
                f"{applicability.status!r}"
            )

        if status == "unresolved":
            raise CanonicalizationError(
                f"{clause_id}: unresolved applicability cannot be "
                "represented safely by the canonical applicability model. "
                "Preserve the unresolved item instead of guessing."
            )

        # --------------------------------------------------------------
        # Conditional applicability
        #
        # Canonical representation:
        #
        #     status="true"
        #     condition=<structured boolean expression>
        #
        # The structured condition is authoritative. The explanation is
        # descriptive only and is never parsed as executable logic.
        # --------------------------------------------------------------

        if status == "conditional":
            if applicability.condition is None:
                raise CanonicalizationError(
                    f"{clause_id}: conditional applicability requires "
                    "a structured condition. The natural-language "
                    "explanation must not be parsed as a substitute."
                )

            condition = self._expression_from_mapping(
                applicability.condition,
                clause_id=clause_id,
            )

            return ApplicabilityReasoning(
                status="true",
                condition=condition,
                explanation=applicability.explanation,
                provenance=self._provenance(
                    clause_id=clause_id,
                    explanation=applicability.explanation,
                ),
            )

        # --------------------------------------------------------------
        # Explicit TRUE/FALSE applicability
        #
        # A structured condition may still be present and is preserved.
        # --------------------------------------------------------------

        condition = None

        if applicability.condition is not None:
            condition = self._expression_from_mapping(
                applicability.condition,
                clause_id=clause_id,
            )

        return ApplicabilityReasoning(
            status=status,
            condition=condition,
            explanation=applicability.explanation,
            provenance=self._provenance(
                clause_id=clause_id,
                explanation=applicability.explanation,
            ),
        )

    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------

    def _canonicalize_parameter(
        self,
        parameter: LLMParameter,
        clause_id: str,
    ) -> ParameterRequirement:
        source = parameter.source.strip().lower()

        # Normalize recognized LLM-facing source descriptions into the
        # controlled canonical M5 vocabulary.
        canonical_source = _PARAMETER_SOURCE_MAP.get(source)

        if canonical_source is None:
            if (
                source.endswith("_record")
                or source.endswith("_test")
                or source.endswith("_data")
                or source.endswith("_evidence")
                or "test" in source
                or "record" in source
                or "evidence" in source
                or "instrument" in source
                or "case" in source
                or "data" in source
                or "spec" in source
            ):
                canonical_source = "test_case"
            elif (
                "regulat" in source
                or "standard" in source
                or "oiml" in source
                or "clause" in source
            ):
                canonical_source = "regulatory_context"
            elif (
                "calculat" in source
                or "deriv" in source
                or "computed" in source
            ):
                canonical_source = "derived"
            else:
                raise CanonicalizationError(
                    f"{parameter.parameter_id}: unsupported parameter source "
                    f"{parameter.source!r}"
                )

        return ParameterRequirement(
            parameter_id=parameter.parameter_id,
            description=parameter.description,
            required=parameter.required,
            source=canonical_source,
            necessity=self._normalize_necessity_proposal(
                getattr(parameter, "necessity", None)
            ),
            provenance=self._provenance(
                clause_id=clause_id,
                explanation=(
                    "Parameter identified by the LLM from the supplied "
                    "regulatory reasoning context."
                ),
            ),
        )

    @staticmethod
    def _normalize_necessity_proposal(
        proposal: Any,
    ) -> str | None:
        """
        Normalize an LLM-proposed necessity class.

        The proposal is passed through unchanged when valid and None
        otherwise. Downstream deterministic classification always
        overrides the proposal; invalid proposals never fail
        canonicalization but are discarded.
        """

        if proposal is None:
            return None

        value = str(proposal).strip().lower()

        if value in {
            "base_regulatory_required",
            "supporting_evidence",
            "optional_diagnostic",
        }:
            return value

        return None

    # ------------------------------------------------------------------
    # Obligations
    # ------------------------------------------------------------------

    def _canonicalize_obligation(
        self,
        obligation: LLMObligation,
        clause_id: str,
    ) -> ObligationReasoning:
        return ObligationReasoning(
            obligation_id=obligation.obligation_id,
            description=obligation.description,
            obligation_type=_OBLIGATION_TYPE_MAP[
                obligation.obligation_type
            ],
            subject=obligation.subject,
            provenance=self._provenance(
                clause_id=clause_id,
                explanation=obligation.description,
            ),
        )

    # ------------------------------------------------------------------
    # Calculations
    # ------------------------------------------------------------------

    def _canonicalize_calculation(
        self,
        calculation: LLMCalculation,
        clause_id: str,
    ) -> CalculationReasoning:
        if not calculation.arguments:
            raise CanonicalizationError(
                f"{calculation.calculation_id}: calculation requires "
                "at least one argument."
            )

        expression = self._calculation_expression(
            calculation,
            clause_id,
        )

        canonical = self._make_calculation(
            calculation=calculation,
            expression=expression,
        )

        return CalculationReasoning(
            calculation=canonical,
            explanation=calculation.explanation,
            provenance=self._provenance(
                clause_id=clause_id,
                explanation=calculation.explanation,
            ),
        )

    def _calculation_expression(
        self,
        calculation: LLMCalculation,
        clause_id: str,
    ):
        operation = calculation.operation.strip().lower()

        if operation in self.ALLOWED_FUNCTIONS:
            arguments = [
                self._expression_from_string(
                    argument,
                    clause_id=clause_id,
                )
                for argument in calculation.arguments
            ]
            if operation == "abs" and len(arguments) != 1:
                raise CanonicalizationError(
                    f"{calculation.calculation_id}: abs requires exactly one argument."
                )
            if operation in {"min", "max"} and len(arguments) < 1:
                raise CanonicalizationError(
                    f"{calculation.calculation_id}: {operation} requires at least one argument."
                )
            return FunctionExpression(
                function=operation,
                arguments=arguments,
            )

        if operation == "function":
            if not calculation.arguments:
                raise CanonicalizationError(
                    f"{calculation.calculation_id}: function operation requires arguments."
                )
            if len(calculation.arguments) == 1:
                expr = self._expression_from_string(
                    calculation.arguments[0],
                    clause_id=clause_id,
                )
                if isinstance(expr, FunctionExpression):
                    return expr
                # Default unary function is abs
                return FunctionExpression(
                    function="abs",
                    arguments=[expr],
                )
            elif (
                len(calculation.arguments) >= 2
                and calculation.arguments[0].strip().lower() in self.ALLOWED_FUNCTIONS
            ):
                func_name = calculation.arguments[0].strip().lower()
                arguments = [
                    self._expression_from_string(
                        arg,
                        clause_id=clause_id,
                    )
                    for arg in calculation.arguments[1:]
                ]
                if func_name == "abs" and len(arguments) != 1:
                    raise CanonicalizationError(
                        f"{calculation.calculation_id}: abs requires exactly one argument."
                    )
                return FunctionExpression(
                    function=func_name,
                    arguments=arguments,
                )
            else:
                raise CanonicalizationError(
                    f"{calculation.calculation_id}: unsupported function operation with arguments {calculation.arguments!r}"
                )

        if operation not in {
            "add",
            "subtract",
            "multiply",
            "divide",
        }:
            raise CanonicalizationError(
                f"{calculation.calculation_id}: unsupported calculation "
                f"operation {calculation.operation!r}"
            )

        operands = [
            self._expression_from_string(
                argument,
                clause_id=clause_id,
            )
            for argument in calculation.arguments
        ]

        if operation == "divide" and len(operands) != 2:
            raise CanonicalizationError(
                f"{calculation.calculation_id}: divide requires "
                "exactly two operands."
            )

        if operation in {
            "subtract",
            "multiply",
        } and len(operands) < 2:
            raise CanonicalizationError(
                f"{calculation.calculation_id}: {operation} requires "
                "at least two operands."
            )

        if operation == "add" and len(operands) < 2:
            raise CanonicalizationError(
                f"{calculation.calculation_id}: add requires "
                "at least two operands."
            )

        return ArithmeticExpression(
            operator=operation,
            operands=operands,
        )

    @staticmethod
    def _make_calculation(
        calculation: LLMCalculation,
        expression,
    ):
        from scripts.schema_v1 import Calculation

        return Calculation(
            calculation_id=calculation.calculation_id,
            name=calculation.calculation_id,
            output_parameter_id=calculation.output_parameter_id,
            expression=expression,
            description=calculation.explanation,
        )

    # ------------------------------------------------------------------
    # Criteria
    # ------------------------------------------------------------------

    OPERATOR_ALIASES = {
        "==": "eq",
        "eq": "eq",
        "equal": "eq",
        "equals": "eq",
        "!=": "neq",
        "neq": "neq",
        "ne": "neq",
        "<": "lt",
        "lt": "lt",
        "<=": "lte",
        "lte": "lte",
        "le": "lte",
        ">": "gt",
        "gt": "gt",
        ">=": "gte",
        "gte": "gte",
        "ge": "gte",
        "in": "in",
        "not_in": "not_in",
        "not in": "not_in",
        "contains": "contains",
        "contains_all": "contains_all",
        "multiple_of": "multiple_of",
    }

    def _canonicalize_criterion(
        self,
        criterion: LLMCriterion,
        clause_id: str,
    ) -> CriterionReasoning:
        raw_op = criterion.operator.strip().lower()
        operator = self.OPERATOR_ALIASES.get(raw_op, raw_op)

        if operator in {
            "eq",
            "neq",
            "lt",
            "lte",
            "gt",
            "gte",
        }:
            expression = self._comparison_expression(
                criterion,
                clause_id,
                operator=operator,
            )

        elif operator in {
            "in",
            "not_in",
            "contains",
            "contains_all",
            "multiple_of",
        }:
            expression = self._membership_expression(
                criterion,
                clause_id,
                operator=operator,
            )

        else:
            raise CanonicalizationError(
                f"{criterion.criterion_id}: unsupported criterion "
                f"operator {criterion.operator!r}. "
                "Descriptive benchmark operators are not executable "
                "M2 expressions and must not be guessed."
            )

        criterion_type = self._criterion_type(
            criterion.criterion_type,
            criterion.criterion_id,
        )

        from scripts.schema_v1 import Criterion

        canonical = Criterion(
            criterion_id=criterion.criterion_id,
            criterion_type=criterion_type,
            expression=expression,
            description=criterion.explanation,
        )

        return CriterionReasoning(
            criterion=canonical,
            explanation=criterion.explanation,
            provenance=self._provenance(
                clause_id=clause_id,
                explanation=criterion.explanation,
            ),
        )

    def _comparison_expression(
        self,
        criterion: LLMCriterion,
        clause_id: str,
        operator: str | None = None,
    ):
        if criterion.left is None:
            raise CanonicalizationError(
                f"{criterion.criterion_id}: comparison requires "
                "a left expression."
            )

        if criterion.right is None:
            raise CanonicalizationError(
                f"{criterion.criterion_id}: comparison requires "
                "a right expression."
            )

        op = operator or criterion.operator.strip().lower()
        return ComparisonExpression(
            operator=op,
            left=self._expression_from_string(
                criterion.left,
                clause_id=clause_id,
            ),
            right=self._expression_from_string(
                criterion.right,
                clause_id=clause_id,
            ),
        )

    def _membership_expression(
        self,
        criterion: LLMCriterion,
        clause_id: str,
        operator: str | None = None,
    ):
        if criterion.left is None:
            raise CanonicalizationError(
                f"{criterion.criterion_id}: membership criterion "
                "requires a left expression."
            )

        if criterion.right is None:
            raise CanonicalizationError(
                f"{criterion.criterion_id}: membership criterion "
                "requires a right expression."
            )

        op = operator or criterion.operator.strip().lower()

        value = self._expression_from_string(
            criterion.left,
            clause_id=clause_id,
        )

        if op in {
            "contains",
            "contains_all",
        }:
            reference = self._parse_reference_collection(
                criterion.right,
                clause_id,
            )
        else:
            reference = self._expression_from_string(
                criterion.right,
                clause_id=clause_id,
            )

        return MembershipExpression(
            operator=op,
            value=value,
            reference=reference,
        )

    @staticmethod
    def _criterion_type(
        criterion_type: str,
        criterion_id: str,
    ):
        from scripts.schema_v1 import CriterionType

        value = criterion_type.strip().lower()

        aliases = {
            "numeric_comparison": CriterionType.NUMERIC,
            "numeric": CriterionType.NUMERIC,
            "range": CriterionType.RANGE,
            "equality": CriterionType.EQUALITY,
            "enumeration": CriterionType.ENUMERATION,
            "multiple_of": CriterionType.MULTIPLE_OF,
            "qualitative": CriterionType.QUALITATIVE,
            "behavioral": CriterionType.BEHAVIORAL,
            "stimulus_response": CriterionType.STIMULUS_RESPONSE,
            "capability": CriterionType.CAPABILITY,
            "required_fields": CriterionType.REQUIRED_FIELDS,
        }

        if value not in aliases:
            raise CanonicalizationError(
                f"{criterion_id}: unsupported criterion type "
                f"{criterion_type!r}"
            )

        return aliases[value]

    # ------------------------------------------------------------------
    # Evidence
    # ------------------------------------------------------------------

    def _canonicalize_evidence(
        self,
        evidence: LLMEvidenceRequirement,
        clause_id: str,
    ) -> EvidenceRequirement:
        try:
            evidence_type = _EVIDENCE_TYPE_MAP[
                evidence.evidence_type.value
            ]
        except KeyError as exc:
            raise CanonicalizationError(
                f"{evidence.evidence_id}: unsupported evidence type "
                f"{evidence.evidence_type.value!r}"
            ) from exc

        return EvidenceRequirement(
            evidence_id=evidence.evidence_id,
            description=evidence.description,
            evidence_type=evidence_type,
            required=evidence.required,
            supports=list(evidence.supports),
            necessity=self._normalize_necessity_proposal(
                getattr(evidence, "necessity", None)
            ),
            provenance=self._provenance(
                clause_id=clause_id,
                explanation=evidence.description,
            ),
        )

    # ------------------------------------------------------------------
    # Dependencies
    # ------------------------------------------------------------------

    def _canonicalize_dependency(
        self,
        dependency: LLMDependency,
        clause_id: str,
    ) -> Dependency:
        return Dependency(
            clause_id=dependency.clause_id,
            reason=dependency.reason,
            required=dependency.required,
            provenance=self._provenance(
                clause_id=clause_id,
                explanation=dependency.reason,
            ),
        )

    # ------------------------------------------------------------------
    # Unresolved items
    # ------------------------------------------------------------------

    @staticmethod
    def _canonicalize_unresolved_item(
        item: LLMUnresolvedItem,
    ) -> UnresolvedItem:
        return UnresolvedItem(
            item_id=item.item_id,
            category=item.category.value,
            description=item.description,
            parameter_id=item.parameter_id,
            clause_id=item.clause_id,
            required_for=list(item.required_for),
        )

    # ------------------------------------------------------------------
    # Expression parser
    # ------------------------------------------------------------------

    def _expression_from_string(
        self,
        expression: str,
        clause_id: str,
    ):
        """
        Parse the deliberately small expression language emitted by the LLM.

        Supported:

            load
            e
            MPE
            observed_error
            abs(observed_error)
            min(a, b)
            max(a, b)
            a + b
            a - b
            a * b
            a / b
            numeric literals
            boolean literals
            quoted string literals

        Python eval() is never used.
        """

        if not isinstance(expression, str):
            raise CanonicalizationError(
                f"{clause_id}: expression must be a string."
            )

        expression = expression.strip()

        if not expression:
            raise CanonicalizationError(
                f"{clause_id}: expression must not be empty."
            )

        try:
            tree = ast.parse(
                expression,
                mode="eval",
            )
        except SyntaxError as exc:
            raise CanonicalizationError(
                f"{clause_id}: invalid expression syntax: "
                f"{expression!r}"
            ) from exc

        return self._ast_to_expression(
            tree.body,
            clause_id=clause_id,
        )

    def _ast_to_expression(
        self,
        node: ast.AST,
        clause_id: str,
    ):
        if isinstance(node, ast.Name):
            name_lower = node.id.lower()
            if name_lower == "true":
                return LiteralExpression(value=True)
            if name_lower == "false":
                return LiteralExpression(value=False)
            if name_lower in {"none", "null"}:
                return LiteralExpression(value=None)

            return ParameterReferenceExpression(
                parameter_id=node.id
            )

        if isinstance(node, ast.Constant):
            if isinstance(
                node.value,
                (int, float, str, bool),
            ):
                return LiteralExpression(
                    value=node.value
                )

            raise CanonicalizationError(
                f"{clause_id}: unsupported literal value "
                f"{node.value!r}"
            )

        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.USub):
                operand = self._ast_to_expression(
                    node.operand,
                    clause_id,
                )

                return ArithmeticExpression(
                    operator="subtract",
                    operands=[
                        LiteralExpression(value=0),
                        operand,
                    ],
                )

            if isinstance(node.op, ast.UAdd):
                return self._ast_to_expression(
                    node.operand,
                    clause_id,
                )

            raise CanonicalizationError(
                f"{clause_id}: unsupported unary operator."
            )

        if isinstance(node, ast.BinOp):
            operator_map = {
                ast.Add: "add",
                ast.Sub: "subtract",
                ast.Mult: "multiply",
                ast.Div: "divide",
            }

            operator = None

            for ast_type, name in operator_map.items():
                if isinstance(node.op, ast_type):
                    operator = name
                    break

            if operator is None:
                raise CanonicalizationError(
                    f"{clause_id}: unsupported arithmetic operator."
                )

            return ArithmeticExpression(
                operator=operator,
                operands=[
                    self._ast_to_expression(
                        node.left,
                        clause_id,
                    ),
                    self._ast_to_expression(
                        node.right,
                        clause_id,
                    ),
                ],
            )

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise CanonicalizationError(
                    f"{clause_id}: only simple function names "
                    "are permitted."
                )

            function = node.func.id

            if function not in {
                "abs",
                "min",
                "max",
            }:
                raise CanonicalizationError(
                    f"{clause_id}: unsupported function "
                    f"{function!r}."
                )

            if node.keywords:
                raise CanonicalizationError(
                    f"{clause_id}: keyword arguments are not permitted."
                )

            arguments = [
                self._ast_to_expression(
                    argument,
                    clause_id,
                )
                for argument in node.args
            ]

            if function == "abs" and len(arguments) != 1:
                raise CanonicalizationError(
                    f"{clause_id}: abs() requires exactly one argument."
                )

            if function in {"min", "max"} and len(arguments) < 1:
                raise CanonicalizationError(
                    f"{clause_id}: {function}() requires "
                    "at least one argument."
                )

            return FunctionExpression(
                function=function,
                arguments=arguments,
            )

        raise CanonicalizationError(
            f"{clause_id}: unsupported expression syntax."
        )

    # ------------------------------------------------------------------
    # Structured expression parser
    # ------------------------------------------------------------------

    def _expression_from_mapping(
        self,
        expression: LLMExpression | dict[str, Any] | Any,
        clause_id: str,
    ):
        if hasattr(expression, "model_dump"):
            expression = expression.model_dump(
                exclude_none=True
            )

        if not isinstance(expression, dict):
            return self._expression_from_string(
                str(expression),
                clause_id,
            )

        expression_type = expression.get(
            "expression_type"
        )

        if expression_type is None:
            if "function" in expression:
                expression_type = "function"
            elif "operator" in expression and "left" in expression:
                expression_type = "comparison"
            elif "operator" in expression and "operands" in expression:
                operator = expression["operator"]
                if operator in {"and", "or", "not"}:
                    expression_type = "logical"
                else:
                    expression_type = "arithmetic"
            elif "parameter_id" in expression:
                expression_type = "parameter_reference"
            elif "value" in expression:
                expression_type = "literal"
            elif "reference" in expression:
                expression_type = "membership"

        if expression_type == "literal":
            if "value" not in expression:
                raise CanonicalizationError(
                    f"{clause_id}: literal requires a value."
                )

            return LiteralExpression(
                value=expression["value"]
            )

        if expression_type == "parameter_reference":
            if "parameter_id" not in expression:
                raise CanonicalizationError(
                    f"{clause_id}: parameter_reference requires "
                    "a parameter_id."
                )

            return ParameterReferenceExpression(
                parameter_id=expression["parameter_id"]
            )

        if expression_type == "arithmetic":
            operator = expression.get("operator")

            if operator not in {
                "add",
                "subtract",
                "multiply",
                "divide",
            }:
                raise CanonicalizationError(
                    f"{clause_id}: unsupported arithmetic operator "
                    f"{operator!r}"
                )

            operands = expression.get("operands", [])

            if operator == "divide" and len(operands) != 2:
                raise CanonicalizationError(
                    f"{clause_id}: divide requires exactly two operands."
                )

            if (
                operator in {"subtract", "multiply"}
                and len(operands) < 2
            ):
                raise CanonicalizationError(
                    f"{clause_id}: {operator} requires at least "
                    "two operands."
                )

            if operator == "add" and len(operands) < 2:
                raise CanonicalizationError(
                    f"{clause_id}: add requires at least two operands."
                )

            return ArithmeticExpression(
                operator=operator,
                operands=[
                    self._expression_from_mapping(
                        operand,
                        clause_id,
                    )
                    for operand in operands
                ],
            )

        if expression_type == "function":
            function = expression.get("function")

            if function not in {
                "abs",
                "min",
                "max",
            }:
                raise CanonicalizationError(
                    f"{clause_id}: unsupported function {function!r}"
                )

            arguments = expression.get("arguments", [])

            if function == "abs" and len(arguments) != 1:
                raise CanonicalizationError(
                    f"{clause_id}: abs requires exactly one argument."
                )

            if function in {"min", "max"} and len(arguments) < 1:
                raise CanonicalizationError(
                    f"{clause_id}: {function} requires at least "
                    "one argument."
                )

            return FunctionExpression(
                function=function,
                arguments=[
                    self._expression_from_mapping(
                        argument,
                        clause_id,
                    )
                    for argument in arguments
                ],
            )

        if expression_type == "comparison":
            operator = expression.get("operator")

            if operator not in {
                "eq",
                "neq",
                "lt",
                "lte",
                "gt",
                "gte",
            }:
                raise CanonicalizationError(
                    f"{clause_id}: unsupported comparison operator "
                    f"{operator!r}"
                )

            if "left" not in expression:
                raise CanonicalizationError(
                    f"{clause_id}: comparison requires a left expression."
                )

            if "right" not in expression:
                raise CanonicalizationError(
                    f"{clause_id}: comparison requires a right expression."
                )

            return ComparisonExpression(
                operator=operator,
                left=self._expression_from_mapping(
                    expression["left"],
                    clause_id,
                ),
                right=self._expression_from_mapping(
                    expression["right"],
                    clause_id,
                ),
            )

        if expression_type == "logical":
            operator = expression.get("operator")

            if operator not in {
                "and",
                "or",
                "not",
            }:
                raise CanonicalizationError(
                    f"{clause_id}: unsupported logical operator "
                    f"{operator!r}"
                )

            operands = expression.get("operands", [])

            return self._logical_expression(
                operator=operator,
                operands=operands,
                clause_id=clause_id,
            )

        if expression_type == "membership":
            operator = expression.get("operator")

            if operator not in {
                "in",
                "not_in",
                "contains",
                "contains_all",
                "multiple_of",
            }:
                raise CanonicalizationError(
                    f"{clause_id}: unsupported membership operator "
                    f"{operator!r}"
                )

            if "value" not in expression:
                raise CanonicalizationError(
                    f"{clause_id}: membership requires a value."
                )

            if "reference" not in expression:
                raise CanonicalizationError(
                    f"{clause_id}: membership requires a reference."
                )

            reference = expression["reference"]

            if isinstance(reference, list):
                canonical_reference = [
                    self._expression_from_mapping(
                        item,
                        clause_id,
                    )
                    for item in reference
                ]
            else:
                canonical_reference = (
                    self._expression_from_mapping(
                        reference,
                        clause_id,
                    )
                )

            return MembershipExpression(
                operator=operator,
                value=self._expression_from_mapping(
                    expression["value"],
                    clause_id,
                ),
                reference=canonical_reference,
            )

        raise CanonicalizationError(
            f"{clause_id}: unsupported structured expression type "
            f"{expression_type!r}"
        )

    def _logical_expression(
        self,
        operator: str,
        operands: list[Any],
        clause_id: str,
    ):
        if operator == "not" and len(operands) != 1:
            raise CanonicalizationError(
                f"{clause_id}: not requires exactly one operand."
            )

        if operator in {"and", "or"} and len(operands) < 2:
            raise CanonicalizationError(
                f"{clause_id}: {operator} requires at least "
                "two operands."
            )

        from scripts.schema_v1 import LogicalExpression

        return LogicalExpression(
            operator=operator,
            operands=[
                self._expression_from_mapping(
                    operand,
                    clause_id,
                )
                for operand in operands
            ],
        )

    def _parse_reference_collection(
        self,
        expression: str,
        clause_id: str,
    ):
        expression = expression.strip()

        if not (
            expression.startswith("[")
            and expression.endswith("]")
        ):
            return self._expression_from_string(
                expression,
                clause_id,
            )

        try:
            tree = ast.parse(
                expression,
                mode="eval",
            )
        except SyntaxError as exc:
            raise CanonicalizationError(
                f"{clause_id}: invalid collection expression."
            ) from exc

        if not isinstance(tree.body, ast.List):
            raise CanonicalizationError(
                f"{clause_id}: expected a list expression."
            )

        return [
            self._ast_to_expression(
                element,
                clause_id,
            )
            for element in tree.body.elts
        ]

    # ------------------------------------------------------------------
    # Provenance
    # ------------------------------------------------------------------

    @staticmethod
    def _provenance(
        clause_id: str,
        explanation: str | None = None,
    ) -> list[ReasoningProvenance]:
        return [
            ReasoningProvenance(
                source_type=SourceType.REGULATORY,
                clause_id=clause_id,
                explanation=explanation,
            )
        ]

    @staticmethod
    def _requirement_provenance(
        clause_id: str,
    ) -> list[ReasoningProvenance]:
        return [
            ReasoningProvenance(
                source_type=SourceType.REGULATORY,
                clause_id=clause_id,
                explanation=(
                    "Requirement interpreted from the supplied "
                    "regulatory context."
                ),
            )
        ]

    @staticmethod
    def _top_level_provenance(
        output: LLMReasoningOutput,
    ) -> list[ReasoningProvenance]:
        clauses = sorted(
            {
                requirement.clause_id
                for requirement in output.requirements
            }
        )

        return [
            ReasoningProvenance(
                source_type=SourceType.LLM_INTERPRETATION,
                clause_id=clause_id,
                explanation=(
                    "Canonicalized from LLM reasoning output."
                ),
            )
            for clause_id in clauses
        ]


__all__ = [
    "CanonicalizationError",
    "ReasoningCanonicalizer",
]