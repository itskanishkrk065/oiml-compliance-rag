from __future__ import annotations

import pytest

from llm.llm_reasoning_schema import (
    LLMApplicability,
    LLMCalculation,
    LLMCriterion,
    LLMExpression,
    LLMObligation,
    LLMObligationType,
    LLMParameter,
    LLMReasoningOutput,
    LLMReasoningStatus,
    LLMRequirement,
)
from llm.reasoning_canonicalizer import (
    CanonicalizationError,
    ReasoningCanonicalizer,
)
from scripts.schema_v1 import (
    ArithmeticExpression,
    ComparisonExpression,
    FunctionExpression,
    LiteralExpression,
    ParameterReferenceExpression,
)
from scripts.reasoning_schema import (
    ObligationType,
    ReasoningStatus,
)


def make_requirement(
    *,
    clause_id: str = "3.5.1",
    applicability_status: str = "true",
    condition=None,
    obligations=None,
    parameters=None,
    calculations=None,
    criteria=None,
    evidence=None,
    dependencies=None,
):
    return LLMRequirement(
        clause_id=clause_id,
        interpretation="Interpret the requirement.",
        applicability=LLMApplicability(
            status=applicability_status,
            condition=condition,
            explanation="The requirement applies.",
        ),
        obligations=obligations or [],
        required_parameters=parameters or [],
        calculations=calculations or [],
        criteria=criteria or [],
        required_evidence=evidence or [],
        dependencies=dependencies or [],
    )


def make_output(requirements):
    return LLMReasoningOutput(
        reasoning_id="M5-test",
        status=LLMReasoningStatus.READY,
        requirements=requirements,
        unresolved_items=[],
        overall_interpretation="Test reasoning.",
    )


def make_parameter_reference(
    parameter_id: str,
):
    return {
        "expression_type": "parameter_reference",
        "parameter_id": parameter_id,
    }


def make_literal(
    value,
):
    return {
        "expression_type": "literal",
        "value": value,
    }


def make_comparison(
    *,
    operator: str,
    left,
    right,
):
    return {
        "expression_type": "comparison",
        "operator": operator,
        "left": left,
        "right": right,
    }


def test_basic_requirement_is_canonicalized():
    output = make_output([
        make_requirement()
    ])

    result = ReasoningCanonicalizer().canonicalize(output)

    assert result.reasoning_id == "M5-test"
    assert result.status == ReasoningStatus.READY
    assert len(result.requirements) == 1

    requirement = result.requirements[0]

    assert requirement.clause_id == "3.5.1"
    assert requirement.interpretation == "Interpret the requirement."
    assert requirement.applicability.status == "true"


def test_status_mapping():
    for llm_status, expected_status in [
        (
            LLMReasoningStatus.READY,
            ReasoningStatus.READY,
        ),
        (
            LLMReasoningStatus.INSUFFICIENT_CONTEXT,
            ReasoningStatus.INSUFFICIENT_CONTEXT,
        ),
        (
            LLMReasoningStatus.INSUFFICIENT_DATA,
            ReasoningStatus.INSUFFICIENT_DATA,
        ),
        (
            LLMReasoningStatus.INVALID_REASONING,
            ReasoningStatus.INVALID_REASONING,
        ),
        (
            LLMReasoningStatus.UNSUPPORTED,
            ReasoningStatus.UNSUPPORTED,
        ),
    ]:
        output = LLMReasoningOutput(
            reasoning_id="status-test",
            status=llm_status,
            requirements=[],
            unresolved_items=[],
            overall_interpretation="Status test.",
        )

        result = ReasoningCanonicalizer().canonicalize(output)

        assert result.status == expected_status


def test_parameter_is_canonicalized():
    parameter = LLMParameter(
        parameter_id="load",
        description="Applied test load.",
        required=True,
        source="test_case",
    )

    output = make_output([
        make_requirement(
            parameters=[parameter]
        )
    ])

    result = ReasoningCanonicalizer().canonicalize(output)

    canonical = result.requirements[0].required_parameters[0]

    assert canonical.parameter_id == "load"
    assert canonical.description == "Applied test load."
    assert canonical.required is True
    assert canonical.source == "test_case"


def test_obligation_type_is_mapped():
    obligation = LLMObligation(
        obligation_id="mpe_check",
        description="Measured error must satisfy MPE.",
        obligation_type=LLMObligationType.NUMERICAL,
        subject="instrument indication",
    )

    output = make_output([
        make_requirement(
            obligations=[obligation]
        )
    ])

    result = ReasoningCanonicalizer().canonicalize(output)

    canonical = result.requirements[0].obligations[0]

    assert canonical.obligation_type == ObligationType.NUMERICAL
    assert canonical.subject == "instrument indication"


def test_all_obligation_types_are_mapped():
    canonicalizer = ReasoningCanonicalizer()

    mappings = [
        (
            LLMObligationType.NUMERICAL,
            ObligationType.NUMERICAL,
        ),
        (
            LLMObligationType.QUALITATIVE,
            ObligationType.QUALITATIVE,
        ),
        (
            LLMObligationType.BEHAVIORAL,
            ObligationType.BEHAVIORAL,
        ),
        (
            LLMObligationType.STRUCTURAL,
            ObligationType.STRUCTURAL,
        ),
        (
            LLMObligationType.INFORMATION,
            ObligationType.INFORMATION,
        ),
        (
            LLMObligationType.PROHIBITION,
            ObligationType.BEHAVIORAL,
        ),
        (
            LLMObligationType.CAPABILITY,
            ObligationType.NUMERICAL,
        ),
    ]

    for llm_type, expected_type in mappings:
        obligation = LLMObligation(
            obligation_id="test",
            description="Test obligation.",
            obligation_type=llm_type,
            subject="instrument",
        )

        output = make_output([
            make_requirement(
                obligations=[obligation]
            )
        ])

        result = canonicalizer.canonicalize(output)

        actual = result.requirements[0].obligations[0]

        assert actual.obligation_type == expected_type


def test_conditional_applicability_is_canonicalized():
    condition = make_comparison(
        operator="gt",
        left=make_parameter_reference("n"),
        right=make_literal(4),
    )

    output = make_output([
        make_requirement(
            clause_id="3.6.2.2",
            applicability_status="conditional",
            condition=condition,
        )
    ])

    result = ReasoningCanonicalizer().canonicalize(
        output
    )

    applicability = (
        result.requirements[0]
        .applicability
    )

    assert applicability.status == "true"
    assert applicability.condition is not None

    assert isinstance(
        applicability.condition,
        ComparisonExpression,
    )

    assert applicability.condition.operator == "gt"

    assert isinstance(
        applicability.condition.left,
        ParameterReferenceExpression,
    )

    assert (
        applicability.condition.left.parameter_id
        == "n"
    )

    assert isinstance(
        applicability.condition.right,
        LiteralExpression,
    )

    assert (
        applicability.condition.right.value
        == 4
    )


def test_conditional_applicability_with_llm_expression_object():
    condition = LLMExpression(
        expression_type="comparison",
        operator="gt",
        left=LLMExpression(
            expression_type="parameter_reference",
            parameter_id="n",
        ),
        right=LLMExpression(
            expression_type="literal",
            value=4,
        ),
    )

    output = make_output([
        make_requirement(
            clause_id="3.6.2.2",
            applicability_status="conditional",
            condition=condition,
        )
    ])

    result = ReasoningCanonicalizer().canonicalize(
        output
    )

    applicability = (
        result.requirements[0]
        .applicability
    )

    assert applicability.status == "true"

    assert isinstance(
        applicability.condition,
        ComparisonExpression,
    )

    assert (
        applicability.condition.operator
        == "gt"
    )

    assert (
        applicability.condition.left.parameter_id
        == "n"
    )

    assert (
        applicability.condition.right.value
        == 4
    )


def test_conditional_applicability_requires_condition():
    output = make_output([
        make_requirement(
            clause_id="3.6.2.2",
            applicability_status="conditional",
            condition=None,
        )
    ])

    with pytest.raises(
        CanonicalizationError,
        match=(
            "conditional applicability requires "
            "a structured condition"
        ),
    ):
        ReasoningCanonicalizer().canonicalize(
            output
        )


def test_conditional_applicability_does_not_parse_explanation():
    output = make_output([
        make_requirement(
            clause_id="3.6.2.2",
            applicability_status="conditional",
            condition=None,
        )
    ])

    output.requirements[0].applicability.explanation = (
        "Applies only when n > 4."
    )

    with pytest.raises(
        CanonicalizationError,
        match=(
            "natural-language explanation must not "
            "be parsed as a substitute"
        ),
    ):
        ReasoningCanonicalizer().canonicalize(
            output
        )


def test_conditional_applicability_rejects_malformed_condition():
    malformed_condition = {
        "expression_type": "comparison",
        "operator": "gt",
        "left": make_parameter_reference("n"),
    }

    output = make_output([
        make_requirement(
            clause_id="3.6.2.2",
            applicability_status="conditional",
            condition=malformed_condition,
        )
    ])

    with pytest.raises(
        CanonicalizationError,
        match="comparison requires a right expression",
    ):
        ReasoningCanonicalizer().canonicalize(
            output
        )


def test_conditional_logical_applicability_is_canonicalized():
    condition = {
        "expression_type": "logical",
        "operator": "and",
        "operands": [
            make_comparison(
                operator="gt",
                left=make_parameter_reference("n"),
                right=make_literal(4),
            ),
            make_comparison(
                operator="lte",
                left=make_parameter_reference("Max"),
                right=make_literal(3000),
            ),
        ],
    }

    output = make_output([
        make_requirement(
            clause_id="3.6.2.2",
            applicability_status="conditional",
            condition=condition,
        )
    ])

    result = ReasoningCanonicalizer().canonicalize(
        output
    )

    applicability = (
        result.requirements[0]
        .applicability
    )

    assert applicability.status == "true"
    assert applicability.condition is not None

    from scripts.schema_v1 import LogicalExpression

    assert isinstance(
        applicability.condition,
        LogicalExpression,
    )

    assert applicability.condition.operator == "and"
    assert len(
        applicability.condition.operands
    ) == 2


def test_unconditional_true_with_condition_is_supported():
    condition = make_comparison(
        operator="gt",
        left=make_parameter_reference("n"),
        right=make_literal(4),
    )

    output = make_output([
        make_requirement(
            clause_id="3.6.2.2",
            applicability_status="true",
            condition=condition,
        )
    ])

    result = ReasoningCanonicalizer().canonicalize(
        output
    )

    applicability = (
        result.requirements[0]
        .applicability
    )

    assert applicability.status == "true"
    assert isinstance(
        applicability.condition,
        ComparisonExpression,
    )


def test_calculation_is_canonicalized():
    calculation = LLMCalculation(
        calculation_id="calculate_m",
        output_parameter_id="m",
        operation="divide",
        arguments=["load", "e"],
        explanation="Calculate verification scale count.",
    )

    output = make_output([
        make_requirement(
            calculations=[calculation]
        )
    ])

    result = ReasoningCanonicalizer().canonicalize(output)

    canonical = (
        result.requirements[0]
        .calculations[0]
        .calculation
    )

    assert canonical.calculation_id == "calculate_m"
    assert canonical.output_parameter_id == "m"

    expression = canonical.expression

    assert isinstance(expression, ArithmeticExpression)
    assert expression.operator == "divide"
    assert len(expression.operands) == 2

    assert isinstance(
        expression.operands[0],
        ParameterReferenceExpression,
    )
    assert expression.operands[0].parameter_id == "load"

    assert isinstance(
        expression.operands[1],
        ParameterReferenceExpression,
    )
    assert expression.operands[1].parameter_id == "e"


def test_criterion_comparison_is_canonicalized():
    criterion = LLMCriterion(
        criterion_id="mpe_error_check",
        criterion_type="numeric_comparison",
        operator="lte",
        left="abs(observed_error)",
        right="MPE",
        explanation="Measured error must not exceed MPE.",
    )

    output = make_output([
        make_requirement(
            criteria=[criterion]
        )
    ])

    result = ReasoningCanonicalizer().canonicalize(output)

    canonical = (
        result.requirements[0]
        .criteria[0]
        .criterion
    )

    assert canonical.criterion_type.value == "numeric"
    assert isinstance(
        canonical.expression,
        ComparisonExpression,
    )

    expression = canonical.expression

    assert expression.operator == "lte"

    assert isinstance(
        expression.left,
        FunctionExpression,
    )

    assert expression.left.function == "abs"

    assert isinstance(
        expression.left.arguments[0],
        ParameterReferenceExpression,
    )

    assert (
        expression.left.arguments[0].parameter_id
        == "observed_error"
    )

    assert isinstance(
        expression.right,
        ParameterReferenceExpression,
    )

    assert expression.right.parameter_id == "MPE"


def test_arithmetic_expression_string_is_parsed():
    criterion = LLMCriterion(
        criterion_id="test",
        criterion_type="numeric_comparison",
        operator="lte",
        left="load / e",
        right="3000",
        explanation="Test arithmetic parsing.",
    )

    output = make_output([
        make_requirement(
            criteria=[criterion]
        )
    ])

    result = ReasoningCanonicalizer().canonicalize(output)

    expression = (
        result.requirements[0]
        .criteria[0]
        .criterion
        .expression
    )

    assert isinstance(expression, ComparisonExpression)
    assert isinstance(
        expression.left,
        ArithmeticExpression,
    )
    assert expression.left.operator == "divide"

    assert isinstance(
        expression.right,
        LiteralExpression,
    )
    assert expression.right.value == 3000


def test_unresolved_applicability_is_rejected():
    output = make_output([
        make_requirement(
            applicability_status="unresolved"
        )
    ])

    with pytest.raises(
        CanonicalizationError,
        match="unresolved applicability",
    ):
        ReasoningCanonicalizer().canonicalize(output)


def test_unsupported_calculation_operation_is_rejected():
    calculation = LLMCalculation(
        calculation_id="bad",
        output_parameter_id="x",
        operation="determine_mpe",
        arguments=["load"],
        explanation="Unsupported operation.",
    )

    output = make_output([
        make_requirement(
            calculations=[calculation]
        )
    ])

    with pytest.raises(
        CanonicalizationError,
        match="unsupported calculation operation",
    ):
        ReasoningCanonicalizer().canonicalize(output)


def test_unsupported_criterion_operator_is_rejected():
    criterion = LLMCriterion(
        criterion_id="bad",
        criterion_type="numeric_comparison",
        operator="determine_applicable_mpe",
        left="load",
        right="MPE",
        explanation="Not executable.",
    )

    output = make_output([
        make_requirement(
            criteria=[criterion]
        )
    ])

    with pytest.raises(
        CanonicalizationError,
        match="unsupported criterion operator",
    ):
        ReasoningCanonicalizer().canonicalize(output)


def test_unresolved_items_are_preserved():
    from llm.llm_reasoning_schema import (
        LLMUnresolvedCategory,
        LLMUnresolvedItem,
    )

    item = LLMUnresolvedItem(
        item_id="missing_mpe",
        category=LLMUnresolvedCategory.MISSING_CONTEXT,
        description="MPE table is missing.",
        clause_id="3.5.1",
        required_for=["mpe_error_check"],
    )

    output = LLMReasoningOutput(
        reasoning_id="unresolved-test",
        status=LLMReasoningStatus.INSUFFICIENT_CONTEXT,
        requirements=[],
        unresolved_items=[item],
        overall_interpretation="Context is insufficient.",
    )

    result = ReasoningCanonicalizer().canonicalize(output)

    assert result.status == ReasoningStatus.INSUFFICIENT_CONTEXT
    assert len(result.unresolved_items) == 1

    canonical = result.unresolved_items[0]

    assert canonical.item_id == "missing_mpe"
    assert canonical.category.value == "missing_context"
    assert canonical.clause_id == "3.5.1"
    assert canonical.required_for == ["mpe_error_check"]


def test_provenance_is_created():
    output = make_output([
        make_requirement(
            clause_id="3.5.1"
        )
    ])

    result = ReasoningCanonicalizer().canonicalize(output)

    requirement = result.requirements[0]

    assert len(requirement.provenance) == 1
    assert requirement.provenance[0].clause_id == "3.5.1"
    assert (
        requirement.provenance[0].source_type.value
        == "regulatory"
    )

    assert len(result.provenance) == 1
    assert result.provenance[0].clause_id == "3.5.1"


def test_multiple_requirements_create_multiple_provenance_entries():
    output = make_output([
        make_requirement(clause_id="3.5.1"),
        make_requirement(clause_id="3.1.1"),
    ])

    result = ReasoningCanonicalizer().canonicalize(output)

    assert len(result.requirements) == 2

    clauses = {
        provenance.clause_id
        for provenance in result.provenance
    }

    assert clauses == {"3.5.1", "3.1.1"}


def test_empty_reasoning_output_is_valid():
    output = LLMReasoningOutput(
        reasoning_id="empty",
        status=LLMReasoningStatus.INSUFFICIENT_CONTEXT,
        requirements=[],
        unresolved_items=[],
        overall_interpretation="No usable reasoning.",
    )

    result = ReasoningCanonicalizer().canonicalize(output)

    assert result.reasoning_id == "empty"
    assert result.status == ReasoningStatus.INSUFFICIENT_CONTEXT
    assert result.requirements == []


def test_non_llm_output_is_rejected():
    with pytest.raises(TypeError):
        ReasoningCanonicalizer().canonicalize(
            {"reasoning_id": "invalid"}
        )