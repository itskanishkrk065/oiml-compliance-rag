"""
OIML R 76 — Deterministic Evaluator Validation

M3.2
Tests the deterministic evaluation engine independently
of LLM, RAG, and agentic reasoning.
"""

import sys
from pathlib import Path


# ============================================================
# PROJECT PATH SETUP
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SCRIPTS_DIR = PROJECT_ROOT / "scripts"
EVALUATION_DIR = PROJECT_ROOT / "evaluation"

sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(EVALUATION_DIR))


# ============================================================
# IMPORTS
# ============================================================

from scripts.schema_v1 import (
    LiteralExpression,
    ParameterReferenceExpression,
    ArithmeticExpression,
    FunctionExpression,
    ComparisonExpression,
    LogicalExpression,
    MembershipExpression,
    Calculation,
)

from evaluator import (
    evaluate,
    EvaluationState,
)


# ============================================================
# HELPERS
# ============================================================

def literal(value):
    return LiteralExpression(value=value)


def ref(name):
    return ParameterReferenceExpression(
        parameter_id=name
    )


def assert_true(result):
    assert result.state == EvaluationState.TRUE


def assert_false(result):
    assert result.state == EvaluationState.FALSE


def assert_unresolved(result):
    assert result.state == EvaluationState.UNRESOLVED


# ============================================================
# 1. LITERALS
# ============================================================

def test_literal_integer():
    result = evaluate(
        literal(10),
        {}
    )

    assert_true(result)
    assert result.value == 10

    print("✓ literal integer")


def test_literal_string():
    result = evaluate(
        literal("OIML"),
        {}
    )

    assert_true(result)
    assert result.value == "OIML"

    print("✓ literal string")


def test_literal_boolean():
    result = evaluate(
        literal(True),
        {}
    )

    assert_true(result)
    assert result.value is True

    print("✓ literal boolean")


# ============================================================
# 2. PARAMETER REFERENCES
# ============================================================

def test_parameter_reference():
    result = evaluate(
        ref("Max"),
        {
            "Max": 3000
        }
    )

    assert_true(result)
    assert result.value == 3000

    print("✓ parameter reference")


def test_missing_parameter():
    result = evaluate(
        ref("Max"),
        {}
    )

    assert_unresolved(result)

    print("✓ missing parameter → UNRESOLVED")


# ============================================================
# 3. ARITHMETIC
# ============================================================

def test_addition():
    expression = ArithmeticExpression(
        operator="add",
        operands=[
            literal(10),
            literal(20),
        ],
    )

    result = evaluate(expression, {})

    assert_true(result)
    assert result.value == 30

    print("✓ arithmetic addition")


def test_subtraction():
    expression = ArithmeticExpression(
        operator="subtract",
        operands=[
            literal(30),
            literal(10),
        ],
    )

    result = evaluate(expression, {})

    assert_true(result)
    assert result.value == 20

    print("✓ arithmetic subtraction")


def test_multiplication():
    expression = ArithmeticExpression(
        operator="multiply",
        operands=[
            literal(10),
            literal(20),
        ],
    )

    result = evaluate(expression, {})

    assert_true(result)
    assert result.value == 200

    print("✓ arithmetic multiplication")


def test_division():
    expression = ArithmeticExpression(
        operator="divide",
        operands=[
            literal(20),
            literal(5),
        ],
    )

    result = evaluate(expression, {})

    assert_true(result)
    assert result.value == 4

    print("✓ arithmetic division")


def test_division_by_zero():
    expression = ArithmeticExpression(
        operator="divide",
        operands=[
            literal(20),
            literal(0),
        ],
    )

    result = evaluate(expression, {})

    assert_unresolved(result)

    print("✓ division by zero → UNRESOLVED")


# ============================================================
# 4. FUNCTIONS
# ============================================================

def test_abs():
    expression = FunctionExpression(
        function="abs",
        arguments=[
            literal(-10)
        ],
    )

    result = evaluate(expression, {})

    assert_true(result)
    assert result.value == 10

    print("✓ abs function")


def test_min():
    expression = FunctionExpression(
        function="min",
        arguments=[
            literal(10),
            literal(5),
            literal(20),
        ],
    )

    result = evaluate(expression, {})

    assert_true(result)
    assert result.value == 5

    print("✓ min function")


def test_max():
    expression = FunctionExpression(
        function="max",
        arguments=[
            literal(10),
            literal(5),
            literal(20),
        ],
    )

    result = evaluate(expression, {})

    assert_true(result)
    assert result.value == 20

    print("✓ max function")


# ============================================================
# 5. COMPARISONS
# ============================================================

def test_equal():
    expression = ComparisonExpression(
        operator="eq",
        left=literal(10),
        right=literal(10),
    )

    result = evaluate(expression, {})

    assert_true(result)

    print("✓ equality comparison")


def test_not_equal():
    expression = ComparisonExpression(
        operator="neq",
        left=literal(10),
        right=literal(20),
    )

    result = evaluate(expression, {})

    assert_true(result)

    print("✓ inequality comparison")


def test_less_than():
    expression = ComparisonExpression(
        operator="lt",
        left=literal(5),
        right=literal(10),
    )

    result = evaluate(expression, {})

    assert_true(result)

    print("✓ less-than comparison")


def test_less_than_or_equal():
    expression = ComparisonExpression(
        operator="lte",
        left=literal(10),
        right=literal(10),
    )

    result = evaluate(expression, {})

    assert_true(result)

    print("✓ less-than-or-equal comparison")


def test_greater_than():
    expression = ComparisonExpression(
        operator="gt",
        left=literal(20),
        right=literal(10),
    )

    result = evaluate(expression, {})

    assert_true(result)

    print("✓ greater-than comparison")


def test_greater_than_or_equal():
    expression = ComparisonExpression(
        operator="gte",
        left=literal(20),
        right=literal(20),
    )

    result = evaluate(expression, {})

    assert_true(result)

    print("✓ greater-than-or-equal comparison")


# ============================================================
# 6. OIML MPE EXAMPLE
# ============================================================

def test_mpe_true():
    expression = ComparisonExpression(
        operator="lte",
        left=FunctionExpression(
            function="abs",
            arguments=[
                ArithmeticExpression(
                    operator="subtract",
                    operands=[
                        ref("indication"),
                        ref("reference"),
                    ],
                )
            ],
        ),
        right=ref("mpe"),
    )

    result = evaluate(
        expression,
        {
            "indication": 1000.2,
            "reference": 1000.0,
            "mpe": 0.5,
        },
    )

    assert_true(result)

    print("✓ MPE expression → TRUE")


def test_mpe_false():
    expression = ComparisonExpression(
        operator="lte",
        left=FunctionExpression(
            function="abs",
            arguments=[
                ArithmeticExpression(
                    operator="subtract",
                    operands=[
                        ref("indication"),
                        ref("reference"),
                    ],
                )
            ],
        ),
        right=ref("mpe"),
    )

    result = evaluate(
        expression,
        {
            "indication": 1001.0,
            "reference": 1000.0,
            "mpe": 0.5,
        },
    )

    assert_false(result)

    print("✓ MPE expression → FALSE")


def test_mpe_missing_data():
    expression = ComparisonExpression(
        operator="lte",
        left=FunctionExpression(
            function="abs",
            arguments=[
                ArithmeticExpression(
                    operator="subtract",
                    operands=[
                        ref("indication"),
                        ref("reference"),
                    ],
                )
            ],
        ),
        right=ref("mpe"),
    )

    result = evaluate(
        expression,
        {
            "indication": 1000.2,
            "reference": 1000.0,
        },
    )

    assert_unresolved(result)

    print("✓ MPE missing data → UNRESOLVED")


# ============================================================
# 7. LOGICAL EXPRESSIONS
# ============================================================

def test_and_true():
    expression = LogicalExpression(
        operator="and",
        operands=[
            literal(True),
            literal(True),
        ],
    )

    result = evaluate(expression, {})

    assert_true(result)

    print("✓ AND → TRUE")


def test_and_false():
    expression = LogicalExpression(
        operator="and",
        operands=[
            literal(True),
            literal(False),
        ],
    )

    result = evaluate(expression, {})

    assert_false(result)

    print("✓ AND → FALSE")


def test_or_true():
    expression = LogicalExpression(
        operator="or",
        operands=[
            literal(False),
            literal(True),
        ],
    )

    result = evaluate(expression, {})

    assert_true(result)

    print("✓ OR → TRUE")


def test_or_false():
    expression = LogicalExpression(
        operator="or",
        operands=[
            literal(False),
            literal(False),
        ],
    )

    result = evaluate(expression, {})

    assert_false(result)

    print("✓ OR → FALSE")


def test_not():
    expression = LogicalExpression(
        operator="not",
        operands=[
            literal(False)
        ],
    )

    result = evaluate(expression, {})

    assert_true(result)

    print("✓ NOT")


# ============================================================
# 8. THREE-VALUED LOGIC
# ============================================================

def test_false_and_unresolved():
    expression = LogicalExpression(
        operator="and",
        operands=[
            literal(False),
            ref("missing"),
        ],
    )

    result = evaluate(expression, {})

    assert_false(result)

    print("✓ FALSE AND UNRESOLVED → FALSE")


def test_true_and_unresolved():
    expression = LogicalExpression(
        operator="and",
        operands=[
            literal(True),
            ref("missing"),
        ],
    )

    result = evaluate(expression, {})

    assert_unresolved(result)

    print("✓ TRUE AND UNRESOLVED → UNRESOLVED")


def test_true_or_unresolved():
    expression = LogicalExpression(
        operator="or",
        operands=[
            literal(True),
            ref("missing"),
        ],
    )

    result = evaluate(expression, {})

    assert_true(result)

    print("✓ TRUE OR UNRESOLVED → TRUE")


def test_false_or_unresolved():
    expression = LogicalExpression(
        operator="or",
        operands=[
            literal(False),
            ref("missing"),
        ],
    )

    result = evaluate(expression, {})

    assert_unresolved(result)

    print("✓ FALSE OR UNRESOLVED → UNRESOLVED")


# ============================================================
# 9. MEMBERSHIP
# ============================================================

def test_membership_in():
    expression = MembershipExpression(
        operator="in",
        value=literal("III"),
        reference=[
            literal("I"),
            literal("II"),
            literal("III"),
            literal("IIII"),
        ],
    )

    result = evaluate(expression, {})

    assert_true(result)

    print("✓ membership IN")


def test_membership_not_in():
    expression = MembershipExpression(
        operator="not_in",
        value=literal("V"),
        reference=[
            literal("I"),
            literal("II"),
            literal("III"),
            literal("IIII"),
        ],
    )

    result = evaluate(expression, {})

    assert_true(result)

    print("✓ membership NOT_IN")


def test_contains():
    expression = MembershipExpression(
        operator="contains",
        value=literal("weight"),
        reference=[
            literal("weight"),
            literal("tare"),
            literal("unit"),
        ],
    )

    result = evaluate(expression, {})

    assert_true(result)

    print("✓ collection CONTAINS")


def test_contains_all():
    expression = MembershipExpression(
        operator="contains_all",
        value=ref("stored_dataset"),
        reference=[
            literal("weight"),
            literal("tare"),
            literal("unit"),
            literal("data_identification"),
        ],
    )

    result = evaluate(
        expression,
        {
            "stored_dataset": [
                "weight",
                "tare",
                "unit",
                "data_identification",
            ],
        },
    )

    assert_true(result)

    print("✓ collection CONTAINS_ALL")


# ============================================================
# 10. MULTIPLE-OF
# ============================================================

def test_multiple_of_true():
    expression = MembershipExpression(
        operator="multiple_of",
        value=literal(0.4),
        reference=literal(0.1),
    )

    result = evaluate(expression, {})

    assert_true(result)

    print("✓ multiple_of → TRUE")


def test_multiple_of_false():
    expression = MembershipExpression(
        operator="multiple_of",
        value=literal(0.45),
        reference=literal(0.1),
    )

    result = evaluate(expression, {})

    assert_false(result)

    print("✓ multiple_of → FALSE")


# ============================================================
# 11. QUANTITY
# ============================================================

def test_quantity_addition():
    expression = ArithmeticExpression(
        operator="add",
        operands=[
            literal({
                "value": 500,
                "unit": "g",
            }),
            literal({
                "value": 200,
                "unit": "g",
            }),
        ],
    )

    result = evaluate(expression, {})

    assert_true(result)

    assert result.value.value == 700
    assert result.value.unit == "g"

    print("✓ quantity addition")


def test_incompatible_quantities():
    expression = ArithmeticExpression(
        operator="add",
        operands=[
            literal({
                "value": 500,
                "unit": "g",
            }),
            literal({
                "value": 2,
                "unit": "kg",
            }),
        ],
    )

    result = evaluate(expression, {})

    assert_unresolved(result)

    print("✓ incompatible quantities → UNRESOLVED")


# ============================================================
# 12. DERIVED CALCULATION
# ============================================================

def test_derived_calculation():
    calculation = Calculation(
        calculation_id="calc_error",
        output_parameter_id="calculated_error",
        name="Error",
        expression=ArithmeticExpression(
            operator="subtract",
            operands=[
                ref("indication"),
                ref("reference"),
            ],
        ),
    )

    result = evaluate(
        calculation.expression,
        {
            "indication": 1002,
            "reference": 1000,
        },
    )

    assert_true(result)
    assert result.value == 2

    print("✓ derived calculation")


# ============================================================
# 13. NESTED REGULATORY EXPRESSION
# ============================================================

def test_nested_regulatory_expression():
    """
    Example:

        |indication - reference| <= MPE
        AND
        indication >= minimum_capacity
    """

    error_expression = FunctionExpression(
        function="abs",
        arguments=[
            ArithmeticExpression(
                operator="subtract",
                operands=[
                    ref("indication"),
                    ref("reference"),
                ],
            )
        ],
    )

    mpe_check = ComparisonExpression(
        operator="lte",
        left=error_expression,
        right=ref("mpe"),
    )

    capacity_check = ComparisonExpression(
        operator="gte",
        left=ref("indication"),
        right=ref("minimum_capacity"),
    )

    expression = LogicalExpression(
        operator="and",
        operands=[
            mpe_check,
            capacity_check,
        ],
    )

    result = evaluate(
        expression,
        {
            "indication": 1000.2,
            "reference": 1000.0,
            "mpe": 0.5,
            "minimum_capacity": 500,
        },
    )

    assert_true(result)

    print("✓ nested regulatory expression")


# ============================================================
# TEST RUNNER
# ============================================================

TESTS = [
    test_literal_integer,
    test_literal_string,
    test_literal_boolean,

    test_parameter_reference,
    test_missing_parameter,

    test_addition,
    test_subtraction,
    test_multiplication,
    test_division,
    test_division_by_zero,

    test_abs,
    test_min,
    test_max,

    test_equal,
    test_not_equal,
    test_less_than,
    test_less_than_or_equal,
    test_greater_than,
    test_greater_than_or_equal,

    test_mpe_true,
    test_mpe_false,
    test_mpe_missing_data,

    test_and_true,
    test_and_false,
    test_or_true,
    test_or_false,
    test_not,

    test_false_and_unresolved,
    test_true_and_unresolved,
    test_true_or_unresolved,
    test_false_or_unresolved,

    test_membership_in,
    test_membership_not_in,
    test_contains,
    test_contains_all,

    test_multiple_of_true,
    test_multiple_of_false,

    test_quantity_addition,
    test_incompatible_quantities,

    test_derived_calculation,

    test_nested_regulatory_expression,
]


def main():
    print()
    print("=" * 60)
    print("OIML R 76 — DETERMINISTIC EVALUATOR VALIDATION")
    print("=" * 60)
    print()

    passed = 0
    failed = 0

    for test in TESTS:
        try:
            test()
            passed += 1

        except Exception as exc:
            failed += 1

            print(f"✗ {test.__name__}")
            print(f"  ERROR: {exc}")

    print()
    print("=" * 60)
    print(f"PASSED : {passed}")
    print(f"FAILED : {failed}")
    print("=" * 60)

    if failed == 0:
        print()
        print("DETERMINISTIC EVALUATOR VALIDATION: SUCCESS")
    else:
        print()
        print("DETERMINISTIC EVALUATOR VALIDATION: FAILED")


if __name__ == "__main__":
    main()