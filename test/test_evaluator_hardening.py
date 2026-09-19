"""
OIML R 76 — Deterministic Evaluator Hardening Validation

M3.3

These tests target edge cases and failure modes that could
produce incorrect compliance decisions.

The evaluator must remain deterministic and must never guess
missing or invalid regulatory data.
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
# 1. NESTED UNRESOLVED PROPAGATION
# ============================================================

def test_nested_unresolved_arithmetic():
    """
    abs(missing - reference)

    Missing input must propagate to UNRESOLVED.
    """

    expression = FunctionExpression(
        function="abs",
        arguments=[
            ArithmeticExpression(
                operator="subtract",
                operands=[
                    ref("missing"),
                    ref("reference"),
                ],
            )
        ],
    )

    result = evaluate(
        expression,
        {
            "reference": 1000,
        },
    )

    assert_unresolved(result)

    print("✓ nested missing parameter → UNRESOLVED")


# ============================================================
# 2. NOT UNRESOLVED
# ============================================================

def test_not_unresolved():
    """
    NOT(UNRESOLVED)

    An unknown condition cannot become TRUE merely because
    NOT is applied to it.
    """

    expression = LogicalExpression(
        operator="not",
        operands=[
            ref("missing")
        ],
    )

    result = evaluate(expression, {})

    assert_unresolved(result)

    print("✓ NOT UNRESOLVED → UNRESOLVED")


# ============================================================
# 3. MISSING COLLECTION
# ============================================================

def test_missing_collection_contains_all():
    """
    Missing dataset must not be interpreted as an empty dataset.
    """

    expression = MembershipExpression(
        operator="contains_all",
        value=ref("missing_dataset"),
        reference=[
            literal("weight"),
            literal("tare"),
        ],
    )

    result = evaluate(expression, {})

    assert_unresolved(result)

    print("✓ missing collection → UNRESOLVED")


# ============================================================
# 4. INVALID ARITHMETIC TYPES
# ============================================================

def test_invalid_arithmetic_types():
    """
    Regulatory arithmetic must not silently coerce invalid types.

    Example:
        "100" + 50
    """

    expression = ArithmeticExpression(
        operator="add",
        operands=[
            literal("100"),
            literal(50),
        ],
    )

    result = evaluate(expression, {})

    assert_unresolved(result)

    print("✓ invalid arithmetic types → UNRESOLVED")


# ============================================================
# 5. INVALID COMPARISON TYPES
# ============================================================

def test_invalid_comparison_types():
    """
    Invalid regulatory comparisons must not be guessed.

    Example:
        "100" > 50
    """

    expression = ComparisonExpression(
        operator="gt",
        left=literal("100"),
        right=literal(50),
    )

    result = evaluate(expression, {})

    assert_unresolved(result)

    print("✓ invalid comparison types → UNRESOLVED")


# ============================================================
# 6. MULTIPLE-OF ZERO VALUE
# ============================================================

def test_multiple_of_zero_value():
    """
    0 is a valid multiple of a non-zero interval.
    """

    expression = MembershipExpression(
        operator="multiple_of",
        value=literal(0),
        reference=literal(0.1),
    )

    result = evaluate(expression, {})

    assert_true(result)

    print("✓ zero multiple_of → TRUE")


# ============================================================
# 7. MULTIPLE-OF ZERO DIVISOR
# ============================================================

def test_multiple_of_zero_divisor():
    """
    Division/modulo by zero must never produce a valid result.
    """

    expression = MembershipExpression(
        operator="multiple_of",
        value=literal(1),
        reference=literal(0),
    )

    result = evaluate(expression, {})

    assert_unresolved(result)

    print("✓ multiple_of zero divisor → UNRESOLVED")


# ============================================================
# 8. EMPTY AND
# ============================================================

def test_empty_and():
    """
    Empty AND should not accidentally produce a compliance result.

    Expected:
        UNRESOLVED
    """

    expression = LogicalExpression(
        operator="and",
        operands=[],
    )

    result = evaluate(expression, {})

    assert_unresolved(result)

    print("✓ empty AND → UNRESOLVED")


# ============================================================
# 9. EMPTY OR
# ============================================================

def test_empty_or():
    """
    Empty OR should not accidentally produce a compliance result.

    Expected:
        UNRESOLVED
    """

    expression = LogicalExpression(
        operator="or",
        operands=[],
    )

    result = evaluate(expression, {})

    assert_unresolved(result)

    print("✓ empty OR → UNRESOLVED")


# ============================================================
# 10. NESTED LOGICAL PROPAGATION
# ============================================================

def test_nested_logical_unresolved():
    """
    (TRUE AND UNRESOLVED) OR FALSE

    Expected:
        UNRESOLVED
    """

    inner_and = LogicalExpression(
        operator="and",
        operands=[
            literal(True),
            ref("missing"),
        ],
    )

    expression = LogicalExpression(
        operator="or",
        operands=[
            inner_and,
            literal(False),
        ],
    )

    result = evaluate(expression, {})

    assert_unresolved(result)

    print("✓ nested logical UNRESOLVED propagation")


# ============================================================
# 11. CHAINED CALCULATIONS
# ============================================================

def test_chained_calculations():
    """
    error = indication - reference
    abs_error = abs(error)
    abs_error <= mpe

    The evaluator must correctly resolve the complete chain.
    """

    error_expression = ArithmeticExpression(
        operator="subtract",
        operands=[
            ref("indication"),
            ref("reference"),
        ],
    )

    abs_error_expression = FunctionExpression(
        function="abs",
        arguments=[
            error_expression
        ],
    )

    criterion = ComparisonExpression(
        operator="lte",
        left=abs_error_expression,
        right=ref("mpe"),
    )

    result = evaluate(
        criterion,
        {
            "indication": 1000.2,
            "reference": 1000.0,
            "mpe": 0.5,
        },
    )

    assert_true(result)

    print("✓ chained calculations")


# ============================================================
# 12. EXACT REGULATORY BOUNDARY
# ============================================================

def test_exact_mpe_boundary():
    """
    |error| <= MPE

    Exactly equal to MPE must PASS.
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

    criterion = ComparisonExpression(
        operator="lte",
        left=error_expression,
        right=ref("mpe"),
    )

    result = evaluate(
        criterion,
        {
            "indication": 1000.5,
            "reference": 1000.0,
            "mpe": 0.5,
        },
    )

    assert_true(result)

    print("✓ exact MPE boundary → TRUE")


# ============================================================
# 13. JUST OUTSIDE REGULATORY BOUNDARY
# ============================================================

def test_outside_mpe_boundary():
    """
    |error| > MPE

    A value just outside the MPE must FAIL.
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

    criterion = ComparisonExpression(
        operator="lte",
        left=error_expression,
        right=ref("mpe"),
    )

    result = evaluate(
        criterion,
        {
            "indication": 1000.5001,
            "reference": 1000.0,
            "mpe": 0.5,
        },
    )

    assert_false(result)

    print("✓ outside MPE boundary → FALSE")


# ============================================================
# 14. MISSING DATA INSIDE LOGICAL EXPRESSION
# ============================================================

def test_missing_data_inside_compliance_expression():
    """
    Valid criterion + missing criterion:

        (error <= mpe) AND (indication >= minimum_capacity)

    Missing minimum_capacity must result in UNRESOLVED.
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
        },
    )

    assert_unresolved(result)

    print("✓ missing data inside compliance expression → UNRESOLVED")


# ============================================================
# 15. TRACE AVAILABILITY
# ============================================================

def test_evaluation_trace_available():
    """
    Evaluation should expose a trace so the final compliance
    decision can be explained and audited.
    """

    expression = ComparisonExpression(
        operator="lte",
        left=literal(0.2),
        right=literal(0.5),
    )

    result = evaluate(expression, {})

    assert_true(result)

    assert hasattr(result, "trace")
    assert result.trace is not None

    print("✓ evaluation trace available")


# ============================================================
# TEST RUNNER
# ============================================================

TESTS = [
    test_nested_unresolved_arithmetic,
    test_not_unresolved,
    test_missing_collection_contains_all,
    test_invalid_arithmetic_types,
    test_invalid_comparison_types,
    test_multiple_of_zero_value,
    test_multiple_of_zero_divisor,
    test_empty_and,
    test_empty_or,
    test_nested_logical_unresolved,
    test_chained_calculations,
    test_exact_mpe_boundary,
    test_outside_mpe_boundary,
    test_missing_data_inside_compliance_expression,
    test_evaluation_trace_available,
]


def main():
    print()
    print("=" * 60)
    print("OIML R 76 — DETERMINISTIC EVALUATOR HARDENING")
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
        print("DETERMINISTIC EVALUATOR HARDENING: SUCCESS")
    else:
        print()
        print("DETERMINISTIC EVALUATOR HARDENING: FAILED")


if __name__ == "__main__":
    main()