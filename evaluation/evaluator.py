"""
M3.3 — OIML R 76 Deterministic Expression Evaluator

Purpose:
    Evaluate structured regulatory expressions deterministically.

This module:
    - does NOT use an LLM
    - does NOT perform RAG
    - does NOT retrieve regulatory clauses
    - does NOT interpret natural language

It evaluates the structured Expression model defined in
schema_v1.py.

Evaluation states:

    TRUE
    FALSE
    UNRESOLVED

UNRESOLVED means that the available data is insufficient
to determine the result reliably.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any

from scripts.schema_v1 import  (
    ArithmeticExpression,
    ComparisonExpression,
    FunctionExpression,
    LiteralExpression,
    LogicalExpression,
    MembershipExpression,
    ParameterReferenceExpression,
    Quantity,
)


# ============================================================
# EVALUATION STATE
# ============================================================

class EvaluationState:
    """
    Three-valued evaluation state.

    TRUE:
        Expression is satisfied.

    FALSE:
        Expression is violated.

    UNRESOLVED:
        Insufficient or invalid data prevents reliable evaluation.
    """

    TRUE = "TRUE"
    FALSE = "FALSE"
    UNRESOLVED = "UNRESOLVED"


# ============================================================
# EVALUATION RESULT
# ============================================================

@dataclass
class EvaluationResult:
    """
    Result of deterministic expression evaluation.
    """

    state: str

    value: Any = None

    expression: Any = None

    trace: list[str] = field(default_factory=list)

    unresolved_parameters: list[str] = field(
        default_factory=list
    )

    error: str | None = None


# ============================================================
# INTERNAL UNRESOLVED VALUE
# ============================================================

@dataclass
class _Unresolved:
    """
    Internal representation of an unresolved expression.
    """

    parameters: list[str] = field(
        default_factory=list
    )

    reason: str | None = None


# ============================================================
# PUBLIC API
# ============================================================

def evaluate(
    expression,
    parameters: dict[str, Any],
) -> EvaluationResult:
    """
    Evaluate an Expression deterministically.

    Parameters
    ----------
    expression:
        A schema_v1 Expression.

    parameters:
        Dictionary mapping parameter IDs to values.

    Returns
    -------
    EvaluationResult
        Deterministic evaluation result.
    """

    trace: list[str] = []

    value = _evaluate_expression(
        expression,
        parameters,
        trace,
    )

    if isinstance(value, _Unresolved):

        return EvaluationResult(
            state=EvaluationState.UNRESOLVED,
            value=None,
            expression=expression,
            trace=trace,
            unresolved_parameters=sorted(
                set(value.parameters)
            ),
            error=value.reason,
        )

    if isinstance(value, bool):

        state = (
            EvaluationState.TRUE
            if value
            else EvaluationState.FALSE
        )

        return EvaluationResult(
            state=state,
            value=value,
            expression=expression,
            trace=trace,
        )

    return EvaluationResult(
        state=EvaluationState.TRUE,
        value=value,
        expression=expression,
        trace=trace,
    )


# ============================================================
# CORE DISPATCH
# ============================================================

def _evaluate_expression(
    expression,
    parameters: dict[str, Any],
    trace: list[str],
):
    """
    Dispatch an expression to its deterministic evaluator.
    """

    if isinstance(
        expression,
        LiteralExpression,
    ):
        return _evaluate_literal(
            expression,
            trace,
        )

    if isinstance(
        expression,
        ParameterReferenceExpression,
    ):
        return _evaluate_parameter_reference(
            expression,
            parameters,
            trace,
        )

    if isinstance(
        expression,
        ArithmeticExpression,
    ):
        return _evaluate_arithmetic(
            expression,
            parameters,
            trace,
        )

    if isinstance(
        expression,
        FunctionExpression,
    ):
        return _evaluate_function(
            expression,
            parameters,
            trace,
        )

    if isinstance(
        expression,
        ComparisonExpression,
    ):
        return _evaluate_comparison(
            expression,
            parameters,
            trace,
        )

    if isinstance(
        expression,
        LogicalExpression,
    ):
        return _evaluate_logical(
            expression,
            parameters,
            trace,
        )

    if isinstance(
        expression,
        MembershipExpression,
    ):
        return _evaluate_membership(
            expression,
            parameters,
            trace,
        )

    return _Unresolved(
        reason=(
            "Unsupported expression type: "
            f"{type(expression).__name__}"
        )
    )


# ============================================================
# LITERALS
# ============================================================

def _evaluate_literal(
    expression: LiteralExpression,
    trace: list[str],
):
    value = expression.value

    trace.append(
        f"Literal → {value!r}"
    )

    return value


# ============================================================
# PARAMETER REFERENCES
# ============================================================

def _evaluate_parameter_reference(
    expression: ParameterReferenceExpression,
    parameters: dict[str, Any],
    trace: list[str],
):
    parameter_id = expression.parameter_id

    if parameter_id not in parameters:

        trace.append(
            f"Parameter '{parameter_id}' → UNRESOLVED"
        )

        return _Unresolved(
            parameters=[parameter_id],
            reason=(
                f"Missing parameter: {parameter_id}"
            ),
        )

    value = parameters[parameter_id]

    if value is None:

        trace.append(
            f"Parameter '{parameter_id}' → UNRESOLVED"
        )

        return _Unresolved(
            parameters=[parameter_id],
            reason=(
                f"Parameter '{parameter_id}' has no value"
            ),
        )

    trace.append(
        f"Parameter '{parameter_id}' → {value!r}"
    )

    return value


# ============================================================
# ARITHMETIC
# ============================================================

def _evaluate_arithmetic(
    expression: ArithmeticExpression,
    parameters: dict[str, Any],
    trace: list[str],
):
    operands = []

    unresolved_parameters = []

    for operand in expression.operands:

        result = _evaluate_expression(
            operand,
            parameters,
            trace,
        )

        if isinstance(result, _Unresolved):

            unresolved_parameters.extend(
                result.parameters
            )

        else:

            operands.append(result)

    if unresolved_parameters:

        return _Unresolved(
            parameters=unresolved_parameters,
            reason="Arithmetic operand unresolved",
        )

    if not operands:

        return _Unresolved(
            reason="Arithmetic expression has no operands"
        )

    operator = expression.operator

    try:

        if operator == "add":

            return _arithmetic_add(
                operands,
                trace,
            )

        if operator == "subtract":

            return _arithmetic_subtract(
                operands,
                trace,
            )

        if operator == "multiply":

            return _arithmetic_multiply(
                operands,
                trace,
            )

        if operator == "divide":

            return _arithmetic_divide(
                operands,
                trace,
            )

        return _Unresolved(
            reason=f"Unsupported arithmetic operator: {operator}"
        )

    except Exception as exc:

        return _Unresolved(
            reason=f"Arithmetic evaluation failed: {exc}"
        )


def _arithmetic_add(
    operands: list[Any],
    trace: list[str],
):
    result = operands[0]

    for operand in operands[1:]:

        result = _add_values(
            result,
            operand,
        )

    trace.append(
        f"Arithmetic add → {result!r}"
    )

    return result


def _arithmetic_subtract(
    operands: list[Any],
    trace: list[str],
):
    result = operands[0]

    for operand in operands[1:]:

        result = _subtract_values(
            result,
            operand,
        )

    trace.append(
        f"Arithmetic subtract → {result!r}"
    )

    return result


def _arithmetic_multiply(
    operands: list[Any],
    trace: list[str],
):
    result = operands[0]

    for operand in operands[1:]:

        result = _multiply_values(
            result,
            operand,
        )

    trace.append(
        f"Arithmetic multiply → {result!r}"
    )

    return result


def _arithmetic_divide(
    operands: list[Any],
    trace: list[str],
):
    result = operands[0]

    for operand in operands[1:]:

        if _is_zero(operand):

            return _Unresolved(
                reason="Division by zero"
            )

        result = _divide_values(
            result,
            operand,
        )

    trace.append(
        f"Arithmetic divide → {result!r}"
    )

    return result


# ============================================================
# VALUE ARITHMETIC
# ============================================================

def _add_values(left, right):

    if isinstance(left, Quantity) and isinstance(right, Quantity):

        if left.unit != right.unit:

            raise ValueError(
                f"Incompatible units: "
                f"{left.unit} and {right.unit}"
            )

        return Quantity(
            value=left.value + right.value,
            unit=left.unit,
        )

    if isinstance(left, Quantity) or isinstance(right, Quantity):

        raise ValueError(
            "Cannot add Quantity and non-Quantity"
        )

    return left + right


def _subtract_values(left, right):

    if isinstance(left, Quantity) and isinstance(right, Quantity):

        if left.unit != right.unit:

            raise ValueError(
                f"Incompatible units: "
                f"{left.unit} and {right.unit}"
            )

        return Quantity(
            value=left.value - right.value,
            unit=left.unit,
        )

    if isinstance(left, Quantity) or isinstance(right, Quantity):

        raise ValueError(
            "Cannot subtract Quantity and non-Quantity"
        )

    return left - right


def _multiply_values(left, right):

    if isinstance(left, Quantity) and isinstance(right, Quantity):

        raise ValueError(
            "Multiplication of two quantities "
            "is not supported in M3.3"
        )

    if isinstance(left, Quantity):

        return Quantity(
            value=left.value * right,
            unit=left.unit,
        )

    if isinstance(right, Quantity):

        return Quantity(
            value=left * right.value,
            unit=right.unit,
        )

    return left * right


def _divide_values(left, right):

    if isinstance(left, Quantity) and isinstance(right, Quantity):

        if left.unit != right.unit:

            raise ValueError(
                f"Incompatible units: "
                f"{left.unit} and {right.unit}"
            )

        return left.value / right.value

    if isinstance(left, Quantity):

        return Quantity(
            value=left.value / right,
            unit=left.unit,
        )

    if isinstance(right, Quantity):

        raise ValueError(
            "Cannot divide non-Quantity by Quantity"
        )

    return left / right


def _is_zero(value):

    if isinstance(value, Quantity):

        return value.value == 0

    return value == 0


# ============================================================
# FUNCTIONS
# ============================================================

def _evaluate_function(
    expression: FunctionExpression,
    parameters: dict[str, Any],
    trace: list[str],
):
    arguments = []

    unresolved_parameters = []

    for argument in expression.arguments:

        result = _evaluate_expression(
            argument,
            parameters,
            trace,
        )

        if isinstance(result, _Unresolved):

            unresolved_parameters.extend(
                result.parameters
            )

        else:

            arguments.append(result)

    if unresolved_parameters:

        return _Unresolved(
            parameters=unresolved_parameters,
            reason="Function argument unresolved",
        )

    if not arguments:

        return _Unresolved(
            reason="Function has no arguments"
        )

    try:

        if expression.function == "abs":

            if len(arguments) != 1:

                return _Unresolved(
                    reason="abs() requires exactly one argument"
                )

            value = arguments[0]

            if isinstance(value, Quantity):

                result = Quantity(
                    value=abs(value.value),
                    unit=value.unit,
                )

            else:

                result = abs(value)

        elif expression.function == "min":

            result = _min_values(arguments)

        elif expression.function == "max":

            result = _max_values(arguments)

        else:

            return _Unresolved(
                reason=(
                    "Unsupported function: "
                    f"{expression.function}"
                )
            )

        trace.append(
            f"Function {expression.function} → {result!r}"
        )

        return result

    except Exception as exc:

        return _Unresolved(
            reason=f"Function evaluation failed: {exc}"
        )


def _min_values(values):

    if all(
        isinstance(value, Quantity)
        for value in values
    ):

        units = {
            value.unit
            for value in values
        }

        if len(units) != 1:

            raise ValueError(
                "Cannot compare quantities with different units"
            )

        minimum = min(
            value.value
            for value in values
        )

        return Quantity(
            value=minimum,
            unit=values[0].unit,
        )

    if any(
        isinstance(value, Quantity)
        for value in values
    ):

        raise ValueError(
            "Cannot mix Quantity and non-Quantity values"
        )

    return min(values)


def _max_values(values):

    if all(
        isinstance(value, Quantity)
        for value in values
    ):

        units = {
            value.unit
            for value in values
        }

        if len(units) != 1:

            raise ValueError(
                "Cannot compare quantities with different units"
            )

        maximum = max(
            value.value
            for value in values
        )

        return Quantity(
            value=maximum,
            unit=values[0].unit,
        )

    if any(
        isinstance(value, Quantity)
        for value in values
    ):

        raise ValueError(
            "Cannot mix Quantity and non-Quantity values"
        )

    return max(values)


# ============================================================
# COMPARISONS
# ============================================================

def _evaluate_comparison(
    expression: ComparisonExpression,
    parameters: dict[str, Any],
    trace: list[str],
):
    left = _evaluate_expression(
        expression.left,
        parameters,
        trace,
    )

    right = _evaluate_expression(
        expression.right,
        parameters,
        trace,
    )

    unresolved_parameters = []

    if isinstance(left, _Unresolved):

        unresolved_parameters.extend(
            left.parameters
        )

    if isinstance(right, _Unresolved):

        unresolved_parameters.extend(
            right.parameters
        )

    if unresolved_parameters:

        return _Unresolved(
            parameters=unresolved_parameters,
            reason="Comparison operand unresolved",
        )

    try:

        result = _compare_values(
            expression.operator,
            left,
            right,
        )

        trace.append(
            f"Comparison {expression.operator} → {result}"
        )

        return result

    except Exception as exc:

        return _Unresolved(
            reason=f"Comparison failed: {exc}"
        )


def _compare_values(
    operator: str,
    left,
    right,
):
    if isinstance(left, Quantity) and isinstance(right, Quantity):

        if left.unit != right.unit:

            raise ValueError(
                f"Incompatible units: "
                f"{left.unit} and {right.unit}"
            )

        left_value = left.value
        right_value = right.value

    elif isinstance(left, Quantity) or isinstance(right, Quantity):

        raise ValueError(
            "Cannot compare Quantity with non-Quantity"
        )

    else:

        left_value = left
        right_value = right

    if operator == "eq":
        return left_value == right_value

    if operator == "neq":
        return left_value != right_value

    if operator == "lt":
        return left_value < right_value

    if operator == "lte":
        return left_value <= right_value

    if operator == "gt":
        return left_value > right_value

    if operator == "gte":
        return left_value >= right_value

    raise ValueError(
        f"Unsupported comparison operator: {operator}"
    )


# ============================================================
# LOGICAL EXPRESSIONS
# ============================================================

def _evaluate_logical(
    expression: LogicalExpression,
    parameters: dict[str, Any],
    trace: list[str],
):
    operator = expression.operator

    if operator == "and":

        return _evaluate_and(
            expression.operands,
            parameters,
            trace,
        )

    if operator == "or":

        return _evaluate_or(
            expression.operands,
            parameters,
            trace,
        )

    if operator == "not":

        return _evaluate_not(
            expression.operands,
            parameters,
            trace,
        )

    return _Unresolved(
        reason=f"Unsupported logical operator: {operator}"
    )


def _evaluate_and(
    operands,
    parameters,
    trace,
):
    # An empty AND is malformed/incomplete for a
    # compliance expression. Do not apply the generic
    # Boolean identity AND([]) == TRUE because that
    # could incorrectly establish compliance.
    if not operands:

        trace.append(
            "Logical AND → UNRESOLVED (no operands)"
        )

        return _Unresolved(
            reason="AND expression has no operands"
        )

    unresolved_parameters = []

    for operand in operands:

        result = _evaluate_expression(
            operand,
            parameters,
            trace,
        )

        if isinstance(result, _Unresolved):

            unresolved_parameters.extend(
                result.parameters
            )

            continue

        if result is False:

            trace.append(
                "Logical AND → FALSE"
            )

            return False

        if result is not True:

            return _Unresolved(
                reason=(
                    "AND operand did not evaluate "
                    "to boolean"
                )
            )

    if unresolved_parameters:

        trace.append(
            "Logical AND → UNRESOLVED"
        )

        return _Unresolved(
            parameters=unresolved_parameters,
            reason="AND contains unresolved operand",
        )

    trace.append(
        "Logical AND → TRUE"
    )

    return True


def _evaluate_or(
    operands,
    parameters,
    trace,
):
    # An empty OR is malformed/incomplete for a
    # compliance expression. Do not apply the generic
    # Boolean identity OR([]) == FALSE because that
    # could incorrectly establish a compliance outcome.
    if not operands:

        trace.append(
            "Logical OR → UNRESOLVED (no operands)"
        )

        return _Unresolved(
            reason="OR expression has no operands"
        )

    unresolved_parameters = []

    for operand in operands:

        result = _evaluate_expression(
            operand,
            parameters,
            trace,
        )

        if isinstance(result, _Unresolved):

            unresolved_parameters.extend(
                result.parameters
            )

            continue

        if result is True:

            trace.append(
                "Logical OR → TRUE"
            )

            return True

        if result is not False:

            return _Unresolved(
                reason=(
                    "OR operand did not evaluate "
                    "to boolean"
                )
            )

    if unresolved_parameters:

        trace.append(
            "Logical OR → UNRESOLVED"
        )

        return _Unresolved(
            parameters=unresolved_parameters,
            reason="OR contains unresolved operand",
        )

    trace.append(
        "Logical OR → FALSE"
    )

    return False


def _evaluate_not(
    operands,
    parameters,
    trace,
):
    if len(operands) != 1:

        return _Unresolved(
            reason="NOT requires exactly one operand"
        )

    result = _evaluate_expression(
        operands[0],
        parameters,
        trace,
    )

    if isinstance(result, _Unresolved):

        return result

    if result is True:

        trace.append(
            "Logical NOT → FALSE"
        )

        return False

    if result is False:

        trace.append(
            "Logical NOT → TRUE"
        )

        return True

    return _Unresolved(
        reason="NOT operand did not evaluate to boolean"
    )


# ============================================================
# MEMBERSHIP
# ============================================================

def _evaluate_membership(
    expression: MembershipExpression,
    parameters: dict[str, Any],
    trace: list[str],
):
    value = _evaluate_expression(
        expression.value,
        parameters,
        trace,
    )

    if isinstance(value, _Unresolved):

        return value

    reference = expression.reference

    if isinstance(reference, list):

        evaluated_reference = []

        unresolved_parameters = []

        for item in reference:

            result = _evaluate_expression(
                item,
                parameters,
                trace,
            )

            if isinstance(result, _Unresolved):

                unresolved_parameters.extend(
                    result.parameters
                )

            else:

                evaluated_reference.append(
                    result
                )

        if unresolved_parameters:

            return _Unresolved(
                parameters=unresolved_parameters,
                reason="Membership reference unresolved",
            )

        reference = evaluated_reference

    else:

        reference = _evaluate_expression(
            reference,
            parameters,
            trace,
        )

        if isinstance(reference, _Unresolved):

            return reference

    try:

        operator = expression.operator

        if operator == "in":

            if not isinstance(reference, list):

                return _Unresolved(
                    reason="IN requires a collection"
                )

            result = value in reference

        elif operator == "not_in":

            if not isinstance(reference, list):

                return _Unresolved(
                    reason="NOT_IN requires a collection"
                )

            result = value not in reference

        elif operator == "contains":

            if not isinstance(reference, list):

                return _Unresolved(
                    reason="CONTAINS requires a collection"
                )

            result = value in reference

        elif operator == "contains_all":

            if not isinstance(value, (list, tuple, set)):

                return _Unresolved(
                    reason=(
                        "CONTAINS_ALL value must be "
                        "a collection"
                    )
                )

            if not isinstance(reference, list):

                return _Unresolved(
                    reason=(
                        "CONTAINS_ALL reference must "
                        "be a collection"
                    )
                )

            result = all(
                item in value
                for item in reference
            )

        elif operator == "multiple_of":

            result = _is_multiple_of(
                value,
                reference,
            )

        else:

            return _Unresolved(
                reason=(
                    "Unsupported membership operator: "
                    f"{operator}"
                )
            )

        trace.append(
            f"Membership {operator} → {result}"
        )

        return result

    except Exception as exc:

        return _Unresolved(
            reason=f"Membership evaluation failed: {exc}"
        )


# ============================================================
# MULTIPLE-OF
# ============================================================

def _is_multiple_of(
    value,
    multiple,
):
    """
    Determine whether value is an exact multiple
    of multiple using Decimal arithmetic.

    This avoids common floating-point problems such as:

        0.3 / 0.1

    producing an imprecise binary floating-point result.
    """

    if isinstance(value, Quantity) and isinstance(
        multiple,
        Quantity,
    ):

        if value.unit != multiple.unit:

            raise ValueError(
                f"Incompatible units: "
                f"{value.unit} and {multiple.unit}"
            )

        value = value.value
        multiple = multiple.value

    elif isinstance(value, Quantity) or isinstance(
        multiple,
        Quantity,
    ):

        raise ValueError(
            "Cannot perform multiple_of between "
            "Quantity and non-Quantity"
        )

    try:

        value_decimal = Decimal(
            str(value)
        )

        multiple_decimal = Decimal(
            str(multiple)
        )

    except (InvalidOperation, ValueError):

        raise ValueError(
            "multiple_of requires numeric values"
        )

    if multiple_decimal == 0:

        raise ValueError(
            "multiple_of reference cannot be zero"
        )

    quotient = (
        value_decimal /
        multiple_decimal
    )

    return quotient == quotient.to_integral_value()