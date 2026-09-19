from __future__ import annotations

import pytest

from llm.llm_reasoning_schema import (
    LLMApplicability,
    LLMCalculation,
    LLMCriterion,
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
    FunctionExpression,
    LiteralExpression,
    ParameterReferenceExpression,
    ArithmeticExpression,
)
from scripts.reasoning_schema import (
    ReasoningOutput,
    ReasoningStatus,
    TestCase,
    EvidenceInput,
    EvidenceType,
)
from evaluation.reasoning_validator import (
    ReasoningValidator,
    ValidationStatus,
    ValidationCategory,
)
from evidence.evidence_verifier import (
    EvidenceVerifier,
    EvidenceVerificationStatus,
    ParameterSupportStatus,
)


def _make_llm_output(
    calculations: list[LLMCalculation] | None = None,
    parameters: list[LLMParameter] | None = None,
    criteria: list[LLMCriterion] | None = None,
) -> LLMReasoningOutput:
    req = LLMRequirement(
        clause_id="3.5.1",
        interpretation="Interpretation for test.",
        applicability=LLMApplicability(
            status="true",
            explanation="Applies.",
        ),
        obligations=[],
        required_parameters=parameters or [],
        calculations=calculations or [],
        criteria=criteria or [],
        required_evidence=[],
        dependencies=[],
    )
    return LLMReasoningOutput(
        reasoning_id="TEST-REASONING",
        status=LLMReasoningStatus.READY,
        requirements=[req],
        unresolved_items=[],
        overall_interpretation="Test reasoning.",
    )


# ==============================================================================
# 1. Correction A: Generic Calculation Function Support Tests
# ==============================================================================

def test_canonicalize_calculation_abs_parameter():
    canonicalizer = ReasoningCanonicalizer()
    calc = LLMCalculation(
        calculation_id="calc_abs_err",
        output_parameter_id="abs_error",
        operation="abs",
        arguments=["observed_error"],
        explanation="Absolute error calculation.",
    )
    output = _make_llm_output(calculations=[calc])
    canonical = canonicalizer.canonicalize(output)

    req = canonical.requirements[0]
    assert len(req.calculations) == 1
    expr = req.calculations[0].calculation.expression
    assert isinstance(expr, FunctionExpression)
    assert expr.function == "abs"
    assert len(expr.arguments) == 1
    assert isinstance(expr.arguments[0], ParameterReferenceExpression)
    assert expr.arguments[0].parameter_id == "observed_error"


def test_canonicalize_calculation_abs_literal():
    canonicalizer = ReasoningCanonicalizer()
    calc = LLMCalculation(
        calculation_id="calc_abs_lit",
        output_parameter_id="val",
        operation="abs",
        arguments=["5.5"],
        explanation="Absolute literal.",
    )
    output = _make_llm_output(calculations=[calc])
    canonical = canonicalizer.canonicalize(output)

    expr = canonical.requirements[0].calculations[0].calculation.expression
    assert isinstance(expr, FunctionExpression)
    assert expr.function == "abs"
    assert len(expr.arguments) == 1
    assert isinstance(expr.arguments[0], LiteralExpression)
    assert expr.arguments[0].value == 5.5


def test_canonicalize_calculation_abs_negative_literal():
    canonicalizer = ReasoningCanonicalizer()
    calc = LLMCalculation(
        calculation_id="calc_abs_neg",
        output_parameter_id="val",
        operation="abs",
        arguments=["-12.3"],
        explanation="Absolute negative literal.",
    )
    output = _make_llm_output(calculations=[calc])
    canonical = canonicalizer.canonicalize(output)

    expr = canonical.requirements[0].calculations[0].calculation.expression
    assert isinstance(expr, FunctionExpression)
    assert expr.function == "abs"
    assert len(expr.arguments) == 1
    # -12.3 is parsed as 0 - 12.3 ArithmeticExpression
    assert isinstance(expr.arguments[0], ArithmeticExpression)


def test_canonicalize_calculation_generic_function_abs_call_string():
    canonicalizer = ReasoningCanonicalizer()
    calc = LLMCalculation(
        calculation_id="calc_func_abs",
        output_parameter_id="abs_error",
        operation="function",
        arguments=["abs(observed_error)"],
        explanation="Function operation with abs call.",
    )
    output = _make_llm_output(calculations=[calc])
    canonical = canonicalizer.canonicalize(output)

    expr = canonical.requirements[0].calculations[0].calculation.expression
    assert isinstance(expr, FunctionExpression)
    assert expr.function == "abs"
    assert isinstance(expr.arguments[0], ParameterReferenceExpression)
    assert expr.arguments[0].parameter_id == "observed_error"


def test_canonicalize_calculation_generic_function_named_args():
    canonicalizer = ReasoningCanonicalizer()
    calc = LLMCalculation(
        calculation_id="calc_func_named",
        output_parameter_id="abs_error",
        operation="function",
        arguments=["abs", "observed_error"],
        explanation="Function operation with function name and arg.",
    )
    output = _make_llm_output(calculations=[calc])
    canonical = canonicalizer.canonicalize(output)

    expr = canonical.requirements[0].calculations[0].calculation.expression
    assert isinstance(expr, FunctionExpression)
    assert expr.function == "abs"
    assert isinstance(expr.arguments[0], ParameterReferenceExpression)
    assert expr.arguments[0].parameter_id == "observed_error"


def test_canonicalize_calculation_min_max():
    canonicalizer = ReasoningCanonicalizer()
    calc_min = LLMCalculation(
        calculation_id="calc_min",
        output_parameter_id="min_val",
        operation="min",
        arguments=["a", "b"],
        explanation="Min calculation.",
    )
    output = _make_llm_output(calculations=[calc_min])
    canonical = canonicalizer.canonicalize(output)

    expr = canonical.requirements[0].calculations[0].calculation.expression
    assert isinstance(expr, FunctionExpression)
    assert expr.function == "min"
    assert len(expr.arguments) == 2


def test_canonicalize_calculation_unsupported_function():
    canonicalizer = ReasoningCanonicalizer()
    calc = LLMCalculation(
        calculation_id="calc_bad_fn",
        output_parameter_id="val",
        operation="sqrt",
        arguments=["a"],
        explanation="Unsupported sqrt.",
    )
    output = _make_llm_output(calculations=[calc])
    with pytest.raises(CanonicalizationError, match="unsupported calculation operation 'sqrt'"):
        canonicalizer.canonicalize(output)


def test_canonicalize_calculation_invalid_function_arguments():
    canonicalizer = ReasoningCanonicalizer()
    calc = LLMCalculation(
        calculation_id="calc_bad_args",
        output_parameter_id="val",
        operation="abs",
        arguments=["a", "b"],  # abs takes exactly 1 argument
        explanation="Too many args for abs.",
    )
    output = _make_llm_output(calculations=[calc])
    with pytest.raises(CanonicalizationError, match="abs requires exactly one argument"):
        canonicalizer.canonicalize(output)


# ==============================================================================
# 2. Correction B: Generic Parameter Synonym Normalization Tests
# ==============================================================================

class _MockContext:
    def __init__(self, clause_id: str):
        self.clause_id = clause_id
        self.section_context = clause_id
        self.section_ancestors = []


def test_validator_parameter_canonical_name():
    canonicalizer = ReasoningCanonicalizer()
    param = LLMParameter(
        parameter_id="instrument_type",
        description="Type of instrument",
        required=True,
        source="test_case",
    )
    output = _make_llm_output(parameters=[param])
    canonical = canonicalizer.canonicalize(output)

    tc = TestCase(
        case_id="TC-1",
        instrument={"instrument_type": "electronic"},
        test_data={},
        evidence=[],
    )
    validator = ReasoningValidator(
        reasoning_output=canonical,
        retrieved_context=[_MockContext("3.5.1")],
        test_case=tc,
    )
    res = validator.validate()
    assert res.status == ValidationStatus.VALID


def test_validator_parameter_valid_alias_type():
    canonicalizer = ReasoningCanonicalizer()
    # LLM requests 'instrument_type'
    param = LLMParameter(
        parameter_id="instrument_type",
        description="Type of instrument",
        required=True,
        source="test_case",
    )
    output = _make_llm_output(parameters=[param])
    canonical = canonicalizer.canonicalize(output)

    # TestCase only provides 'type'
    tc = TestCase(
        case_id="TC-2",
        instrument={"type": "electronic"},
        test_data={},
        evidence=[],
    )
    validator = ReasoningValidator(
        reasoning_output=canonical,
        retrieved_context=[_MockContext("3.5.1")],
        test_case=tc,
    )
    res = validator.validate()
    assert res.status == ValidationStatus.VALID


def test_validator_parameter_missing_triggers_insufficient_data():
    canonicalizer = ReasoningCanonicalizer()
    param = LLMParameter(
        parameter_id="instrument_type",
        description="Type of instrument",
        required=True,
        source="test_case",
    )
    output = _make_llm_output(parameters=[param])
    canonical = canonicalizer.canonicalize(output)

    # TestCase lacks both 'instrument_type' and 'type'
    tc = TestCase(
        case_id="TC-3",
        instrument={"Max": 30.0},
        test_data={},
        evidence=[],
    )
    validator = ReasoningValidator(
        reasoning_output=canonical,
        retrieved_context=[_MockContext("3.5.1")],
        test_case=tc,
    )
    res = validator.validate()
    assert res.status == ValidationStatus.INSUFFICIENT_DATA
    assert any(i.category == ValidationCategory.DATA and i.parameter_id == "instrument_type" for i in res.issues)


def test_validator_unrelated_spelling_not_accepted():
    canonicalizer = ReasoningCanonicalizer()
    param = LLMParameter(
        parameter_id="instrument_type",
        description="Type of instrument",
        required=True,
        source="test_case",
    )
    output = _make_llm_output(parameters=[param])
    canonical = canonicalizer.canonicalize(output)

    # TestCase has typo/unrelated field 'instrument_type_other'
    tc = TestCase(
        case_id="TC-4",
        instrument={"instrument_type_other": "electronic"},
        test_data={},
        evidence=[],
    )
    validator = ReasoningValidator(
        reasoning_output=canonical,
        retrieved_context=[_MockContext("3.5.1")],
        test_case=tc,
    )
    res = validator.validate()
    assert res.status == ValidationStatus.INSUFFICIENT_DATA


def test_validator_conflicting_aliases_detected():
    canonicalizer = ReasoningCanonicalizer()
    param = LLMParameter(
        parameter_id="instrument_type",
        description="Type of instrument",
        required=True,
        source="test_case",
    )
    output = _make_llm_output(parameters=[param])
    canonical = canonicalizer.canonicalize(output)

    # TestCase provides conflicting values: 'type' vs 'instrument_type'
    tc = TestCase(
        case_id="TC-5",
        instrument={
            "type": "electronic",
            "instrument_type": "mechanical",
        },
        test_data={},
        evidence=[],
    )
    validator = ReasoningValidator(
        reasoning_output=canonical,
        retrieved_context=[_MockContext("3.5.1")],
        test_case=tc,
    )
    res = validator.validate()
    assert res.status == ValidationStatus.INSUFFICIENT_DATA
    assert any(i.category == ValidationCategory.DATA and "Conflicting values" in i.message for i in res.issues)


def test_evidence_verifier_synonym_verification_and_conflict():
    canonicalizer = ReasoningCanonicalizer()
    param = LLMParameter(
        parameter_id="instrument_type",
        description="Type of instrument",
        required=True,
        source="test_case",
    )
    output = _make_llm_output(parameters=[param])
    canonical = canonicalizer.canonicalize(output)

    # 1. Matching alias verification
    tc_valid = TestCase(
        case_id="TC-6",
        instrument={"type": "electronic"},
        test_data={},
        evidence=[],
    )
    verifier = EvidenceVerifier()
    res_valid = verifier.verify(canonical, tc_valid)
    assert res_valid.overall_status == EvidenceVerificationStatus.SUPPORTED
    assert res_valid.verified_parameters.get("instrument_type") == "electronic"

    # 2. Conflicting alias verification
    tc_conflicting = TestCase(
        case_id="TC-7",
        instrument={
            "type": "electronic",
            "instrument_type": "mechanical",
        },
        test_data={},
        evidence=[],
    )
    res_conf = verifier.verify(canonical, tc_conflicting)
    assert res_conf.overall_status == EvidenceVerificationStatus.CONFLICTING
    assert "instrument_type" not in res_conf.verified_parameters
