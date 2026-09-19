"""
M2.5 — OIML R 76 Semantic Schema Validation

Purpose:
    Validate whether schema_v1.py can represent the major
    regulatory archetypes identified in Chapters 3, 4 and 5.

This test does NOT evaluate compliance.
It only validates semantic representation.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from schema_v1 import (
    Applicability,
    ApplicabilityOutcome,
    ApplicabilityRule,
    ArithmeticExpression,
    BehaviorSpec,
    ComparisonExpression,
    CompliancePath,
    CompliancePathType,
    Criterion,
    CriterionType,
    FunctionExpression,
    LiteralExpression,
    LogicalExpression,
    MembershipExpression,
    Obligation,
    ObligationType,
    ParameterReferenceExpression,
    Provenance,
    TestProcedure,
)


# ------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------

def provenance(clause_id: str) -> Provenance:
    return Provenance(
        clause_id=clause_id,
        page=1,
        source_text=f"Test representation of OIML R 76 clause {clause_id}",
    )


def ref(parameter_id: str):
    return ParameterReferenceExpression(
        parameter_id=parameter_id
    )


# ------------------------------------------------------------
# CHAPTER 3
# ------------------------------------------------------------

def test_3_5_mpe():
    error = ref("error")
    mpe = ref("MPE")

    absolute_error = FunctionExpression(
        function="abs",
        arguments=[error],
    )

    expression = ComparisonExpression(
        operator="lte",
        left=absolute_error,
        right=mpe,
    )

    criterion = Criterion(
        criterion_id="criterion_3_5",
        criterion_type=CriterionType.NUMERIC,
        expression=expression,
        description="Absolute error shall not exceed MPE.",
    )

    assert criterion.criterion_type == CriterionType.NUMERIC

    print("✓ 3.5 MPE numerical criterion")


def test_3_6_2_conditional_test():
    n = ref("n")

    condition = ComparisonExpression(
        operator="gt",
        left=n,
        right=LiteralExpression(value=1),
    )

    applicability_rule = ApplicabilityRule(
        condition=condition,
        outcome=ApplicabilityOutcome.APPLICABLE,
    )

    applicability = Applicability(
        rules=[applicability_rule]
    )

    procedure = TestProcedure(
        test_procedure_id="test_3_6_2",
        name="Eccentric loading test",
        clause_reference="3.6.2",
        description="Evaluate indication under eccentric loading.",
        required_inputs=["Max", "e", "n"],
        expected_outputs=["error"],
    )

    assert applicability.rules
    assert procedure.test_procedure_id == "test_3_6_2"

    print("✓ 3.6.2 conditional test procedure")


def test_3_7_3_conditional_relaxation():
    repeatability = ref("repeatability")
    threshold = ref("0.3e")

    condition = ComparisonExpression(
        operator="lte",
        left=repeatability,
        right=threshold,
    )

    path = CompliancePath(
        path_id="path_3_7_3_reduced_weights",
        path_type=CompliancePathType.ALTERNATIVE_METHOD,
        condition=condition,
        required_tests=["repeatability_test"],
        satisfies_requirements=["3.7.3"],
        description=(
            "Reduced standard-weight requirement when "
            "repeatability condition is satisfied."
        ),
    )

    assert path.condition is not None

    print("✓ 3.7.3 conditional compliance path")


def test_3_8_2_2_stimulus_response():
    d = ref("d")

    additional_load = ArithmeticExpression(
        operator="multiply",
        operands=[
            LiteralExpression(value=1.4),
            d,
        ],
    )

    response = ref("indication_change")

    criterion_expression = ComparisonExpression(
        operator="eq",
        left=response,
        right=LiteralExpression(value=True),
    )

    criterion = Criterion(
        criterion_id="criterion_3_8_2_2",
        criterion_type=CriterionType.STIMULUS_RESPONSE,
        expression=criterion_expression,
        description=(
            "Additional load shall produce an unambiguous "
            "change in indication."
        ),
    )

    assert additional_load is not None
    assert criterion.criterion_type == CriterionType.STIMULUS_RESPONSE

    print("✓ 3.8.2.2 stimulus-response requirement")


# ------------------------------------------------------------
# CHAPTER 4
# ------------------------------------------------------------

def test_4_4_2_behavior():
    unstable_equilibrium = ref("unstable_equilibrium")

    behavior = BehaviorSpec(
        precondition=unstable_equilibrium,
        prohibited_action="PRINT_OR_STORE_WEIGHT_RESULT",
    )

    obligation = Obligation(
        obligation_id="obligation_4_4_2",
        obligation_type=ObligationType.BEHAVIOR,
        subject_entity_ids=["instrument_001"],
        description=(
            "Printing and storage shall be prohibited "
            "during unstable equilibrium."
        ),
        behavior=behavior,
    )

    assert obligation.behavior is not None
    assert obligation.behavior.precondition is not None
    assert obligation.behavior.prohibited_action is not None

    print("✓ 4.4.2 behavioral requirement")


def test_4_7_rounding():
    tare = ref("preset_tare")
    interval = ref("tare_interval")

    rounded_value = ArithmeticExpression(
        operator="divide",
        operands=[
            tare,
            interval,
        ],
    )

    calculation = rounded_value

    assert calculation is not None

    print("✓ 4.7 data transformation / calculation")


def test_4_10_state_transition():
    transition_condition = LogicalExpression(
        operator="and",
        operands=[
            ComparisonExpression(
                operator="eq",
                left=ref("load"),
                right=LiteralExpression(value=0),
            ),
            ComparisonExpression(
                operator="eq",
                left=ref("zero"),
                right=LiteralExpression(value=True),
            ),
        ],
    )

    assert transition_condition.operator == "and"

    print("✓ 4.10 state-transition logic")


# ------------------------------------------------------------
# CHAPTER 5
# ------------------------------------------------------------

def test_5_1_1_fault_handling():
    no_fault = ref("no_significant_fault")
    fault_detected = ref("fault_detected")
    fault_action = ref("fault_action")

    handled_fault = LogicalExpression(
        operator="and",
        operands=[
            fault_detected,
            fault_action,
        ],
    )

    expression = LogicalExpression(
        operator="or",
        operands=[
            no_fault,
            handled_fault,
        ],
    )

    criterion = Criterion(
        criterion_id="criterion_5_1_1",
        criterion_type=CriterionType.BEHAVIORAL,
        expression=expression,
        description="Significant faults shall be handled appropriately.",
    )

    assert expression.operator == "or"

    print("✓ 5.1.1 fault-handling alternative")


def test_5_3_6_interface_capability():
    prohibited_capability = ref(
        "interface_can_modify_legally_relevant_data"
    )

    expression = ComparisonExpression(
        operator="eq",
        left=prohibited_capability,
        right=LiteralExpression(value=False),
    )

    criterion = Criterion(
        criterion_id="criterion_5_3_6",
        criterion_type=CriterionType.CAPABILITY,
        expression=expression,
        description=(
            "Interface shall not permit inadmissible "
            "modification of legally relevant data."
        ),
    )

    assert criterion.criterion_type == CriterionType.CAPABILITY

    print("✓ 5.3.6 interface capability constraint")


def test_5_5_3_2_required_fields():
    required_fields = [
        LiteralExpression(value="weight"),
        LiteralExpression(value="tare"),
        LiteralExpression(value="unit"),
        LiteralExpression(value="data_identification"),
    ]

    criterion_expression = MembershipExpression(
        operator="contains_all",
        value=ref("stored_dataset"),
        reference=required_fields,
    )

    criterion = Criterion(
        criterion_id="criterion_5_5_3_2",
        criterion_type=CriterionType.REQUIRED_FIELDS,
        expression=criterion_expression,
        description=(
            "Stored data shall contain all required information."
        ),
    )

    assert criterion.criterion_type == CriterionType.REQUIRED_FIELDS
    assert criterion.expression.operator == "contains_all"

    assert criterion.expression.value.parameter_id == "stored_dataset"

    assert len(criterion.expression.reference) == 4

    assert [
        item.value
        for item in criterion.expression.reference
    ] == [
        "weight",
        "tare",
        "unit",
        "data_identification",
    ]

    print("✓ 5.5.3.2 required data fields")


# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------

if __name__ == "__main__":

    print()
    print("=" * 60)
    print("OIML R 76 — SEMANTIC SCHEMA VALIDATION")
    print("=" * 60)
    print()

    tests = [
        test_3_5_mpe,
        test_3_6_2_conditional_test,
        test_3_7_3_conditional_relaxation,
        test_3_8_2_2_stimulus_response,
        test_4_4_2_behavior,
        test_4_7_rounding,
        test_4_10_state_transition,
        test_5_1_1_fault_handling,
        test_5_3_6_interface_capability,
        test_5_5_3_2_required_fields,
    ]

    passed = 0
    failed = 0

    for test in tests:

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
        print("SCHEMA VALIDATION: SUCCESS")
        print()

    else:

        print()
        print("SCHEMA VALIDATION: FAILED")
        print()