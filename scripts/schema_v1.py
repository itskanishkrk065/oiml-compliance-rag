"""
OIML R 76 Regulatory Semantic Model
-----------------------------------

Pydantic schema for representing:
- regulatory clauses
- requirements
- entities
- parameters
- conditions
- obligations
- criteria
- calculations
- verification procedures
- evidence
- compliance paths
- decisions
- provenance

This file defines the semantic model only.
It does NOT perform compliance calculations.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field


# ============================================================
# ENUMS
# ============================================================

class EntityType(str, Enum):
    INSTRUMENT = "instrument"
    COMPONENT = "component"
    MODULE = "module"
    INTERFACE = "interface"
    SOFTWARE = "software"
    DATA = "data"
    DEVICE = "device"
    TEST_EQUIPMENT = "test_equipment"
    DISPLAY = "display"
    OTHER = "other"


class ParameterType(str, Enum):
    DECLARED = "declared"
    MEASURED = "measured"
    DERIVED = "derived"
    REGULATORY = "regulatory"


class ObligationType(str, Enum):
    PROPERTY = "property"
    BEHAVIOR = "behavior"
    DATA = "data"
    STRUCTURAL = "structural"
    INFORMATION = "information"


class CriterionType(str, Enum):
    NUMERIC = "numeric"
    RANGE = "range"
    EQUALITY = "equality"
    ENUMERATION = "enumeration"
    MULTIPLE_OF = "multiple_of"
    QUALITATIVE = "qualitative"
    BEHAVIORAL = "behavioral"
    STIMULUS_RESPONSE = "stimulus_response"
    CAPABILITY = "capability"
    REQUIRED_FIELDS = "required_fields"


class VerificationMethod(str, Enum):
    MEASUREMENT = "measurement"
    CALCULATION = "calculation"
    FUNCTIONAL_TEST = "functional_test"
    INSPECTION = "inspection"
    DOCUMENT_REVIEW = "document_review"
    SOFTWARE_INSPECTION = "software_inspection"
    CERTIFICATE_REVIEW = "certificate_review"
    COMBINATION = "combination"


class EvidenceType(str, Enum):
    MEASUREMENT = "measurement"
    TEST_RESULT = "test_result"
    OBSERVATION = "observation"
    DOCUMENT = "document"
    CERTIFICATE = "certificate"
    SOFTWARE_IDENTIFICATION = "software_identification"
    CONFIGURATION = "configuration"
    INSPECTION = "inspection"


class CompliancePathType(str, Enum):
    DIRECT_TEST = "direct_test"
    TEST_PRESUMPTION = "test_presumption"
    ACCEPTABLE_SOLUTION = "acceptable_solution"
    CERTIFICATE = "certificate"
    ALTERNATIVE_METHOD = "alternative_method"
    DOCUMENTARY = "documentary"


class DecisionStatus(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class EvaluationState(str, Enum):
    TRUE = "TRUE"
    FALSE = "FALSE"
    UNRESOLVED = "UNRESOLVED"


# ============================================================
# PROVENANCE
# ============================================================

class Provenance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document: str = "OIML R 76-1:2006"
    clause_id: str
    page: int | None = None
    source_text: str | None = None
    source_file: str | None = None
    notes: str | None = None


# ============================================================
# QUANTITY
# ============================================================

class Quantity(BaseModel):
    model_config = ConfigDict(extra="forbid")

    value: float
    unit: str


# ============================================================
# ENTITY
# ============================================================

class Entity(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entity_id: str
    entity_type: EntityType
    name: str | None = None
    description: str | None = None
    parent_entity_id: str | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)


# ============================================================
# PARAMETER
# ============================================================

class Parameter(BaseModel):
    model_config = ConfigDict(extra="forbid")

    parameter_id: str
    name: str
    parameter_type: ParameterType
    value: Quantity | float | int | str | bool | None = None
    unit: str | None = None
    description: str | None = None
    source: str | None = None
    derivation_calculation_id: str | None = None


# ============================================================
# EXPRESSIONS
# ============================================================

class ExpressionBase(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        discriminator="expression_type",
    )

    expression_type: str


class LiteralExpression(ExpressionBase):
    expression_type: Literal["literal"] = "literal"

    value: Quantity | float | int | str | bool


class ParameterReferenceExpression(ExpressionBase):
    expression_type: Literal["parameter_reference"] = "parameter_reference"

    parameter_id: str


class ArithmeticExpression(ExpressionBase):
    expression_type: Literal["arithmetic"] = "arithmetic"

    operator: Literal[
        "add",
        "subtract",
        "multiply",
        "divide",
    ]

    operands: list["Expression"]


class FunctionExpression(ExpressionBase):
    expression_type: Literal["function"] = "function"

    function: Literal[
        "abs",
        "min",
        "max",
    ]

    arguments: list["Expression"]


class ComparisonExpression(ExpressionBase):
    expression_type: Literal["comparison"] = "comparison"

    operator: Literal[
        "eq",
        "neq",
        "lt",
        "lte",
        "gt",
        "gte",
    ]

    left: "Expression"
    right: "Expression"


class LogicalExpression(ExpressionBase):
    expression_type: Literal["logical"] = "logical"

    operator: Literal[
        "and",
        "or",
        "not",
    ]

    operands: list["Expression"]


class MembershipExpression(ExpressionBase):
    expression_type: Literal["membership"] = "membership"

    operator: Literal[
        "in",
        "not_in",
        "contains",
        "contains_all",
        "multiple_of",
    ]

    value: "Expression"
    reference: "Expression | list[Expression]"


Expression = Union[
    LiteralExpression,
    ParameterReferenceExpression,
    ArithmeticExpression,
    FunctionExpression,
    ComparisonExpression,
    LogicalExpression,
    MembershipExpression,
]


# ============================================================
# APPLICABILITY
# ============================================================

class ApplicabilityOutcome(str, Enum):
    APPLICABLE = "applicable"
    NOT_APPLICABLE = "not_applicable"


class ApplicabilityRule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    condition: Expression
    outcome: ApplicabilityOutcome


class Applicability(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rules: list[ApplicabilityRule] = Field(default_factory=list)

    default_outcome: ApplicabilityOutcome = (
        ApplicabilityOutcome.APPLICABLE
    )


# ============================================================
# OBLIGATIONS
# ============================================================

class BehaviorSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trigger: Expression | None = None
    precondition: Expression | None = None
    required_action: str | None = None
    prohibited_action: str | None = None
    response: str | None = None
    persistence_condition: Expression | None = None
    termination_condition: Expression | None = None


class DataRequirement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    required_fields: list[str] = Field(default_factory=list)
    prohibited_fields: list[str] = Field(default_factory=list)
    integrity_requirement: str | None = None
    identification_requirement: str | None = None


class Obligation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    obligation_id: str
    obligation_type: ObligationType

    subject_entity_ids: list[str] = Field(
        default_factory=list
    )

    description: str | None = None

    behavior: BehaviorSpec | None = None

    data_requirement: DataRequirement | None = None

    property_name: str | None = None


# ============================================================
# CRITERIA
# ============================================================

class Criterion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    criterion_id: str
    criterion_type: CriterionType

    expression: Expression

    description: str | None = None


# ============================================================
# CALCULATIONS
# ============================================================

class Calculation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    calculation_id: str
    name: str
    output_parameter_id: str

    expression: Expression

    description: str | None = None


# ============================================================
# TEST PROCEDURES
# ============================================================

class TestProcedure(BaseModel):
    model_config = ConfigDict(extra="forbid")

    test_procedure_id: str
    name: str

    clause_reference: str | None = None
    description: str | None = None

    required_inputs: list[str] = Field(
        default_factory=list
    )

    steps: list[str] = Field(
        default_factory=list
    )

    expected_outputs: list[str] = Field(
        default_factory=list
    )


# ============================================================
# TEST EXECUTION
# ============================================================

class TestExecution(BaseModel):
    model_config = ConfigDict(extra="forbid")

    execution_id: str
    test_procedure_id: str
    instrument_entity_id: str

    parameters: list[Parameter] = Field(
        default_factory=list
    )

    observations: dict[str, Any] = Field(
        default_factory=dict
    )

    configuration: dict[str, Any] = Field(
        default_factory=dict
    )

    execution_date: str | None = None
    operator: str | None = None
    notes: str | None = None


# ============================================================
# EVIDENCE
# ============================================================

class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evidence_id: str
    evidence_type: EvidenceType
    description: str

    source: str | None = None

    test_execution_id: str | None = None

    parameter_ids: list[str] = Field(
        default_factory=list
    )

    content: dict[str, Any] = Field(
        default_factory=dict
    )

    provenance: Provenance | None = None


# ============================================================
# COMPLIANCE PATH
# ============================================================

class CompliancePath(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path_id: str
    path_type: CompliancePathType

    condition: Expression | None = None

    required_tests: list[str] = Field(
        default_factory=list
    )

    required_evidence: list[str] = Field(
        default_factory=list
    )

    satisfies_requirements: list[str] = Field(
        default_factory=list
    )

    description: str | None = None


# ============================================================
# VERIFICATION
# ============================================================

class Verification(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verification_id: str

    methods: list[VerificationMethod]

    test_procedure_ids: list[str] = Field(
        default_factory=list
    )

    calculation_ids: list[str] = Field(
        default_factory=list
    )

    criterion_ids: list[str] = Field(
        default_factory=list
    )

    required_evidence_types: list[EvidenceType] = Field(
        default_factory=list
    )

    compliance_path_ids: list[str] = Field(
        default_factory=list
    )


# ============================================================
# DECISION
# ============================================================

class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: DecisionStatus
    evaluation_state: EvaluationState

    requirement_id: str

    criterion_results: dict[str, EvaluationState] = Field(
        default_factory=dict
    )

    evidence_ids: list[str] = Field(
        default_factory=list
    )

    explanation: str | None = None

    unresolved_parameters: list[str] = Field(
        default_factory=list
    )


# ============================================================
# REQUIREMENT
# ============================================================

class Requirement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requirement_id: str
    source_clause_id: str

    title: str | None = None
    description: str | None = None

    subject_entity_ids: list[str] = Field(
        default_factory=list
    )

    applicability: Applicability | None = None

    obligation_ids: list[str] = Field(
        default_factory=list
    )

    criterion_ids: list[str] = Field(
        default_factory=list
    )

    calculation_ids: list[str] = Field(
        default_factory=list
    )

    test_procedure_ids: list[str] = Field(
        default_factory=list
    )

    compliance_path_ids: list[str] = Field(
        default_factory=list
    )

    dependencies: list[str] = Field(
        default_factory=list
    )

    provenance: Provenance


# ============================================================
# CLAUSE
# ============================================================

class Clause(BaseModel):
    model_config = ConfigDict(extra="forbid")

    clause_id: str

    title: str | None = None

    text: str

    parent_clause_id: str | None = None

    clause_type: Literal[
        "section",
        "requirement",
        "body",
        "table",
        "note",
        "reference",
    ]

    page: int | None = None

    child_clause_ids: list[str] = Field(
        default_factory=list
    )

    requirement_ids: list[str] = Field(
        default_factory=list
    )

    provenance: Provenance


# ============================================================
# DECISION TABLE
# ============================================================

class DecisionTable(BaseModel):
    model_config = ConfigDict(extra="forbid")

    table_id: str
    name: str

    input_parameters: list[str]

    output_parameters: list[str]

    conditions: list[Expression] = Field(
        default_factory=list
    )

    rows: list[dict[str, Any]] = Field(
        default_factory=list
    )

    source_clause_id: str | None = None

    provenance: Provenance | None = None


# ============================================================
# REGULATORY MODEL
# ============================================================

class RegulatoryModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    standard: str = "OIML R 76-1:2006"

    version: str = "2006"

    clauses: list[Clause] = Field(
        default_factory=list
    )

    requirements: list[Requirement] = Field(
        default_factory=list
    )

    entities: list[Entity] = Field(
        default_factory=list
    )

    parameters: list[Parameter] = Field(
        default_factory=list
    )

    calculations: list[Calculation] = Field(
        default_factory=list
    )

    obligations: list[Obligation] = Field(
        default_factory=list
    )

    criteria: list[Criterion] = Field(
        default_factory=list
    )

    test_procedures: list[TestProcedure] = Field(
        default_factory=list
    )

    test_executions: list[TestExecution] = Field(
        default_factory=list
    )

    evidence: list[Evidence] = Field(
        default_factory=list
    )

    compliance_paths: list[CompliancePath] = Field(
        default_factory=list
    )

    verifications: list[Verification] = Field(
        default_factory=list
    )

    decision_tables: list[DecisionTable] = Field(
        default_factory=list
    )


# ============================================================
# PYDANTIC FORWARD-REFERENCE RESOLUTION
# ============================================================

ExpressionBase.model_rebuild()

ArithmeticExpression.model_rebuild()
FunctionExpression.model_rebuild()
ComparisonExpression.model_rebuild()
LogicalExpression.model_rebuild()
MembershipExpression.model_rebuild()