# Metrology Compliance Reasoning Using Agentic RAG

> **Implementation handover specification for the complete research project**
>
> **Domain:** Metrology compliance for non-automatic weighing instruments  
> **Regulatory source:** OIML R 76-1:2006  
> **Core approach:** Evidence-grounded Agentic RAG + deterministic verification  
> **Current LLM:** Gemini `gemini-3.5-flash-lite`

## 1. Project definition

### Research question

> **Can an evidence-grounded Agentic RAG framework improve the accuracy, traceability and reliability of OIML R 76 compliance reasoning compared with rule-based, standalone LLM and conventional RAG approaches?**

### One-sentence definition

**Metrology Compliance Reasoning Using Agentic RAG is an evidence-grounded regulatory reasoning framework that combines OIML clause retrieval, agentic information acquisition, structured LLM interpretation, evidence verification, and deterministic evaluation to produce traceable PASS/FAIL/INSUFFICIENT_DATA compliance decisions for non-automatic weighing instruments under OIML R 76-1:2006.**

This is a **research system**, not merely a chatbot.

The system must be able to explain:

- which OIML clauses apply;
- why they apply;
- which parameters are required;
- which evidence is required;
- which calculations were performed;
- which criteria were evaluated;
- what evidence supports the decision;
- what information was missing;
- how the final decision was reached.

---

# 2. Core problem

Regulatory compliance reasoning is not ordinary question answering.

For OIML R 76-1:2006, a valid compliance decision can require:

1. identifying applicable clauses;
2. understanding applicability conditions;
3. extracting obligations;
4. identifying required instrument/test parameters;
5. identifying required evidence;
6. deriving calculations;
7. applying numerical criteria;
8. resolving dependencies;
9. determining whether evidence is sufficient;
10. handling missing or ambiguous information;
11. producing a traceable decision.

A standalone LLM can produce plausible regulatory prose, but plausibility is not compliance verification.

A conventional RAG system improves grounding, but retrieval alone does not guarantee:

- complete requirement identification;
- correct calculations;
- correct applicability;
- evidence sufficiency;
- safe handling of missing information;
- traceability;
- iterative acquisition of missing regulatory context.

Therefore the project combines:

```text
OIML regulatory knowledge
        +
retrieval
        +
LLM interpretation
        +
agentic information acquisition
        +
evidence verification
        +
deterministic computation
        ↓
traceable compliance decision
```

---

# 3. Non-negotiable architectural principle

> **The LLM interprets regulation and controls information-acquisition/reasoning flow; deterministic components control compliance computation and final numerical verification.**

The LLM is **not** the sole source of truth.

The system must never:

- invent clauses;
- invent test data;
- invent evidence;
- turn missing data into a guessed PASS/FAIL;
- silently correct an LLM error;
- execute arbitrary LLM-generated Python;
- use an LLM's prose as the final numerical authority.

---

# 4. Frozen architecture

The dependency chain is:

```text
M1 Regulatory Document Processing
                ↓
M2 Regulatory Semantic Modeling
                ↓
M3 Deterministic Evaluation
                ↓
M4 Retrieval / RAG
                ↓
M5 LLM Regulatory Reasoning
                ↓
M6 Agentic Workflow
                ↓
M7 Evidence Verification
                ↓
M8 Experimental Evaluation
                ↓
UI / final product
```

Target end-to-end flow:

```text
Instrument + test data + evidence
              ↓
        Agent / query intent
              ↓
       Retrieve regulation
              ↓
        LLM reasoning
              ↓
      Canonical reasoning
              ↓
       Reasoning validation
              ↓
   ┌──────────┴──────────┐
   │                     │
missing information    sufficient
   │                     │
   ↓                     ↓
targeted retrieval   evidence verification
/data inspection          ↓
   │                 deterministic
   └───────→         evaluation
                         ↓
              PASS / FAIL /
              INSUFFICIENT_DATA
                         ↓
                 traceable report
```

---

# 5. Current project status

```text
M1 Document Processing        COMPLETE / FROZEN
M2 Semantic Modeling          COMPLETE / FROZEN
M3 Deterministic Evaluation  COMPLETE / FROZEN
M4 Retrieval / RAG            COMPLETE / FROZEN
M5 LLM Reasoning              COMPLETE / FROZEN
M6 Agentic Workflow           COMPLETE / FROZEN
M7 Evidence Verification      COMPLETE / FROZEN
M8 Experimental Evaluation    COMPLETE / FROZEN (results: data/experiments/results/m8_final_v2/)
M9 Reasoning Control          COMPLETE / FROZEN (results: data/experiments/results/m9_final_v2/)
Ablations (M9 components)     IN PROGRESS (m9_ablation_* dirs)
Benchmark v3 expansion        PLANNED (statistical significance; separate experiment)
UI                            LATER
```

Milestone summary:

```text
M8 (frozen):  System D 66.7% accuracy, 0% false PASS/FAIL/certainty,
              hallucination 0.0, traceability 1.000
M9 (frozen):  System D 83.3% accuracy on the SAME model
              (gemini-3.5-flash-lite), 0% false PASS/FAIL/certainty,
              hallucination 0.0, traceability 1.000
              (3 of 4 documented M8 failure classes fixed; remaining
              misses are conservative INSUFFICIENT_DATA abstentions,
              root-caused in M9_POST_EXPERIMENT_ERROR_ANALYSIS.md)
```

Key documents for the current state:

```text
M9_IMPLEMENTATION_CHANGE_REPORT.md   what changed in M9 and why (generic controls)
M9_FINAL_INTEGRITY_FREEZE.md         frozen M9 experiment verification
M9_POST_EXPERIMENT_ERROR_ANALYSIS.md root cause of the two remaining misses
M9_ABLATION_RESULTS.md               component ablations + strong-model status
BENCHMARK_V3_DESIGN_PROPOSAL.md      planned 60-case benchmark (awaiting approval)
data/experiments/m9_experiment_config_v2.json   frozen M9 configuration
```

Working end-to-end demonstration (no API key required):

```bash
PYTHONPATH=. python scripts/run_compliance_query.py --provider stub
```

Live providers:

```bash
# Cerebras (provider-neutral OpenAI-compatible transport)
PYTHONPATH=. CEREBRAS_API_KEY=... python scripts/run_compliance_query.py \
    --provider cerebras --model qwen-3.8-27b --case my_case.json

# Gemini
PYTHONPATH=. GEMINI_API_KEY=... python scripts/run_compliance_query.py \
    --provider gemini --model gemini-3.5-flash-lite
```

Retrieval corpus: `retrieval_units_v2.json` (1,483 units) is the complete
OIML R 76-1:2006 corpus — the frozen v1 corpus (1,473 units) plus 10
substantive regulatory fragments recovered from the M1 unclassified set
(`scripts/build_retrieval_units_v2.py`; v1 artifacts unchanged).

The immediate goal is **not** to redesign the architecture or optimize everything.

The immediate goal is:

```text
component ablations (gate / necessity / M7)
        ↓
stronger-model configuration experiment
        ↓
benchmark v3 expansion (50+ cases) for statistical significance
        ↓
thesis chapter and final research package
```

---

# 6. M1 — Regulatory Document Processing

## Status: COMPLETE / FROZEN

Official source:

`https://www.oiml.org/en/files/pdf_r/r076-1-e06.pdf`

Local source:

```text
data/raw/r076-1-e06.pdf
```

Artifacts:

```text
data/extracted/r76_raw.txt
data/extracted/r76_pages.json

data/knowledge_base/r76_structure_v3_2.json
data/knowledge_base/r76_unclassified_v3_2.json

scripts/extract_layout.py
scripts/parse_clauses_v3_2.py
```

Current extraction:

```text
artifact                    9
body                     1464
note                       45
page_number               120
reference                  12
requirement                26
section                   483
table                      70
unclassified_clause       122
```

Structural clauses:

```text
509
├── 483 sections
└── 26 explicit requirements
```

Relationship validation:

```text
0 errors
```

The 26 explicit requirements are:

```text
3.6.2.1
3.6.2.2
3.6.2.3
3.6.2.4
4.2.2.1
4.2.2.2
5.1.1
5.1.2
5.1.3
5.1.4
5.3.1
5.3.2
5.3.3
5.3.4
5.3.5
5.3.6
5.3.6.1
5.3.6.2
5.3.6.3
5.5.3.1
5.5.3.2
5.5.3.3
5.5.3.4
5.5.3.5
5.5.3.6
5.5.3.7
```

### Critical structural insight

Do not model the document only as:

```text
SECTION → REQUIREMENT
```

OIML contains structures such as:

```text
SECTION
 ├── body paragraph
 ├── table
 ├── note
 └── explicit numbered requirement
```

These relationships matter to retrieval and reasoning.

---

# 7. M2 — Regulatory Semantic Modeling

## Status: COMPLETE / FROZEN

Six conceptual layers:

```text
1. Regulatory requirement
2. Applicability & logic
3. Obligation / regulatory behavior
4. Verification
5. Evidence
6. Provenance / relationships
```

Core concepts:

```text
Clause
Requirement
Entity
Parameter
Condition
Obligation
Criterion
Expression
Calculation
TestProcedure
TestExecution
Evidence
Verification
Decision
CompliancePath
DecisionTable
Provenance
Relationships
```

Critical distinctions:

```text
Clause ≠ Requirement
Test Data ≠ Evidence
Calculation ≠ Criterion
Applicability logic ≠ Obligation
Regulatory semantics ≠ verification mechanics ≠ evidence
```

Do not collapse these concepts simply to make implementation easier.

---

# 8. M2 expression model

Hierarchy:

```text
Expression
├── Literal
├── ParameterReference
├── Arithmetic
├── Function
├── Comparison
├── Logical
└── Membership
```

Arithmetic:

```text
add
subtract
multiply
divide
```

Functions:

```text
abs
min
max
```

Comparisons:

```text
eq
neq
lt
lte
gt
gte
```

Logic:

```text
and
or
not
```

Membership:

```text
in
not_in
contains
contains_all
multiple_of
```

Quantity:

```text
value + unit
```

Calculation:

```text
named derived parameter + Expression
```

Criterion:

```text
Boolean Expression
```

Condition:

```text
Boolean Expression used for applicability
```

---

# 9. Three-valued evaluation

The evaluator uses:

```text
TRUE
FALSE
UNRESOLVED
```

Mapping:

```text
TRUE       → satisfied
FALSE      → violated
UNRESOLVED → INSUFFICIENT_DATA
```

Missing information must never be silently interpreted as a compliant result.

---

# 10. M3 — Deterministic Evaluation

## Status: COMPLETE / FROZEN

Files:

```text
evaluation/evaluator.py
test/test_evaluator.py
test/test_evaluator_hardening.py
```

Canonical API:

```python
from evaluation.evaluator import (
    EvaluationState,
    EvaluationResult,
    evaluate,
)
```

```python
evaluate(
    expression,
    parameters: dict[str, Any],
) -> EvaluationResult
```

Supports:

- literal evaluation;
- parameter references;
- arithmetic;
- abs/min/max;
- comparisons;
- three-valued logic;
- membership;
- missing parameters;
- chained calculations;
- quantity/unit handling;
- decision mapping;
- trace generation;
- Decimal-safe `multiple_of`;
- divide-by-zero → unresolved;
- empty AND/OR unresolved handling.

Current test status:

```text
56 tests passed
```

Run:

```bash
PYTHONPATH=. python -m pytest test/test_evaluator.py test/test_evaluator_hardening.py -q
```

---

# 11. M4 — Retrieval / RAG

## Status: COMPLETE / FROZEN

Files:

```text
scripts/build_retrieval_units.py

data/knowledge_base/retrieval_units_v1.json
data/benchmarks/retrieval_gold_v1.json

retrieval/lexical_retriever.py
retrieval/semantic_retriever.py
retrieval/hybrid_retriever.py
retrieval/relationship_expander.py
```

Current retrieval units:

```text
1473
```

Retrieval stack:

```text
Lexical Retriever
Semantic Retriever
Hybrid Retriever
Relationship Expander
```

Embedding model:

```text
all-MiniLM-L6-v2
```

Embedding dimension:

```text
384
```

Current retrieval uses brute-force similarity. A vector database is not required for the current research corpus.

Do not replace M4 merely for engineering novelty before preserving and comparing against the frozen baseline.

---

# 12. M4 benchmark

Frozen benchmark:

```text
40 queries
```

Section-level evaluation.

### Lexical

```text
Recall@1   0.2500
Recall@3   0.3875
Recall@5   0.5500
Recall@10  0.6458

Precision@1   0.3000
Precision@3   0.1583
Precision@5   0.1500
Precision@10  0.1225

MRR 0.4018
```

### Semantic

```text
Recall@1   0.2875
Recall@3   0.4625
Recall@5   0.5875
Recall@10  0.6750

Precision@1   0.3250
Precision@3   0.2000
Precision@5   0.1750
Precision@10  0.1250

MRR 0.4313
```

### Hybrid

Weights:

```text
0.35 / 0.35 / 0.30
```

Candidate K:

```text
50
```

Anchor K:

```text
5
```

Results:

```text
Recall@1   0.2750
Recall@3   0.5750
Recall@5   0.5958
Recall@10  0.6458

Precision@1   0.3250
Precision@3   0.2750
Precision@5   0.2100
Precision@10  0.1650

MRR        0.4540
Direct MRR 0.3998
```

Relationship expansion:

```text
K=1   0.2750 → 0.3000
K=3   0.5750 → 0.6250
K=5   0.5958 → 0.6708
K=10  0.6458 → 0.6458
```

Conclusion:

> Relationship expansion improves completeness at constrained retrieval budgets.

These values are baseline research artifacts. Preserve them.

---

# 13. M4 relationship model

Known relationships:

```text
section_context
parent
previous_sibling
next_sibling
```

Important implementation detail:

```text
parent / section_context
    → structural clause IDs

previous_sibling / next_sibling
    → source item IDs
```

Do not assume all relationship types use identical identifiers.

---

# 14. M5 — LLM Regulatory Reasoning

## Status: MOSTLY COMPLETE; LIVE INTEGRATION BEING FINISHED

Pipeline:

```text
Retrieved OIML context
+
instrument/test data
        ↓
Gemini
        ↓
LLMReasoningOutput
        ↓
ReasoningCanonicalizer
        ↓
canonical ReasoningOutput
        ↓
M5.7 validator
        ↓
M3 / M7
```

The LLM may:

- interpret clauses;
- identify requirements;
- identify applicability;
- identify parameters;
- identify calculations;
- identify criteria;
- identify evidence;
- identify dependencies;
- identify unresolved information.

The LLM must not independently establish numerical compliance.

---

# 15. M5 schema concepts

Reasoning input:

```text
ReasoningInput
├── query
├── test_case
└── retrieved_context[]
```

Test case:

```text
TestCase
├── case_id
├── instrument
├── test_data
└── evidence
```

Retrieved context:

```text
RetrievedContext
├── retrieval_id
├── clause_id
├── text
├── unit_type
├── section_context
├── section_ancestors
└── provenance
```

Requirement:

```text
clause_id
interpretation
applicability
obligations
required_parameters
calculations
criteria
required_evidence
dependencies
provenance
```

---

# 16. M5 canonical categories

Obligation types:

```text
NUMERICAL
QUALITATIVE
BEHAVIORAL
STRUCTURAL
INFORMATION
PROHIBITION
CAPABILITY
```

Evidence types:

```text
TEST_RECORD
INSPECTION
DOCUMENTATION
CERTIFICATE
SOFTWARE_RECORD
DATA_RECORD
PHYSICAL_EXAMINATION
OTHER
```

Unresolved categories:

```text
MISSING_DATA
MISSING_CONTEXT
AMBIGUOUS_REQUIREMENT
UNSUPPORTED_CLAIM
```

Source types:

```text
REGULATORY
TEST_DATA
DERIVED
LLM_INTERPRETATION
```

---

# 17. M5.7 validation

File:

```text
evaluation/reasoning_validator.py
```

Statuses:

```text
VALID
INVALID
INSUFFICIENT_CONTEXT
INSUFFICIENT_DATA
```

Issue categories:

```text
SCHEMA
GROUNDING
EXPRESSION
DEPENDENCY
DATA
CONSISTENCY
```

Precedence:

```text
INSUFFICIENT_CONTEXT
        >
INSUFFICIENT_DATA
        >
INVALID
        >
VALID
```

Validation must cover:

- clause grounding;
- provenance grounding;
- dependency resolution;
- required parameter availability;
- evidence IDs;
- unresolved/READY consistency;
- executable calculations;
- executable criteria;
- missing-data consistency.

Do not weaken validation simply to make a live case pass.

---

# 18. M5 benchmark

File:

```text
data/benchmarks/reasoning_gold_v1.json
```

Cases:

```text
M5-001 ... M5-010
```

Example case:

```text
accuracy_class = III
Max = 30 kg
e = 0.01 kg
load = 5 kg
observed_error = 0.02 kg
```

Expected clauses include:

```text
3.5.1
3.1.1
3.1.2
```

Expected parameters:

```text
accuracy_class
Max
e
load
observed_error
```

Benchmark operators such as:

```text
determine_applicable_mpe
alternative_outcomes
must_not_permit
satisfy_required_fields_and_integrity
```

are descriptive gold semantics, not automatically executable M2 operators.

Do not hard-code them into the canonicalizer just to make model output match the benchmark.

---

# 19. M5 reasoning metrics

Files:

```text
evaluation/reasoning_metrics.py
scripts/evaluate_reasoning.py
```

Metrics:

```text
clause precision / recall / F1
parameter precision / recall / F1
evidence precision / recall / F1
dependency precision / recall / F1
applicability accuracy
expected status accuracy
```

No prose similarity metric should be treated as a substitute for regulatory correctness.

---

# 20. LLM provider boundary

The transport contract is:

```python
generate(prompt: str) -> str
```

Pipeline:

```text
ReasoningInput
      ↓
Prompt builder
      ↓
Provider transport
      ↓
raw JSON
      ↓
LLMReasoningOutput
      ↓
canonicalizer
      ↓
ReasoningOutput
      ↓
validator
```

This provider-neutral boundary must remain intact.

---

# 21. Gemini

Current model:

```text
gemini-3.5-flash-lite
```

Files:

```text
llm/gemini_transport.py
llm/reasoning_prompt.py
llm/reasoning_adapter.py
llm/llm_reasoning_schema.py
llm/reasoning_canonicalizer.py
```

API key comes from the environment.

Current transport uses Gemini structured output with JSON schema.

Do not migrate the current live experiment to another provider/API unless there is a concrete compatibility reason.

A Gemini automatic-function-calling warning has appeared. It is a warning and is not itself the current failure.

---

# 22. Ollama

**Ollama is explicitly excluded.**

Do not reintroduce it.

---

# 23. Provider-facing schema rule

The internal semantic model must remain richer than the provider schema where necessary.

Gemini has schema restrictions around recursive/nullable representations.

`LLMReasoningOutput.json_schema_for_llm()` exists to create a provider-compatible schema.

Do not weaken the internal canonical model just to satisfy Gemini.

---

# 24. Canonicalizer rules

The canonicalizer is a translator, not an answer-corrector.

It should:

- normalize LLM statuses;
- normalize obligation types;
- normalize evidence types;
- normalize applicability;
- parse expressions safely;
- reject unsupported expressions;
- validate calculation structure;
- preserve provenance;
- reject malformed output.

LLM expressions must never be executed with:

```python
eval(...)
```

Use the structured expression model and M3 evaluator.

---

# 25. Important OIML 3.6.2.2 case

This case is deliberately important to the research.

OIML R 76-1:2006 §3.6.2 concerns eccentric loading.

For the relevant support-point condition in §3.6.2.2, the support-load calculation is based on:

```text
(Max + maximum_additive_tare_effect) / (n - 1)
```

for the applicable condition.

A previous live Gemini output generated an incorrect formula similar to:

```text
Max / n
```

and omitted maximum additive tare effect.

**Do not hard-code the correct formula into Gemini, the canonicalizer, or the benchmark adapter.**

The intended architecture is:

```text
OIML clause
      ↓
Gemini interpretation
      ↓
canonical calculation
      ↓
M3 deterministic verification
      ↓
discrepancy detected
```

This is a research-relevant failure mode demonstrating why deterministic verification exists.

---

# 26. M6 — Agentic Workflow

## Status: MOSTLY IMPLEMENTED; LIVE VALIDATION IN PROGRESS

Conventional RAG:

```text
retrieve once
    ↓
reason once
    ↓
evaluate
```

Agentic RAG:

```text
retrieve
    ↓
reason
    ↓
identify missing information
    ↓
choose next action
    ↓
targeted retrieval / data inspection
    ↓
reason again
    ↓
validate
    ↓
verify
    ↓
decision
```

Core principle:

> **The agent controls information acquisition/reasoning flow; deterministic components control compliance computation/final verification.**

---

# 27. AgentState

File:

```text
agent/agent_state.py
```

Important statuses:

```text
INITIALIZING
RETRIEVING
REASONING
VALIDATING
NEEDS_RETRIEVAL
READY_FOR_VERIFICATION
VERIFYING
COMPLETED
INSUFFICIENT_DATA
INSUFFICIENT_CONTEXT
INVALID
FAILED
BUDGET_EXCEEDED
```

Decision:

```text
PASS
FAIL
INSUFFICIENT_DATA
```

Action validation:

```text
VALID
INVALID
```

Execution:

```text
NOT_EXECUTED
EXECUTED
FAILED
```

---

# 28. Agent actions

Supported:

```text
RETRIEVE
EXPAND
INSPECT_DATA
REASON
VERIFY
STOP
FAIL
```

Architecture:

```text
LLM proposes action
       ↓
Action validator
       ↓
Action executor
       ↓
Agent state mutation
```

The LLM must not directly mutate agent state.

---

# 29. Agent budgets

Current:

```text
MAX_AGENT_ITERATIONS = 5
MAX_RETRIEVAL_CALLS = 8
MAX_INVALID_ACTION_RETRIES = 2
```

Execution must remain bounded.

No infinite loops.

---

# 30. Retrieval planner

File:

```text
agent/retrieval_planner.py
```

Strategies:

```text
DIRECT_CLAUSE
RELATIONSHIP_EXPANSION
HYBRID_SEARCH
DATA_INSPECTION
NO_RETRIEVAL
```

Priorities:

```text
HIGH
MEDIUM
LOW
```

Current ranking:

```text
DATA_INSPECTION
RELATIONSHIP_EXPANSION
DIRECT_CLAUSE
HYBRID_SEARCH
NO_RETRIEVAL
```

This ranking can later be experimentally improved, but must not be changed merely to conceal current behavior.

---

# 31. Verification gate

Verification is allowed only when:

```text
valid reasoning
+
sufficient regulatory context
+
required parameters available
+
required evidence available
+
dependencies resolved
+
executable calculations
+
executable criteria
+
no blocking unresolved items
```

Missing required data:

```text
INSUFFICIENT_DATA
```

Insufficient regulatory context:

```text
INSUFFICIENT_CONTEXT
```

Budget exhausted while unresolved:

```text
BUDGET_EXCEEDED
```

---

# 32. Agent retrieval history

Every retrieval should record:

```text
iteration
strategy
query
requested_clause_ids
returned_clause_ids
result_count
outcome
```

Duplicate retrieval prevention uses a fingerprint based on:

```text
strategy
normalized query
sorted requested clauses
```

---

# 33. M6 test state

M6 regression coverage has reached approximately:

```text
210 tests passing
```

Exact current count must always be obtained by running the repository tests.

Do not claim a test count without running the tests after modifications.

---

# 34. LIVE-001

Script:

```text
scripts/run_m6_14_7_live_001.py
```

Purpose:

Demonstrate safe handling of incomplete information.

The case contains:

```text
accuracy_class = III
Max = 30
e = 0.01
load = 5
observed_error = 0.02
```

but lacks information such as:

```text
n
instrument specification information
```

The successful outcome was:

```text
INSUFFICIENT_DATA
```

This is an intended safety behavior, not a failure.

---

# 35. LIVE-002

Script:

```text
scripts/run_m6_14_8_live_002.py
```

Run:

```bash
PYTHONPATH=. python scripts/run_m6_14_8_live_002.py
```

Run ID:

```text
M6.14.8-LIVE-002
```

Case:

```python
instrument = {
    "instrument_type": "non_automatic_weighing_instrument",
    "accuracy_class": "III",
    "Max": 30.0,
    "e": 0.01,
    "n": 5,
    "maximum_additive_tare_effect": 2.0,
}

test_data = {
    "applied_load_per_support": 8.0,
    "observed_error": 0.01,
}
```

Evidence:

```text
instrument_specification
accuracy_class_record
verification_scale_record
support_load_test_record
error_test_record
```

The deterministic verification must:

1. evaluate calculations;
2. expose derived parameters;
3. evaluate criteria;
4. map criteria to final decision.

Rules:

```text
unresolved calculation/criterion → INSUFFICIENT_DATA
any FALSE criterion             → FAIL
all criteria TRUE               → PASS
no criteria                     → INSUFFICIENT_DATA
```

A calculation result must never itself be interpreted as PASS.

---

# 36. Current LIVE-002 integration issue

M4 currently loads correctly:

```text
M4 Retrieval units : 1473
M4 Embeddings      : (1473, 384)
M4 Lexical docs    : 1473
M4 Semantic docs   : 1473
M4 Hybrid docs     : 1473
```

Gemini can propose retrieval of clause `3.6.2.2`.

The previous LIVE-002 failure was:

```text
M5 reasoning failure:
output must be an LLMReasoningOutput
```

Root cause:

The adapter was using the wrong reasoning model type.

The adapter has been corrected to use:

```python
from llm.llm_reasoning_schema import LLMReasoningOutput
```

and:

```python
LLMReasoningOutput.model_validate_json(...)
```

The next test exposed:

```text
provenance
Extra inputs are not permitted
```

because the LLM-facing schema and test/traceability contract were not aligned.

### Immediate task

Align the LLM-facing schema and canonicalization pipeline so provenance is preserved.

Do **not** solve this by:

- removing provenance;
- stripping provenance in the adapter;
- weakening strict schema validation.

Traceability is a research requirement.

---

# 37. M4 → M5 provenance boundary

M4 provenance can contain fields such as:

```text
source_pdf
source_item_ids
pages
block_ids
```

M5 canonical provenance is centered on:

```text
clause_id
source_text
```

Therefore LIVE-002 contains an explicit normalization boundary:

```text
M4 provenance
      ↓
M4 → M5 adapter
      ↓
M5 Provenance
```

Keep this boundary.

Do not pass arbitrary M4 dictionaries directly into strict M5 provenance models.

---

# 38. Immediate next steps

## Step 1 — Finish M5 integration

Align:

```text
llm/llm_reasoning_schema.py
llm/reasoning_adapter.py
llm/reasoning_canonicalizer.py
scripts/reasoning_schema.py
```

Ensure:

```text
LLM JSON
 ↓
LLMReasoningOutput
 ↓
canonical ReasoningOutput
```

preserves provenance.

Run:

```bash
PYTHONPATH=. python -m pytest test/test_reasoning_adapter.py test/test_reasoning_canonicalizer.py -q
```

Target based on the current known failure state:

```text
32 passed
```

Verify the actual result after the change.

---

# 39. Step 2 — Finish LIVE-002

Run:

```bash
PYTHONPATH=. python scripts/run_m6_14_8_live_002.py
```

Target:

```text
Gemini action
      ↓
M4 retrieval
      ↓
M5 reasoning
      ↓
canonicalization
      ↓
M5 validation
      ↓
M3 calculation
      ↓
M3 criteria
      ↓
deterministic final decision
```

Do not hard-code the correct OIML formula.

---

# 40. Step 3 — Run a live safety matrix

Before declaring the basic working model complete, run representative cases for:

```text
PASS
FAIL
INSUFFICIENT_DATA
INSUFFICIENT_CONTEXT
wrong LLM calculation
missing evidence
ambiguous requirement
conflicting evidence
multi-requirement case
```

---

# 41. M7 — Evidence Verification

## Status: NEXT MAJOR MODULE

M7 is necessary for true evidence-grounded compliance.

Purpose:

> Determine whether available evidence actually supports the regulatory requirements identified by the reasoning system.

Conceptual pipeline:

```text
Requirement
      ↓
Required evidence
      ↓
Available evidence
      ↓
Evidence matching
      ↓
Parameter coverage
      ↓
Consistency checks
      ↓
Support status
```

Suggested statuses:

```text
SUPPORTED
PARTIALLY_SUPPORTED
UNSUPPORTED
MISSING
CONFLICTING
```

M7 should check:

- evidence type;
- evidence identity;
- required fields;
- parameter coverage;
- consistency with instrument data;
- consistency with test data;
- consistency across evidence sources;
- provenance;
- whether evidence supports the actual requirement.

M7 must not become another free-form LLM opinion.

Use deterministic checks wherever possible.

---

# 42. M7 integration into M6

Final agent flow should become:

```text
retrieve
   ↓
reason
   ↓
validate
   ↓
evidence verification
   ↓
deterministic evaluation
```

Missing required evidence:

```text
INSUFFICIENT_DATA
```

Conflicting evidence must never silently become PASS.

---

# 43. M8 — Experimental Evaluation

## Status: NOT YET IMPLEMENTED

This is where the research hypothesis is tested.

Compare four systems.

### Baseline A — Rule-based

```text
Input
 ↓
hard-coded deterministic rules
 ↓
decision
```

### Baseline B — Standalone LLM

```text
Regulation + test data
 ↓
LLM
 ↓
decision
```

### Baseline C — Conventional RAG

```text
query
 ↓
retrieve
 ↓
LLM
 ↓
decision
```

### Proposed system — Agentic RAG

```text
query
 ↓
retrieve
 ↓
reason
 ↓
identify missing information
 ↓
targeted retrieval / inspection
 ↓
reason
 ↓
validate
 ↓
evidence verification
 ↓
deterministic evaluation
 ↓
decision
```

All systems must be evaluated on comparable cases.

---

# 44. Experimental benchmark

Build a controlled benchmark with independently authored ground truth.

At minimum include:

```text
correct PASS
correct FAIL
missing data
missing evidence
ambiguous context
wrong calculation
wrong applicability
wrong clause
conflicting evidence
multi-requirement case
```

Each case should define:

```text
case_id
instrument
test_data
evidence
expected applicable clauses
expected parameters
expected evidence
expected calculations
expected criteria
expected decision
expected unresolved conditions
```

Ground truth must not be solely generated by the LLM being evaluated.

---

# 45. Evaluation metrics

## Compliance accuracy

```text
correct final decisions / total cases
```

Evaluate PASS, FAIL, and INSUFFICIENT_DATA separately where useful.

## Clause retrieval

```text
Recall@K
Precision@K
MRR
```

## Parameter identification

```text
Precision
Recall
F1
```

## Evidence grounding

Measure whether decisions can be traced to:

```text
regulatory clause
+
required evidence
+
actual test/instrument data
```

## Calculation accuracy

Compare generated calculation structures with gold structures.

A wrong formula that happens to produce the correct number for one input is still a reasoning error.

## Hallucination rate

Track:

- invented clauses;
- invented requirements;
- invented parameters;
- invented evidence;
- unsupported regulatory claims;
- invented data.

## Insufficient-data handling

Measure whether the system correctly refuses to decide when required information is missing.

## Traceability

Measure whether:

```text
Decision
 ↓
Criterion
 ↓
Calculation
 ↓
Parameter
 ↓
Test data / evidence
 ↓
Requirement
 ↓
OIML clause
```

can be reconstructed.

---

# 46. Error taxonomy

Classify failed cases as appropriate:

```text
RETRIEVAL_ERROR
REASONING_ERROR
APPLICABILITY_ERROR
PARAMETER_ERROR
CALCULATION_ERROR
CRITERION_ERROR
EVIDENCE_ERROR
PROVENANCE_ERROR
AGENT_PLANNING_ERROR
VALIDATION_ERROR
DETERMINISTIC_EVALUATION_ERROR
INSUFFICIENT_DATA_ERROR
HALLUCINATION
```

Aggregate accuracy alone is insufficient.

The thesis should explain **why** systems fail.

---

# 47. Ablation studies

Where feasible, compare:

```text
RAG
vs
RAG + relationship expansion
```

```text
RAG
vs
Agentic RAG
```

```text
Agentic RAG
vs
Agentic RAG + deterministic verification
```

```text
Agentic RAG
vs
Agentic RAG + evidence verification
```

The goal is to determine which architectural component contributes to which metric.

---

# 48. Baseline freeze

The complete baseline must be frozen before optimization:

```text
BUILD
 ↓
INTEGRATE
 ↓
TEST
 ↓
LIVE CASES
 ↓
FREEZE
 ↓
BENCHMARK
 ↓
OPTIMIZE
 ↓
RE-BENCHMARK
```

Do not continuously change the system while collecting baseline results.

---

# 49. Future retrieval improvements

After baseline evaluation, possible improvements:

- better query formulation;
- clause-aware retrieval;
- requirement-focused retrieval;
- hierarchical retrieval;
- reranking;
- improved relationship expansion;
- retrieval confidence;
- better cross-reference handling.

Example:

```text
document
 ↓
section
 ↓
subsection
 ↓
requirement
 ↓
supporting context
```

Every retrieval improvement must be compared against the frozen M4 benchmark.

---

# 50. Future reasoning improvements

Potential:

- requirement-by-requirement reasoning;
- applicability-first reasoning;
- explicit intermediate plans;
- improved ambiguity handling;
- stronger calculation construction;
- better dependency resolution;
- confidence-aware reasoning;
- contradiction-aware reasoning;
- constrained output generation.

Do not claim an improvement without measuring it.

---

# 51. Future agent improvements

Potential:

- better action planning;
- adaptive retrieval budgets;
- confidence-driven stopping;
- uncertainty-aware retrieval;
- smarter strategy selection;
- evidence-driven follow-up;
- conflict resolution;
- dynamic verification depth.

All agent changes should remain bounded and observable.

---

# 52. Future deterministic verification improvements

Potential:

- additional regulatory operators;
- richer unit support;
- tolerance arithmetic;
- interval reasoning;
- rounding rules;
- comparison tolerances;
- measurement uncertainty where required;
- table-driven criteria;
- decision tables;
- multi-condition applicability.

Do not turn the whole regulation into an enormous collection of hidden hard-coded rules.

The semantic model should remain general.

---

# 53. Future evidence improvements

Potential:

```text
Evidence extraction
Evidence classification
Evidence-to-requirement matching
Evidence contradiction detection
Evidence completeness scoring
Evidence provenance graph
```

Potential graph:

```text
Requirement
    │
    ├── requires → Parameter
    │                 │
    │                 └── supplied_by → Evidence
    │
    ├── requires → Test
    │                 │
    │                 └── produces → Test Data
    │
    └── verified_by → Criterion
```

---

# 54. Traceability graph

The final system should expose:

```text
Final Decision
      │
      ▼
Verification
      │
      ▼
Criterion
      │
      ▼
Calculation
      │
      ▼
Derived Parameter
      │
      ▼
Raw Test Data
      │
      ▼
Evidence
      │
      ▼
Requirement
      │
      ▼
OIML Clause
      │
      ▼
Source PDF / page
```

This is a core research objective.

---

# 55. Final compliance report

The final report should ideally contain:

```text
Case information
Instrument information
Applicable requirements
Regulatory clauses
Retrieved context
Required parameters
Observed parameters
Calculations
Criteria
Evidence verification
Individual requirement decisions
Overall decision
Unresolved items
Warnings
Provenance
Agent execution trace
```

A decision should be explainable without reading source code.

---

# 56. UI

## Status: LATER

Do not prioritize UI before the research pipeline works.

Suggested views:

```text
Case input
    ↓
Agent timeline
    ↓
Retrieved clauses
    ↓
Reasoning plan
    ↓
Evidence
    ↓
Calculations
    ↓
Verification
    ↓
Decision
```

The UI should expose traceability rather than hide it.

---

# 57. Repository organization

Expected structure:

```text
.
├── README.md
├── data/
│   ├── raw/
│   │   └── r076-1-e06.pdf
│   ├── extracted/
│   │   ├── r76_raw.txt
│   │   └── r76_pages.json
│   ├── knowledge_base/
│   │   ├── r76_structure.json
│   │   ├── r76_structure_v3_2.json
│   │   ├── r76_unclassified_v3_2.json
│   │   └── retrieval_units_v1.json
│   └── benchmarks/
│       ├── retrieval_gold_v1.json
│       └── reasoning_gold_v1.json
├── scripts/
│   ├── extract_layout.py
│   ├── parse_clauses_v3_2.py
│   ├── build_retrieval_units.py
│   ├── evaluate_reasoning.py
│   ├── run_m6_14_7_live_001.py
│   └── run_m6_14_8_live_002.py
├── evaluation/
│   ├── evaluator.py
│   └── reasoning_validator.py
├── retrieval/
│   ├── lexical_retriever.py
│   ├── semantic_retriever.py
│   ├── hybrid_retriever.py
│   └── relationship_expander.py
├── llm/
│   ├── llm_reasoning_schema.py
│   ├── reasoning_prompt.py
│   ├── reasoning_adapter.py
│   ├── reasoning_canonicalizer.py
│   └── gemini_transport.py
├── agent/
│   ├── agent_state.py
│   ├── agent_action.py
│   ├── action_validator.py
│   ├── action_executor.py
│   └── retrieval_planner.py
└── test/
    └── ...
```

The actual repository may contain additional files. Do not delete files simply because they are not listed here.

---

# 58. Compatibility rules

Before changing an existing module:

1. Inspect its current implementation.
2. Inspect its tests.
3. Inspect every relevant caller.
4. Preserve public APIs unless a deliberate change is justified.
5. Make the smallest correct change.
6. Run focused tests.
7. Run regression tests.
8. Run live integration tests when relevant.

The current repository is authoritative.

Do not reconstruct an API from an old conversation snippet if the current file says otherwise.

---

# 59. Known current API facts

## SemanticRetriever

Current constructor accepts approximately:

```python
SemanticRetriever(
    retrieval_units,
    model_name=...,
    model=None,
    batch_size=32,
)
```

It does not currently accept:

```text
embeddings=
```

It exposes retrieval units through:

```text
units
```

not:

```text
documents
```

## LexicalRetriever

Exposes:

```text
document_count
```

## HybridRetriever

Normal retrieval interface:

```text
retrieve(query, top_k=10, candidate_k=None)
```

Do not invent a `clause_ids` argument.

## RelationshipExpander

Consumes retrieval results/context according to its current implementation. Do not assume it has the same API as HybridRetriever.

---

# 60. Current LIVE-002 retrieval workaround

The LIVE-002 script currently initializes the semantic retriever and injects the already-loaded embeddings into its existing internal attribute:

```python
semantic_retriever = SemanticRetriever(
    retrieval_units,
    model_name=SEMANTIC_MODEL_NAME,
)

semantic_retriever._embeddings = embeddings
```

This is current experimental integration behavior.

Do not redesign M4 merely to remove this workaround unless the resulting change is deliberately tested and documented.

---

# 61. Current EXPAND status in LIVE-002

EXPAND execution is intentionally not wired into LIVE-002 while the direct retrieval/integration experiment is being stabilized.

The current behavior explicitly raises a runtime error for EXPAND rather than silently pretending expansion happened.

Do not remove this guard without implementing and testing the full expansion path.

---

# 62. Action-proposal compatibility

The Gemini action proposal interface is conceptually:

```python
propose(
    *,
    query,
    unresolved_items,
    current_context,
    current_status,
)
```

The LIVE-002 runner uses a compatibility helper to map AgentState into these fields.

Do not pass an unsupported:

```text
state=
```

argument unless the adapter is intentionally redesigned.

---

# 63. Development discipline

For every code change:

```text
inspect
 ↓
understand
 ↓
change
 ↓
test
 ↓
integrate
 ↓
regress
 ↓
document
```

When an error occurs, trace:

```text
caller
 ↓
interface
 ↓
schema
 ↓
data
 ↓
implementation
 ↓
test
```

Fix the actual contract mismatch instead of patching the symptom.

---

# 64. Code-change requirement

When changing a file for this project, provide the **full complete file**, not a partial patch.

Every modified file must remain:

```text
copy/pasteable
complete
runnable
consistent with its callers
```

Do not give instructions such as "replace this small block" when handing implementation work to another agent.

---

# 65. Versioning

Frozen artifacts must remain reproducible.

Current examples:

```text
r76_structure_v3_2.json
retrieval_units_v1.json
retrieval_gold_v1.json
reasoning_gold_v1.json
```

When semantics genuinely change, create a new version rather than overwriting historical research artifacts.

---

# 66. Configuration

Eventually centralize experiment configuration for:

```text
LLM model
temperature
embedding model
hybrid weights
candidate K
retrieval K
agent iteration budget
retrieval-call budget
invalid-action budget
benchmark version
prompt/schema version
```

This prevents accidental experimental differences.

---

# 67. Reproducibility

The repository should support commands along these lines:

```bash
# all tests
PYTHONPATH=. python -m pytest -q

# evaluator tests
PYTHONPATH=. python -m pytest test/test_evaluator.py test/test_evaluator_hardening.py -q

# reasoning tests
PYTHONPATH=. python -m pytest test/test_reasoning_adapter.py test/test_reasoning_canonicalizer.py -q

# safe live case
PYTHONPATH=. python scripts/run_m6_14_7_live_001.py

# end-to-end live case
PYTHONPATH=. python scripts/run_m6_14_8_live_002.py
```

Exact benchmark commands should be kept updated as evaluation scripts are finalized.

---

# 68. Basic working model acceptance criteria

The basic working model is complete when:

```text
[ ] M1 regression checks pass
[ ] M2 schemas validate
[ ] M3 tests pass
[ ] M4 tests pass
[ ] M5 adapter tests pass
[ ] M5 canonicalizer tests pass
[ ] M5 validator tests pass
[ ] Gemini produces structured reasoning
[ ] M6 executes an LLM-proposed action
[ ] LIVE-001 reaches INSUFFICIENT_DATA safely
[ ] LIVE-002 reaches deterministic verification
[ ] PASS/FAIL/INSUFFICIENT_DATA work
[ ] provenance survives the pipeline
[ ] no hidden benchmark answer is hard-coded
```

---

# 69. Complete research system acceptance criteria

The research system is complete when:

```text
[ ] M1–M7 are integrated
[ ] end-to-end cases are reproducible
[ ] benchmark ground truth is frozen
[ ] rule-based baseline exists
[ ] standalone LLM baseline exists
[ ] conventional RAG baseline exists
[ ] proposed Agentic RAG exists
[ ] all systems run on comparable cases
[ ] metrics are generated automatically
[ ] error taxonomy is applied
[ ] ablations are completed
[ ] traceability is demonstrated
[ ] results are reproducible
[ ] statistical analysis is completed
```

---

# 70. Research integrity requirements

The project must preserve errors so they can be measured.

Example:

```text
Gemini generates wrong formula
          ↓
canonicalizer preserves it
          ↓
M3 evaluates it
          ↓
verification detects discrepancy
          ↓
research records reasoning error
```

Do not add hidden correction logic.

Likewise:

```text
retrieval misses clause
```

must remain observable.

Do not add an invisible fallback that magically retrieves every gold clause only during evaluation.

---

# 71. Future system architecture

Once M7 and M8 are complete, the mature system should look like:

```text
                    ┌──────────────────────┐
                    │   OIML R 76 Source   │
                    └──────────┬───────────┘
                               ↓
                    ┌──────────────────────┐
                    │ M1 + M2 Knowledge     │
                    │ Representation        │
                    └──────────┬───────────┘
                               ↓
User case ───────────────→  Agent
                               │
                 ┌─────────────┼─────────────┐
                 ↓             ↓             ↓
             Retrieval      Data          Evidence
                 │         Inspection     Verification
                 ↓             │             │
                 └─────────────┼─────────────┘
                               ↓
                         LLM Reasoning
                               ↓
                       Canonical Model
                               ↓
                        M5 Validation
                               ↓
                  Deterministic M3 Engine
                               ↓
                         Final Decision
                               ↓
                    Traceable Compliance
                            Report
```

---

# 72. Final research contribution

The contribution is **not**:

> "A chatbot that knows OIML."

The intended contribution is:

> **An evidence-grounded Agentic RAG framework for regulatory compliance reasoning that separates regulatory interpretation from deterministic verification and evaluates whether iterative information acquisition improves compliance accuracy, traceability, and reliability.**

The central separation is:

```text
LLM
│
├── interprets
├── retrieves
├── plans
└── identifies uncertainty
        │
        ▼
Canonical regulatory model
        │
        ▼
Evidence verification
        │
        ▼
Deterministic evaluator
        │
        ▼
Compliance decision
```

---

# 73. Final mental model

The project can be remembered as:

```text
                 OIML R 76
                     │
                     ▼
              Understand regulation
                     │
                     ▼
               Retrieve clauses
                     │
                     ▼
              Agent acquires info
                     │
                     ▼
               LLM interprets
                     │
                     ▼
             Canonical semantics
                     │
                     ▼
              Validate reasoning
                     │
                     ▼
             Verify evidence
                     │
                     ▼
          Deterministic calculation
                     │
                     ▼
             Deterministic criteria
                     │
                     ▼
        PASS / FAIL / INSUFFICIENT_DATA
                     │
                     ▼
              Traceable report
```

Research comparison:

```text
Rule-based
    │
Standalone LLM
    │
Conventional RAG
    │
Agentic RAG
    │
    ▼
Experimental comparison
    │
    ├── accuracy
    ├── grounding
    ├── traceability
    ├── hallucination
    ├── calculation correctness
    └── insufficient-data handling
```

---

# 74. Handoff instruction for Antigravity

**Do not rebuild the project from scratch.**

First inspect the existing repository and continue from the current implementation.

Immediate order:

```text
1. Finish M5 schema/provenance integration
2. Run M5 tests
3. Finish LIVE-002
4. Run representative live safety cases
5. Implement M7
6. Integrate M7 with M6
7. Freeze the complete baseline
8. Implement M8 evaluation
9. Run baseline comparison
10. Perform ablations
11. Improve weak components
12. Re-run evaluation
13. Build final report/UI
14. Finalize research documentation
```

The completed modules are research assets. Preserve them.

The goal is not simply to make the software run.

The goal is to produce a **reproducible, evidence-grounded, traceable, deterministic-at-verification, experimentally evaluated regulatory compliance reasoning system**.

---

# 75. Definition of DONE

The project is DONE only when the following complete chain works:

```text
OIML R 76-1:2006
        ↓
structured regulatory knowledge
        ↓
retrieval
        ↓
agentic information acquisition
        ↓
LLM regulatory interpretation
        ↓
canonical semantic representation
        ↓
reasoning validation
        ↓
evidence verification
        ↓
deterministic calculations
        ↓
deterministic criteria
        ↓
PASS / FAIL / INSUFFICIENT_DATA
        ↓
full provenance
        ↓
traceable compliance report
        ↓
benchmark comparison against
rule-based / LLM / conventional RAG
        ↓
research conclusions
```

The final result must demonstrate not only **whether** the system reaches the correct decision, but also **why**, **from which OIML clause**, **using which evidence**, **through which calculation/criterion**, and **what happens when the information is insufficient**.
