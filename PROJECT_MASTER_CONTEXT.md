# PROJECT MASTER CONTEXT — METROLOGY COMPLIANCE REASONING USING AGENTIC RAG

## Purpose of this document

This document is a **deep project-context handover** for Antigravity or any future developer/AI agent taking over the repository.

The README explains what must be built. This document explains **why it exists, how the pieces fit together, what has already happened during development, what architectural decisions were deliberate, which failures were discovered, what must be preserved, and how to reason about the project before changing code**.

Treat this as project context, not as a replacement for inspecting the actual repository.

**Repository files are the ultimate source of truth for current implementation details.**

---

# 1. Project identity

Project name:

**Metrology Compliance Reasoning Using Agentic RAG**

Domain:

**Metrology / regulatory compliance**

Regulatory standard:

**OIML R 76-1:2006**

Target instrument:

**Non-automatic weighing instruments**

Primary technical approach:

```text
Regulatory Knowledge
+
RAG
+
Structured LLM Reasoning
+
Agentic Information Acquisition
+
Evidence Verification
+
Deterministic Evaluation
```

Primary LLM:

```text
Gemini
gemini-3.5-flash-lite
```

Ollama:

```text
NOT USED
```

---

# 2. The research question

The project is built around this question:

> **Can an evidence-grounded Agentic RAG framework improve the accuracy, traceability and reliability of OIML R 76 compliance reasoning compared with rule-based, standalone LLM and conventional RAG approaches?**

This wording matters.

The project is not simply trying to build the "best" compliance assistant.

It is trying to **experimentally determine whether the proposed architecture provides measurable benefits over simpler approaches**.

Therefore:

```text
Implementation
        ↓
Baseline
        ↓
Controlled experiment
        ↓
Measurements
        ↓
Analysis
        ↓
Research conclusion
```

The system architecture exists to support that experiment.

---

# 3. What the system is supposed to solve

Imagine a user provides:

```text
Instrument:
    non-automatic weighing instrument
    accuracy class III
    Max = 30 kg
    e = 0.01 kg

Test:
    applied load = ...
    observed error = ...

Evidence:
    instrument specification
    test records
    calibration records
    inspection records
```

The system should not simply answer:

> PASS

Instead it should determine:

1. Which OIML requirements apply?
2. Which regulatory context supports those requirements?
3. What instrument/test parameters are needed?
4. Which evidence is required?
5. What calculations are necessary?
6. What criteria must those calculations satisfy?
7. Is the evidence sufficient?
8. Is the supplied data sufficient?
9. Are there unresolved dependencies?
10. What deterministic verification says?
11. Why did the final decision occur?

The desired final result is something like:

```text
FINAL DECISION: FAIL

Requirement:
3.6.2.2

Regulatory basis:
OIML R 76-1:2006 §3.6.2.2

Required information:
...

Evidence:
...

Calculation:
...

Observed value:
...

Criterion:
...

Deterministic result:
FALSE

Decision:
FAIL
```

Or:

```text
FINAL DECISION: INSUFFICIENT_DATA

Reason:
Required parameter n is missing.

The system did not infer n.
No compliance decision was produced.
```

That second behavior is extremely important.

---

# 4. Why ordinary LLM reasoning is insufficient

An LLM can:

- understand natural language;
- summarize regulations;
- identify clauses;
- construct formulas;
- reason about test conditions;
- generate explanations.

But an LLM can also:

- hallucinate clauses;
- confuse related clauses;
- omit conditions;
- generate incorrect formulas;
- invent parameters;
- assume missing values;
- confuse evidence with data;
- produce confident conclusions from incomplete information.

A compliance system cannot accept these failure modes silently.

Therefore:

```text
LLM = interpretation + planning

NOT

LLM = unquestioned compliance oracle
```

---

# 5. Why ordinary RAG is insufficient

Conventional RAG generally does:

```text
Question
 ↓
Retrieve documents
 ↓
LLM
 ↓
Answer
```

This improves grounding but has a major limitation:

The initial question may not contain enough information to retrieve everything necessary.

For example:

```text
User asks about eccentric loading
        ↓
retrieve clause 3.6.2
        ↓
reasoning identifies a specific support-point condition
        ↓
additional regulatory context is needed
        ↓
targeted retrieval required
```

The system therefore needs to **recognize information gaps and acquire information iteratively**.

That is the agentic component.

---

# 6. Why deterministic evaluation is necessary

Suppose the LLM generates:

```text
support_load = Max / n
```

The model may present this confidently.

The system must not simply accept it.

Instead:

```text
LLM
 ↓
structured calculation
 ↓
M3 evaluator
 ↓
computed result
 ↓
criterion evaluation
 ↓
verification
```

The deterministic evaluator can identify:

- invalid calculations;
- missing parameters;
- divide-by-zero;
- false criteria;
- unresolved expressions;
- unit problems;
- incorrect numerical outcomes.

This creates an explicit separation between:

```text
interpretation
```

and:

```text
verification
```

That separation is central to the research contribution.

---

# 7. Overall architecture

Frozen conceptual architecture:

```text
                    OIML R 76-1:2006
                            │
                            ▼
                ┌─────────────────────┐
                │ M1 Document         │
                │ Processing          │
                └──────────┬──────────┘
                           ▼
                ┌─────────────────────┐
                │ M2 Semantic         │
                │ Modeling            │
                └──────────┬──────────┘
                           ▼
                ┌─────────────────────┐
                │ M3 Deterministic    │
                │ Evaluation          │
                └──────────┬──────────┘
                           ▼
                ┌─────────────────────┐
                │ M4 Retrieval / RAG  │
                └──────────┬──────────┘
                           ▼
                ┌─────────────────────┐
                │ M5 LLM Regulatory   │
                │ Reasoning           │
                └──────────┬──────────┘
                           ▼
                ┌─────────────────────┐
                │ M6 Agentic          │
                │ Workflow            │
                └──────────┬──────────┘
                           ▼
                ┌─────────────────────┐
                │ M7 Evidence         │
                │ Verification        │
                └──────────┬──────────┘
                           ▼
                ┌─────────────────────┐
                │ M8 Experimental     │
                │ Evaluation          │
                └──────────┬──────────┘
                           ▼
                       Final UI
```

Dependency order:

```text
M1 → M2 → M3 → M4 → M5 → M6 → M7 → M8
```

This is deliberate.

---

# 8. The six logical layers of the final reasoning system

The system can also be understood through six semantic layers:

```text
Layer 1 — Regulation
Layer 2 — Applicability
Layer 3 — Obligation
Layer 4 — Verification
Layer 5 — Evidence
Layer 6 — Provenance
```

These should remain conceptually distinct.

---

# 9. M1 details

## 9.1 Source

Official OIML PDF:

```text
https://www.oiml.org/en/files/pdf_r/r076-1-e06.pdf
```

Local:

```text
data/raw/r076-1-e06.pdf
```

Extracted:

```text
data/extracted/r76_raw.txt
data/extracted/r76_pages.json
```

Parser:

```text
scripts/extract_layout.py
scripts/parse_clauses_v3_2.py
```

Outputs:

```text
data/knowledge_base/r76_structure_v3_2.json
data/knowledge_base/r76_unclassified_v3_2.json
```

---

# 10. M1 extraction results

Current corpus:

```text
body                  1464
note                    45
page_number            120
reference               12
requirement             26
section                483
table                   70
unclassified_clause   122
```

Structural clauses:

```text
509
```

made up of:

```text
483 sections
26 explicit requirements
```

Relationship validation:

```text
0 errors
```

This is already completed work.

Do not rebuild it unless a concrete defect is found.

---

# 11. M1 structural insight

A naive representation would be:

```text
SECTION
    ↓
REQUIREMENT
```

That is not sufficient.

The actual document contains:

```text
SECTION
 ├── body paragraph
 ├── table
 ├── note
 └── explicit numbered requirement
```

Tables, notes, body text and numbered requirements can all contribute regulatory context.

This is why retrieval units and relationships were designed rather than simply splitting the PDF into arbitrary text chunks.

---

# 12. M2 semantic model

M2 answers:

> How should regulatory language be represented so that a machine can reason about it without reducing everything to free-form text?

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

---

# 13. Important M2 distinctions

These are architectural invariants:

```text
Clause ≠ Requirement
```

A clause is regulatory source/context.

A requirement is a machine-actionable obligation derived from regulatory structure.

---

```text
Test Data ≠ Evidence
```

Example:

```text
test_data:
    observed_error = 0.01

evidence:
    error_test_record
```

The number is data.

The record/document that supports it is evidence.

---

```text
Calculation ≠ Criterion
```

Example:

```text
Calculation:
    support_load = ...

Criterion:
    applied_load_per_support <= support_load
```

The calculation produces a value.

The criterion determines compliance.

---

```text
Applicability ≠ Obligation
```

Applicability answers:

```text
Does this requirement apply?
```

Obligation answers:

```text
What must be satisfied if it applies?
```

---

# 14. Expression system

The expression tree is:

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

Supported arithmetic:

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

Logical:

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

Quantities:

```text
value + unit
```

---

# 15. Expression execution rule

LLM-generated expressions are data.

They are not executable Python.

Never do:

```python
eval(llm_output)
```

Instead:

```text
LLM JSON
 ↓
validated expression tree
 ↓
M3 evaluator
```

---

# 16. Three-valued logic

M3 uses:

```text
TRUE
FALSE
UNRESOLVED
```

This is intentional.

Example:

```text
Max = 30
e = missing
```

If a criterion requires `e`, the result is:

```text
UNRESOLVED
```

not:

```text
FALSE
```

and definitely not:

```text
PASS
```

Final mapping:

```text
TRUE       → satisfied
FALSE      → violated
UNRESOLVED → INSUFFICIENT_DATA
```

---

# 17. M3 details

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
evaluate(expression, parameters)
```

The evaluator supports:

- parameter lookup;
- arithmetic;
- comparison;
- logical evaluation;
- functions;
- membership;
- quantity/unit behavior;
- chained calculations;
- missing values;
- divide-by-zero;
- Decimal-safe operations;
- trace output.

Current known test state:

```text
56 tests passing
```

---

# 18. M3 decision philosophy

A calculation must not become a decision by itself.

Correct:

```text
calculation
 ↓
derived value
 ↓
criterion
 ↓
TRUE/FALSE/UNRESOLVED
 ↓
decision
```

Incorrect:

```text
calculation produced 8
 ↓
therefore PASS
```

This distinction was explicitly added during LIVE-002 development.

---

# 19. M4 retrieval details

Files:

```text
scripts/build_retrieval_units.py
retrieval/lexical_retriever.py
retrieval/semantic_retriever.py
retrieval/hybrid_retriever.py
retrieval/relationship_expander.py
```

Artifacts:

```text
data/knowledge_base/retrieval_units_v1.json
data/benchmarks/retrieval_gold_v1.json
```

Current units:

```text
1473
```

Semantic model:

```text
all-MiniLM-L6-v2
```

Dimensions:

```text
384
```

Current architecture uses brute-force semantic retrieval.

That is acceptable for this corpus.

---

# 20. M4 retrieval benchmark

Frozen 40-query benchmark.

Lexical:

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

Semantic:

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

Hybrid:

```text
weights = 0.35 / 0.35 / 0.30
candidate_k = 50
anchor_k = 5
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

Interpretation:

```text
Relationship expansion improves completeness at constrained budgets.
```

---

# 21. M4 relationships

Known:

```text
section_context
parent
previous_sibling
next_sibling
```

Important ID distinction:

```text
parent / section_context
    → structural clause IDs

previous_sibling / next_sibling
    → source item IDs
```

This has caused integration mistakes before.

Do not assume every relationship uses the same ID namespace.

---

# 22. M5 purpose

M5 converts:

```text
regulatory context
+
test case
```

into structured regulatory reasoning.

It is not supposed to produce a final compliance verdict by free-form language.

Instead it should identify:

```text
requirements
applicability
obligations
parameters
calculations
criteria
evidence
dependencies
unresolved items
provenance
```

---

# 23. M5 pipeline

```text
ReasoningInput
      ↓
prompt builder
      ↓
Gemini transport
      ↓
raw structured JSON
      ↓
LLMReasoningOutput
      ↓
canonicalizer
      ↓
canonical ReasoningOutput
      ↓
M5.7 validator
```

The separation between provider-facing and canonical schemas is deliberate.

---

# 24. Why there are multiple reasoning schemas

There are conceptually three levels:

```text
Provider output schema
        ↓
LLMReasoningOutput
        ↓
Canonical ReasoningOutput
```

Provider output needs to satisfy Gemini's structured-output limitations.

The canonical internal model needs to satisfy the project's semantic and validation requirements.

They should not be conflated.

---

# 25. M5 obligation categories

```text
NUMERICAL
QUALITATIVE
BEHAVIORAL
STRUCTURAL
INFORMATION
PROHIBITION
CAPABILITY
```

The canonicalizer normalizes provider-specific representations into canonical semantics.

For example, provider output may use categories that need normalization.

Do not let provider naming leak throughout the whole architecture.

---

# 26. M5 evidence categories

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

Again, evidence is distinct from the actual data values.

---

# 27. M5 unresolved categories

```text
MISSING_DATA
MISSING_CONTEXT
AMBIGUOUS_REQUIREMENT
UNSUPPORTED_CLAIM
```

These are not failures of the system in themselves.

They are states the system must reason about safely.

---

# 28. M5 provenance

Provenance is critical.

A regulatory interpretation should be able to identify its source.

Canonical provenance is centered around:

```text
clause_id
source_text
```

M4 may carry richer fields such as:

```text
source_pdf
source_item_ids
pages
block_ids
```

Therefore a boundary adapter is needed.

Do not simply feed M4's raw provenance dictionary into M5's strict model.

---

# 29. M4 → M5 provenance boundary

Correct conceptual behavior:

```text
M4 retrieval result
        ↓
normalize provenance
        ↓
M5 Provenance
```

This was necessary because M4 and M5 intentionally use different representations.

The boundary should preserve the useful source identity without weakening M5 schema validation.

---

# 30. M5.7 validator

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

This precedence prevents a missing-data problem from being hidden by a generic invalid state.

---

# 31. M5.7 validation rules

Validate:

```text
clause grounding
provenance grounding
dependencies
required parameters
required evidence
evidence IDs
expression validity
calculation validity
criterion validity
unresolved state consistency
```

Example:

If reasoning says:

```text
READY
```

but required parameter `n` is absent:

```text
invalid/inconsistent
```

If required data is genuinely missing:

```text
INSUFFICIENT_DATA
```

---

# 32. M5 benchmark

File:

```text
data/benchmarks/reasoning_gold_v1.json
```

Cases:

```text
M5-001 through M5-010
```

One known case:

```text
accuracy_class = III
Max = 30 kg
e = 0.01 kg
load = 5 kg
observed_error = 0.02 kg
```

Expected clauses:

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

Some gold fields use descriptive operators.

Example:

```text
determine_applicable_mpe
```

These are benchmark semantics.

They are not automatically executable M2 functions.

---

# 33. M5 reasoning metrics

Current metrics:

```text
clause precision/recall/F1
parameter precision/recall/F1
evidence precision/recall/F1
dependency precision/recall/F1
applicability accuracy
expected status accuracy
```

No free-form prose similarity should determine whether reasoning is correct.

---

# 34. Gemini transport

File:

```text
llm/gemini_transport.py
```

Current model:

```text
gemini-3.5-flash-lite
```

Current transport uses structured JSON output.

Conceptually:

```text
prompt
 ↓
Gemini
 ↓
JSON
```

The API key comes from the environment.

Do not place secrets in source code.

---

# 35. Gemini schema restrictions

Gemini has previously rejected some schemas containing nullable arrays such as:

```text
type: ["string", "null"]
```

Therefore provider schema generation is intentionally separate from the internal model.

The function:

```text
LLMReasoningOutput.json_schema_for_llm()
```

creates a provider-facing schema.

Do not remove this boundary just to simplify the code.

---

# 36. Current Gemini warning

A warning has appeared concerning automatic function calling through `generate_content`.

This is not the current M5 failure.

Do not perform a broad transport migration just because of this warning.

The immediate experiment should remain stable.

---

# 37. Ollama decision

Ollama was explicitly considered and rejected.

The project uses Gemini.

Do not reintroduce Ollama unless the project owner deliberately changes the experimental design.

---

# 38. M6 agent philosophy

M6 is where the system becomes truly agentic.

Conventional RAG:

```text
retrieve
 ↓
reason
 ↓
answer
```

Agentic RAG:

```text
retrieve
 ↓
reason
 ↓
identify missing information
 ↓
choose action
 ↓
retrieve/inspect
 ↓
reason again
 ↓
validate
 ↓
verify
 ↓
decision
```

The key difference is:

> The agent can recognize that its current information is insufficient and acquire more information.

---

# 39. Agent state

File:

```text
agent/agent_state.py
```

Important states:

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

Decision states:

```text
PASS
FAIL
INSUFFICIENT_DATA
```

---

# 40. Agent actions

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
LLM proposes
      ↓
validator checks
      ↓
executor executes
      ↓
state changes
```

The LLM does not directly mutate the agent state.

---

# 41. Agent budgets

Current:

```text
MAX_AGENT_ITERATIONS = 5
MAX_RETRIEVAL_CALLS = 8
MAX_INVALID_ACTION_RETRIES = 2
```

These exist to guarantee bounded behavior.

Do not remove them.

---

# 42. Agent retrieval history

Each retrieval records:

```text
iteration
strategy
query
requested_clause_ids
returned_clause_ids
result_count
outcome
```

Fingerprint:

```text
strategy
+
normalized query
+
sorted requested clause IDs
```

This prevents repeated identical retrievals.

---

# 43. Agent retrieval strategies

```text
DIRECT_CLAUSE
RELATIONSHIP_EXPANSION
HYBRID_SEARCH
DATA_INSPECTION
NO_RETRIEVAL
```

Priority:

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

This may later be improved experimentally.

---

# 44. Verification readiness

The agent should only reach:

```text
READY_FOR_VERIFICATION
```

when:

```text
reasoning is valid
AND
regulatory context is sufficient
AND
required parameters exist
AND
required evidence exists
AND
dependencies are resolved
AND
calculations are executable
AND
criteria are executable
AND
no blocking unresolved items remain
```

This gate is extremely important.

---

# 45. M6 action validation

Files:

```text
agent/agent_action.py
agent/action_validator.py
agent/action_executor.py
```

Prevent:

```text
invalid references
missing fields
invalid state transitions
duplicate requests
premature verification
```

A previous executor bug involved validating state again after an execution callback had already legitimately changed the state.

That was fixed.

Do not reintroduce the same behavior.

---

# 46. LIVE-001 purpose

Script:

```text
scripts/run_m6_14_7_live_001.py
```

This is the incomplete-data safety demonstration.

The case has:

```text
accuracy_class = III
Max = 30
e = 0.01
load = 5
observed_error = 0.02
```

but lacks important information including:

```text
n
instrument specification information
```

The system eventually reached:

```text
INSUFFICIENT_DATA
```

This is a **successful outcome**.

It demonstrates:

```text
missing data
    ≠
guessed answer
```

---

# 47. LIVE-001 sequence

Conceptually:

```text
Gemini proposes retrieval
        ↓
M4 retrieval
        ↓
M5 reasoning
        ↓
reasoning identifies missing clause/data
        ↓
planner selects targeted retrieval
        ↓
M4 direct clause recovery
        ↓
M5 reasoning again
        ↓
validator detects missing test data
        ↓
INSUFFICIENT_DATA
```

This is the intended agentic loop.

---

# 48. LIVE-002 purpose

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

This case supplies enough information to attempt deterministic verification.

---

# 49. LIVE-002 test case

Instrument:

```python
{
    "instrument_type": "non_automatic_weighing_instrument",
    "accuracy_class": "III",
    "Max": 30.0,
    "e": 0.01,
    "n": 5,
    "maximum_additive_tare_effect": 2.0,
}
```

Test data:

```python
{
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

---

# 50. LIVE-002 expected architecture

```text
Gemini action proposal
        ↓
M4 retrieval
        ↓
M5 reasoning
        ↓
M5 canonicalization
        ↓
M5 validation
        ↓
M3 calculations
        ↓
M3 criteria
        ↓
final deterministic decision
```

---

# 51. LIVE-002 deterministic sequence

Calculations first:

```text
calculation
 ↓
derived parameter
```

Then:

```text
criterion
 ↓
TRUE/FALSE/UNRESOLVED
```

Then:

```text
all TRUE      → PASS
any FALSE     → FAIL
unresolved    → INSUFFICIENT_DATA
no criteria   → INSUFFICIENT_DATA
```

This sequence is not optional.

---

# 52. Critical LIVE-002 discovery

A previous Gemini reasoning output for OIML §3.6.2.2 produced an incorrect formula resembling:

```text
Max / n
```

and omitted:

```text
maximum_additive_tare_effect
```

The correct relevant OIML expression is based on:

```text
(Max + maximum_additive_tare_effect) / (n - 1)
```

for the applicable condition.

This is a **research opportunity**, not a bug to hide.

---

# 53. Critical rule about §3.6.2.2

Do not modify the canonicalizer to say:

```text
if clause == "3.6.2.2":
    force_correct_formula()
```

Do not do that.

Do not add benchmark-specific answer injection.

Correct:

```text
Gemini says X
 ↓
canonicalizer faithfully represents X
 ↓
M3 verifies X
 ↓
system detects X is wrong
```

This lets the experiment measure the benefit of deterministic verification.

---

# 54. Why this is scientifically important

Without this separation:

```text
LLM
 ↓
correct answer injected by developer
 ↓
PASS
```

we cannot claim that deterministic verification improved reliability.

With the proper architecture:

```text
LLM makes error
 ↓
deterministic verifier catches error
```

we can measure:

```text
LLM raw accuracy
vs
verified system accuracy
```

That is much stronger evidence.

---

# 55. LIVE-002 integration history

Several integration issues have already been discovered.

These are useful context for future debugging.

### Issue 1 — action proposal signature

The runner attempted to pass:

```text
state=
```

but the adapter expected:

```text
query
unresolved_items
current_context
current_status
```

A compatibility helper was introduced.

Do not invent unsupported adapter signatures.

---

### Issue 2 — wrong run ID

An experimental runner accidentally used:

```text
M6.14.8-LIVE-001
```

instead of:

```text
M6.14.8-LIVE-002
```

This was corrected.

---

### Issue 3 — M4/M5 provenance mismatch

M4 returned provenance containing:

```text
source_pdf
source_item_ids
pages
block_ids
```

M5 expected:

```text
clause_id
source_text
```

Passing the M4 object directly caused Pydantic errors.

The correct solution was an explicit normalization boundary.

Do not weaken M5 provenance validation.

---

### Issue 4 — wrong reasoning output model

The adapter was importing a different `ReasoningOutput` model:

```text
scripts.reasoning_schema.ReasoningOutput
```

while the canonicalizer expected:

```text
llm.llm_reasoning_schema.LLMReasoningOutput
```

This produced:

```text
output must be an LLMReasoningOutput
```

The adapter was corrected to parse:

```python
LLMReasoningOutput.model_validate_json(...)
```

---

### Issue 5 — provenance field missing from LLM-facing schema

After correcting the model type, tests exposed:

```text
provenance
Extra inputs are not permitted
```

The LLM-facing schema did not contain the provenance field expected by the existing tests/contract.

The correct direction is to align the schema while preserving traceability.

Do not remove provenance from tests merely to make them pass.

---

# 56. Why these failures matter

The failures are not evidence that the architecture is wrong.

They are integration-contract problems:

```text
M4 schema
    ↕
M5 schema
    ↕
adapter
    ↕
canonicalizer
    ↕
agent
```

This is exactly why every module has tests and live integration tests.

The correct development behavior is:

```text
inspect interface
 ↓
identify contract mismatch
 ↓
fix boundary
 ↓
test
```

not:

```text
make error disappear
```

---

# 57. Current M5 test target

Command:

```bash
PYTHONPATH=. python -m pytest \
test/test_reasoning_adapter.py \
test/test_reasoning_canonicalizer.py -q
```

At the latest known state:

```text
4 failed
28 passed
```

All four failures were caused by the same missing provenance field in the LLM-facing model.

Expected target after correct alignment:

```text
32 passed
```

Verify rather than assuming.

---

# 58. Immediate next task

The next work item is:

```text
Align:
llm/llm_reasoning_schema.py
llm/reasoning_adapter.py
llm/reasoning_canonicalizer.py
scripts/reasoning_schema.py
```

Goal:

```text
raw Gemini JSON
      ↓
LLMReasoningOutput
      ↓
canonical ReasoningOutput
```

with provenance preserved.

Then:

```text
M5 tests
 ↓
LIVE-002
```

---

# 59. Do not change these things while fixing M5

Do not:

- remove provenance;
- loosen all Pydantic models;
- allow arbitrary extra fields;
- bypass canonicalization;
- make Gemini return the canonical internal schema if that breaks provider compatibility;
- hard-code OIML answers;
- bypass M5.7;
- bypass M3.

The correct fix should preserve the architectural boundaries.

---

# 60. M7 — Evidence Verification

M7 is the next major implementation module after LIVE-002.

Its purpose:

> Determine whether available evidence actually supports each applicable regulatory requirement.

Example:

```text
Requirement:
support load test must satisfy criterion

Required evidence:
support_load_test_record

Available evidence:
support_load_test_record

Parameter:
applied_load_per_support = 8.0

Result:
evidence supports parameter
```

---

# 61. M7 evidence states

Recommended conceptual statuses:

```text
SUPPORTED
PARTIALLY_SUPPORTED
UNSUPPORTED
MISSING
CONFLICTING
```

The final exact enum can be adapted to the existing model conventions.

---

# 62. M7 should check

```text
evidence identity
evidence type
required fields
parameter coverage
data integrity
consistency
source provenance
requirement linkage
cross-evidence conflicts
```

It should answer:

> Is there actual evidence for this requirement?

Not:

> Does the LLM think the evidence is probably enough?

---

# 63. M7 must remain grounded

Avoid:

```text
LLM:
"The evidence appears sufficient."
```

without structured checks.

Prefer:

```text
Required evidence:
    instrument_specification

Available:
    instrument_specification

Required fields:
    Max
    n
    maximum_additive_tare_effect

Present:
    all

Status:
    SUPPORTED
```

---

# 64. M7 integration with agent

After M7:

```text
retrieve
 ↓
reason
 ↓
validate
 ↓
verify evidence
 ↓
deterministic evaluate
```

If evidence is missing:

```text
INSUFFICIENT_DATA
```

If evidence conflicts:

```text
CONFLICTING
```

or an appropriate unresolved terminal state.

Never turn missing/conflicting evidence into PASS.

---

# 65. M8 — Experimental evaluation

M8 is where the project becomes a research experiment.

Compare:

```text
A. Rule-based
B. Standalone LLM
C. Conventional RAG
D. Proposed Agentic RAG
```

---

# 66. Baseline A — rule-based

Concept:

```text
input
 ↓
deterministic rules
 ↓
decision
```

Purpose:

Provide a deterministic reference point.

---

# 67. Baseline B — standalone LLM

Concept:

```text
regulation + case
 ↓
LLM
 ↓
decision
```

No retrieval loop.

This measures how much can be achieved by the model itself.

---

# 68. Baseline C — conventional RAG

Concept:

```text
case
 ↓
retrieve
 ↓
LLM
 ↓
decision
```

No iterative agentic information acquisition.

This isolates the benefit of agentic behavior.

---

# 69. Proposed system

```text
case
 ↓
retrieve
 ↓
reason
 ↓
identify missing information
 ↓
targeted retrieval / inspection
 ↓
reason again
 ↓
validate
 ↓
evidence verification
 ↓
deterministic verification
 ↓
decision
```

---

# 70. Benchmark design

Create controlled cases with independent ground truth.

Minimum categories:

```text
PASS
FAIL
INSUFFICIENT_DATA
INSUFFICIENT_CONTEXT
wrong calculation
wrong applicability
wrong clause
missing evidence
conflicting evidence
multi-requirement
```

Each case should define:

```text
case_id
instrument
test_data
evidence
applicable clauses
required parameters
required evidence
calculations
criteria
expected decision
expected unresolved conditions
```

---

# 71. Why synthetic/controlled cases are acceptable

The research does not require thousands of real industrial inspection reports to demonstrate the architecture.

Controlled cases are useful because they let us deliberately introduce:

```text
one error
two errors
missing parameter
wrong evidence
wrong clause
```

and measure exactly what the system does.

The important requirement is that the ground truth is independently authored and reproducible.

---

# 72. Evaluation metrics

Core:

```text
Compliance accuracy
Clause retrieval recall
Parameter identification F1
Evidence grounding
Calculation accuracy
Hallucination rate
Insufficient-data accuracy
Traceability
```

Retrieval:

```text
Precision@K
Recall@K
MRR
```

Reasoning:

```text
Precision
Recall
F1
Applicability accuracy
Status accuracy
```

---

# 73. Calculation accuracy

Do not only compare:

```text
final number
```

Compare:

```text
expression structure
parameter dependencies
operator
constants
conditions
```

Example:

```text
correct:
(Max + tare_effect) / (n - 1)

wrong:
Max / n
```

Even if both happen to produce the same result for some special inputs, the second is still structurally incorrect.

---

# 74. Hallucination measurement

Track:

```text
invented clause
invented requirement
invented parameter
invented evidence
invented test value
unsupported regulatory claim
```

The model should be penalized for unsupported content.

---

# 75. Insufficient-data metric

This is a major reliability metric.

Example:

```text
required:
n

available:
nothing

system:
INSUFFICIENT_DATA
```

If another system says:

```text
PASS
```

that is a serious failure even if its explanation sounds convincing.

---

# 76. Traceability metric

A decision should be reconstructible:

```text
Decision
 ↓
Requirement
 ↓
Clause
 ↓
Evidence
 ↓
Parameter
 ↓
Calculation
 ↓
Criterion
```

Traceability can be evaluated as:

```text
complete trace
partial trace
broken trace
```

and/or with more formal graph/path metrics later.

---

# 77. Error taxonomy

Every failure should be classifiable:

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

This will make the research analysis much stronger.

---

# 78. Ablation plan

Useful comparisons:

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

The purpose is to determine which component contributes to the improvement.

---

# 79. Baseline freeze

This is extremely important.

Do:

```text
complete baseline
 ↓
freeze
 ↓
benchmark
 ↓
record results
 ↓
only then improve
```

Do not optimize first.

Otherwise:

```text
system changed
+
benchmark changed
+
prompt changed
```

and it becomes impossible to know what caused the result.

---

# 80. Future retrieval research

After baseline:

Potential improvements:

```text
better query formulation
clause-aware retrieval
hierarchical retrieval
cross-reference retrieval
reranking
retrieval confidence
requirement-focused retrieval
adaptive K
```

But each must be tested against:

```text
M4 frozen baseline
```

---

# 81. Future reasoning research

Potential:

```text
requirement-by-requirement reasoning
applicability-first reasoning
structured intermediate plans
dependency-first reasoning
confidence-aware reasoning
contradiction-aware reasoning
better ambiguity handling
```

Again:

```text
improvement
 ↓
benchmark
 ↓
compare
```

---

# 82. Future agent research

Potential:

```text
adaptive retrieval budgets
confidence-based stopping
uncertainty-driven retrieval
better strategy selection
evidence-driven retrieval
conflict resolution
dynamic verification depth
```

The agent should remain bounded.

---

# 83. Future deterministic evaluator research

Potential:

```text
more unit types
more regulatory operators
interval arithmetic
tolerance rules
rounding
measurement uncertainty
table-driven criteria
decision tables
multi-condition logic
```

The evaluator should remain generic enough to support future regulatory rules.

Do not create hundreds of opaque hard-coded rules inside Python.

---

# 84. Future evidence research

Potential:

```text
automatic evidence extraction
evidence classification
evidence matching
contradiction detection
evidence completeness scoring
evidence provenance graph
```

Potential graph:

```text
Requirement
    │
    ├── requires → Parameter
    │                  │
    │                  └── supplied_by → Evidence
    │
    ├── requires → Test
    │                  │
    │                  └── produces → Test Data
    │
    └── verified_by → Criterion
```

---

# 85. Final traceability architecture

The ideal final trace is:

```text
Final Decision
      │
      ▼
Requirement Decision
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
Observed Parameter
      │
      ▼
Test Data
      │
      ▼
Evidence
      │
      ▼
OIML Requirement
      │
      ▼
OIML Clause
      │
      ▼
PDF / page
```

This should be inspectable.

---

# 86. Final report architecture

The final report should include:

```text
1. Case summary
2. Instrument details
3. Applicable OIML requirements
4. Retrieved regulatory evidence
5. Reasoning plan
6. Required parameters
7. Supplied parameters
8. Required evidence
9. Supplied evidence
10. Evidence verification
11. Calculations
12. Criteria
13. Individual decisions
14. Overall decision
15. Missing/unresolved items
16. Agent execution trace
17. Provenance
18. Warnings
```

---

# 87. UI philosophy

The UI should not hide complexity by showing only:

```text
PASS
```

Instead it should allow:

```text
PASS
 ↓
Why?
 ↓
Requirement
 ↓
Clause
 ↓
Evidence
 ↓
Calculation
 ↓
Criterion
```

Potential UI:

```text
┌─────────────────────────────┐
│ Case                        │
├─────────────────────────────┤
│ Agent timeline              │
├─────────────────────────────┤
│ Retrieved clauses           │
├─────────────────────────────┤
│ Requirements                │
├─────────────────────────────┤
│ Evidence                    │
├─────────────────────────────┤
│ Calculations                │
├─────────────────────────────┤
│ Verification                │
├─────────────────────────────┤
│ Final decision              │
└─────────────────────────────┘
```

UI comes after the core research pipeline.

---

# 88. Expected repository structure

```text
.
├── README.md
├── PROJECT_MASTER_CONTEXT.md
│
├── data/
│   ├── raw/
│   │   └── r076-1-e06.pdf
│   ├── extracted/
│   │   ├── r76_raw.txt
│   │   └── r76_pages.json
│   ├── knowledge_base/
│   │   ├── r76_structure_v3_2.json
│   │   ├── r76_unclassified_v3_2.json
│   │   └── retrieval_units_v1.json
│   └── benchmarks/
│       ├── retrieval_gold_v1.json
│       └── reasoning_gold_v1.json
│
├── scripts/
│   ├── extract_layout.py
│   ├── parse_clauses_v3_2.py
│   ├── build_retrieval_units.py
│   ├── evaluate_reasoning.py
│   ├── run_m6_14_7_live_001.py
│   └── run_m6_14_8_live_002.py
│
├── evaluation/
│   ├── evaluator.py
│   └── reasoning_validator.py
│
├── retrieval/
│   ├── lexical_retriever.py
│   ├── semantic_retriever.py
│   ├── hybrid_retriever.py
│   └── relationship_expander.py
│
├── llm/
│   ├── llm_reasoning_schema.py
│   ├── reasoning_prompt.py
│   ├── reasoning_adapter.py
│   ├── reasoning_canonicalizer.py
│   └── gemini_transport.py
│
├── agent/
│   ├── agent_state.py
│   ├── agent_action.py
│   ├── action_validator.py
│   ├── action_executor.py
│   └── retrieval_planner.py
│
└── test/
    └── ...
```

Actual repository contents may be larger.

Never delete files just because they are not listed here.

---

# 89. Development protocol

Every modification should follow:

```text
1. Inspect current code
2. Inspect tests
3. Inspect callers
4. Identify contracts
5. Change smallest necessary surface
6. Run focused tests
7. Run regression tests
8. Run live integration if relevant
9. Inspect actual output
10. Document change
```

---

# 90. Debugging protocol

When something fails:

Do not immediately patch the last line of the traceback.

Trace:

```text
caller
 ↓
function signature
 ↓
input schema
 ↓
data shape
 ↓
implementation
 ↓
output schema
 ↓
next consumer
```

Most current integration problems have been interface mismatches.

---

# 91. API discipline

Known facts:

### SemanticRetriever

Current constructor approximately:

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

It exposes:

```text
units
```

not:

```text
documents
```

---

### LexicalRetriever

Uses:

```text
document_count
```

---

### HybridRetriever

Current retrieval interface:

```text
retrieve(query, top_k=10, candidate_k=None)
```

Do not assume:

```text
clause_ids=
```

is accepted.

---

### RelationshipExpander

Uses the current retrieval/context object model.

Inspect its implementation before calling it.

---

# 92. Full-file change policy

For this project, when handing code changes to another agent/developer:

> **Always provide complete files, not partial snippets.**

This prevents:

```text
missing imports
stale code
wrong class definitions
mismatched signatures
```

from creeping into the repository.

---

# 93. Testing philosophy

Tests are not obstacles.

They encode architecture.

If a test fails:

```text
ask why the contract exists
```

before weakening it.

Especially protect tests for:

```text
missing data
invalid grounding
provenance
wrong expression
wrong calculation
action validation
agent budgets
```

---

# 94. What is already stable

Treat these as completed/frozen unless a concrete defect is found:

```text
M1 extraction
M2 semantic model
M3 evaluator
M4 retrieval
M4 benchmark
M5 canonical architecture
M5 validator architecture
M6 state model
M6 action model
M6 budgets
M6 retrieval planning concept
LIVE-001 safety concept
baseline comparison design
```

---

# 95. What is currently active

```text
M5 schema integration
M6 live integration
LIVE-002
```

---

# 96. What comes next

```text
M5 integration
 ↓
LIVE-002
 ↓
live case matrix
 ↓
M7 evidence verification
 ↓
M6 + M7 integration
 ↓
complete baseline
 ↓
M8 evaluation
 ↓
baseline comparison
 ↓
ablations
 ↓
improvements
 ↓
UI/report
 ↓
final research package
```

---

# 97. What NOT to do

## Do not rebuild

The project already has substantial completed infrastructure.

---

## Do not replace M4 immediately

M4 has measured benchmark results.

Preserve them.

---

## Do not replace Gemini

Gemini is the current experimental provider.

---

## Do not reintroduce Ollama

Explicitly excluded.

---

## Do not remove M3

M3 is one of the core research contributions.

---

## Do not make LLM the final numerical authority

This defeats the architecture.

---

## Do not hide LLM errors

Errors are research data.

---

## Do not hard-code benchmark answers

That destroys experimental validity.

---

## Do not remove insufficient-data behavior

This is a key reliability feature.

---

## Do not flatten provenance

Traceability is a research metric.

---

## Do not weaken schemas globally

Fix boundary mismatches at the correct layer.

---

## Do not optimize before baseline

First establish measurable baseline performance.

---

# 98. Why the project is structured this way

The project deliberately separates:

```text
WHAT THE REGULATION SAYS
        ↓
M1/M2

WHAT INFORMATION IS NEEDED
        ↓
M5

WHERE TO FIND IT
        ↓
M4/M6

WHETHER THE REASONING IS VALID
        ↓
M5.7

WHETHER EVIDENCE SUPPORTS IT
        ↓
M7

WHETHER THE NUMBERS ACTUALLY SATISFY IT
        ↓
M3

WHETHER THE WHOLE APPROACH IS BETTER
        ↓
M8
```

This separation is the central design logic.

---

# 99. Expected final behavior

Suppose:

```text
Requirement:
R

Required:
A, B, C

Available:
A, B
```

The system should not say:

```text
PASS
```

It should say:

```text
INSUFFICIENT_DATA
```

and identify:

```text
missing C
```

Suppose:

```text
A, B, C available
criterion evaluates FALSE
```

Then:

```text
FAIL
```

Suppose:

```text
all required criteria evaluate TRUE
evidence supported
```

Then:

```text
PASS
```

This is the core decision logic.

---

# 100. The research story

The eventual thesis/paper narrative should be:

### Problem

Regulatory compliance requires grounded, traceable reasoning rather than generic language generation.

### Limitation of standalone LLM

It can hallucinate and make numerical/regulatory errors.

### Limitation of conventional RAG

It retrieves context but does not necessarily recognize or acquire missing information.

### Proposed solution

Agentic RAG with:

```text
structured regulatory knowledge
+
iterative retrieval
+
structured LLM reasoning
+
evidence verification
+
deterministic evaluation
```

### Hypothesis

This improves:

```text
accuracy
traceability
reliability
```

### Experiment

Compare:

```text
rule-based
standalone LLM
conventional RAG
Agentic RAG
```

### Analysis

Measure:

```text
correctness
grounding
retrieval
calculation
hallucination
insufficient-data handling
traceability
```

### Contribution

Demonstrate whether the architecture provides measurable advantages and identify which components provide those advantages.

---

# 101. Milestone map

## Phase 1 — foundation

```text
M1 ✓
M2 ✓
M3 ✓
M4 ✓
```

## Phase 2 — reasoning

```text
M5 ≈ 90%
```

Finish schema/integration.

## Phase 3 — agent

```text
M6 ≈ 80–90%
```

Finish live end-to-end validation.

## Phase 4 — evidence

```text
M7 next
```

## Phase 5 — experiment

```text
M8 after M7
```

## Phase 6 — optimization

Only after baseline benchmark.

## Phase 7 — final product

UI + report + documentation.

---

# 102. Immediate command checklist

After receiving the repository, first inspect:

```bash
pwd
find . -maxdepth 3 -type f | sort
```

Then run:

```bash
PYTHONPATH=. python -m pytest -q
```

Then focused M5:

```bash
PYTHONPATH=. python -m pytest \
test/test_reasoning_adapter.py \
test/test_reasoning_canonicalizer.py -q
```

Then M6/live:

```bash
PYTHONPATH=. python scripts/run_m6_14_7_live_001.py
```

```bash
PYTHONPATH=. python scripts/run_m6_14_8_live_002.py
```

Do not assume old test counts are still valid.

---

# 103. Current target after M5 fix

Expected flow:

```text
M5 adapter tests
        ↓
M5 canonicalizer tests
        ↓
M5 validator tests
        ↓
LIVE-002
```

The goal is not merely:

```text
script exits 0
```

The goal is to inspect:

```text
retrieval
reasoning
canonicalization
validation
calculation
criterion
decision
trace
```

---

# 104. If LIVE-002 generates an incorrect calculation

Do not modify Gemini output.

Do not correct it in the adapter.

Do not correct it in the canonicalizer.

Instead inspect:

```text
LLMReasoningOutput
        ↓
canonical calculation
        ↓
M3 calculation
        ↓
M3 criterion
```

Then determine whether M3 catches the error.

If it does, that is a successful demonstration of the architecture.

If it does not, improve deterministic verification rather than silently changing the LLM output.

---

# 105. If LIVE-002 generates insufficient information

That may be a valid outcome.

Determine:

```text
Was information genuinely missing?
```

If yes:

```text
INSUFFICIENT_DATA
```

If context was missing:

```text
INSUFFICIENT_CONTEXT
```

If the agent stopped prematurely:

```text
agent planning problem
```

Do not force PASS.

---

# 106. If retrieval misses the exact clause

Do not immediately replace M4.

First inspect:

```text
query
retrieval ranking
candidate K
relationship expansion
agent strategy
```

The system is supposed to be able to respond to retrieval failure through agentic behavior.

A missed initial retrieval can be useful if the agent then recovers it.

---

# 107. If a test fails after a change

Do not delete the test.

Classify:

```text
implementation bug
schema mismatch
API mismatch
test expectation mismatch
architectural regression
```

Then fix at the correct layer.

---

# 108. Research artifact preservation

Never overwrite:

```text
retrieval_gold_v1.json
reasoning_gold_v1.json
retrieval benchmark results
historical live outputs
```

without versioning.

Use:

```text
v2
v3
...
```

when semantics genuinely change.

---

# 109. Reproducibility metadata

Future experiments should record:

```text
LLM model
LLM temperature
embedding model
retrieval weights
candidate K
retrieval K
agent budgets
prompt version
schema version
benchmark version
software version
date/time
result
```

This is important for thesis reproducibility.

---

# 110. Final acceptance test

The complete research system must be able to demonstrate:

```text
CASE A
correct information
→ PASS

CASE B
deliberate violation
→ FAIL

CASE C
missing required parameter
→ INSUFFICIENT_DATA

CASE D
missing regulatory context
→ INSUFFICIENT_CONTEXT

CASE E
LLM generates wrong formula
→ deterministic verification catches it

CASE F
missing evidence
→ INSUFFICIENT_DATA

CASE G
conflicting evidence
→ unresolved/conflict-safe result

CASE H
multi-requirement case
→ all applicable requirements evaluated
```

---

# 111. Final definition of technical completion

Technical completion means:

```text
M1
 ↓
M2
 ↓
M3
 ↓
M4
 ↓
M5
 ↓
M6
 ↓
M7
```

all function together.

The system must support:

```text
retrieval
reasoning
agentic iteration
evidence verification
deterministic evaluation
safe decisions
traceability
```

---

# 112. Final definition of research completion

Research completion means:

```text
technical system
+
frozen benchmark
+
four comparison systems
+
metrics
+
ablations
+
error analysis
+
reproducibility
```

and a defensible answer to:

> Does Agentic RAG actually improve regulatory compliance reasoning, and if so, where and why?

---

# 113. Final instruction to Antigravity

Treat this project as a **research engineering system**, not as a normal application.

Do not optimize for:

```text
"make the demo look good"
```

Optimize for:

```text
correctness
grounding
traceability
determinism
reproducibility
measurability
```

The system should be able to fail safely.

A correct:

```text
INSUFFICIENT_DATA
```

is better than an invented:

```text
PASS
```

A visible:

```text
CALCULATION_ERROR
```

is better research evidence than a silently corrected answer.

A retrieval miss that is measured is more useful than a hidden fallback.

A schema error should be fixed at the boundary rather than by weakening validation everywhere.

---

# 114. Final architecture in one diagram

```text
                     OIML R 76-1:2006
                              │
                              ▼
                    ┌─────────────────┐
                    │ M1              │
                    │ Document        │
                    │ Processing      │
                    └────────┬────────┘
                             ▼
                    ┌─────────────────┐
                    │ M2              │
                    │ Semantic Model  │
                    └────────┬────────┘
                             ▼
                    ┌─────────────────┐
                    │ M4              │◄──────────────┐
                    │ Retrieval       │               │
                    └────────┬────────┘               │
                             ▼                        │
                    ┌─────────────────┐               │
                    │ M5              │               │
                    │ LLM Reasoning   │               │
                    └────────┬────────┘               │
                             ▼                        │
                    ┌─────────────────┐               │
                    │ M5.7            │               │
                    │ Validation      │               │
                    └────────┬────────┘               │
                             │                        │
                    missing │                        │
                    info    │                        │
                             ▼                        │
                    ┌─────────────────┐               │
                    │ M6              │───────────────┘
                    │ Agent           │
                    └────────┬────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │ M7              │
                    │ Evidence        │
                    │ Verification    │
                    └────────┬────────┘
                             ▼
                    ┌─────────────────┐
                    │ M3              │
                    │ Deterministic   │
                    │ Evaluation      │
                    └────────┬────────┘
                             ▼
                  PASS / FAIL / INSUFFICIENT
                             │
                             ▼
                    Traceable Report
                             │
                             ▼
                    M8 Experimental
                       Evaluation
```

---

# 115. Bottom line

The project is already beyond the "idea" stage.

The foundational engineering is substantially complete:

```text
M1 ✓
M2 ✓
M3 ✓
M4 ✓
```

The current work is finishing the bridge from:

```text
retrieval
```

to:

```text
live structured reasoning
```

and then completing:

```text
evidence verification
```

and:

```text
experimental evaluation
```

The most important thing for a future agent is to **preserve the architecture and research validity while completing the integrations**.

The project should ultimately prove, with measurements rather than claims, whether:

```text
Agentic RAG
+
Evidence Grounding
+
Deterministic Verification
```

provides a meaningful improvement over:

```text
Rule-based
Standalone LLM
Conventional RAG
```

for OIML R 76-1:2006 compliance reasoning.
