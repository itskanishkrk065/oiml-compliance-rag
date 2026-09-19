# Module M9: Improved Reasoning-Control Architecture

## 1. Executive Summary & Research Motivation

In the Metrology Compliance Reasoning using Agentic RAG framework for OIML R 76-1:2006 compliance verification, the empirical evaluation conducted in Module M8 revealed a critical performance bottleneck: **unnecessary abstention (`INSUFFICIENT_DATA`) decisions caused by failures at the semantic boundary between LLM reasoning, structured validation, agent planning, and evidence verification**.

While the deterministic symbolic evaluator (Module M3) and lexical-semantic retriever (Module M4) functioned reliably, the agentic reasoning loop exhibited four primary failure modes:
1. **Conflation of Missing Evidence with Failing Evidence**: A deterministically failing criterion (e.g., applied test load $8.0\text{ kg} < 10.0\text{ kg}$ required) was treated as missing information rather than non-compliance, triggering unneeded iterative retrieval until budget exhaustion.
2. **Over-Specification of Evidence Requirements**: The LLM frequently requested auxiliary measurements (e.g., support-point indication errors or qualitative warm-up stabilization curves) that were not required by the evaluated regulatory criteria, causing the deterministic evidence verifier (Module M7) to reject support and force abstention.
3. **Structured Output Vulnerability**: The model's natural language interpretation correctly identified compliance conditions (e.g., $\lvert\text{observed\_error}\rvert \le \text{MPE}$), but generated incomplete structured requirement objects, leading to validation failure.
4. **Lack of Early Termination on Deterministic Decidability**: The agent treated every uncertainty as an external retrieval problem rather than evaluating whether available evidence already proved a definitive outcome.

Module M9 introduces a set of **generic, domain-grounded reasoning-control mechanisms** designed to answer the core research question:
> *"Can improved reasoning-control mechanisms reduce unnecessary `INSUFFICIENT_DATA` decisions without increasing unsafe PASS/FAIL decisions?"*

---

## 2. Core Architectural Improvements

```
+-----------------------------------------------------------------------------------+
|                           M9 Reasoning-Control Architecture                       |
+-----------------------------------------------------------------------------------+
|                                                                                   |
|  [Test Case & Retrieved Context]                                                  |
|                 │                                                                 |
|                 ▼                                                                 |
|  [M5 Structured LLM Reasoning] ───► Normalized Operator & AST Construction         |
|                 │                                                                 |
|                 ▼                                                                 |
|  [M5.7 Semantic Validation Gate]                                                  |
|     ├── AST Syntax & Type Validation                                              |
|     ├── Calculation DAG & Cycle Prevention                                        |
|     └── Minimal Evidence Classification (Regulatory Required vs Model Auxiliary)   |
|                 │                                                                 |
|                 ▼                                                                 |
|  [M7 Deterministic Evidence Verifier]                                             |
|     ├── Evaluates Evidence State: {MISSING, AVAILABLE, CONFLICTING, INVALID}      |
|     └── Verifies Only Regulatory-Required Parameters                              |
|                 │                                                                 |
|                 ▼                                                                 |
|  [Deterministic Criterion Sufficiency Gate]                                       |
|     ├── Symbolic M3 Evaluation: {TRUE, FALSE, UNRESOLVED}                         |
|     ├── IF ANY Criterion == FALSE ──────────────► STOP & Output FAIL             |
|     ├── IF ALL Criteria == TRUE & Supported ────► STOP & Output PASS             |
|     └── IF Criterion == UNRESOLVED ─────────────► Route to M6 Planning            |
|                 │                                                                 |
|                 ▼                                                                 |
|  [M6 Information-Seeking Planner]                                                 |
|     └── Unresolved Item Taxonomy: {MISSING_DATA, MISSING_CONTEXT, CONFLICT, ...}  |
|                                                                                   |
+-----------------------------------------------------------------------------------+
```

### 2.1 Explicit Separation of Evidence State from Criterion State
M9 formalizes the distinction between the physical/documentary **Evidence State** and the symbolic **Criterion Evaluation State**:

- **Evidence States**:
  - `AVAILABLE`: Parameter/evidence is present and verified from instrument specs, test records, or test data.
  - `MISSING`: Required regulatory parameter or evidence document is absent from the case record.
  - `CONFLICTING`: Two or more data sources assert conflicting values for the same parameter.
  - `INVALID`: Evidence payload is malformed or type-mismatched.

- **Criterion States**:
  - `TRUE`: Expression evaluates deterministically to boolean `True` under verified parameters.
  - `FALSE`: Expression evaluates deterministically to boolean `False` under verified parameters.
  - `UNRESOLVED`: Expression references missing or undefined parameters.

**Semantic Resolution Rules**:
$$\text{ANY Criterion} = \text{FALSE} \implies \text{Decision} = \text{FAIL}$$
$$\text{ALL Criteria} = \text{TRUE} \land \text{Evidence} = \text{AVAILABLE} \implies \text{Decision} = \text{PASS}$$
$$\text{Evidence} = \text{CONFLICTING} \implies \text{Decision} = \text{INSUFFICIENT\_DATA}$$
$$\text{Criterion} = \text{UNRESOLVED} \land \text{Budget Exhausted} \implies \text{Decision} = \text{INSUFFICIENT\_DATA}$$

### 2.2 Formal Reasoning Contract & Minimal Evidence Principle
Under the **Minimal Evidence Principle**, the system distinguishes:
1. **Regulatory-Required Parameters & Evidence**: Parameters and evidence directly referenced in the mathematical ASTs of calculations, criteria, or applicability conditions.
2. **Model-Requested Auxiliary Parameters & Evidence**: Speculative or optional fields suggested by the LLM (e.g., extra test graphs, redundant timestamps).

If all regulatory-required parameters are verified from the test case, missing model-requested auxiliary items do **NOT** block compliance evaluation or trigger false abstention.

### 2.3 Deterministic Criterion Sufficiency Gate
Before the agent proposes or executes an external retrieval action, the Criterion Sufficiency Gate evaluates the currently formulated criteria using available verified parameters:
- If an applicable criterion evaluates to `FALSE` (e.g. $8.0\text{ kg} \ge 10.0\text{ kg} \implies \text{False}$), the gate halts immediately with `FAIL`. No further retrieval is executed because regulatory failure cannot be overturned by supplementary text.
- If all criteria evaluate to `TRUE` and all required inputs are verified, the gate halts with `PASS`.
- Only genuinely unresolved criteria trigger further information-seeking actions.

### 2.4 Criterion & Calculation Sanity Checking (M5.7)
`ReasoningValidator` deterministically validates:
- **Expression AST Syntax**: Validates parsing into canonical AST nodes (`ComparisonExpression`, `ArithmeticExpression`, `FunctionExpression`, `LiteralExpression`, `ParameterReferenceExpression`).
- **Calculation DAG**: Checks for circular dependencies (e.g., $x = x + 1$) and ensures topological order.
- **Operator Compatibility**: Verifies operators against supported M3 symbolic operators (`add`, `subtract`, `multiply`, `divide`, `eq`, `neq`, `lt`, `lte`, `gt`, `gte`, `abs`, `min`, `max`, `in`, `contains`, etc.).
- **Consistency**: Rejects trivial contradictions (e.g., $1 == 2$).

### 2.5 Structured Output Robustness & Operator Normalization
`ReasoningCanonicalizer` maps standard LLM operator representations (`<=`, `le`, `>=`, `gte`, `==`, `eq`, `!=`, `ne`) to canonical AST definitions without relying on heuristic guessing.

---

## 3. Implementation Summary & File Traceability

| Component | File Path | Architectural Responsibility |
|---|---|---|
| **Validation Gate** | `evaluation/reasoning_validator.py` | Implements AST sanity checking, calculation DAG verification, and parameter reference extraction. |
| **Evidence Verifier** | `evidence/evidence_verifier.py` | Implements Minimal Evidence Principle, verifying only regulatory-required parameters. |
| **Evidence Schema** | `evidence/evidence_schema.py` | Adds structured properties for missing and conflicting parameter tracking. |
| **Canonicalizer** | `llm/reasoning_canonicalizer.py` | Normalizes comparison and membership operators into canonical M3 AST expressions. |
| **Agent Controller & System D** | `evaluation/system_d_agentic_rag.py` | Integrates Deterministic Criterion Sufficiency Gate and terminal stop conditions. |
| **Retrieval Planner** | `agent/retrieval_planner.py` | Classifies unresolved items into taxonomy categories and routes information-seeking actions. |
| **Diagnostic Test Suite** | `test/test_m9_reasoning_control.py` | 15 deterministic unit and diagnostic tests verifying reasoning-control invariants. |
| **Experiment Runner** | `scripts/run_m9_experimental_evaluation.py` | Controlled 4-system benchmark evaluation runner with extended M9 metrics. |

---

## 4. Generality & Invariant Safety Guarantees

Every modification in Module M9 is strictly domain-generic:
1. **Zero Case Hardcoding**: No logic references benchmark case identifiers (`COMP-003`, `COMP-004`, `COMP-005`, `COMP-011`).
2. **AST-Driven Dependence**: Required parameters are derived dynamically by traversing the AST of whatever clauses the LLM formulates.
3. **Safety Preservation**: Unresolved expressions, missing regulatory clauses, or conflicting test records strictly terminate as `INSUFFICIENT_DATA`.
4. **Deterministic Gate**: Complies with the OIML legal metrology verification protocol: a single deterministic failure across any mandatory clause requires an overall verdict of non-compliance (`FAIL`).
