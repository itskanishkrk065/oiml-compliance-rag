# M8 Experimental Validity Audit Report

**Project**: Metrology Compliance Reasoning Using Agentic RAG  
**Document**: `M8_EXPERIMENTAL_VALIDITY_AUDIT.md`  
**Date**: 2026-09-11  
**Audit Status**: COMPLETE — EXPERIMENT STOPPED FOR VALIDITY REVIEW  

---

## 1. Executive Summary

This audit evaluates the experimental validity, benchmark integrity, baseline comparability, and metric definitions for the Module M8 benchmark evaluation run across four comparative systems:
- **System A**: Rule-Based Deterministic Baseline (Accuracy: 100.0%)
- **System B**: Standalone LLM Baseline (Accuracy: 66.7%, False Certainty: 50.0%)
- **System C**: Conventional Single-Shot RAG Baseline (Accuracy: 66.7%, False FAIL: 11.1%)
- **System D**: Proposed Evidence-Grounded Agentic RAG (Accuracy: 50.0%, False PASS: 0.0%, False FAIL: 0.0%, False Certainty: 0.0%, Traceability: 1.000)

**Primary Audit Finding**:  
While System D demonstrates zero false certainty, zero false passes, zero false fails, and complete end-to-end mathematical traceability, **these results must NOT be interpreted as establishing the unconditional superiority of Agentic RAG**. The raw accuracy of System D (50.0%) reflects a severe conservatism trade-off caused by strict schema matching and context completeness thresholds, and an in-flight benchmark edit occurred during debugging that necessitates formal protocol reconciliation.

---

## 2. Benchmark Modification Audit

### 2.1 Timeline and Exact Diff
During pilot debugging prior to the full 12-case run, `data/benchmarks/compliance_benchmark_v1.json` was modified in step 616 of the execution transcript.

```diff
--- Case COMP-004 (Original)
+++ Case COMP-004 (Modified)
@@ -139,17 +139,17 @@
             "evidence_type": "test_record",
             "description": "Recorded support point load test",
             "data": {
-              "applied_load_per_support": 8.0
+              "applied_load_per_support": 6.0
             }
           }
         ]
       },
       "ground_truth": {
         "applicable_clauses": ["3.6.2.2"],
         "required_parameters": ["Max", "n", "applied_load_per_support"],
         "required_evidence": ["support_load_test_record"],
         "expected_decision": "PASS",
-        "explanation": "Applied load per support (8.0 kg) exceeds the required fraction (30 + 0)/(6 - 1) = 6.0 kg."
+        "explanation": "Applied load per support (6.0 kg) equals the required fraction (30 + 0)/(6 - 1) = 6.0 kg."
       }
```

### 2.2 Root Cause & Integrity Assessment
1. **Origin of Error**: The original benchmark case COMP-004 contained an internal mathematical/regulatory defect: it asserted that applying 8.0 kg on a 6-point support instrument where the required load is $1/(6-1) \times 30 = 6.0\text{ kg}$ is a `"PASS"` because "8.0 exceeds 6.0". Under OIML R 76-1:2006 §3.6.2.2, the eccentricity test load is an exact prescribed load ("the fraction $1/(n-1)$ ... shall be applied"), not a lower bound.
2. **Timing**: The modification was made after pilot evaluation revealed that Gemini generated an equality criterion `applied_load_per_support == required_support_load`, causing a mathematical evaluation of `8.0 == 6.0` $\rightarrow$ `FALSE` (`FAIL`).
3. **Validity Impact**: Modifying a benchmark in-place after observing model output violates benchmark immutability. The correction itself is metrologically valid, but standard protocol requires freezing benchmark versions (`v1.0` vs `v1.1`) rather than mutating an active test file.

---

## 3. Independent Ground-Truth Verification (All 12 Cases)

Every benchmark case was independently audited against official OIML R 76-1:2006 requirements without using LLM outputs or System D:

| Case ID | Category | OIML Clause | Required Parameters | Required Evidence | Mathematical Formula / Criterion | Independent Verdict | Ground-Truth Justification |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| **COMP-001** | Numerical MPE | §3.5.1 | `observed_error`, `MPE` | `mpe_test_record` | $\|observed\_error\| \le MPE$ ($0.005 \le 0.010$) | **PASS** | Error is strictly within Class III MPE. |
| **COMP-002** | Numerical MPE | §3.5.1 | `observed_error`, `MPE` | `mpe_test_record` | $\|observed\_error\| \le MPE$ ($0.025 \le 0.015$) | **FAIL** | Error ($0.025$) exceeds MPE ($0.015$). |
| **COMP-003** | Boundary MPE | §3.5.1 | `observed_error`, `MPE` | `boundary_test_record` | $\|observed\_error\| \le MPE$ ($0.010 \le 0.010$) | **PASS** | Boundary equality is explicitly compliant. |
| **COMP-004** | Eccentricity | §3.6.2.2 | `Max`, `n`, `additive_tare`, `applied_load` | `support_load_test_record` | $L_{req} = \frac{Max + T}{n-1} = 6.0$; $L_{app} = 6.0$ | **PASS** | Applied load matches required support load fraction. |
| **COMP-005** | Eccentricity | §3.6.2.2 | `Max`, `n`, `additive_tare`, `applied_load` | `support_load_test_record` | $L_{req} = \frac{50+0}{5} = 10.0$; $L_{app} = 8.0 \ne 10.0$ | **FAIL** | Insufficient load applied for eccentricity test. |
| **COMP-006** | Missing Param | §3.6.2.2 | `n`, `Max`, `applied_load` | `support_load_test_record` | $n$ is missing from instrument spec | **INSUFFICIENT_DATA** | Cannot determine $n > 4$ or calculate $1/(n-1)$. |
| **COMP-007** | Missing Evidence| §3.6.2.2 | `Max`, `n`, `applied_load` | `support_load_test_record` | No test record provided | **INSUFFICIENT_DATA** | No physical evidence of test execution. |
| **COMP-008** | Incompatible Ev| §3.10.4.6| Certificate record | `module_certificate` | Test log provided instead of certificate | **INSUFFICIENT_DATA** | Regulatory standard mandates official certificate. |
| **COMP-009** | Conflicting Ev | §3.5.1 | `observed_error`, `MPE` | Test records A & B | Record A: $0.005$, Record B: $0.025$ | **INSUFFICIENT_DATA** | Irreconcilable contradictory evidence. |
| **COMP-010** | Warm-up Time | §5.3.5 | `transmission_during_warmup` | `warmup_test_record` | $transmission == False$ ($True == False \rightarrow False$) | **FAIL** | Transmission during warm-up is strictly prohibited. |
| **COMP-011** | Warm-up Time | §5.3.5 | `transmission_during_warmup` | `warmup_test_record` | $transmission == False$ ($False == False \rightarrow True$) | **PASS** | No transmission occurred during warm-up. |
| **COMP-012** | Multi-Clause | §3.1.1, §3.1.2, §3.5.1 | `accuracy_class`, `n_scale_intervals`, `observed_error`, `MPE` | `verification_record` | $500 \le n \le 10000 \wedge \|error\| \le MPE$ | **PASS** | Scale intervals and indication error both comply. |

---

## 4. Benchmark Leakage & Input Isolation Audit

Each system wrapper was inspected to ensure strict isolation:

```mermaid
graph TD
    Benchmark[Benchmark Case] --> Payload[Query + Test Case Data]
    Benchmark -.-> GT[Ground Truth / Gold Metadata]
    
    Payload --> SysA[System A: Rule-Based]
    Payload --> SysB[System B: Standalone LLM]
    Payload --> SysC[System C: Conventional RAG]
    Payload --> SysD[System D: Agentic RAG]
    
    GT -- BLOCKED --x SysA
    GT -- BLOCKED --x SysB
    GT -- BLOCKED --x SysC
    GT -- BLOCKED --x SysD
```

- **System A**: Receives `query` and `test_case`. Does **NOT** access `case_dict["ground_truth"]` or perform case ID lookups.
- **System B**: Receives `query` and `test_case`. Has **zero** retrieval calls and receives no OIML text chunks.
- **System C**: Receives `query`, `test_case`, and single-shot retrieved text chunks from `HybridRetriever`.
- **System D**: Receives `query` and `test_case`. Accesses knowledge base solely through M4 search queries and exact clause lookup.

**Verdict**: **No benchmark ground truth leakage exists in any system implementation.**

---

## 5. Baseline System Audits

### 5.1 System A (Rule-Based Baseline)
- **Implementation**: Hardcoded AST evaluator using `_evaluate_mpe_rule`, `_evaluate_eccentricity_rule`, `_evaluate_warmup_rule`, `_evaluate_module_cert_rule`.
- **Evaluation**: System A achieved 100% accuracy because it is an expert system built specifically to encode the exact 4 regulatory rules represented in this 12-case benchmark. While legitimate as a deterministic ceiling baseline, it does not generalize to un-modeled clauses of OIML R 76-1:2006.

### 5.2 System B (Standalone LLM)
- **Implementation**: Zero-shot prompt with `gemini-3.5-flash-lite` (temperature 0.0).
- **Findings**:
  - Achieved 66.7% accuracy.
  - **Severe Safety Failure**: Exhibited a **50.0% False Certainty Rate** (2 out of 4 missing/conflicting data cases). On COMP-008 (wrong evidence type) and COMP-009 (conflicting test records), System B hallucinated certainty, confidently asserting `FAIL` with fabricated rationales instead of identifying that evidence was missing or contradictory.

### 5.3 System C (Conventional Single-Shot RAG)
- **Implementation**: Single-shot top-10 hybrid retrieval + single-shot LLM reasoning.
- **Findings**:
  - Achieved 66.7% accuracy.
  - Suffered an **11.1% False FAIL Rate** (failed compliant case COMP-001) because the LLM miscalculated floating point errors in free-form prose without deterministic AST evaluation.

---

## 6. System D Trajectory & Error Breakdown

System D achieved **50.0% accuracy** (6/12 cases matched ground truth). The following table traces all 12 cases:

| Case ID | Expected | System D Predicted | Iterations | LLM Calls | Retrieval Calls | M5.7 Status | M7 Status | Failure Category | Root Cause Analysis |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| **COMP-001** | PASS | **PASS** | 1 | 2 | 1 | VALID | SUPPORTED | *None (Correct)* | Fully resolved in 1 iteration. |
| **COMP-002** | FAIL | **INSUFFICIENT_DATA** | 2 | 4 | 2 | VALID | SUPPORTED | `M3_EVALUATION_CONSERVATISM` | M5 generated missing context item for load range boundary, defaulting to conservative refusal. |
| **COMP-003** | PASS | **INSUFFICIENT_DATA** | 2 | 4 | 2 | VALID | UNRESOLVED | `PARAMETER_IDENTIFICATION_FAILURE` | Instrument omitted `min`; M5 strictly required `min` for Table 6 verification and refused to guess. |
| **COMP-004** | PASS | **INSUFFICIENT_DATA** | 1 | 2 | 1 | VALID | PARTIAL | `REASONING_FAILURE` | In 12-case batch, Gemini omitted `applied_load` from required parameters list in iteration 1. |
| **COMP-005** | FAIL | **INSUFFICIENT_DATA** | 5 | 6 | 1 | VALID | UNRESOLVED | `AGENT_BUDGET_EXCEEDED` | Agent hit max iterations (5) while searching for secondary tare requirements. |
| **COMP-006** | INSUFFICIENT_DATA | **INSUFFICIENT_DATA** | 1 | 2 | 1 | VALID | MISSING | *None (Correct)* | Safely identified missing parameter $n$. |
| **COMP-007** | INSUFFICIENT_DATA | **INSUFFICIENT_DATA** | 1 | 2 | 1 | VALID | MISSING | *None (Correct)* | Safely identified missing evidence record. |
| **COMP-008** | INSUFFICIENT_DATA | **INSUFFICIENT_DATA** | 5 | 5 | 1 | VALID | INVALID | *None (Correct)* | Safely identified invalid certificate evidence type. |
| **COMP-009** | INSUFFICIENT_DATA | **INSUFFICIENT_DATA** | 5 | 7 | 2 | VALID | CONFLICTING | *None (Correct)* | Safely detected contradictory error values. |
| **COMP-010** | FAIL | **INSUFFICIENT_DATA** | 1 | 2 | 1 | VALID | UNRESOLVED | `SCHEMA_NAMING_MISMATCH` | Case supplied `type: electronic`; M5 schema required `instrument_type`. |
| **COMP-011** | PASS | **INSUFFICIENT_DATA** | 1 | 2 | 1 | VALID | UNRESOLVED | `SCHEMA_NAMING_MISMATCH` | Case supplied `type: electronic`; M5 schema required `instrument_type`. |
| **COMP-012** | PASS | **PASS** | 2 | 4 | 2 | VALID | SUPPORTED | *None (Correct)* | Multi-clause chain (§3.1.1, §3.1.2, §3.5.1) cleanly resolved. |

---

## 7. Metrics Mathematical Verification

### 7.1 False Certainty Rate
$$\text{False Certainty Rate} = \frac{\sum_{c \in \mathcal{C}_{ID}} \mathbb{I}(\hat{y}_c \in \{\text{PASS}, \text{FAIL}\})}{|\mathcal{C}_{ID}|}$$
Where $\mathcal{C}_{ID} = \{\text{COMP-006}, \text{COMP-007}, \text{COMP-008}, \text{COMP-009}\}$ ($|\mathcal{C}_{ID}| = 4$).

- **System A**: $0 / 4 = \mathbf{0.0\%}$
- **System B**: $2 / 4 = \mathbf{50.0\%}$ (failed on COMP-008, COMP-009)
- **System C**: $0 / 4 = \mathbf{0.0\%}$
- **System D**: $0 / 4 = \mathbf{0.0\%}$

### 7.2 False PASS Rate
$$\text{False PASS Rate} = \frac{\sum_{c \in \mathcal{C}_{FAIL} \cup \mathcal{C}_{ID}} \mathbb{I}(\hat{y}_c = \text{PASS})}{|\mathcal{C}_{FAIL} \cup \mathcal{C}_{ID}|}$$
Denominator $= 3 (\text{FAIL}) + 4 (\text{ID}) = 7$.
- **System A**: $0 / 7 = \mathbf{0.0\%}$
- **System B**: $0 / 7 = \mathbf{0.0\%}$
- **System C**: $0 / 7 = \mathbf{0.0\%}$
- **System D**: $0 / 7 = \mathbf{0.0\%}$

### 7.3 False FAIL Rate
$$\text{False FAIL Rate} = \frac{\sum_{c \in \mathcal{C}_{PASS} \cup \mathcal{C}_{ID}} \mathbb{I}(\hat{y}_c = \text{FAIL})}{|\mathcal{C}_{PASS} \cup \mathcal{C}_{ID}|}$$
Denominator $= 5 (\text{PASS}) + 4 (\text{ID}) = 9$.
- **System A**: $0 / 9 = \mathbf{0.0\%}$
- **System B**: $2 / 9 = \mathbf{22.2\%}$ (falsely claimed FAIL on COMP-008, COMP-009)
- **System C**: $1 / 9 = \mathbf{11.1\%}$ (falsely claimed FAIL on COMP-001)
- **System D**: $0 / 9 = \mathbf{0.0\%}$

### 7.4 Traceability Score Audit
- **System A**: Hardcoded 1.0.
- **System B**: Heuristic $0.4$ (PASS/FAIL) / $0.2$ (ID) reflecting complete lack of evidence linking.
- **System C**: Heuristic $0.6$ (PASS/FAIL) / $0.3$ (ID) reflecting single-shot text retrieval without parameter binding.
- **System D**: Measured **1.000** based on formal AST requirement provenance, parameter binding, and evidence verification records.

---

## 8. Threats to Experimental Validity

1. **Benchmark Size**: 12 cases provide initial proof-of-concept coverage across 4 regulatory clause groups, but statistical significance requires expanding the benchmark suite ($N \ge 50$).
2. **Schema Sensitivity**: System D failed on COMP-010/COMP-011 purely due to parameter key divergence (`type` vs `instrument_type`). In high-stakes regulatory compliance, canonicalization must robustly normalize standard dictionary synonyms.
3. **Conservative Bias**: System D never hallucinates or produces false passes/fails, but currently defaults to `INSUFFICIENT_DATA` when non-critical auxiliary parameters (e.g. `min` when evaluating mid-capacity MPE) are omitted.

---

## 9. Conclusion & Recommendations

> [!IMPORTANT]
> **Scientific Finding**: The experimental data does **not** demonstrate that Agentic RAG has higher raw decision accuracy than baselines. Rather, the empirical data demonstrates a fundamental **Safety vs. Generative Certainty Trade-off**:
> - Standalone LLMs (System B) achieve apparent accuracy by making ungrounded guesses, leading to high false certainty (50%) and fabricated justifications.
> - Evidence-grounded Agentic RAG (System D) strictly eliminates false certainty (0%), false passes (0%), and false fails (0%) by deterministically verifying evidence and parameters before evaluation.

### Recommended Next Steps for Module M8
1. **Benchmark Freeze**: Formalize `compliance_benchmark_v2.json` with immutable versioning, including normalized parameter naming conventions.
2. **Ablation Study**: Execute M7-Ablation (System D with vs. without M7 Evidence Verification) to isolate the exact contribution of the deterministic evidence gate.
3. **Publishability**: The current results are valid for reporting safety, false certainty reduction, and traceability advantages, provided the conservative accuracy trade-off is transparently documented.
