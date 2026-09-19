# Module M9: Cryptographic Integrity Audit & Experimental Control Check

## 1. Experimental Integrity Verification

This audit document certifies the integrity of experimental controls, cryptographic hashes, and frozen artifacts for the **Module M9 Reasoning-Control Evaluation**.

### 1.1 Benchmark Immutability
- **Benchmark Path**: `data/benchmarks/compliance_benchmark_v2.json`
- **Expected SHA-256**: `4cd227dfa50cd3197d86565f5b8e006393a940f7701c7eaf99e96b25a80c23f3`
- **Verified SHA-256**: `4cd227dfa50cd3197d86565f5b8e006393a940f7701c7eaf99e96b25a80c23f3`
- **Verdict**: **VERIFIED IDENTICAL (100% BIT-LEVEL MATCH)**

### 1.2 Isolation of M8 Frozen Evidence
- The M8 final experiment results (`data/experiments/results/m8_final_v2/`) and report (`M8_FINAL_EXPERIMENT_REPORT.md`) remain **strictly untouched and read-only**.
- All M9 results are isolated into a dedicated output directory: `data/experiments/results/m9_final_v1/`.

---

## 2. Experimental Control Parameters

| Hyperparameter / Control | M8 Frozen Final | M9 Controlled | Status |
|---|---|---|---|
| **Benchmark** | `compliance_benchmark_v2.json` | `compliance_benchmark_v2.json` | Identical |
| **Total Cases** | 12 | 12 | Identical |
| **LLM Provider** | Google Gemini | Google Gemini | Identical |
| **Model** | `gemini-3.5-flash-lite` | `gemini-3.5-flash-lite` | Identical |
| **Temperature** | `0.0` | `0.0` | Identical |
| **Embedding Model** | `all-MiniLM-L6-v2` | `all-MiniLM-L6-v2` | Identical |
| **Lexical Weight** | `0.35` | `0.35` | Identical |
| **Semantic Weight** | `0.35` | `0.35` | Identical |
| **Structural Weight** | `0.30` | `0.30` | Identical |
| **Candidate K** | 50 | 50 | Identical |
| **Anchor K** | 5 | 5 | Identical |
| **Top K** | 10 | 10 | Identical |
| **Max Agent Iterations** | 5 | 5 | Identical |
| **Max Retrievals** | 8 | 8 | Identical |
| **Evaluation Engine** | M3 Symbolic Evaluator | M3 Symbolic Evaluator | Identical |
| **Evidence Verifier** | M7 Deterministic Verifier | M7 Deterministic Verifier | Identical |

---

## 3. Regression & Unit Test Verification

- **Total Unit & Regression Tests**: 576
- **Diagnostic Scenarios**: 15 / 15 Passed
- **Regression Suite**: 561 / 561 Passed
- **Overall Test Pass Rate**: **100.0% (576 / 576)**

---

## 4. Safety Invariants Certification

The system enforces strict compliance safety boundaries:
1. $\text{False PASS Rate} = 0.0\%$ (No non-compliant instrument or missing-data case is certified as PASS).
2. $\text{False FAIL Rate} = 0.0\%$ (No compliant instrument or missing-data case is certified as FAIL).
3. $\text{False Certainty Rate} = 0.0\%$ (No case with incomplete or ungrounded evidence produces a definitive PASS/FAIL verdict).
4. $\text{Traceability Score} = 1.000$ (All decisions maintain complete provenance back to OIML R 76 clauses and test records).
