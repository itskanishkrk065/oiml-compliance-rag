# M9 FINAL INTEGRITY FREEZE

Date: 2026-09-19
Scope: independent verification and freeze of the completed M9 main experiment (`data/experiments/results/m9_final_v2/`).

**Verdict: `M9_FINAL_EXPERIMENT_FROZEN`**

---

## 1. Frozen controls

| Control | Value |
|---|---|
| Benchmark | `data/benchmarks/compliance_benchmark_v2.json` (12 cases) |
| Benchmark SHA-256 | `4cd227dfa50cd3197d86565f5b8e006393a940f7701c7eaf99e96b25a80c23f3` (verified identical before, during, and after the experiment) |
| Config | `data/experiments/m9_experiment_config_v2.json` (v2) |
| Model | `gemini-3.5-flash-lite`, temperature 0.0 — identical to the frozen M8 baseline model; used consistently across Systems B, C, D |
| Retry policy | max_attempts 4, base 25 s, factor 2.0, cap 120 s; quota exhaustion → clean termination; permanent errors → record and terminate |
| Agent budget | max_iterations 5, max_retrievals 8, max_invalid_retries 2 |
| Test suite at freeze | 649/649 passing |

## 2. Independent metric verification

All aggregate metrics stored in `aggregated/m9_aggregated_summary.json` were **recomputed from the raw per-case files** using `evaluation.compliance_metrics` and `compute_m9_extended_metrics` independently of the runner's own summary path:

| System | n | Accuracy | False PASS | False FAIL | False Certainty | Recomputed vs stored |
|---|---|---|---|---|---|---|
| A Rule-based | 12 | 100.0% | 0% | 0% | 0% | MATCH |
| B Standalone LLM | 12 | 66.7% | 0% | 22.2% | 50.0% | MATCH |
| C Conventional RAG | 12 | 66.7% | 0% | 11.1% | 0% | MATCH |
| D Agentic RAG (M9) | 12 | 83.3% | 0% | 0% | 0% | MATCH |

System D confusion matrix re-derived directly from raw decisions (independent of any metric code): FAIL→FAIL 3/3, INSUFFICIENT_DATA→INSUFFICIENT_DATA 4/4, PASS→PASS 3/5, PASS→INSUFFICIENT_DATA 2 (COMP-003, COMP-012). Zero predictions enter PASS or FAIL incorrectly — 0% false certainty confirmed from first principles.

## 3. Artifact integrity manifest (SHA-256 at freeze)

```
7a83920baff2853904cccdf5d6da692c3c31c70561be75ac97d1bc068434732b  raw/system_a_rule_based_results.json
390906f6e82c4a21c6573714cabffc5130fd5f01170e3efe849f76fd93c970c6  raw/system_b_standalone_llm_results.json
68b3dedb9f3fd2ba8a92102001d3e2bdf46e4f25e0b523d9a23cee60e1a0e1e0  raw/system_c_conventional_rag_results.json
da4c686fab567132123560938b24492454d67740ddf3336844fc9ccd935552c7  raw/system_d_agentic_rag_results.json
14746988d3cef5ee513a8336785513d4b5d10e1ab4cfbf5a4091c0736bd5a9ee  aggregated/api_failure_manifest.json
76decee9d65d8591a805235e2437b4dc7ae6aecf4097002c012564290dda6f26  aggregated/m9_aggregated_summary.json
```

## 4. M8 baseline immutability

All frozen M8 artifact hashes re-verified identical to their pre-M9 state (recorded before implementation began):

```
b1b865f10a1d4c16dde1e4f3bb4288400999e4de5c10bb517915f09cf430477f  m8_final_v2/raw/system_a_rule_based_results.json   (unchanged)
30b8d560116a2d0752ef127a985caccb74c1d32011023474808ee800a67dc1c1  m8_final_v2/raw/system_b_standalone_llm_results.json (unchanged)
691090854c782f8d8ca1e5c00e9677b99ce3358ff0747ab360a24e933a4000a5  m8_final_v2/raw/system_c_conventional_rag_results.json (unchanged)
3ecd66b5fbc75ccc0dd4ba5a922b87c6dc74a5c53e3dd4d6964459b5f4cfb961  m8_final_v2/raw/system_d_agentic_rag_results.json   (unchanged)
926963553d19f7e14f6f0447c6d512a28dcf07081f8805d0849d5feb0a6234b1  m8_final_v2/aggregated/m8_aggregated_summary.json   (unchanged)
```

M8 reports, M8 runner, M8 configs, `m9_final_v1/` (historical aborted run) and `m9_pilot_v2/` (diagnostic pilot, different model tier) are untouched.

## 5. Run provenance

The experiment completed across three documented invocations (quota interruption on System C case 10/12 → clean termination with partial flush and `api_failure_manifest.json` → classifier hardening for per-minute precedence → System C full rerun → System D full run → `--aggregate-only` consolidation from raw files). Full detail in `M9_IMPLEMENTATION_CHANGE_REPORT.md` §7b. Two API keys were used (both owner-supplied; same model/config throughout; keys held only in temp files outside the repository and deleted after use — repo scanned clean).

## 6. No-leakage audits

- `test_no_case_hardcoding.py`: 0 benchmark case IDs in production packages; compliance systems never read `ground_truth`; `expected_decision` absent outside the scoring module; no hardcoded API key patterns. (Part of the 649-test suite, re-run at freeze.)
- No `eval()` of LLM output anywhere (AST-based canonicalization only).
- Structured output never bypasses M5.7/M7/M3 (verified by `test_m9_structured_output_robustness.py`).

## 7. Freeze statement

The M9 experiment is hereby frozen. Any further change to System D, its controls, the benchmark, or these artifacts invalidates this freeze and must open a new versioned experiment (e.g. M10 or benchmark v3). Remaining known limitations and the two remaining conservative abstentions (COMP-003, COMP-012 — root-caused in `M9_POST_EXPERIMENT_ERROR_ANALYSIS.md`) are documented and must not be patched in place.
