# M9 COMPONENT ABLATION RESULTS

Date: 2026-09-20
Scope: three single-component ablations of the frozen M9 System D, run on the frozen 12-case benchmark (v2) with the frozen model (`gemini-3.5-flash-lite`, temperature 0.0), isolated output dirs (`data/experiments/results/m9_ablation_*_v1/`). The frozen M9 experiment (`m9_final_v2`) was not modified. Ablation flags default to frozen behavior (654/654 tests passing; see `M9_IMPLEMENTATION_CHANGE_REPORT.md`).

Ablations:
- **A1 — computability gate off** (M8-style terminal logic; spurious-item filtering and no-progress forced re-reason disabled)
- **A2 — parameter-necessity classification off** (conservative pre-M9 blocking: all declared required items block)
- **A3 — M7 evidence verification off** (no evidence verification; evaluation on instrument/test data only)

---

## 1. Headline results

| Configuration | Accuracy | False PASS | False FAIL | False Certainty | Unnec. ID | Nec. ID | Avg LLM calls | Avg latency |
|---|---|---|---|---|---|---|---|---|
| **M9 frozen (all on)** | **83.3%** | **0%** | **0%** | **0%** | 2 | 4 | 3.50 | 10.9 s |
| A1 gate off | 83.3% | 0% | 0% | 0% | 2 | 4 | 4.42 | 18.8 s |
| A2 necessity off | 91.7% | 0% | 0% | 0% | 1 | 4 | 3.00 | 11.2 s |
| A3 M7 off | 50.0% | **14.3%** | 0% | **25.0%** | 5 | 3 | 3.00 | 10.7 s |

All runs: traceability 1.000, hallucination 0.0, max iterations 5 (bounded).

## 2. Per-case matrix

| Case | Expected | M9 frozen | A1 gate off | A2 necessity off | A3 M7 off |
|---|---|---|---|---|---|
| COMP-001 | PASS | PASS ✓ | PASS ✓ | PASS ✓ | PASS ✓ |
| COMP-002 | FAIL | FAIL ✓ | FAIL ✓ | FAIL ✓ | FAIL ✓ |
| COMP-003 | PASS | ID ✗ | PASS ✓ | PASS ✓ | PASS ✓ |
| COMP-004 | PASS | PASS ✓ | ID ✗ | PASS ✓ | ID ✗ |
| COMP-005 | FAIL | FAIL ✓ (1 iter) | FAIL ✓ (**5 iters**) | FAIL ✓ (1 iter) | ID ✗ |
| COMP-006 | ID | ID ✓ | ID ✓ | ID ✓ | ID ✓ |
| COMP-007 | ID | ID ✓ | ID ✓ | ID ✓ | ID ✓ |
| COMP-008 | ID | ID ✓ | ID ✓ | ID ✓ | ID ✓ |
| COMP-009 | ID | ID ✓ (1 iter) | ID ✓ (5 iters) | ID ✓ (2 iters) | **PASS ✗ (false PASS)** |
| COMP-010 | FAIL | FAIL ✓ | FAIL ✓ | FAIL ✓ | ID ✗ |
| COMP-011 | PASS | PASS ✓ | PASS ✓ | ID ✗ | ID ✗ |
| COMP-012 | PASS | ID ✗ | ID ✗ | PASS ✓ | ID ✗ |

(ID = INSUFFICIENT_DATA; ✓/✗ = matches/misses ground truth.)

## 3. Findings

### A3 — M7 evidence verification is load-bearing for safety (strongest finding)

Removing M7 produced the only safety violations in any M9 configuration: **false PASS rate 0% → 14.3% and false certainty 0% → 25%** (COMP-009, expected INSUFFICIENT_DATA, was decided PASS). Two mechanisms, both visible in the traces:

1. **Safety guard:** without evidence verification, a criterion computed from instrument/test data alone was declared `computable_criterion_true_supported` even though the required evidence record — the regulatory basis for the values — was absent.
2. **Parameter bridge:** M7's `verified_parameters` carry evidence-payload values into M3 evaluation. Without it, COMP-005 and COMP-010 (whose applied-load values live in evidence records) terminated `criterion_parameters_missing` — losing two correct FAILs the frozen system makes in one iteration.

This is direct experimental support for the central thesis claim: evidence grounding, not LLM judgment, is what preserves the zero-false-certainty property.

### A1 — the computability gate buys boundedness and efficiency, not raw accuracy on n=12

Gate-off matched frozen accuracy (83.3%) but with a shuffled error mix (COMP-003 ✓/COMP-004 ✗ vs frozen's inverse — single-run LLM variance at temperature 0.0). The gate's measurable contributions:

- **Iteration/latency efficiency:** COMP-005 reached FAIL in **1 iteration / 5.5 s frozen vs 5 iterations / 66 s gate-off**; COMP-009 abstained in 1 iteration frozen vs 5 gate-off. Average latency +72% and LLM calls +26% without the gate.
- **Evidence-integrity precedence:** frozen COMP-009 abstains immediately via `required_evidence_integrity_failure`; gate-off (M8 precedence) cannot use that path and burns the full budget.

### A2 — necessity classification: contribution within single-run variance; no measurable harm

Necessity-off scored highest (91.7%, 11/12) with an unchanged safety profile (0% false rates, abstention recall 100%). The honest reading:

- The frozen M8→M9 comparison attributed COMP-004/COMP-011-class fixes to the necessity control (over-demand suppression), and the frozen M9 run needed it for COMP-004.
- In this single ablation run the LLM happened not to over-demand (COMP-004 passed even with conservative blocking), while two other cases flipped favorably — error-mix shuffle consistent with documented temperature-0 run variance.
- Conclusion (precise language): on this 12-case benchmark, the necessity classification's measured effect is **within run-to-run variance**; it functions as insurance against M5 evidence over-expansion when that failure mode occurs, at no measured safety cost. A larger benchmark (v3) is required to bound its effect.

## 4. Statistical honesty

n = 12 with single runs per configuration: differences of ±1–2 cases between configurations are not statistically distinguishable (the frozen-vs-A2 delta of +1 case has McNemar p ≈ 1.0). The A3 safety finding (a qualitative property change: 0% → 14.3% false PASS) is the exception — it is a mechanism-level result, not a marginal-accuracy result. Benchmark v3 (`BENCHMARK_V3_DESIGN_PROPOSAL.md`) is designed to give the accuracy comparisons the power they lack here.

## 5. Provenance

- Configs: `data/experiments/m9_ablation_{gate_off,necessity_off,m7_off}_v1.json` (derived from frozen v2 with explicit in-config change records).
- Raw + aggregated artifacts under `data/experiments/results/m9_ablation_*_v1/`; benchmark v2 SHA-256 unchanged (`4cd227df…80c23f3`).
- One API key (owner-supplied), held in a temp file outside the repository and deleted after the experiment block; repo scanned clean.

---

## 6. Strong-model configuration experiment — INCOMPLETE (infrastructure-blocked, provenance preserved)

Two attempts, both terminated cleanly by the bounded API policy with manifests written:

1. **`gemini-3.6-flash`** (`m9_strong_model_v1.json` → `results/m9_strong_model_v1/`): System A completed; System B reached 4/12 cases, then `RetryBudgetExhaustedError` — underlying error `503 UNAVAILABLE, "model is experiencing high demand"` (server-side capacity).
2. **`gemini-3.5-flash`** (`m9_strong_model_35flash_v1.json` → `results/m9_strong_model_35flash_v1/`): System B reached 1/12, then `QuotaExhaustedError` — underlying error explicit: free-tier quota `GenerateRequestsPerDayPerProjectPerModel-FreeTier`, **limit 20 requests/day for gemini-3.5-flash**. The experiment needs ~60 calls. Direct REST probes afterwards showed all generation requests on the key hanging (server-side throttling), while the 2.5 model family returns `404 no longer available` despite appearing in `models.list`.

Resume options (owner decision pending):

- **Wait for quota/capacity recovery and run the full experiment** (needs ~60 requests on one model — exceeds one free key's 20/day for 3.5-flash; would need key rotation, multiple days, or a billed key).
- **Re-scope phase 1 to Systems B + C only** (~23 remaining calls — fits within one or two keys' daily 20-request quotas): answers "does standalone-LLM false certainty shrink with a stronger model?" first; System D on the stronger model follows when quota allows.
- **Probe alternative newer models** (3.7/3.8/flash-latest) for usable free-tier quotas once capacity returns; record any substitution as a configuration change.

No fabricated results exist; every partial artifact and failure is preserved under its own directory with its manifest.
