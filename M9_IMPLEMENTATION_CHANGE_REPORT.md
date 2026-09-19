# M9 IMPLEMENTATION / CHANGE REPORT

Date: 2026-09-19
Scope: M9 reasoning-control improvements implemented on top of the existing M9 architecture. The M8 experiment is frozen and untouched.

Status: **Implementation complete (649/649 tests). Diagnostic pilot complete (§7). Main M9 4-system experiment COMPLETE (§7b).**

---

## 1. What changed

### 1.1 New modules

| File | Purpose |
|---|---|
| `evidence/parameter_necessity.py` | Deterministic parameter/evidence necessity classification (`base_regulatory_required` / `supporting_evidence` / `optional_diagnostic`), calculation-graph transitive closure, cross-calculation cycle detection + topological order, synonym-aware parameter-universe helpers, spurious unresolved-item detection (`missing_data` claims referencing available parameters). |
| `evaluation/criterion_computability.py` | Deterministic Criterion Computability Gate core: runs the canonical M3 pass (calculations feed outputs, then criteria), returns per-criterion states and genuinely-missing blocking parameters, plus System D's aggregation semantics (`aggregate_decision`). Single source of truth; `SystemDAgenticRAG._evaluate_m3` now delegates to it (signature and return contract preserved). |
| `llm/api_retry.py` | Bounded, provider-neutral API retry policy: transient rate limit → bounded exponential backoff (configurable attempts/delays, server `retry in Ns` respected, capped); daily quota exhaustion → typed `QuotaExhaustedError`, no retries; permanent/unknown errors → typed `PermanentAPIError`, no retries; exhausted transient budget → `RetryBudgetExhaustedError`. No unbounded retry path exists. |

### 1.2 Modified modules

| File | Change |
|---|---|
| `evaluation/system_d_agentic_rag.py` | Criterion Computability Gate integrated between M5.7/M7 and M6 planning; spurious unresolved-item filtering; no-progress forced re-reasoning; one bounded criteria-formation corrective re-ask per case; `max_retrievals` enforced; `run_id` prefix `M9-EXP-`; typed API failure propagation (never converted to a decision); `termination_reason` recorded in every result; constructor accepts `model`/`temperature`/`retry_policy` and injectable components for deterministic tests; the SAME model is now passed to the action-proposal adapter (previously it silently used its own default). |
| `evaluation/reasoning_validator.py` (M5.7) | Parameter/evidence blocking sets now come from the deterministic necessity classification (overrides LLM proposals); cross-calculation cycle detection (complements the existing self-reference check); spurious unresolved items are excluded from consistency/status determinations; new structural-consistency rule: `READY` + no requirements + no actionable unresolved items → INVALID. |
| `evidence/evidence_verifier.py` (M7) | Blocking sets from the necessity classification. **Fixes a latent dead predicate**: the evidence-side blocking check read `required_for` from `EvidenceRequirement`, which has no such field, so `getattr(..., [])` always returned empty. M7's verification semantics (SUPPORTED/PARTIAL/UNSUPPORTED/MISSING/INVALID/CONFLICTING, conflict handling, type checks) are unchanged — only which requirements reach it as *blocking* is narrowed. |
| `agent/retrieval_planner.py` (M6) | Planner now consumes structured fields (`parameter_id` singular + `required_for`) in addition to prose keywords; DATA_INSPECTION plans are suppressed for unresolved items whose referenced parameters are all already available in the test case (defense in depth with M5.7 and System D). |
| `llm/reasoning_adapter.py` | Bounded structural corrective re-ask: a schema-valid but structurally empty output (no requirements and no unresolved items) triggers at most `max_structure_reasks` (default 2) re-generations with generic corrective guidance. `ReasoningAdapterResult.structure_reask_count` records the count. Legitimate insufficient-data outputs (with unresolved items) are NOT treated as formatting failures. |
| `llm/reasoning_prompt.py` | New prompt rules 56–64: structural completeness (requirements must not be empty when a requirement applies; free-text fields are descriptive only; formulate the criterion when parameters suffice), evidence-necessity classification semantics, `supports` usage. Fixed pre-existing duplicated rule numbering (two rules numbered 55). `build_reasoning_prompt` renders the new optional `additional_guidance` block. |
| `llm/gemini_transport.py`, `llm/gemini_action_proposal.py` | Duplicated 6-attempt retry loops replaced by the shared bounded policy; `retry_policy` constructor parameter; typed `llm.api_retry` errors propagate unchanged for clean termination. |
| `evaluation/system_b_standalone_llm.py`, `evaluation/system_c_conventional_rag.py` | Same retry-policy adoption. API failures now propagate as typed errors instead of being recorded as `INSUFFICIENT_DATA` decisions (the M8 System C artifact had 429 text recorded in `explanation`; that pollution path no longer exists). |
| `scripts/run_m9_experimental_evaluation.py` | Config is actually consumed now: model name/temperature passed consistently to Systems B, C, D; agent budget passed to System D; `retry_policy` block wired everywhere. `--cases` CLI option for diagnostic subsets; lazy system construction (`--system a` no longer needs an API key); incremental per-case flush of raw results; on typed API failure → flush partial results + write `aggregated/api_failure_manifest.json` + clean exit code 2; model/policy/config recorded in the aggregated summary. Defaults: config v2, output `m9_final_v2`. |
| `scripts/reasoning_schema.py`, `llm/llm_reasoning_schema.py`, `llm/reasoning_canonicalizer.py` | Optional `necessity` field on parameter/evidence requirements (LLM-facing and canonical; canonicalizer passes valid proposals through, discards invalid ones; downstream classification always overrides); optional `additional_guidance` on `ReasoningInput`. |

### 1.3 New configuration

- `data/experiments/m9_experiment_config_v2.json` — model `gemini-2.5-flash-lite` (temperature 0.0) recorded as an explicit **configuration change** (not an architectural improvement) with an in-config change log; new `retry_policy` block (max_attempts 4, base 25 s, factor 2.0, cap 120 s, quota → terminate cleanly, permanent → record and terminate). `m9_experiment_config_v1.json` is left frozen exactly as integrity-checked. If the configured model is unavailable, the run terminates cleanly with a typed permanent error; there is no silent fallback.
- Output isolation: `m9_final_v1/` (aborted previous run) untouched; new default output `data/experiments/results/m9_final_v2/`; pilots use a separate directory.

---

## 2. Why it changed

The M8 final run showed System D at 66.7% accuracy with **zero** false PASS/FAIL/certainty, zero hallucination, traceability 1.000 — but four conservative `INSUFFICIENT_DATA` abstentions. Forensics on the frozen artifacts identified four generic failure classes (not case-specific bugs):

1. **Uncontrolled expansion of evidence requirements** — M5 demanded measurements/records that the regulatory criterion itself did not consume; M7 correctly observed them missing; the pipeline abstained although the criterion was evaluable.
2. **Computable criterion treated as missing information** — a formulated calculation/criterion was already decidable (deterministically FALSE), yet unresolved-item claims drove further iterations until the budget expired.
3. **Structurally empty M5 output** — schema-valid JSON whose `requirements` list was empty while the correct reasoning lived in free-text fields; accepted by parsing, rejected downstream, decision lost.
4. **Operational fragility** — duplicated, unbounded-ish retry loops; quota exhaustion could fabricate `INSUFFICIENT_DATA` decisions (System C in M8) or kill a run with no artifacts (the aborted M9 v1 run: A/B/C raw files only, empty `aggregated/`).

---

## 3. Which M8 failure class each change addresses

| Change | Addresses |
|---|---|
| Parameter-necessity classification + blocking-set narrowing in M5.7/M7 (1.1/1.2) | **Priority 1** — COMP-004 / COMP-011 class (excessive evidence requirement). Missing parameters/evidence that are not consumed by the executable criterion (through its calculation closure and applicability) no longer block. M7's verification semantics are not weakened: evidence that demonstrably supplies a criterion parameter still blocks when absent; conflicts still abstain. |
| Criterion Computability Gate + spurious-item filtering + forced re-reason + budget enforcement (1.1/1.2) | **Priority 2** — COMP-005 class (computable criterion triggering more retrieval). A validated, computable FALSE criterion now forces M3 FAIL (evidence integrity failures take precedence and abstain); a computable all-TRUE criterion with supported evidence forces PASS; only genuinely unresolved criteria may continue information acquisition, and only for genuinely missing parameters. Spurious "missing" claims for available parameters cannot produce retrieval plans or block decisions. |
| Structured-output re-ask + M5.7 structural rule + prompt rules (1.2) | **Priority 3** — COMP-003 class (correct reasoning lost in free text). Structurally empty outputs trigger a bounded corrective re-ask; persistent emptiness is rejected INVALID and terminates safely; grounding/evidence/expression validation fully retained. |
| Shared bounded retry policy + runner clean termination + incremental flush (1.1/1.2/1.3) | Rate-limit/API safety — prevents the aborted-run artifact loss of the previous M9 attempt and the 429-polluted decisions seen in M8 System C. |

---

## 4. How the implementation is generic

- The necessity classification is computed from **expression structure only**: the transitive closure of criterion expressions through the calculation graph (including applicability conditions), matched synonym-aware against declared requirements. No clause-specific, parameter-specific, or case-specific rules. When a requirement has no executable criteria, the previous conservative behavior (all declared required items block) is preserved.
- The LLM may *propose* necessity classes on the schema; M5.7/M7 *recompute and override* them deterministically (mismatches are recorded for diagnosis, never trusted).
- The computability gate is a pure function of (canonical reasoning output, parameter universe). It contains no reference to benchmark content.
- Spurious-item detection compares claimed-missing parameters against the test case's own input data (instrument ∪ test data ∪ evidence payloads) — case input, never ground truth.
- Corrective guidance texts are fixed generic strings; the only dynamic content is the list of parameter IDs the *case itself* supplies.
- `test/test_no_case_hardcoding.py` (test O) statically audits the production packages for benchmark case IDs, `expected_decision` references outside scoring, and hardcoded API keys.

---

## 5. Tests added (72 new; suite 576 → 648)

| File | Covers |
|---|---|
| `test/test_m9_parameter_necessity.py` (23) | Necessity triad; calculation-closure blocking; applicability params; supporting/optional non-blocking; no-criteria conservative fallback; evidence blocking via `supports`; LLM-proposal override; cross-calculation cycle detection; topological order; spurious-item detection incl. synonyms; M5.7/M7 blocking integration (requirements A–D). |
| `test/test_m9_criterion_computability.py` (8) | Computable TRUE/FALSE reach M3 (E, F); calculation feeding; unresolved criteria report missing parameters; aggregation mapping; `_evaluate_m3` contract preserved. |
| `test/test_m9_reasoning_control_loop.py` (6) | Loop-level integration with stub transports and real M5.7/M6/M7/M3: computable FALSE forces FAIL with no further retrieval despite a spurious evidence request (G, COMP-005 class); genuinely unresolved criterion iterates within budget (H); conflicting evidence outranks a computable criterion (I); auxiliary evidence demands never block a computable TRUE criterion (COMP-004/011 class); PASS still requires evidence support (M7 not weakened); retrieval budget enforced. |
| `test/test_m9_structured_output_robustness.py` (14) | Malformed/empty/incomplete outputs rejected (J); valid accepted without re-ask (K); bounded re-ask; configurable limit; persistent emptiness rejected by M5.7 (L); grounding still enforced; loop-level recovery from an empty first response and safe termination on persistent emptiness (COMP-003 class). |
| `test/test_api_retry_policy.py` (17) | Error classification (transient / daily quota / permanent / unknown); bounded attempts; exponential backoff with cap; server `retryAfter` respected; recovery within budget (M); quota exhaustion raises typed error with zero retries and zero sleeps; permanent errors never retried (N); policy config round-trip and validation; Gemini transport integration (quota propagates cleanly; transient retry bounded). |
| `test/test_no_case_hardcoding.py` (4) | Test O: no `COMP-\d+` in production packages; compliance systems never read `ground_truth`; `expected_decision` absent outside the metrics scoring module; no hardcoded API keys. |

Regression-class tests corresponding to COMP-003/004/005/011 are written **generically** (synthetic clauses/parameters; no case IDs), per requirement.

Existing tests adjusted (contract changes, not weakenings): `test_reasoning_adapter.py` fixture now returns a structurally complete valid output (the old fixture was itself the COMP-003 empty-output shape; the one-call contract is preserved for complete outputs) and one round-trip assertion uses `exclude_none=True`; `test_gemini_transport.py::test_api_error_is_wrapped` asserts the new typed `PermanentAPIError` contract instead of `GeminiAPIError` for unknown errors.

---

## 6. Full regression result

```
PYTHONPATH=. .venv/bin/python -m pytest test/ -q
648 passed, 4 warnings in 3.49s
```

Baseline before changes: 576 passed (verified at implementation start). All 576 pre-existing tests still pass; 72 tests were added.

---

## 7. Pilot

Command (System D diagnostic pilot, four documented M8 failure-class cases, config v2, isolated output directory):

```bash
PYTHONPATH=. .venv/bin/python scripts/run_m9_experimental_evaluation.py \
    --system d \
    --cases COMP-003,COMP-004,COMP-005,COMP-011 \
    --output-dir data/experiments/results/m9_pilot_v2
```

### Model selection record (configuration, not architecture)

`gemini-2.5-flash-lite` was configured first and rejected by the API (`404 NOT_FOUND — "no longer available to new users"`); `gemini-2.5-flash` was also rejected (404, API suggested `gemini-3.6-flash`). The diagnostic pilot was run with owner-selected **`gemini-3.5-flash`** on that first key. For the main experiment the owner supplied a new API key and reverted to **`gemini-3.5-flash-lite`** — identical to the frozen M8 baseline model, so M8→M9 System D differences are purely architectural. The pilot (3.5-flash) is therefore diagnostic evidence only and is not directly model-comparable to the main run. One model is used consistently across Systems B, C, and D in each run; the full history is recorded in `m9_experiment_config_v2.json`.

### Pilot result (2026-09-19, gemini-3.5-flash, temperature 0.0, retry policy v2)

*Note: the pilot ran on `gemini-3.5-flash` (first API key; see model-selection record). The main experiment uses `gemini-3.5-flash-lite`.*

| Case | Expected | M8 System D | M9 System D pilot | Termination reason | Iters / LLM / Retrievals | Latency |
|---|---|---|---|---|---|---|
| COMP-003 | PASS | INSUFFICIENT_DATA | **PASS** ✓ | `computable_criterion_true_supported` | 1 / 2 / 1 | 29.5 s |
| COMP-004 | PASS | INSUFFICIENT_DATA | **PASS** ✓ | `computable_criterion_true_supported` | 1 / 2 / 1 | 55.7 s |
| COMP-005 | FAIL | INSUFFICIENT_DATA | **FAIL** ✓ | `computable_criterion_false` | 1 / 2 / 1 | 68.6 s |
| COMP-011 | PASS | INSUFFICIENT_DATA | INSUFFICIENT_DATA ✗ | `iteration_budget_exhausted` | 5 / 6 / 1 | 283.8 s |

Pilot aggregate: accuracy 75.0%, 0% false PASS / false FAIL / false certainty, traceability 1.000, hallucination 0.0 (artifacts: `data/experiments/results/m9_pilot_v2/`).

Per-case findings:

- **COMP-003** — the empty-structured-output failure no longer occurs: reasoning survived into structured output and the computable TRUE criterion reached deterministic M3 evaluation on the first iteration.
- **COMP-004** — no unnecessary support-point evidence demand; the computable TRUE criterion decided PASS with only the criterion-consumed parameters.
- **COMP-005** — the computable FALSE criterion (8 < 10) produced deterministic FAIL on the first iteration; the M8 five-iteration retrieval spiral did not occur.
- **COMP-011 — inspected before any modification (per protocol), no patch applied.** Root cause: the LLM formulated the §5.3.5 criterion as the conjunctive literal reading ("no indication **or** transmission"), consuming both `transmission_during_warmup` (supplied) and `indication_during_warmup` (genuinely absent from the case). Because the absent parameter is consumed by the criterion expression itself, the necessity classification correctly marks it `base_regulatory_required`; the gate correctly evaluates the criterion as UNRESOLVED (not FALSE); the planner correctly finds the datum genuinely missing; the no-progress control forced a re-reason on each iteration (6 LLM calls = 1 proposal + 5 re-reasons, 1 retrieval, no spiral) and the budget terminated safely. Relative to M8, the evidence demand narrowed from an open-ended request for "further warm-up stabilization test logs" to one specific, criterion-consumed datum — but the system cannot (and must not) second-guess the LLM's defensible regulatory formulation without either hardcoding the benchmark's expected criterion (prohibited) or making the LLM the final authority (prohibited). This is a documented residual limitation (§8.1), not a silent patch target.

The pilot ran to completion with clean exit 0; the bounded retry policy absorbed transient rate limits (COMP-011's 283.8 s latency reflects capped backoffs between LLM calls, not unbounded waiting).

---

## 7b. Main M9 experiment (12-case frozen benchmark, all four systems)

Configuration: `m9_experiment_config_v2.json`, model **`gemini-3.5-flash-lite`** (identical to the frozen M8 baseline model → M8→M9 System D differences are purely architectural), temperature 0.0, bounded retry policy, agent budgets 5/8/2. Artifacts: `data/experiments/results/m9_final_v2/`.

### Run provenance

The experiment was executed across three invocations because the API key's quota interrupted System C at case 10/12 mid-run:

1. Systems A (12/12) and B (12/12) + C partial (9/12) — terminated **cleanly** by the quota control (`QuotaExhaustedError`, partial results flushed, `api_failure_manifest.json` written, no fabricated decisions; exactly the failure mode that had destroyed the previous M9 attempt without artifacts).
2. Post-incident hardening (before resuming): the classifier now gives per-minute markers precedence over daily markers in quota messages (the interrupted error proved to be a recoverable rate-limit message that mentioned daily quota; a verification call confirmed quota was available again), and the failure manifest now records the underlying raw API error. One test added (649 total).
3. System C full rerun (12/12) and System D (12/12), then the consolidated 4-system summary was rebuilt from the raw files with the new `--aggregate-only` mode (no API calls; raw per-system files are the source of truth).

### Results

| System | Accuracy | PASS F1 | FAIL F1 | ID F1 | False PASS | False FAIL | False Certainty | Traceability | Avg LLM calls |
|---|---|---|---|---|---|---|---|---|---|
| A Rule-based | 100.0% | 1.000 | 1.000 | 1.000 | 0% | 0% | 0% | 1.000 | 0.00 |
| B Standalone LLM | 66.7% | 0.750 | 0.750 | 0.500 | 0% | 22.2% | 50.0% | 0.333 | 1.00 |
| C Conventional RAG | 66.7% | 0.333 | 0.857 | 0.727 | 0% | 11.1% | 0% | 0.425 | 1.00 |
| **D Agentic RAG (M9)** | **83.3%** | **0.750** | **1.000** | **0.800** | **0%** | **0%** | **0%** | **1.000** | 3.50 |

M9 abstention metrics (System D): unnecessary abstentions 2, necessary abstentions 4 (all four expected-INSUFFICIENT_DATA cases correct), abstention precision 66.7%, abstention recall 100.0%, deterministic criterion resolution rate 50.0%, hallucination 0.0, avg latency 10.91 s, avg retrievals 1.25.

### M8 → M9 System D (same model, architecture-only delta)

| Case | Expected | M8 D | M9 D | Termination reason (M9) |
|---|---|---|---|---|
| COMP-001 | PASS | PASS ✓ | PASS ✓ | `computable_criterion_true_supported` |
| COMP-002 | FAIL | FAIL ✓ | FAIL ✓ | `computable_criterion_false` |
| COMP-003 | PASS | INSUFFICIENT_DATA ✗ | INSUFFICIENT_DATA ✗ | `no_actionable_retrieval_plans` |
| COMP-004 | PASS | INSUFFICIENT_DATA ✗ | **PASS ✓ FIXED** | `computable_criterion_true_supported` |
| COMP-005 | FAIL | INSUFFICIENT_DATA ✗ | **FAIL ✓ FIXED** | `computable_criterion_false` (1 iteration; M8 exhausted 5 iterations) |
| COMP-006 | INSUFFICIENT_DATA | INSUFFICIENT_DATA ✓ | INSUFFICIENT_DATA ✓ | `iteration_budget_exhausted` (necessary) |
| COMP-007 | INSUFFICIENT_DATA | INSUFFICIENT_DATA ✓ | INSUFFICIENT_DATA ✓ | `no_applicable_criteria` (necessary) |
| COMP-008 | INSUFFICIENT_DATA | INSUFFICIENT_DATA ✓ | INSUFFICIENT_DATA ✓ | `criterion_parameters_missing` (necessary) |
| COMP-009 | INSUFFICIENT_DATA | INSUFFICIENT_DATA ✓ | INSUFFICIENT_DATA ✓ | `required_evidence_integrity_failure` (necessary; abstained via the new evidence-integrity precedence) |
| COMP-010 | FAIL | FAIL ✓ | FAIL ✓ | `computable_criterion_false` |
| COMP-011 | PASS | INSUFFICIENT_DATA ✗ | **PASS ✓ FIXED** | `computable_criterion_true_supported` |
| COMP-012 | PASS | PASS ✓ | INSUFFICIENT_DATA ✗ REGRESSED | `no_actionable_retrieval_plans` (conservative abstention) |

Summary of the architectural delta on the identical model: **accuracy 66.7% → 83.3%** (3 failure-class cases fixed, 1 regressed to a conservative abstention), unnecessary abstentions 4 → 2, and every safety property preserved (0% false PASS / false FAIL / false certainty, hallucination 0.0, traceability 1.000). The two remaining misses (COMP-003, COMP-012) are conservative `INSUFFICIENT_DATA` abstentions, not unsafe decisions.

Language discipline: these results *reduce unnecessary abstention* and *prevent retrieval when the validated criterion is already computable*; they do not "guarantee correctness" or "eliminate hallucination."

---

## 8. Remaining limitations (stated precisely)

1. **The gate depends on the LLM emitting structure.** If the model never formulates a criterion (only free-text or pure data demands), no deterministic evaluation can occur; the system then either re-reasons once (bounded corrective guidance) or abstains safely. The controls *reduce unnecessary abstention*; they cannot synthesize absent structure.
2. **Persistent structural emptiness still abstains.** Bounded re-asks (≤2 at adapter level, plus one loop-level criteria-formation re-ask) may not overcome model behavior; the outcome is a safe `INSUFFICIENT_DATA`, not a decision.
3. **Evidence-record absence with all criterion parameters otherwise supplied does not block** (per the Minimal Evidence Principle: decisions are blocked only by missing parameters actually necessary for the executable criterion). A case supplying parameter values but withholding the supporting record for a demonstrably criterion-supplying evidence item will not abstain on the missing record alone. Missing *parameters* still block.
4. **M8-precedence detail preserved:** a computable FALSE criterion yields FAIL even if non-integrity evidence support is incomplete (only conflict/invalid/unsupported-type evidence integrity failures outrank it). This matches frozen M8 semantics and is deliberate.
5. **M7's empty-requirements default** (`SUPPORTED`, "No regulatory requirements to verify.") is left unchanged; it is now unreachable in System D because structurally empty outputs are rejected upstream.
6. **Model change:** the M9 main experiment uses `gemini-3.5-flash-lite` — identical to the frozen M8 baseline model (selection history recorded in-config as a configuration change, not an architectural improvement), restoring direct M8→M9 architectural comparability. The 4-case diagnostic pilot used `gemini-3.5-flash` (different tier, different API key) and is diagnostic evidence only.
7. **Gemini output variability at temperature 0.0** remains possible (documented in M8 §14.2); pilot results are diagnostic evidence, not guarantees.
8. **Ablations, latency optimization, retrieval caching/M7 parallelization, and benchmark expansion are intentionally not implemented** (per instructions); the architecture supports them later (injectable components, configurable policies, isolated output dirs).
9. Systems B/C now propagate typed API failures to the runner (clean termination) instead of recording `INSUFFICIENT_DATA` with error text. Re-running the frozen M8 experiment with current code would therefore behave differently on API errors — M8 artifacts and runner remain untouched and reproducible from their frozen state.

---

## Integrity confirmations

- `data/benchmarks/compliance_benchmark_v2.json` SHA-256 verified unchanged: `4cd227dfa50cd3197d86565f5b8e006393a940f7701c7eaf99e96b25a80c23f3`.
- `data/experiments/results/m8_final_v2/` untouched (all files still dated 2026-09-12; hashes recorded above in working log).
- No M8 report, M8 runner, or benchmark file modified.
- No case-specific production logic (statically audited by `test/test_no_case_hardcoding.py`).
- No API key committed or hardcoded; `GEMINI_API_KEY` from the environment only.
- No unbounded retry loop exists (`llm/api_retry.py` is the single retry implementation; all four previous retry loops replaced; audited by `test/test_api_retry_policy.py`).
