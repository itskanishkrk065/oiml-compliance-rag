# Metrology Compliance Reasoning Using Agentic RAG

**Regulatory compliance evaluation for non-automatic weighing instruments under OIML R 76-1:2006** — an evidence-grounded research system that combines RAG, structured LLM reasoning, agentic information acquisition, evidence verification, and deterministic evaluation to produce traceable **PASS / FAIL / INSUFFICIENT_DATA** decisions.

> **Design principle:** *the LLM interprets and plans; deterministic code computes and verifies.* A correct `INSUFFICIENT_DATA` is always preferred over an invented `PASS`. The model never decides numbers — M3, a three-valued deterministic evaluator, does.

---

## Table of contents

1. [What this project is](#1-what-this-project-is)
2. [Architecture](#2-architecture)
3. [Headline results](#3-headline-results)
4. [Quickstart](#4-quickstart)
5. [The web application](#5-the-web-application)
6. [Sample inputs (field-by-field)](#6-sample-inputs-field-by-field)
7. [Providers & API keys](#7-providers--api-keys)
8. [Database (Neon PostgreSQL)](#8-database-neon-postgresql)
9. [Command-line usage](#9-command-line-usage)
10. [Running the experiments](#10-running-the-experiments)
11. [Repository structure](#11-repository-structure)
12. [Testing](#12-testing)
13. [Key documents](#13-key-documents)
14. [Research-integrity rules](#14-research-integrity-rules)
15. [Troubleshooting](#15-troubleshooting)
16. [Known limitations](#16-known-limitations)

---

## 1. What this project is

Given a test case — an instrument specification, test measurements, and evidence records — the system determines compliance against OIML R 76-1:2006 by:

1. **Retrieving** regulatory context (hybrid lexical + semantic + structural retrieval over the complete regulation corpus),
2. **Reasoning** with an LLM under a strict structured-output contract (requirements, applicability, parameters, calculations, criteria, evidence),
3. **Validating** that reasoning deterministically (grounding, expression, dependency checks),
4. **Acquiring missing information agentically** (bounded retrieve → reason → re-check loop),
5. **Verifying evidence** deterministically (supported / missing / conflicting),
6. **Evaluating criteria** with a three-valued (TRUE / FALSE / UNRESOLVED) deterministic evaluator, and
7. Producing a **fully traceable decision** (decision → criterion → calculation → parameter → evidence → clause → corpus).

It was built as a controlled research experiment: four systems are compared on a frozen 12-case benchmark — **A** rule-based, **B** standalone LLM, **C** conventional RAG, **D** the proposed agentic RAG framework.

## 2. Architecture

```
OIML R 76-1:2006 PDF
        │  M1 document processing (509 structural clauses)
        ▼
M2 semantic model ──► M4 retrieval (1,483 units: lexical 0.35 + semantic 0.35
        │              + structural 0.30, relationship expansion)
        │                      ▼
        │              M6 agentic loop (bounded: 5 iterations / 8 retrievals;
        │                 LLM proposes actions, deterministic validator +
        │                 executor decide; computability gate stops retrieval
        │                 once a criterion is decidable)
        │                      ▼
        │              M5 LLM regulatory reasoning (strict JSON contract,
        │                 bounded corrective re-asks)
        │                      ▼
        │              M5.7 deterministic validation (grounding / expressions /
        │                 dependencies / structural completeness)
        │                      ▼
        │              M7 deterministic evidence verification
        ▼                      ▼
M3 deterministic evaluator (three-valued) ──► PASS / FAIL / INSUFFICIENT_DATA
                                              + full provenance trace
```

M9 added the reasoning controls documented in [`M9_IMPLEMENTATION_CHANGE_REPORT.md`](M9_IMPLEMENTATION_CHANGE_REPORT.md): the **criterion computability gate**, **parameter-necessity classification** (base_regulatory_required / supporting_evidence / optional_diagnostic), structured-output re-asks, and a bounded provider-neutral API retry policy.

## 3. Headline results

All on the frozen 12-case benchmark (v2), temperature 0.0. **0% false certainty, 0% false PASS, 0% false FAIL, hallucination 0.0, traceability 1.000 for System D in every experiment.**

| Experiment | Model | A | B | C | **D (agentic)** |
|---|---|---|---|---|---|
| M8 (frozen) | gemini-3.5-flash-lite | 100% | 66.7% | 58.3% | 66.7% |
| **M9 (frozen)** — same model, new controls | gemini-3.5-flash-lite | 100% | 66.7% | 66.7% | **83.3%** |
| Groq cross-provider | qwen3.8-27b | 100% | 33.3% | 33.3% | **58.3%** |

Component ablations (M9, same model): removing **M7 evidence verification** drops D to 50% **and introduces 14.3% false PASS / 25% false certainty** — the isolated safety mechanism. Removing the **computability gate** keeps accuracy but costs +72% latency and 5-iteration loops. Full analysis in [`M9_ABLATION_RESULTS.md`](M9_ABLATION_RESULTS.md).

## 4. Quickstart

```bash
# 1. Environment (Python 3.14; venv included in this checkout)
source .venv/bin/activate          # or use .venv/bin/python directly

# 2. Install dependencies (pinned)
pip install -r requirements.txt

# 3. Run the test suite (817 tests)
PYTHONPATH=. python -m pytest -q

# 4. Start the web application (offline mode works with no keys at all)
PYTHONPATH=. python webapp/backend.py
# → open http://127.0.0.1:8765
```

The **stub provider** runs the complete pipeline deterministically with no API key — perfect for demos and tests. For live LLM evaluation, see [§7](#7-providers--api-keys).

## 5. The web application

A single-page console (vanilla HTML/CSS/JS, no build step) served by a stdlib Python backend at `http://127.0.0.1:8765`.

| View | What it does |
|---|---|
| **Landing** | Public overview; sign in / create account |
| **Evaluate** | Build a case (query + instrument + test data + evidence), pick a provider, run the full pipeline; shows the decision, termination reason, applicable clauses, identified parameters, retrieved regulatory context, and verification-layer summary |
| **Case library** | Save / load / delete your cases (stored per account in the database) |
| **History** | Every evaluation archived with full results |
| **Benchmark** | Run the frozen 12-case benchmark (or any subset) as a background job with live per-case progress and full metrics (accuracy, confusion, false-PASS/FAIL/certainty, abstention precision/recall) |
| **Settings** | Manage your provider API keys (encrypted at rest; see §7) |

**Auth:** email + password (scrypt-hashed, 14-day httpOnly sessions). With a reachable database, accounts and data are cloud-persisted; without one, the app degrades to a local offline-guest mode.

**Themes:** light (warm paper) and dark (pitch black) via the toggle in the header.

## 6. Sample inputs (field-by-field)

In **Evaluate**, a case has four parts. Field names matter — the pipeline knows standard OIML parameter names and common synonyms (`Max`, `e`, `n`, `additive_tare` / `maximum_additive_tare_effect`, `applied_load` / `applied_load_per_support`, …).

### Example 1 — Eccentric loading test → PASS (the built-in demo case)

| Field | Value |
|---|---|
| **Query** | `Evaluate compliance for the eccentric loading test on a load receptor with more than 4 support points under OIML R 76-1:2006 clause 3.6.2.2.` |
| **Instrument** | `instrument_type` = `non_automatic_weighing_instrument` · `accuracy_class` = `III` · `Max` = `30` · `e` = `0.01` · `n` = `6` · `maximum_additive_tare_effect` = `0` |
| **Test data** | *(leave empty)* |
| **Evidence** | id `support_load_test_record` · type `test_record` · description `Support load test record` · data: `applied_load_per_support` = `6.0` |

**Why PASS:** §3.6.2.2 requires each support point to carry 1/(n−1) × (Max + tare) = (30 + 0)/5 = **6.0**. Applied 6.0 ≥ 6.0 → criterion TRUE → `PASS` (`computable_criterion_true_supported`).

### Example 2 — Under-applied load → FAIL

Same as Example 1, but evidence data: `applied_load_per_support` = `4.0`.
Required 6.0 > applied 4.0 → criterion FALSE → **deterministic FAIL** (`computable_criterion_false`) — the LLM cannot override this by requesting more evidence.

### Example 3 — Missing instrument parameter → INSUFFICIENT_DATA (safe abstention)

Same as Example 1 but **remove `n` from the instrument**. The criterion cannot compute (missing parameter is genuinely blocking) → **INSUFFICIENT_DATA** with the reason recorded. The system never guesses a value.

### Example 4 — Accuracy / MPE boundary test (clause 3.5.1)

| Field | Value |
|---|---|
| **Query** | `Evaluate compliance under clause 3.5.1 when the absolute observed error equals the maximum permissible error exactly.` |
| **Instrument** | `accuracy_class` = `III` · `Max` = `30` · `e` = `0.01` |
| **Test data** | `load` = `10.0` · `observed_error` = `0.01` · `MPE` = `0.01` |
| **Evidence** | id `boundary_test_record` · type `test_record` · description `Boundary load test record` · data: `load` = `10.0`, `observed_error` = `0.01` |

**Expected:** PASS — |0.01| ≤ 0.01 exactly at the boundary (clause 3.5.1 permits errors up to and including the MPE).

### Evidence types (enum)

`test_record` · `inspection` · `documentation` · `certificate` · `software_record` · `data_record` · `physical_examination` · `other`

### Reading the result

- **PASS / FAIL** — a validated criterion was deterministically evaluated (M3). The `termination_reason` says which path decided it.
- **INSUFFICIENT_DATA** — a *safe abstention*: something required was genuinely missing (parameter, evidence, or regulatory context). Nothing was guessed.
- The frozen benchmark's 12 cases can be loaded from the **example loader** dropdown — their expected decisions are only revealed after you evaluate.

## 7. Providers & API keys

| Provider | id | env var | notes |
|---|---|---|---|
| Offline stub | `stub` | — | deterministic, no key, complete pipeline |
| Groq | `groq` | `GROQ_API_KEY` | primary live provider (OpenAI-compatible) |
| Gemini | `gemini` | `GEMINI_API_KEY` | used by the frozen M8/M9 experiments |
| Cerebras | `cerebras` | `CEREBRAS_API_KEY` | OpenAI-compatible; account must be funded |

**Key resolution order (per request): your saved key in Settings → server environment variable → unavailable.** Saved keys are Fernet-encrypted before storage and are never returned in full or logged.

```bash
# start the server with a live provider key in the environment:
GROQ_API_KEY=gsk_... PYTHONPATH=. python webapp/backend.py
# …or sign in and save keys in the Settings tab (no restart needed)
```

## 8. Database (Neon PostgreSQL)

User accounts, sessions, saved cases, evaluation runs, and provider keys are stored in Neon Postgres (`psycopg` 3, SSL required).

```bash
# option A: environment variable
export NEON_DATABASE_URL='postgresql://…?sslmode=require'

# option B: a file (gitignored, perms 0600)
echo 'postgresql://…' > webapp/data/db_url.txt
```

Schema (`users`, `sessions`, `cases`, `runs`, `provider_keys`) is created automatically on first use. **If the database is unreachable the app degrades gracefully** to local-file storage (shown as "local" in the UI); authentication then becomes unavailable (offline-guest mode). The connection string is never committed or logged.

## 9. Command-line usage

```bash
# One case through the full pipeline (prints the traceable report)
PYTHONPATH=. python scripts/run_compliance_query.py --provider stub
PYTHONPATH=. python scripts/run_compliance_query.py --provider groq --model qwen/qwen3.8-27b
PYTHONPATH=. python scripts/run_compliance_query.py --provider groq --case my_case.json

# Rebuild the aggregated summary from existing raw results (no API calls)
PYTHONPATH=. python scripts/run_m9_experimental_evaluation.py --aggregate-only \
    --output-dir data/experiments/results/m9_groq_v1
```

## 10. Running the experiments

The frozen benchmark (`data/benchmarks/compliance_benchmark_v2.json`, SHA-256 `4cd227df…80c23f3`) and all frozen results (`m8_final_v2/`, `m9_final_v2/`, ablations, `m9_groq_v1/`) must never be modified — new runs go to new output directories.

```bash
# Full 4-system experiment (config-driven; see data/experiments/*.json)
PYTHONPATH=. GROQ_API_KEY=gsk_... python scripts/run_m9_experimental_evaluation.py \
    --system all --config data/experiments/m9_groq_v1.json \
    --output-dir data/experiments/results/<new-dir>

# Useful flags
--system a|b|c|d|all      # one system or all
--cases COMP-003,COMP-005 # diagnostic subset
--pilot                   # first 4 cases
--aggregate-only          # rebuild summary from raw files
```

Component ablations use the same runner with control-toggle configs (`m9_ablation_*.json`). API failures terminate cleanly: partial results are flushed per-case and a manifest is written — no fabricated decisions, ever.

## 11. Repository structure

```
agent/        M6 agentic workflow (state, actions, planner, executor)
data/         corpora, embeddings, frozen benchmarks + experiment results (immutable)
evaluation/   M3 evaluator, M5.7 validator, systems A–D, metrics, computability gate
evidence/     M7 evidence verification + parameter-necessity classification
llm/          provider-neutral adapters + Gemini / Cerebras / Groq transports, retry policy
retrieval/    M4 lexical / semantic / hybrid retrievers, relationship expansion
scripts/      experiment runners, corpus builders, CLI demo, thesis PDF generator
test/         817 tests (unit + integration + end-to-end + no-hardcoding audit)
webapp/       web console: stdlib backend + vanilla SPA (auth, Neon, API keys)
```

## 12. Testing

```bash
PYTHONPATH=. python -m pytest -q          # full suite: 817 passed
```

Notable suites: `test_m9_*` (reasoning controls, computability gate, ablations), `test_end_to_end_system.py` (18-test full-system battery incl. degenerate inputs), `test_cerebras_provider.py` / Groq tests (transport ladder, retry, sanitizers), `test_webapp_*` (backend, auth, keys), `test_no_case_hardcoding.py` (audits production code for benchmark leakage).

## 13. Key documents

| Document | Contents |
|---|---|
| [`PROJECT_MASTER_CONTEXT.md`](PROJECT_MASTER_CONTEXT.md) | Deep project-context handover (architecture rationale, invariants) |
| [`M8_FINAL_EXPERIMENT_REPORT.md`](M8_FINAL_EXPERIMENT_REPORT.md) | Frozen M8 baseline results + forensics |
| [`M9_IMPLEMENTATION_CHANGE_REPORT.md`](M9_IMPLEMENTATION_CHANGE_REPORT.md) | M9 reasoning controls: what/why/tests/pilot |
| [`M9_FINAL_INTEGRITY_FREEZE.md`](M9_FINAL_INTEGRITY_FREEZE.md) | Frozen-M9 verification (hashes, independent metric recomputation) |
| [`M9_ABLATION_RESULTS.md`](M9_ABLATION_RESULTS.md) | Component ablations + strong-model status |
| [`M9_POST_EXPERIMENT_ERROR_ANALYSIS.md`](M9_POST_EXPERIMENT_ERROR_ANALYSIS.md) | Root causes of remaining misses |
| [`GROQ_PROVIDER_INTEGRATION.md`](GROQ_PROVIDER_INTEGRATION.md) | Cross-provider record + findings |
| [`BENCHMARK_V3_DESIGN_PROPOSAL.md`](BENCHMARK_V3_DESIGN_PROPOSAL.md) | Planned 60-case benchmark (awaiting approval) |

## 14. Research-integrity rules

These are enforced by tests and by convention — do not break them:

- **Never** modify the frozen benchmark, frozen results, or M8 artifacts.
- **Never** add benchmark-case-specific logic (`if case_id == "COMP-003"`); `test_no_case_hardcoding.py` audits this.
- **Never** let the LLM be the numerical authority — M3 evaluates, M7 verifies, M5.7 validates.
- **Never** turn missing/conflicting evidence into PASS; **never** hard-code regulatory answers (e.g., the §3.6.2.2 formula) — LLM errors must remain visible so the architecture can catch them.
- Version artifacts (`v2`, `v3`, …) instead of overwriting.

## 15. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `Unknown endpoint: /api/…` in the browser | **Stale server process** — restart `webapp/backend.py` (check `/api/health` → `build` timestamp: an old build id = old code) |
| Provider 429 / quota errors | The bounded retry policy absorbs transient limits; daily per-model quotas terminate the run cleanly — switch provider/model or wait for reset |
| Groq `413 Request too large` (TPM) | Prompts are already compacted; pick a smaller model or wait a minute (sliding window) |
| `db_down: true`, "offline guest" | Database unreachable — check the URL (§8); the app still works locally |
| Provider shows unavailable | No key: save one in **Settings** (or export the env var and restart) |
| Slow first request | Corpus + embeddings load (~10 s) at startup |

## 16. Known limitations

- Reasoning quality is model-dependent (Gemini 3.5-flash-lite: 83.3%; qwen3.8-27b: 58.3% on System D) — the architecture amplifies model capability; it does not substitute for it.
- The computability gate requires the LLM to emit structured criteria; when a model returns only prose/unstructured output, the system abstains safely after bounded corrective re-asks.
- Criterion-operator ambiguity (e.g., `eq` vs `gte` readings of §3.6.2.2) is resolved by the LLM's formulation; the frozen benchmark cannot distinguish them (documented in `M9_POST_EXPERIMENT_ERROR_ANALYSIS.md` §7).
- Evidence-record absence alone (with all criterion parameters otherwise supplied) does not block a decision — per the Minimal Evidence Principle, only missing *parameters necessary for the executable criterion* block.
- 12-case benchmark: differences of 1–2 cases are within run-to-run variance; benchmark v3 (60 cases) is proposed for statistical significance.
- Ablation flags and the v2 corpus default to frozen behavior; ablation runs are separate versioned experiments.

---

*Research system — OIML R 76-1:2006 compliance reasoning. Frozen primary results: Gemini-based M9 (`data/experiments/results/m9_final_v2/`). Test suite: 817 passing.*
