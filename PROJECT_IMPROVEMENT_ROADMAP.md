# PROJECT IMPROVEMENT ROADMAP — Metrology Compliance Reasoning Using Agentic RAG

Date: 2026-09-20
Status: DEFINITIVE — supersedes no frozen document; complements `PROJECT_MASTER_CONTEXT.md` (§95–97 "what's active / what comes next / what NOT to do"), `BENCHMARK_V3_DESIGN_PROPOSAL.md`, and §5 of `M9_POST_EXPERIMENT_ERROR_ANALYSIS.md` (candidate M10 controls).
Scope: every improvement a competent developer needs to continue this project to completion — retrieval (M4), reasoning (M5/5.7), agent (M6), evidence (M7), evaluation (M3), benchmarking, providers, webapp, infrastructure, and thesis artifacts.

**Reading rules for this document.** Every "Current state" claim cites a file path (repo-relative) or a frozen artifact. Numbers recomputed for this roadmap from raw JSON artifacts are marked *(recomputed)*. Every improvement is designed to be executable without asking questions: it names files, functions, validation, and expected impact. Estimates are labeled *estimate*; where a number is unknown, the item states exactly what to measure and how.

**Non-negotiable integrity constraints (from `README.md` §14, `PROJECT_MASTER_CONTEXT.md` §97, `test/test_no_case_hardcoding.py`):**
- Never modify frozen benchmarks, frozen results (`m8_final_v2/`, `m9_final_v2/`, `m9_ablation_*_v1/`, `m9_groq_v1/`, `m9_v2corpus_v1/`), or M8 artifacts. New work → new versioned output directories.
- Never add case-specific logic (`if case_id == "COMP-003"`); the static audit `test/test_no_case_hardcoding.py` must be extended, not bypassed.
- The LLM never decides numbers: M3 evaluates, M7 verifies, M5.7 validates.
- Never turn missing/conflicting evidence into PASS; never hard-code regulatory answers (the §3.6.2.2 formula must remain LLM-extracted).
- Version artifacts (`v2`, `v3`, …) instead of overwriting. Frozen retrieval weights (0.35/0.35/0.30) and the frozen 40-query gold remain the reported baseline; improvements are measured as deltas against them in *new* artifact files.

---

## 1. Executive summary

### 1.1 Where the project stands (measured)

| Property | Value | Source |
|---|---|---|
| Frozen benchmark | 12 cases, 5 PASS / 3 FAIL / 4 INSUFFICIENT_DATA, SHA-256 `4cd227df…80c23f3` | `data/benchmarks/compliance_benchmark_v2.json`; `M8_FINAL_EXPERIMENT_REPORT.md` §3 |
| M9 headline (gemini-3.5-flash-lite, temp 0.0) | A 100% · B 66.7% · C 66.7% · **D 83.3%**, 0% false PASS/FAIL/certainty, hallucination 0.0, traceability 1.000 | `M9_IMPLEMENTATION_CHANGE_REPORT.md` §7b |
| Remaining D misses | 2/12, both structure-emission abstentions (`no_actionable_retrieval_plans` on COMP-003/COMP-012) | `M9_POST_EXPERIMENT_ERROR_ANALYSIS.md` §1–2 |
| M7 ablation (safety-critical) | M7 off → D 50%, **false PASS 14.3%, false certainty 25%** | `M9_ABLATION_RESULTS.md` §1, §3 |
| Gate ablation | A1 off → same accuracy, latency +72% (10.9 s → 18.8 s), LLM calls +26% | `M9_ABLATION_RESULTS.md` §3 |
| Cross-provider (Groq qwen3.8-27b) | A 100% · B 33.3% · C 33.3% · **D 58.3%**; B/C resolution rate 0.0% | `GROQ_PROVIDER_INTEGRATION.md` §3 |
| Retrieval (frozen 40-query gold) | Hybrid: R@1 0.2750, R@3 0.5750, R@5 0.5958, R@10 0.6458, MRR 0.4540 | `PROJECT_MASTER_CONTEXT.md` §20; `data/benchmarks/hybrid_baseline_results_v1.json` |
| Retrieval pathology | Hybrid **worse than pure semantic at R@10** (0.6458 vs 0.6750); 5 of 16 query types have R@10 = 0.000 | *(recomputed)* from `data/benchmarks/hybrid_baseline_results_v1.json` |
| Tests | 854 collected | *(recomputed)* `PYTHONPATH=. .venv/bin/python -m pytest test/ --collect-only -q` |

### 1.2 Top 10 improvements (ranked by impact ÷ effort)

| # | ID | Improvement | Effort | Priority | Why it is first |
|---|---|---|---|---|---|
| 1 | **BM-1** | Author + freeze + run **benchmark v3 (60 cases)** per `BENCHMARK_V3_DESIGN_PROPOSAL.md` | M | P0 | Every accuracy claim is currently n=12 (McNemar p ≈ 0.63 for M8→M9; `BENCHMARK_V3_DESIGN_PROPOSAL.md` §1). Without v3 nothing downstream is statistically defensible. |
| 2 | **R-1** | Add a **cross-encoder reranker** stage to M4 (local, no API) | S | P0 | Cheapest large retrieval win. R@1 0.2750 and MRR 0.4540 are ranked by a weighted-fusion proxy score with no query–document interaction model (`retrieval/hybrid_retriever.py:678–717`). |
| 3 | **R-9** | **Retrieval dev/test protocol**: author `retrieval_gold_v2.json` (40 dev + 40 held-out test queries) *before* any tuning | S | P0 | The frozen methodology explicitly states "No benchmark tuning. Hybrid weights… fixed before benchmark evaluation" (`data/benchmarks/hybrid_baseline_results_v1.json` → methodology). Tuning on gold v1 would invalidate the baseline comparison. |
| 4 | **BM-4** | **Multi-seed run protocol + McNemar/bootstrap significance testing** in the aggregation script | S | P0 | Temperature-0.0 run variance already flipped cases across runs (`M9_ABLATION_RESULTS.md` §3, `M8_FINAL_EXPERIMENT_REPORT.md` §14.2). All future comparisons need seeds + paired tests. |
| 5 | **R-4** | Upgrade the **semantic embedding model** (MiniLM-L6-v2 384-d → bge/e5 small-base class, local) | S | P0 | Semantic is already the best single channel (R@10 0.6750 > hybrid 0.6458). A stronger encoder lifts both the semantic channel and the hybrid ceiling. |
| 6 | **M5-1** | **M10 structure-emission controls** (extend structural re-ask to "requirements-empty with unplannable unresolved items" + planner HYBRID_SEARCH fallback) — already designed in `M9_POST_EXPERIMENT_ERROR_ANALYSIS.md` §5 | S | P0 | Targets the *only* remaining Gemini failure class (2/12) and the dominant Groq failure class (5× `no_actionable_retrieval_plans` + 2× `reasoning_generation_error` of 12; *(recomputed)* from `data/experiments/results/m9_groq_v1/raw/system_d_agentic_rag_results.json`). |
| 7 | **M5-2** | **Criterion-operator convention** (encode eq/gte semantics in schema + prompt; over-applied trap cases in v3) | S | P1 | The `eq` vs `gte` reading of §3.6.2.2 is invisible to benchmark v2 (`M9_POST_EXPERIMENT_ERROR_ANALYSIS.md` §7) and produced a live FAIL on a compliant over-applied load. |
| 8 | **VAL-1** | **M3 unit-awareness** (kg/g/mg conversion table, interval arithmetic for MPE bands) | M | P1 | `evaluation/evaluator.py:510–552` raises "Incompatible units" on `kg` vs `g` instead of converting; MPE Table 6 band boundaries need intervals. |
| 9 | **AG-1** | **M6 planner upgrades**: query synthesis from structured parameters, learned/statistical strategy selection, confidence-based stopping | M | P1 | Planner routing is keyword-based with a fixed strategy priority (`agent/retrieval_planner.py:146,156,1540`; `PROJECT_MASTER_CONTEXT.md` §43 "This may later be improved experimentally"). |
| 10 | **WA-1 + INF-1** | **Webapp run-detail depth** (persist full System D trace) + **CI (GitHub Actions)** + deployment hardening | M | P2 | `evaluation/system_d_agentic_rag.py:641–654` returns a slim dict — the webapp cannot show what the agent did; no `.github/` exists, so the 854-test suite runs only locally. |

### 1.3 Dependency graph (text form)

```
INF-1 CI ──────────────────────────────────────────────┐ (protects everything)
R-9 gold v2 (dev/test split) ──► R-1 reranker ─────────┤
        │                     ──► R-2 BM25            ├──► R-8 hybrid v2 config ──► corpus v3 + M9-style
        │                     ──► R-4 embeddings ─────┘         retrieval experiment (new output dir)
        │                     ──► R-3 weights/K sweep
        │
M5-1 M10 structure controls ──► M5-3 few-shot / M5-4 self-consistency (measure on top)
M5-2 operator convention ─────► BM-1 v3 trap cases (needs convention decision BEFORE authoring)
VAL-1 unit-awareness ─────────► BM-1 v3 unit-variant cases (kg/g traps need M3 to convert)
        │
BM-1 benchmark v3 (author + freeze) ──► BM-2 per-error-class metrics ──► BM-3 McNemar/bootstrap
        │                                     ▲
BM-4 multi-seed protocol ─────────────────────┘
        │
PR-1 provider matrix runs (Gemini M9/M10 + Groq + strong-model resume)
        │
AG-1..AG-4 M6 planner upgrades ──► AG-2 ablation on v3
EV-1..EV-3 M7 evidence graph ─────► EV-2 conflict-policy ablation
WA-1 trace capture/persistence ──► WA-2 history ──► WA-4 export ──► WA-5 streaming ──► WA-6 deployment
TH-1..TH-4 thesis artifacts (consume ALL of the above; regenerate last)
```

Hard ordering constraints:
1. **R-9 before R-1/R-2/R-3/R-4 evaluation** — otherwise improvements are tuned on the test set.
2. **M5-2 + VAL-1 decisions before BM-1 authoring freezes** — the v3 ground truth must state the operator convention explicitly (`BENCHMARK_V3_DESIGN_PROPOSAL.md` §3 already includes 4 operator-trap cases), and unit-variant cases require M3 conversion semantics to exist so ground truth is recomputable.
3. **M5-1 (M10) lands before the primary v3 runs** — v3 should record frozen-M9 *and* M10 behavior as two versioned configs; running v3 only after M10 loses the M9-vs-M10 paired comparison the benchmark powers.
4. **TH-1 regeneration strictly last** — the results chapter (`Chapter_X_Results_and_Discussion.pdf`, `scripts/generate_thesis_chapter_pdf.py`) must ingest only frozen artifacts.

### 1.4 Suggested execution order

| Phase | Weeks (indicative) | Items | Gate to exit phase |
|---|---|---|---|
| 0 — protect | 1 | INF-1 CI, INF-2 pre-commit, INF-3 hash manifest of frozen artifacts | CI green on 854 tests; manifest committed |
| 1 — measure honestly | 1–2 | R-9 gold v2 authoring; BM-4 multi-seed + stats scripts; BM-2 per-class metrics | gold v2 frozen; `scripts/stats_significance.py` produces McNemar + bootstrap on existing raw results |
| 2 — retrieval offline (no API cost) | 2–3 | R-1 reranker, R-2 BM25, R-3 weights, R-4 embeddings, R-5 structural scoring, R-6 adaptive K, R-7 RRF | A "hybrid v2" config beats frozen hybrid on the held-out 40 queries by ≥ +0.05 R@10; results written to `data/benchmarks/hybrid_v2_results_*.json` |
| 3 — reasoning (M10) | 2 | M5-1 structure controls, M5-2 operator convention, M5-3 exemplars, M5-5 model guidance | M10 config beats/equals M9 on the 12-case v2 benchmark in a versioned run (`m10_v1/`); no safety regressions |
| 4 — benchmark v3 | 3–4 | BM-1 authoring + validation + freeze; VAL-1 unit-awareness first | v3 frozen with SHA-256 manifest; System A recompute pass 60/60 |
| 5 — definitive experiments | 2–3 | v3 runs: frozen M9-D, M10-D, ablations A1–A3, B/C baselines, Groq provider, strong-model resume (PR-1) | aggregated v3 artifacts + significance table |
| 6 — agent & evidence depth | 3 | AG-1..AG-4, EV-1..EV-3 | ablations on v3 show each mechanism's marginal effect |
| 7 — product & thesis | 3 | WA-1..WA-6, TH-1..TH-4, INF-4..INF-6 | deployed console; thesis package regenerated from frozen artifacts |

---

## 2. M4 / RAG retrieval accuracy (deepest section)

### 2.0 Frozen baseline (all numbers from `data/benchmarks/hybrid_baseline_results_v1.json` and `PROJECT_MASTER_CONTEXT.md` §20; 40 gold queries in `data/benchmarks/retrieval_gold_v1.json` — 16 query types: conditional 10, direct 4, behavioral 4, numerical 3, cross_clause 3, evidence 3, test_standard 2, software 2, data 2, and 1 each of paraphrase/family/procedure/classification/environmental_test/exception/state_transition; difficulty: medium 25, hard 8, easy 7 *(recomputed)*)

| Method | R@1 | R@3 | R@5 | R@10 | MRR | direct MRR |
|---|---|---|---|---|---|---|
| Lexical (hand-rolled TF-IDF, `retrieval/lexical_retriever.py`) | 0.2500 | 0.3875 | 0.5500 | 0.6458 | 0.4018 | 0.3424 |
| Semantic (MiniLM-L6-v2, brute-force cosine, `retrieval/semantic_retriever.py`) | 0.2875 | 0.4625 | 0.5875 | **0.6750** | 0.4313 | 0.3854 |
| Hybrid (0.35/0.35/0.30, candidate_k=50, anchor_k=5, `retrieval/hybrid_retriever.py`) | 0.2750 | **0.5750** | 0.5958 | 0.6458 | **0.4540** | 0.3998 |
| Hybrid + 1-hop relationship expansion (`retrieval/relationship_expander.py`, `relationship_expansion_results_v1.json`) | 0.3000 | 0.6250 | **0.6708** | 0.6458 | 0.4586–0.4606 | — |

Per-type failure pockets, hybrid R@10 *(recomputed from `hybrid_baseline_results_v1.json` → results.hybrid.by_query_type)*:
- **Zero recall at every K**: `classification` (1 query), `exception` (1), `family` (1), `procedure` (1), `state_transition` (1) → 5/40 = 12.5% of queries get nothing.
- **Severely degraded**: `cross_clause` R@10 = 0.2778 (3 queries).
- **Strong types** (R@10 ≥ 1.0): evidence, software, paraphrase, test_standard, behavioral(lexical only).
- Relationship expansion never degrades any query (improved 3 / unchanged 37 / degraded 0 at K=5 *(recomputed from `relationship_expansion_results_v1.json` → results.5.aggregate*)) but adds nothing at K=10.

Diagnosis driving the whole section:
1. **Ranking quality is the bottleneck, not candidate coverage**: hybrid R@10 (0.6458) < semantic R@10 (0.6750) while hybrid R@3 (0.5750) ≫ semantic R@3 (0.4625) — the fusion re-ranks the top-3 well but pollutes depths 5–10 with structurally-adjacent-but-irrelevant units (structural weight 0.30 with same-section score 0.95, `retrieval/hybrid_retriever.py:350–437`).
2. **No reranker exists**: `HybridRetriever.retrieve()` (`retrieval/hybrid_retriever.py:723–850`) goes straight from weighted fusion to deterministic sort. No query–document cross-attention anywhere in M4.
3. **Score calibration is per-query min-max** (`_min_max_normalize`, `retrieval/hybrid_retriever.py:443–472`) — scores are not comparable across queries, so downstream thresholds/K adaptation have no stable meaning.
4. **The lexical channel is a homemade TF-IDF**, not BM25 (`retrieval/lexical_retriever.py:134–341`: tokenize → term counts → tf-idf vector → cosine); clause numbers like "3.6.2.2" and metrology terms are not phrase-indexed.
5. **40 queries is a small, unsplit gold set** — any tuning on it is self-contamination (the frozen run explicitly avoided tuning; future tuning must not).

---

### R-1. Cross-encoder reranking stage

- **Current state:** `retrieval/hybrid_retriever.py` fuses three channel scores and sorts; no reranker (verified by reading the full `retrieve()` path, lines 723–850). Hybrid R@1 = 0.2750, MRR = 0.4540, Precision@1 = 0.3250 (`PROJECT_MASTER_CONTEXT.md` §20).
- **Gap:** The first retrieved unit is a required target only 27.5% of the time; M5 receives mostly-unranked context in its top-10. Cross-encoder rerankers typically convert strong candidate recall (R@50 here is unmeasured but candidate_k=50 union recall is plausibly ≥ 0.85 — measure it, see R-10) into much better top-1/top-3 precision.
- **Improvement:** Insert a deterministic local cross-encoder between fusion and top-k cut: `hybrid.retrieve(query, top_k=10, rerank_depth=25)` → take top-25 fused candidates → score `(query, unit.retrieval_text)` pairs with a local model → reorder. Model candidates (all local, no API): `cross-encoder/ms-marco-MiniLM-L-6-v2` (fast, 22M params), `BAAI/bge-reranker-base` (stronger, multilingual; regulation text is English), `mixedbread-ai/mxbai-rerank-xsmall-m1-v1`. Determinism: eval mode, CPU, float32, fixed batch order.
- **Implementation sketch:**
  - New `retrieval/reranker.py`: `class CrossEncoderReranker` with `__init__(model_name, device="cpu")`, `rerank(query: str, results: list[HybridResult], depth: int) -> list[HybridResult]` producing `RerankedHybridResult(HybridResult)` with `rerank_score: float` and `original_rank: int`.
  - `retrieval/hybrid_retriever.py`: optional `reranker=None` constructor arg (keeps frozen default behavior when absent); in `retrieve()`, after `ranked = sorted(...)`, if `reranker and len(ranked) > top_k`: rerank top `min(rerank_depth, len(ranked))`.
  - New `scripts/evaluate_reranking.py` modeled on `scripts/evaluate_hybrid_baseline.py`, writing `data/benchmarks/reranker_results_v1.json` (frozen-format clone of `hybrid_baseline_results_v1.json`).
  - Cache: load model once at module singleton (corpus load already takes ~10 s at startup, `README.md` §15; reranker adds ~1–2 s one-time and ~50–150 ms/query for 25 pairs on CPU — *measure*).
- **Validation:** gold v2 held-out split (R-9); metrics identical to frozen protocol (Recall@{1,3,5,10}, Precision@k, MRR, direct MRR via `evaluation/retrieval_metrics.py`); plus new Recall@25 (candidate ceiling). Unit tests in `test/test_reranker.py` (determinism: same input → byte-identical ranking; depth boundary; absent-model fallback = identity).
- **Expected impact:** *estimate* MRR 0.454 → 0.55–0.62, R@1 0.275 → 0.40–0.50, Precision@1 0.325 → 0.45+ (ms-marco-class rerankers on small-domain corpora typically gain 10–20 MRR points over score-fusion baselines). Downstream: better top-3 context improves System C and the M6 first retrieval; measure via a versioned v2-benchmark run.
- **Effort / Priority:** S / P0.
- **Dependencies / Risks:** requires R-9 (honest eval split). Risk: reranker may not understand clause-number-heavy queries — mitigate by including `clause_id` in the rerank input text (`f"{clause_id} | {retrieval_text}"`). Keep the reranker OUT of the frozen-default path so frozen M9 reproduction is unchanged; enable via config for new experiments.

### R-2. Replace TF-IDF with BM25 (Okapi) in the lexical channel

- **Current state:** `retrieval/lexical_retriever.py` implements token counting + tf-idf cosine (`_build_index` line 205, `_tf_idf_vector` line 260, `_cosine_similarity` line 318) with a stopword list and hyphen retention (line 174–199). Lexical R@10 = 0.6458, MRR 0.4018.
- **Gap:** TF-IDF cosine under-weights rare high-signal tokens (clause numbers, "eccentricity", "tare") and has no document-length saturation. BM25's k1/b saturation + length normalization is the standard lexical fix and is trivially deterministic. Also: exact clause-ID strings ("3.6.2.2") should be a field-preserving match channel (a query naming a clause should retrieve that clause first — currently `direct` type R@1 is only 0.25 hybrid).
- **Improvement:** In-house Okapi BM25 (≈60 lines, no new dependency — consistent with the no-vector-DB ethos documented in `retrieval/hybrid_retriever.py:38–45`), plus a clause-ID exact-match boost: units whose `clause_id`/`section_context` string appears in the query get a bounded additive bonus (e.g., +2.0 before normalization).
- **Implementation sketch:**
  - `retrieval/lexical_retriever.py`: keep class name and `LexicalResult` contract; replace `_tf_idf_vector`/`_cosine_similarity` internals with `k1=1.2, b=0.75` BM25 scoring over the same token stream; add `avgdl` precomputation in `_build_index`. Add a `LexicalRetrieverV2` subclass or `mode: Literal["tfidf","bm25"]` constructor param (default `tfidf` = frozen).
  - The hybrid retriever consumes the same interface — zero changes elsewhere; `evaluation/system_c_conventional_rag.py` and the M6 executor keep working.
- **Validation:** gold v2 dev split for k1/b selection (grid k1 ∈ {0.9, 1.2, 1.5}, b ∈ {0.4, 0.75, 1.0}); report held-out delta; extend `test/test_lexical_retriever.py` with BM25 reference vectors computed by hand for 3 toy docs.
- **Expected impact:** *estimate* lexical R@10 0.6458 → 0.68–0.72; hybrid R@1/R@3 +0.02–0.04 via a better lexical prior. Clause-ID boost should push `direct` type R@1 from 0.25 toward 0.75+.
- **Effort / Priority:** S / P1.
- **Dependencies / Risks:** none functional; keep frozen TF-IDF results untouched (new artifact file). Risk: hybrid weights were tuned against TF-IDF score distributions — re-run R-3 sweep after.

### R-3. Hybrid weight / K / normalization sweep with gold-driven ablation

- **Current state:** weights 0.35/0.35/0.30, candidate_k=50, anchor_k=5 "fixed before benchmark evaluation" (`data/benchmarks/hybrid_baseline_results_v1.json` → methodology.tuning). Normalization is per-query min–max within the candidate set (`retrieval/hybrid_retriever.py:443–472`), which makes lexical_normalized/semantic_normalized range-dependent on candidate composition.
- **Gap:** (a) weights never validated; (b) min–max lets one outlier compress everyone else to ~0; (c) hybrid@10 < semantic@10 shows structural weight 0.30 with 0.95 same-section scores overshoots at depth. The structural channel's four hardcoded strengths (0.95/0.90/0.70/0.55, `hybrid_retriever.py:350–437`) were also never tuned.
- **Improvement:** Offline sweep on the gold v2 **dev** split only: weights grid (α,β,γ over {0.0,0.1,…,1.0}² summing to 1), candidate_k ∈ {30,50,80,100}, anchor_k ∈ {3,5,8}, structural strengths (same-section ∈ {0.6..0.95}), and normalization ∈ {minmax, zscore, rank-based (RRF-style), raw}. Select by dev MRR + R@10; freeze; report once on held-out test.
- **Implementation sketch:**
  - New `scripts/tune_hybrid_v2.py`: loads gold v2 dev split, constructs `HybridRetriever` per config (constructor already parameterized, `hybrid_retriever.py:160–170`), evaluates via `evaluation/retrieval_metrics.py`, writes `data/experiments/retrieval_tuning_v1.json` (full grid + chosen config + dev/test split provenance).
  - Add rank-based normalization option to `_calculate_final_scores` (`hybrid_retriever.py:678–717`): `norm = 1 - rank/(n+1)` per channel — immune to score-scale artifacts.
  - Config plumbing: `data/experiments/m9_*` configs already carry a `retrieval` block (`m9_v2corpus_v1.json` shows the pattern) — add `weights`, `candidate_k`, `anchor_k`, `normalization`, `reranker` keys read by the system construction path in `scripts/run_m9_experimental_evaluation.py`.
- **Validation:** held-out gold v2 test metrics vs frozen hybrid; McNemar-style per-query sign test (40 paired queries) for "does the new config beat frozen on more queries than it loses?" — report wins/losses/ties.
- **Expected impact:** *estimate* hybrid R@10 0.6458 → 0.70–0.75 (closing the semantic gap is nearly free: γ→0.20 plus rank normalization); MRR 0.454 → 0.48+.
- **Effort / Priority:** S / P0 (script) — the sweep itself is CPU-only.
- **Dependencies / Risks:** strictly after R-9. Risk: overfitting 40 dev queries — keep the search space small and prefer configs that win on ≥ 3 metrics; document every tried configuration.

### R-4. Embedding-model upgrade for the semantic channel

- **Current state:** `retrieval/semantic_retriever.py` pins `sentence-transformers/all-MiniLM-L6-v2` (384-d, brute-force cosine, `DEFAULT_MODEL_NAME` line 25); frozen embeddings at `data/embeddings/semantic_all-MiniLM-L6-v2_v1.npz` (v1, 1473 units) and `_v2.npz` (1483 units). Semantic R@10 = 0.6750 is the best single channel.
- **Gap:** MiniLM-L6-v2 is a 2019-architecture 22M model; modern small encoders (bge-small/base, e5-small/base, gte-small, Snowflake-arctic-embed-s) materially outperform it on retrieval benchmarks with the same local/no-API constraint. The corpus is tiny (1,483 units), so even a 109M-param base model stays brute-force fast (~1.5 M matrix multiply per query — negligible).
- **Improvement:** Swap-in candidates, in priority order: `BAAI/bge-small-en-v1.5` (384-d, drop-in), `intfloat/e5-small-v2` (needs "query: "/"passage: " prefixes — implement in the retriever), `BAAI/bge-base-en-v1.5` (768-d, stronger). Regenerate embeddings to `data/embeddings/semantic_<model>_v3.npz` keyed to `retrieval_units_v2.json`.
- **Implementation sketch:**
  - `retrieval/semantic_retriever.py`: `model_name` param already exists via `DEFAULT_MODEL_NAME`; add `query_prefix`/`passage_prefix` support (e5-style); relax `EXPECTED_EMBEDDING_DIMENSION` to a per-model recorded value with a validation check.
  - New `scripts/build_embeddings_v3.py` (clone of the v2 builder logic used to produce the existing `.npz` files): writes npz with metadata block `{model, units_file, units_sha256, dim, row_for_retrieval_id}`.
  - Extend `scripts/evaluate_semantic_baseline.py` with `--model` flag; write `data/benchmarks/semantic_model_comparison_v1.json`.
- **Validation:** gold v2 held-out; also re-run hybrid with new semantic channel (R-3 weights may shift). Determinism tests: same text → same embedding (bitwise, CPU, eval mode) in `test/test_semantic_retriever.py`.
- **Expected impact:** *estimate* semantic R@10 0.675 → 0.75–0.82; hybrid R@10 ceiling moves with it (bge-small gains ~+5–10 points over MiniLM-L6 on BEIR-style sets; verify on gold v2 — this corpus's regulatory register may respond differently).
- **Effort / Priority:** S / P0.
- **Dependencies / Risks:** R-9 for honest eval. Frozen experiments keep MiniLM embeddings — never overwrite `_v1/_v2.npz`. Risk: model download (~100–400 MB) at first run; commit the model to a gitignored `data/models/` cache dir or document the download step.

### R-5. Structural-scoring improvements (targeted at cross-clause & table units)

- **Current state:** structural score = best of {same-section 0.95, parent/child 0.90, shared parent 0.70, shared ancestor 0.55} vs anchors (`retrieval/hybrid_retriever.py:350–437`); anchors = top-5 lexical + top-5 semantic results (line 547–573). Corpus-wide eligibility means *every* unit gets a structural score (line 579–614), so a same-section neighbor of a top-5 anchor can outrank a lexically/semantically perfect match — the mechanism behind hybrid@10 < semantic@10.
- **Gap:** (a) No cross-reference relationships: §3.5.1 ↔ Table 6, §3.6.2.2 ↔ §3.6.1, §5.3.5 — yet `cross_clause` R@10 = 0.2778 and `relationship_expansion_results_v1.json` methodology lists `cross_reference_expansion: false` (explicitly not done). (b) Table units (69 of 1,473; MPE Table 6 is decision-critical for clause 3.5.1) have no special linkage to the clauses that consume them. (c) Structural score ignores anchor *rank* — the 5th semantic anchor contributes as much as the 1st.
- **Improvement:** (1) Extract cross-references from `data/knowledge_base/r76_structure.json` (clause text already contains "see 3.5.1"/"Table 6" markers — parse once, store as a new relationship type `cross_reference` in retrieval-unit `relationships`); (2) add relationship type `table_consumer` linking each table unit to clauses citing it; (3) make structural score anchor-rank-weighted: `score * (1/(anchor_rank+1))`; (4) cap structural-only promotion: a unit with zero lexical and zero semantic presence can rank no higher than rank `ceil(top_k/2)` on structural score alone (prevents depth pollution).
- **Implementation sketch:**
  - `scripts/build_retrieval_units_v3.py` (extend `scripts/build_retrieval_units_v2.py`): regex `\b(?:see\s+)?(\d+\.\d+(?:\.\d+)*)\b` over `text` fields within clause bodies → emit `cross_reference` edges into each unit's `relationships` dict; emit `table_consumer` edges from "Table N" citations.
  - `retrieval/hybrid_retriever.py`: extend `_structural_relationship` with the two new edge types (strengths ~0.85/0.80 — tune in R-3); add anchor-rank decay in `_score_structural_relationships` (line 620–672); add the structural-only cap in the final sort (line 829–837).
  - `retrieval/relationship_expander.py`: enable `cross_reference_expansion` as an opt-in flag (default off = frozen).
- **Validation:** per-type metrics on gold v2 — success criterion: `cross_clause` R@10 0.2778 → ≥ 0.5 and zero-regression on the currently-perfect types (evidence/software). Extend `test/test_relationship_expander.py` with cross-reference fixtures.
- **Expected impact:** *estimate* +0.02–0.04 overall R@10 (driven by cross_clause and the 5 zero-recall types where the target is reachable only via structure); removes the depth-pollution mechanism.
- **Effort / Priority:** M / P1.
- **Dependencies / Risks:** corpus v3 must be a new file (`retrieval_units_v3.json`) + new embeddings (R-4 pipeline); run a corpus-completeness experiment like `m9_v2corpus_v1` to attribute deltas. Risk: noisy cross-reference regex creates spurious edges — validate edges against `r76_structure.json` clause IDs (drop non-matching).

### R-6. Adaptive K + multi-query retrieval with RRF fusion

- **Current state:** fixed top_k=10 everywhere (`m9_v2corpus_v1.json` → retrieval.top_k: 10; System C uses single-shot K=10 per `M8_FINAL_EXPERIMENT_REPORT.md` §4); one query string per retrieval (the agent's HYBRID_SEARCH passes the LLM's query verbatim, `agent/controller.py:769–928`).
- **Gap:** Hard K wastes context slots when 3 units suffice and starves M5 when 10 are too few (cross_clause cases). Long natural-language queries underperform multiple focused sub-queries (the M6 planner already knows which parameters/clauses it wants).
- **Improvement:** (1) Score-gap adaptive K: return units until the fused-score gap between consecutive ranks exceeds a threshold τ (tuned on dev gold; bounded [3, 15]). (2) Multi-query fusion: when the agent supplies structured fields (`parameter_ids`, `clause_ids` — already in `RetrievalPlan`, `agent/retrieval_planner.py:26–46`), issue 2–4 synthetic sub-queries (parameter name + clause text fragment) and fuse rankings with Reciprocal-Rank Fusion `RRF(d) = Σ_q 1/(60 + rank_q(d))`.
- **Implementation sketch:**
  - `retrieval/hybrid_retriever.py`: `retrieve(..., adaptive_k: bool=False, k_threshold: float)` implementing the gap cut.
  - New `retrieval/query_synth.py`: `synthesize_queries(plan: RetrievalPlan, unit_texts) -> list[str]` — deterministic templates, no LLM (`[f"{param} requirement {clause}" for ...]`).
  - New `retrieval/rrf.py`: `fuse(rankings: list[list[HybridResult]]) -> list[HybridResult]`.
  - `agent/controller.py::_execute_retrieval`: when plan has structured IDs and strategy is HYBRID_SEARCH, call the fusion path.
- **Validation:** gold v2 with synthetic multi-query gold entries (author 10 multi-aspect queries in gold v2); v2-benchmark System D run comparing fixed-K vs adaptive-K (context token usage + accuracy).
- **Expected impact:** *estimate* +0.03–0.06 R@10 on multi-aspect queries; context-token reduction ~20–40% per retrieval (Groq TPM pressure documented in `GROQ_PROVIDER_INTEGRATION.md` §2 makes this operationally valuable).
- **Effort / Priority:** M / P1.
- **Dependencies / Risks:** R-3 (calibrated scores make the gap threshold meaningful). Risk: adaptive K changes prompt sizes between runs — keep it inside a versioned config so frozen comparisons stay intact.

### R-7. Hard-negative mining + calibration of channel scores

- **Current state:** No notion of hard negatives; normalization is per-query min–max (`retrieval/hybrid_retriever.py:443–472`); no calibration of the final score.
- **Gap:** Same-section non-relevant units (the structural channel's false positives) are exactly the hard negatives a reranker/weight-tuner must see; without them, offline tuning optimizes average case, not the depth pollution that actually costs R@10.
- **Improvement:** (1) Mine hard negatives from gold v1: for each query, top-25 fused candidates that are not required/supporting targets → persist `data/benchmarks/retrieval_hard_negatives_v1.json`. (2) Use them for: reranker sanity checks (reranker must demote ≥ 80% of them), weight-sweep objective (add a depth-penalty term), and regression tests. (3) Score calibration: report per-channel score distributions for relevant vs non-relevant units (a `scripts/analyze_score_calibration.py` producing histograms) so downstream adaptive-K thresholds (R-6) are grounded.
- **Validation:** the hard-negative demotion rate becomes a tracked metric in every retrieval experiment; unit test `test/test_hard_negatives.py` asserts the frozen hybrid's demotion-rate baseline is recorded (it will be low — that IS the gap evidence).
- **Expected impact:** mostly amplifies R-1/R-3; *estimate* +0.02 MRR beyond tuning alone.
- **Effort / Priority:** S / P1.
- **Dependencies / Risks:** depends on gold v1 targets only (no split needed since it's diagnostic, not tuning).

### R-8. Consolidated "hybrid v2" retrieval configuration experiment

- **Current state:** improvements above land as independent toggles; frozen experiments must keep defaults (`.gitignore`'d configs pattern: `data/experiments/*.json` per-experiment).
- **Gap:** The thesis needs ONE table: frozen M4 (0.35/0.35/0.30/TF-IDF/MiniLM/no reranker) vs M4-v2 (BM25 + bge + rank-norm + reranker + cross-refs), each on the same held-out gold, plus the intermediate ablations (reranker only / embeddings only).
- **Improvement:** Compose R-1..R-7 winners into `data/experiments/retrieval_v2_config.json`; run `scripts/evaluate_hybrid_baseline.py --config` variant → `data/benchmarks/hybrid_v2_results_final.json`; then a System-D end-to-end run on benchmark v2 (`results/m10_retrieval_v2_v1/`) and later on benchmark v3 to measure decision-level impact of retrieval deltas (currently unmeasured: no experiment isolates retrieval quality → decision accuracy).
- **Validation:** the retrieval-metric delta plus the decision-accuracy delta; guard: zero safety regressions (false-certainty stays 0%).
- **Expected impact:** retrieval-side R@10 *estimate* 0.6458 → 0.75–0.85; decision-level impact to be measured (hypothesis: mostly helps C and reduces D's `no_actionable_retrieval_plans` count — 2/12 on Gemini, 5/12 on Groq).
- **Effort / Priority:** S (composition) / P1, after R-1..R-5.
- **Dependencies / Risks:** all of §2; keep frozen paths default-off.

### R-9. Retrieval gold v2: dev/test split + per-dimension expansion (evaluation-protocol upgrade)

- **Current state:** `data/benchmarks/retrieval_gold_v1.json` = 40 queries, 16 types, unsplit; every retrieval number in the thesis comes from it; the frozen methodology explicitly refused tuning on it.
- **Gap:** Any improvement in §2 requires tuning (weights, K, model choice, reranker choice). Tuning on the only gold set destroys the "no benchmark tuning" property that makes frozen numbers defensible. Also 5 of 16 types are singletons — per-type deltas are pure noise at n=1.
- **Improvement:** Author `data/benchmarks/retrieval_gold_v2.json`: 80 queries = 40 dev + 40 test, stratified so every type has ≥ 3 queries per split (implies ~3× more queries for singleton types: classification, exception, family, procedure, state_transition, environmental_test, paraphrase). Same authoring discipline as compliance v3: targets derived from `r76_structure.json`, independent double-pass review, SHA-256 freeze manifest (`data/benchmarks/retrieval_gold_v2_manifest.json`). Add difficulty labels per query and a `multi_aspect: bool` flag for R-6 evaluation.
- **Implementation sketch:**
  - New `scripts/author_retrieval_gold_v2.py` (template + validator: targets must exist in `retrieval_units_v2.json`; no duplicate queries; type quotas enforced).
  - Extend `scripts/validate_retrieval_gold.py` for v2 schema.
  - All §2 scripts take `--split dev|test|all`.
- **Validation:** freeze manifest; spot-check 20% by a second reviewer (same protocol as `BENCHMARK_V3_DESIGN_PROPOSAL.md` §4).
- **Expected impact:** enables every other §2 item honestly; *estimate* singleton-type coverage 1→3+ queries each makes per-type metrics interpretable.
- **Effort / Priority:** S–M / **P0 — do first**.
- **Dependencies / Risks:** authoring bias risk — mitigate by deriving queries from clause text templates, not from system failure cases (no "queries written to fix COMP-003").

### R-10. Report the candidate ceiling (Recall@50) in every retrieval evaluation

- **Current state:** metrics stop at R@10; candidate_k=50 union recall is unknown; nobody knows whether misses are ranking failures (fixable by R-1) or retrieval failures (need R-4/R-5).
- **Gap:** Without R@25/R@50, the reranker's achievable gain cannot be bounded before building it.
- **Improvement:** Extend `evaluation/retrieval_metrics.py` + the evaluation scripts to compute R@{25,50} for lexical/semantic/hybrid from the frozen gold (pure recomputation — zero API calls) and emit a one-page diagnosis: for each of the 5 zero-recall types, is the target in the top-50 of ANY channel?
- **Expected impact:** decision data for §2 priorities; *do this before R-1 to size the reranker's ceiling*.
- **Effort / Priority:** S / P0.
- **Dependencies / Risks:** none — recomputation from `data/benchmarks/retrieval_gold_v1.json` + corpus files.

---

## 3. M5 reasoning

### M5-1. Structure-emission reliability: implement the two documented M10 controls

- **Current state:** The two remaining frozen-M9 misses (COMP-003, COMP-012) share one root cause: M5 emitted no structured `requirements`; reasoning stayed in prose/unresolved items; termination `no_actionable_retrieval_plans` with empty `identified_clauses`/`identified_parameters` (`M9_POST_EXPERIMENT_ERROR_ANALYSIS.md` §1–2). On Groq the same class dominates: 5× `no_actionable_retrieval_plans` + 2× `reasoning_generation_error` out of 12 *(recomputed from `data/experiments/results/m9_groq_v1/raw/system_d_agentic_rag_results.json`)*. The current structural re-ask fires only for *fully* empty outputs (no requirements AND no unresolved items, `M9_IMPLEMENTATION_CHANGE_REPORT.md` §1.2, `llm/reasoning_adapter.py`).
- **Gap:** An output with requirements empty, no criteria, and *unplannable* unresolved items is equally unproductive but never triggers a corrective re-ask; and the planner returns "no plan" for unresolved items lacking structured references (`agent/retrieval_planner.py`), ending the case.
- **Improvement (both already designed, `M9_POST_EXPERIMENT_ERROR_ANALYSIS.md` §5):**
  1. **Extended structural re-ask:** treat "requirements empty ∧ no criteria ∧ all unresolved items unplannable" as structurally unproductive → bounded re-ask (same ≤2 budget discipline) with generic guidance instructing structured requirement formulation.
  2. **Planner fallback:** for an unresolved item with no `parameter_id`/`required_for` and no strategy-keyword match, derive a HYBRID_SEARCH plan from item description + case query — one bounded retrieval chance before abstaining.
- **Implementation sketch:**
  - `evaluation/system_d_agentic_rag.py`: add the "requirements-empty with unplannable unresolved" condition alongside the existing re-ask trigger (near line 460, `structurally_empty_output` handling); needs a planner consult (`agent/retrieval_planner.plan_all` returns empty) to classify "unplannable" — deterministic, no benchmark references.
  - `agent/retrieval_planner.py::_plan_for_item`: final fallback branch emitting `RetrievalPlan(strategy=HYBRID_SEARCH, query=item.description + " " + state.query, priority=LOW, reason="under-specified unresolved item fallback")`.
  - Prompt guidance string for the re-ask in `llm/reasoning_prompt.py` `additional_guidance` (generic text; rule count 69 → add rule 70: "If a requirement applies, you MUST emit it in requirements[]; free-text fields are never evaluated").
  - Config flag `structure_controls_v2` in a new `data/experiments/m10_config_v1.json` (default off; frozen M9 reproduction unchanged).
- **Validation:** (a) unit tests mirroring `test/test_m9_structured_output_robustness.py` patterns with synthetic cases (prose-only output + unplannable unresolved → re-ask fires; genuinely-missing-parameter case must NOT loop — safety); (b) versioned 12-case v2 run `results/m10_v1/` — target: COMP-003/COMP-012 class converts with 0% false PASS/FAIL/certainty preserved; (c) Groq re-run `results/m10_groq_v1/` to measure on the weaker model; (d) v3 (§7) for the statistically powered verdict.
- **Expected impact:** *estimate* +1–2 cases on Gemini (83.3% → 91.7% at best), +2–4 on Groq (58.3% → 75%+); risk-adjusted: converts "a subset" per the error analysis. Must measure added LLM calls (expected +0.3–0.8/case) on genuinely-unanswerable cases.
- **Effort / Priority:** S / P0.
- **Dependencies / Risks:** must remain generic (audited by `test/test_no_case_hardcoding.py`); budget discipline — cap total extra calls; document as M10, never patch into frozen M9.

### M5-2. Criterion-operator convention (eq vs gte)

- **Current state:** The live demo (§3.6.2.2, applied 8.0 > required 6.0) FAILed because the model formulated `eq` while ground truth uses `gte`; both readings are defensible; benchmark v2 cannot distinguish them (COMP-004 equality and COMP-005 under-application agree under both operators) — `M9_POST_EXPERIMENT_ERROR_ANALYSIS.md` §7. The schema places no semantics on `criterion.operator` beyond the M3 comparators (`PROJECT_MASTER_CONTEXT.md` §14).
- **Gap:** Operator choice is invisible, unmeasured, and decisive for over-applied loads. The thesis currently cannot state the system's operator convention.
- **Improvement (three parts):**
  1. **Convention encoding in the prompt/schema:** add an explicit rule to `llm/reasoning_prompt.py` (new rule 71): "For test-prescription clauses (a load/value 'shall be applied'), formulate the criterion as `gte` (applied ≥ prescribed) unless the clause text states exact equality; record `operator_convention: "prescription_min" | "exact" | "tolerance_band"` on the criterion." Add the optional `operator_convention` field to `scripts/reasoning_schema.py` + `llm/llm_reasoning_schema.py` + `llm/reasoning_canonicalizer.py` (pass-through like `necessity` in M9).
  2. **Benchmark v3 traps:** the 4 operator-convention cases in `BENCHMARK_V3_DESIGN_PROPOSAL.md` §3 with ground truth stating the convention and its regulatory justification.
  3. **Diagnostics:** log every criterion's operator + convention into the run artifacts so operator-disagreement with ground truth becomes a measurable error class (§7 BM-2).
- **Validation:** unit tests in `test/test_llm_reasoning_schema.py` (convention field round-trip; invalid values discarded); the v3 trap-category F1; before/after on the live demo case (applied 8.0 → expected PASS under `gte`).
- **Expected impact:** eliminates a silent 1-case-class error source; *estimate* on v3 the trap category would otherwise score ~0–50% depending on the model's mood.
- **Effort / Priority:** S / P1 (must land before v3 authoring freezes).
- **Dependencies / Risks:** the convention decision is a research call (document it as such: prescription-min is the audit-defensible reading — under-application is non-compliance, over-application is not); never special-case §3.6.2.2 in code.

### M5-3. Few-shot exemplars in the reasoning prompt

- **Current state:** `llm/reasoning_prompt.py` is rule-only (69 rules across STRICT/APPLICABILITY/STRUCTURED EXPRESSION sections, numbered lines = 72 incl. section intros *(counted)*); no worked examples of a *correct* requirements/calculations/criteria JSON structure.
- **Gap:** Structure-emission failures (M5-1) are the top error class; canonical research practice shows 1–2 compact exemplars substantially improve schema-conformance and criterion formulation, especially on weaker models (qwen3.8-27b: 7/12 structure-failure terminations).
- **Improvement:** Add a `WORKED EXAMPLE` block with ONE fully-formed synthetic requirement (invented clause ID like "X.Y.Z", invented parameters — synthetic so no benchmark leakage; `test_no_case_hardcoding.py` extended to assert the exemplar does not match any v2/v3 case). Show the criterion formulation including the MPE comparison, the calculation closure, and an unresolved item done correctly.
- **Implementation sketch:** `llm/reasoning_prompt.py`: new `EXAMPLE_BLOCK` constant rendered after rules; token budget: keep ≤ 400 tokens (Groq compaction already showed 9.2k→3.1k is achievable, `GROQ_PROVIDER_INTEGRATION.md` §1 — verify the compact-prompt path includes the example).
- **Validation:** A/B on the 12-case v2 (versioned run), then v3; metrics: structure-failure termination count, criterion resolution rate (M9 extended metrics already compute `deterministic_criterion_resolution_rate`, `m9_final_v2` shows 50%).
- **Expected impact:** *estimate* structure failures −30–60% on weak models; prompt token cost +~400 (fits Groq 8k TPM post-compaction with margin — verify).
- **Effort / Priority:** S / P1.
- **Dependencies / Risks:** exemplar must be synthetic and audited; risk of the model copying exemplar parameter names — validation will catch via grounding checks (M5.7 rejects ungrounded parameters anyway).

### M5-4. Self-consistency (k-sample voting) for structure emission

- **Current state:** single greedy decode per reasoning call (temperature 0.0 everywhere, `M9_IMPLEMENTATION_CHANGE_REPORT.md` §7b).
- **Gap:** Temperature-0 single samples still flip across runs (documented variance, `M9_ABLATION_RESULTS.md` §3). A bounded k=3 majority vote over structured outputs would trade latency/cost for stability, but the deterministic layers make a *safe* variant possible: vote only on structure presence (did any sample emit requirements?) before spending more calls.
- **Improvement:** Config-gated `self_consistency_k` (default 1 = frozen): when k>1 and the first output is structurally unproductive, draw up to k−1 additional samples at temperature 0.7 (bounded by the existing `max_structure_reasks` budget) and take the first structurally-valid output; criteria themselves are still evaluated by M3 (no majority-vote on numbers — that would violate the numerical-authority invariant).
- **Implementation sketch:** `llm/reasoning_adapter.py`: extend the re-ask loop with alternate temperature sampling; record `samples_drawn` in `ReasoningAdapterResult`; `evaluation/system_d_agentic_rag.py` passes the flag from config.
- **Validation:** v3 multi-seed protocol (BM-4) measures variance reduction: per-case decision agreement across seeds before/after.
- **Expected impact:** *estimate* run-to-run flip rate (2/12 observed between frozen M9 and A1) reduced to ≤1/12; cost +1–2 LLM calls only on structure failures.
- **Effort / Priority:** S / P2.
- **Dependencies / Risks:** cost/quota (each extra sample is a request against 20/day free tiers, `M9_ABLATION_RESULTS.md` §6); keep default off for primary experiments.

### M5-5. Reasoning-model settings + model-selection guidance

- **Current state:** Only temperature is configurable (`m9_experiment_config_v2.json`); no reasoning-effort/thinking-budget control; model tier determined outcome (flash-lite 83.3% vs flash pilot 3/4 vs qwen 58.3%, `M9_POST_EXPERIMENT_ERROR_ANALYSIS.md` §3, `GROQ_PROVIDER_INTEGRATION.md` §3).
- **Gap:** For reasoning-class providers (groq `qwen3.8-27b` emits `<think>` blocks — already stripped in `llm/openai_compat_transport.py`), effort settings materially affect structure emission, and the project has no recorded guidance.
- **Improvement:** (1) Add `reasoning_effort`/`thinking_budget` pass-through to the transports (Groq/OpenAI-compat `reasoning_effort`; Gemini `thinkingConfig`) with per-provider no-op fallback; (2) document a **model-tier matrix** (§8 PR-1) recording: structure-emission rate, criterion resolution rate, latency, cost per 12-case run; (3) thesis guidance: "the architecture amplifies model capability" (`GROQ_PROVIDER_INTEGRATION.md` §3) becomes a quantified function of tier.
- **Validation:** v2 12-case versioned runs per tier/effort setting (bounded by quota; prioritize flash-lite baseline already done + one effort-level experiment).
- **Expected impact:** *estimate* +5–15 pp accuracy for mid-tier models via effort settings; primarily a documentation/positioning win for the thesis.
- **Effort / Priority:** S / P2 (runs are the cost).
- **Dependencies / Risks:** quota (§8); never change frozen-experiment settings.

---

## 4. M5.7 validation + M3 evaluator

### VAL-1. Unit-aware quantities (kg/g/mg/% conversion)

- **Current state:** `evaluation/evaluator.py:510–552` requires identical unit strings for `+`/`-`/comparisons (`"Incompatible units: {a} and {b}"`) — `Quantity` carries `value + unit` (`PROJECT_MASTER_CONTEXT.md` §14) but there is no conversion table (verified: `grep -n "convert|kg|gram" evaluation/evaluator.py` returns nothing).
- **Gap:** A case supplying `Max` in kg and `observed_error` in g, or `e` in mg, either fails evaluation (safe abstention — unnecessary) or, worse, forces the LLM to pre-convert (violating the "model never decides numbers" principle). No benchmark case currently exercises mixed units (v2 uses consistent kg) — silent fragility.
- **Improvement:** Deterministic unit registry in M3: `evaluation/unit_registry.py` with a dimension table (mass: kg/g/mg/t; dimensionless; counts) and SI-prefix conversion. Comparison/arithmetic between same-dimension units converts the right-hand side automatically; cross-dimension stays an error → UNRESOLVED. Values recorded in the trace in original units plus the conversion factor applied.
- **Implementation sketch:** new `evaluation/unit_registry.py` (~80 lines, pure); modify `evaluation/evaluator.py` quantity branches (lines ~505–575) to attempt registry conversion before raising; extend `test/test_evaluator.py` with kg-vs-g comparison/arithmetic fixtures.
- **Validation:** unit tests + 2–3 mixed-unit cases in benchmark v3 (§7) whose ground truth derivation shows the conversion explicitly.
- **Expected impact:** removes a whole class of future unnecessary abstentions; needed before v3 unit-trap cases can be authored.
- **Effort / Priority:** S–M / P1.
- **Dependencies / Risks:** none; must land before v3 freeze. Keep conversions deterministic (fixed factors, `Decimal` or scaled-integer arithmetic if float rounding at boundaries matters — MPE equality boundaries demand exactness; consider `fractions.Fraction` internally for comparisons).

### VAL-2. Interval arithmetic + tolerance handling for MPE bands

- **Current state:** M3 evaluates point values; MPE bands are single values supplied by the case (`MPE` given directly in COMP-001..003) or derived by the LLM; Table 6 band edges (0 ≤ m ≤ 5×10³e etc., `M8.3_FORENSIC_VALIDATION.md` §4) are evaluated as point comparisons. No interval type exists (verified: no "interval" in `evaluation/evaluator.py`).
- **Gap:** Compliance margins ("error is 0.0095 vs MPE 0.010 — within measurement uncertainty?") and band membership at boundaries require interval semantics; OIML R 76-1 evaluates at load points with real measurement uncertainty, and the thesis will be attacked on this if unaddressed.
- **Improvement:** Add `IntervalExpression`/`Interval` literal (lo, hi, unit) with conservative three-valued semantics: comparison of an interval against a threshold is TRUE only if the *whole* interval satisfies it, FALSE only if none of it does, else UNRESOLVED (matches the existing TRUE/FALSE/UNRESOLVED philosophy, `PROJECT_MASTER_CONTEXT.md` §16). Use it for: MPE compliance with stated measurement uncertainty, and Table 6 band membership for interval loads.
- **Implementation sketch:** extend the canonical expression model (`scripts/schema_v1.py` / `evaluation/evaluator.py` dispatch), canonicalizer passthrough, 3-valued truth tables, ~15 tests in `test/test_evaluator.py`.
- **Validation:** synthetic interval cases + at least one v3 case with stated uncertainty whose expected decision is INSUFFICIENT_DATA (interval straddles the MPE) — a beautiful demonstration of safe abstention.
- **Expected impact:** thesis-defensibility (metrological realism); no accuracy change on v2 (no interval cases).
- **Effort / Priority:** M / P2.
- **Dependencies / Risks:** VAL-1 (units inside intervals); expression-schema version bump (v1 → v1.1, additive).

### VAL-3. Decision tables: encode OIML R 76 tables as deterministic lookup expressions

- **Current state:** 69 table units exist in the corpus (`data/knowledge_base/retrieval_units_v1.json` → statistics.retrieval_unit_types.table = 69) and are retrieved as text; MPE Table 6 values are either supplied by the case or extracted by the LLM from retrieved text. System A hardcodes `_evaluate_mpe_rule` (`M8_EXPERIMENTAL_VALIDITY_AUDIT.md` §5.1) — the deterministic oracle — but System D has no table-lookup primitive.
- **Gap:** The LLM reading Table 6 from prose is a silent numeric-authority leak: the model chooses which MPE row applies. The architecture principle says M3 computes numbers; table selection is a computation.
- **Improvement:** A generic `lookup_row(table_id, conditions)` expression function: M1-parsed tables (`data/knowledge_base/r76_structure.json` carries table structure; table units carry `provenance`) are indexed at corpus build into `data/knowledge_base/r76_tables_v1.json` (machine-readable rows); the LLM emits `lookup_row("table_6_mpe", {class: "III", load_band: expr})`; M3 performs the row selection deterministically and records the selected row in the trace.
- **Implementation sketch:** new `evaluation/table_lookup.py` + builder section in `scripts/build_retrieval_units_v3.py`; extend `Function` expressions (`PROJECT_MASTER_CONTEXT.md` §14 currently abs/min/max) with `lookup_row`; prompt rules updated (`llm/reasoning_prompt.py` STRUCTURED EXPRESSION section); M5.7 grounding check: table_id must exist in the corpus tables (reject invented tables — same discipline as clause grounding).
- **Validation:** unit tests with synthetic tables; v3 cases that withhold `MPE` and require Table 6 lookup (ground truth derivation quotes the table row); compare D-with-lookup vs frozen D on v2 (no change expected — v2 supplies MPE).
- **Expected impact:** closes the last LLM numeric-authority gap; enables a v3 case family ("MPE must be derived, not supplied") that v2 cannot test.
- **Effort / Priority:** M / P1 (high thesis value; moderate parser work).
- **Dependencies / Risks:** table parsing fidelity from `r76_structure.json` — spot-check all R 76 tables (there are ~10 decision-relevant ones; Tables 3/4/6/7/8 minimum). Risk: LLM emits wrong lookup conditions — mitigate: M3 evaluates conditions from case parameters where the schema allows parameter references inside `conditions`.

### VAL-4. Expression-coverage extension (modulo/rounding/percent/count)

- **Current state:** supported: +,−,×,÷; abs/min/max; eq/neq/lt/lte/gt/gte; and/or/not; in/not_in/contains/contains_all/multiple_of; value+unit (`PROJECT_MASTER_CONTEXT.md` §14). M8.4 added function-expression canonicalization (`M8.4_GENERIC_CORRECTIONS.md` §1).
- **Gap:** Real R 76 clauses need: rounding to verification scale interval e (`round_to_e` — §3.2, "error of indication shall be rounded"), percentage/ratio (`Max/tare` ratios), integer divisibility beyond `multiple_of`, and string/enum normalization for class comparisons. Each missing operator is a future canonicalization error (the M8 failure class `CANONICALIZATION_ERROR`, `M8.3_FORENSIC_VALIDATION.md` §1.4, was exactly this).
- **Improvement:** Add `round_to_scale_interval(value, e)`, `percent(x)`, `clamp`, `to_int`, and tolerant enum-eq with the existing `PARAM_SYNONYM_MAP` machinery (`evidence/evidence_verifier.py` export). Deterministic, documented semantics (half-up rounding; R 76 rounding convention stated in the clause text).
- **Validation:** extend `test/test_evaluator.py` + `test/test_reasoning_canonicalizer.py`; every new operator gets a v3 case exercising it (§7 coverage requirement).
- **Expected impact:** removes a known historical failure class from future benchmarks; *estimate* 0 impact on v2 (backward compatible).
- **Effort / Priority:** S / P2.
- **Dependencies / Risks:** none; keep additive schema changes versioned.

### VAL-5. M5.7 validation depth: cross-calculation type checking + criterion-reachability lint

- **Current state:** M5.7 checks grounding, expression validity, dependency cycles, structural completeness (READY + no requirements + no actionable items → INVALID, added in M9), spurious-item filtering (`M9_IMPLEMENTATION_CHANGE_REPORT.md` §1.2).
- **Gap:** No static check that every criterion *references* at least one calculation output or parameter that exists in the case universe (unreachable criteria pass validation and later resolve UNRESOLVED at the gate), and no unit-consistency lint inside expressions (kg compared to dimensionless passes until M3 raises).
- **Improvement:** Two new deterministic validation rules in `evaluation/reasoning_validator.py`: (1) criterion-reachability — each criterion's expression tree must contain ≥1 ParameterReference resolvable in the case parameter universe, else INVALID with issue `criterion_unreachable`; (2) unit-consistency lint — walk expression trees; flag comparisons between incompatible dimensions (using VAL-1 registry) as issues (warning-level, not INVALID, to avoid blocking legitimate abstentions).
- **Validation:** unit tests in `test/test_reasoning_validator.py`; re-run the 12-case v2 with lint-only mode (no decision changes expected; issues recorded for diagnosis).
- **Expected impact:** earlier, cheaper failure signals; diagnostic fields for the thesis error taxonomy.
- **Effort / Priority:** S / P2.
- **Dependencies / Risks:** VAL-1 for the registry; do not let new INVALID paths create new abstention classes without measuring on v2 first.

---

## 5. M6 agent

### AG-1. Retrieval-query synthesis from structured parameters

- **Current state:** HYBRID_SEARCH plans carry the LLM's prose query verbatim (`agent/retrieval_planner.py:26–46` `RetrievalPlan.query`; executed in `agent/controller.py:769–928`); the planner consumes `parameter_id` + `required_for` structured fields only for strategy selection, not query construction.
- **Gap:** Natural-language queries from unresolved-item prose underuse the structured knowledge the planner already has (parameter name, clause ID). Retrieval gold shows `direct`-type queries (parameter-ish) work poorly at R@1 (0.25 hybrid) while well-formed regulatory phrasing works well — the agent should emit the latter.
- **Improvement:** Deterministic query templates in the executor: when a plan has `parameter_ids`/`clause_ids`, construct `"OIML R 76-1 {clause} requirement for {param} (units, limits, applicability)"` plus the prose query as a second query; fuse via RRF (R-6). Purely deterministic — no LLM, no case references.
- **Implementation sketch:** `retrieval/query_synth.py` (from R-6) consumed by `agent/controller.py::_execute_retrieval`; retrieval history already deduplicates (`agent/agent_state.py` fingerprinting via `RetrievalPlan.fingerprint()`, `retrieval_planner.py:111`).
- **Validation:** v2 12-case run comparing retrieval-hit usefulness: new metric "fraction of retrievals that added a previously-unseen required clause" (computable from existing artifacts' `identified_clauses` + retrieval log if captured — else extend the slim result contract, WA-1); then v3.
- **Expected impact:** *estimate* reduces `no_actionable_retrieval_plans` (currently the #1 termination for misses) and iteration counts.
- **Effort / Priority:** S–M / P1.
- **Dependencies / Risks:** R-6 fusion; must respect `max_retrievals=8` accounting (a fused multi-query counts as ONE retrieval for budget purposes — decide and document).

### AG-2. Strategy selection: from fixed priority to measured statistical routing

- **Current state:** fixed ranking DATA_INSPECTION > RELATIONSHIP_EXPANSION > DIRECT_CLAUSE > HYBRID_SEARCH > NO_RETRIEVAL (`PROJECT_MASTER_CONTEXT.md` §43, "may later be improved experimentally"; `agent/retrieval_planner.py:494` `_priority_key`).
- **Gap:** No measurement exists of which strategy actually resolves information needs; the priority order is an assumption. The keyword routing (`DATA_KEYWORDS`/`CONTEXT_KEYWORDS`, lines 146/156) is brittle to phrasing (the exact failure in COMP-003-class cases where no keyword matches → no plan).
- **Improvement:** Instrument every executed plan with outcome labels (did the retrieval change the parameter universe / enable a criterion?) in the run artifacts; after v3 runs, compute per-strategy resolution rates; either (a) re-order priorities from data, or (b) replace keyword routing with a small deterministic classifier (feature: has parameter_id, has clause_id, prose length, keyword hits → decision list learned from the v3 instrumented data). Keep it deterministic and auditable — no learned weights without a frozen training artifact.
- **Implementation sketch:** extend `AgentState`/result contract with `retrieval_events: [{strategy, query, added_clause_ids, added_parameter_ids}]`; new `scripts/analyze_agent_strategies.py` reading v3 raw results.
- **Validation:** ablation on v3: fixed-priority vs data-driven routing (paired per-case, McNemar).
- **Expected impact:** currently unknown — this item's first deliverable IS the measurement; *estimate* 1–2 case flips on v3 if routing is materially wrong today.
- **Effort / Priority:** M / P1 (instrumentation S — do that immediately as part of WA-1).
- **Dependencies / Risks:** needs WA-1 trace capture + v3 for sample size.

### AG-3. Confidence-based stopping and budget adaptivity

- **Current state:** budgets are fixed (5 iterations / 8 retrievals / 2 invalid retries, frozen in every config; `README.md` §2). The computability gate already stops early when a criterion is decidable (`evaluation/criterion_computability.py`) — A1 ablation shows it saves 72% latency (`M9_ABLATION_RESULTS.md` §3).
- **Gap:** No intermediate logic: cases that will never become computable burn the full budget (COMP-006-class `iteration_budget_exhausted` = 1 case in frozen M9; gate-off COMP-005 burned 5 iterations/66 s), while complex multi-clause cases (COMP-012 class) may deserve more budget than 5.
- **Improvement:** (1) **No-progress early stop** (already partially present as forced re-reason): add a deterministic "two consecutive iterations with no new clauses, no new parameters, no state transition → terminate with reason `no_progress_stop`" (distinct from budget exhaustion for cleaner metrics). (2) **Adaptive budgets:** config-level `budget_profile: {minimal: 3/4, standard: 5/8, deep: 8/12}` selected by a deterministic case-complexity signal at iteration 1 (count of identified clauses + applicability conjunctions — e.g., multi-clause chains get `deep`). No LLM involvement in the decision.
- **Implementation sketch:** `evaluation/system_d_agentic_rag.py` main loop (lines 296–637): track per-iteration state deltas (already recorded via `_update_identified_information`, line 1150 of controller; mirror in system_d); `agent/agent_state.py` add `progress_signature()`; config schema addition.
- **Validation:** v2 12-case regression (must not change any decision, only latency/termination reasons); v3 latency distribution before/after; safety metrics unchanged.
- **Expected impact:** *estimate* mean latency −20–30% on abstention cases (10.9 s baseline, `M9_IMPLEMENTATION_CHANGE_REPORT.md` §7b); cleaner termination taxonomy.
- **Effort / Priority:** S–M / P1.
- **Dependencies / Risks:** termination-reason vocabulary changes must not rename existing values used by frozen metrics (add new values only).

### AG-4. Multi-requirement orchestration

- **Current state:** Multi-clause chains (COMP-012: §3.1.1 + §3.1.2 + §3.5.1) are handled inside a single M5 output whose criteria aggregate via `aggregate_decision` (`evaluation/criterion_computability.py`); the agent iterates on one global unresolved set.
- **Gap:** The aggregation semantics (one failing link → FAIL) are correct, but the *retrieval* side treats the case as one bag: a missing parameter for clause 3.1.2 can trigger retrievals irrelevant to 3.5.1. v3 has 4 multi-clause-chain cases (`BENCHMARK_V3_DESIGN_PROPOSAL.md` §3) and COMP-012 was a 2026-09-19 regression — this class needs dedicated machinery.
- **Improvement:** Per-requirement retrieval context: when the planner builds plans, group unresolved items by `required_for` (the field already exists, `M9_IMPLEMENTATION_CHANGE_REPORT.md` §1.2) and constrain HYBRID_SEARCH queries to that requirement's clause family (via R-5 cross-reference edges). The M5 prompt gains one rule: "emit one requirement per regulatory clause; do not merge clause chains into one criterion."
- **Implementation sketch:** `agent/retrieval_planner.py::_plan_for_item` gains a `clause_scope` filter; `retrieval/hybrid_retriever.py` gains optional `filter_clause_prefixes` (post-filter on `section_context` ancestry — trivially deterministic).
- **Validation:** v3 multi-clause category per-case results vs frozen M9; `cross_clause` retrieval-type metrics from R-9 gold v2.
- **Expected impact:** *estimate* +1–2 cases on the v3 multi-clause category; reduces context dilution for M5.
- **Effort / Priority:** M / P2.
- **Dependencies / Risks:** R-5 cross-reference edges; risk of over-constraining retrieval (scope filter too narrow → miss) — keep it as a soft boost not a hard filter initially.

---

## 6. M7 evidence

### EV-1. Evidence-graph provenance

- **Current state:** M7 verifies evidence records against requirement expectations (SUPPORTED/PARTIAL/UNSUPPORTED/MISSING/INVALID/CONFLICTING; semantics unchanged since M8, blocking narrowed by necessity classification, `M9_IMPLEMENTATION_CHANGE_REPORT.md` §1.2); A3 ablation proves it load-bearing (removal → 14.3% false PASS, `M9_ABLATION_RESULTS.md` §3).
- **Gap:** Verification outcomes are per-requirement lists; there is no persisted graph connecting decision → criterion → parameter → evidence record → clause → retrieval unit. Traceability 1.000 is an *architectural* score (per `M8_FINAL_EXPERIMENT_REPORT.md` §10 caveat), not a queryable graph.
- **Improvement:** Emit an explicit provenance DAG per run: nodes = {decision, criterion, calculation, parameter, evidence_record, clause, retrieval_unit}; edges typed {evaluates, computes, supplies, grounds, retrieves}. Store as a JSON object in the run artifact (`provenance_graph` key) and render it in the webapp run detail (WA-1).
- **Implementation sketch:** new `evidence/provenance_graph.py` building the DAG from existing structures (M3 criterion results already carry provenance per `PROJECT_MASTER_CONTEXT.md` §28–29; M5.7 carries grounding links); wire into `evaluation/system_d_agentic_rag.py` result construction; unit tests asserting acyclicity and that every PASS decision has ≥1 evidence-supplied parameter edge (the A3 lesson, made structural).
- **Validation:** graph invariants tested (`test/test_provenance_graph.py`); webapp renders it; thesis uses it to substantiate the traceability claim beyond the scalar metric.
- **Expected impact:** thesis-grade auditability; enables EV-3 partial-evidence scoring and the "traceability is queryable" defense against the M8 §10 caveat.
- **Effort / Priority:** M / P1.
- **Dependencies / Risks:** WA-1 result-contract extension (additive key).

### EV-2. Conflict-resolution policy (beyond abstain)

- **Current state:** Conflicting evidence → CONFLICTING → safe INSUFFICIENT_DATA (COMP-009 is the canonical case, `M8_FINAL_EXPERIMENT_REPORT.md` §6; 4/4 necessary abstentions include it).
- **Gap:** All conflicts abstain, even "resolvable" ones (e.g., two records disagree within measurement uncertainty — VAL-2 intervals — or a stale certificate superseded by a newer one with explicit dates). The regulatory answer for supersession ("later calibration record prevails") is defensible and currently unimplemented.
- **Improvement:** A deterministic conflict-resolution policy ladder: (1) if records carry `recorded_at`/validity dates and differ → newest prevails, others marked superseded (policy recorded in trace); (2) if values differ but their uncertainty intervals overlap → resolve via VAL-2 interval semantics (TRUE/FALSE/UNRESOLVED); (3) otherwise abstain (unchanged). Every resolution logs its policy trigger; the ladder is config-gated (`conflict_policy: conservative|dated_supersession`) with `conservative` default = frozen behavior.
- **Validation:** unit tests with dated-conflict fixtures; v3 conflicting-evidence cases split between unresolvable (abstain) and dated-supersession (decidable with justification); safety metrics unchanged for the unresolvable family.
- **Expected impact:** *estimate* 2–4 v3 cases of the 12 INSUFFICIENT_DATA dimension become decidable *without* any safety loss on the trap subset; sharpens the thesis's "safe but not paralyzed" argument.
- **Effort / Priority:** M / P2.
- **Dependencies / Risks:** VAL-2 intervals; must be ablated on v3 (policy on/off) to prove no false-certainty introduction — this is precisely the kind of change the A3 methodology exists to test.

### EV-3. Partial-evidence scoring

- **Current state:** M7 statuses include PARTIAL (`M9_IMPLEMENTATION_CHANGE_REPORT.md` §1.2) but downstream logic treats non-SUPPORTED as blocking-or-ignored per the Minimal Evidence Principle (missing *records* alone don't block; missing *parameters* do, `README.md` §16).
- **Gap:** PARTIAL has no graded semantics (what fraction of expected payload fields are present); a record supplying 1 of 3 criterion parameters is indistinguishable from one supplying 2 of 3.
- **Improvement:** Deterministic partial score = verified_fields / expected_fields per evidence item (pure count, no LLM); surfaced in the provenance graph (EV-1) and in a new run-level metric `mean_evidence_completeness`. Not used to alter decisions (that would risk false certainty) — used for diagnosis and for the webapp UI (show users *what* is missing).
- **Validation:** unit tests; report the metric across frozen runs (recomputable from raw artifacts if M7 outputs are logged — verify, else add capture first).
- **Expected impact:** better UI guidance ("add field X to evidence Y"), one new thesis metric; zero decision impact by design.
- **Effort / Priority:** S / P2.
- **Dependencies / Risks:** needs M7 output capture in run artifacts (check current run JSON; likely needs WA-1).

---

## 7. Benchmark & evaluation

### BM-1. Execute benchmark v3 end-to-end (the proposal → an actionable plan)

- **Current state:** `BENCHMARK_V3_DESIGN_PROPOSAL.md` is a complete design: 60 cases, 7 dimensions (15 PASS incl. boundary/eccentricity/warm-up/multi-chain; 15 FAIL; 4 operator-convention traps incl. over-applied support load; 12 necessary INSUFFICIENT_DATA; 6 applicability traps; 8 structure traps; 4 multi-clause chains), derivation-record protocol, validation script pass, freeze discipline; status DRAFT awaiting owner approval; risks listed in its §6.
- **Gap:** No authoring tooling, no validation script, no freeze manifest, no run configs exist. McNemar p ≈ 0.63 on n=12 (`BENCHMARK_V3_DESIGN_PROPOSAL.md` §1) leaves every accuracy comparison unpowered; `M9_ABLATION_RESULTS.md` §4 states the honest bound explicitly.
- **Improvement — step-by-step execution plan:**
  1. **Decisions first (owner sign-off, one sitting):** approve n=60 mix (or shift +4 to structure traps if M5-1 is the thesis focus); approve the operator convention (M5-2) — required *before* authoring the 4 trap cases; approve which systems run (recommendation: all four — the full comparison is the thesis; ~5× cost ≈ 300–400 LLM calls, plan quota per §8); approve ground-truth independence protocol (second reviewer).
  2. **Tooling:** `scripts/author_benchmark_v3.py` — case template + derivation-record schema (inputs → clause(s) from `r76_structure.json` → quoted formula → arithmetic → criterion outcome → expected decision + expected unresolved conditions); `scripts/validate_benchmark_v3.py` — five gates: (a) schema, (b) deterministic recompute: every PASS/FAIL ground truth re-derived by the System A rule-table engine (`evaluation/system_a_rule_based.py` extended where new clauses appear — extensions live in a new `evaluation/system_a_rule_table_v3.py`, never editing the frozen v2 logic), (c) no duplicate case shapes, (d) parameter-name normalization vs `PARAM_SYNONYM_MAP`, (e) no ground-truth leakage into production code paths (extend `test/test_no_case_hardcoding.py` to the v3 file).
  3. **Authoring workflow:** draft in `data/benchmarks/compliance_benchmark_v3_draft.json`; per-dimension batches of 10; each case gets `derivation` (auditable), `difficulty`, `case_category` (maps to the §3 matrix rows); ≥ 20% v2-category reuse with different values (`BENCHMARK_V3_DESIGN_PROPOSAL.md` §3 coverage requirement).
  4. **Power check before freeze:** exact binomial/McNemar power for the paired M9-vs-M8-architecture comparison at n=60, α=0.05, discordant fraction from the v2 observed 4/12 — the proposal claims ≈80% power for 15–20 pp deltas; recompute with `scripts/stats_significance.py` (BM-4) and record in the manifest.
  5. **Independent validation pass:** owner/manual spot-check ≥ 20% (`BENCHMARK_V3_DESIGN_PROPOSAL.md` §4.2) + the deterministic recompute gate must pass 60/60.
  6. **Freeze:** SHA-256 manifest `data/benchmarks/compliance_benchmark_v3_manifest.json` (mirroring the v2 manifest); from then on only v3.1/v3.2 version bumps.
  7. **Runs (each a new results dir):** `m9_benchmark_v3_v1/` (frozen M9 config, all systems) → `m10_benchmark_v3_v1/` (M5-1/M5-2 controls) → ablations A1/A2/A3 on v3 → `m9_groq_v3_v1/` (provider robustness) → retrieval-v2 variant (R-8).
  8. **Primary analysis:** paired McNemar M9-D vs M8-behavior-D (gate-off config as M8 proxy, exactly as the proposal §5 specifies), per-dimension F1s, safety metrics, abstention precision/recall; secondary: per-error-class confusion (BM-2).
- **Validation:** the freeze manifest + validation-gate logs are the artifact; all runs reproduce from configs.
- **Expected impact:** converts every "within run-to-run variance" statement (`M9_ABLATION_RESULTS.md` §4) into a powered statistical claim; the thesis's central table.
- **Effort / Priority:** M–L (authoring is the long pole: ~60 derivation records) / **P0**.
- **Dependencies / Risks:** M5-2 (convention), VAL-1 (units) land before freeze; API quota for ~5 runs × 4 systems (§8); authoring bias mitigated by the independence protocol.

### BM-2. Per-error-class metrics

- **Current state:** aggregation reports overall accuracy, per-decision F1, safety rates, abstention precision/recall, deterministic resolution rate (`m9_final_v2/aggregated/m9_aggregated_summary.json` fields verified). Error taxonomy exists in prose (structure-emission, operator-ambiguity, applicability, evidence-integrity classes across `M8.3_FORENSIC_VALIDATION.md` §5, `M9_POST_EXPERIMENT_ERROR_ANALYSIS.md`).
- **Gap:** No machine-readable per-error-class breakdown; case `category` fields exist in the benchmark but are not used in metrics.
- **Improvement:** Extend `scripts/run_m9_experimental_evaluation.py` aggregation (or a new `scripts/aggregate_by_class.py` that post-processes raw results — safer, no runner changes) to emit per-category accuracy/F1 and per-termination-reason counts (termination reasons are in every raw record — verified keys). Map termination reasons → error classes {structure_emission, unplannable_unresolved, budget, evidence_integrity, parameter_missing, no_applicable} via a documented static table.
- **Validation:** recompute on frozen `m9_final_v2` and `m9_groq_v1` raw files — must match the manually reported counts (Gemini: 2 structure misses; Groq: 5+2) *(already verified by recomputation for this roadmap)*.
- **Expected impact:** error-class F1 becomes the primary lens for M5-1/M5-3/M5-4 improvements; v3 dimensions map 1:1.
- **Effort / Priority:** S / P0 (build now, use on v2 immediately).
- **Dependencies / Risks:** none; do not modify frozen aggregates — write new files.

### BM-3. Statistical testing harness (McNemar + bootstrap + paired margins)

- **Current state:** significance statements in reports are hand-computed one-offs (McNemar p ≈ 0.63, p ≈ 1.0 cited in `BENCHMARK_V3_DESIGN_PROPOSAL.md` §1 and `M9_ABLATION_RESULTS.md` §4); `evaluation/compliance_metrics.py` has no test-statistics module.
- **Gap:** No reusable, tested significance tooling; every future comparison (M9 vs M10, ablations on v3, providers) needs paired tests with exact semantics (paired per-case predictions on the same frozen benchmark).
- **Improvement:** New `evaluation/significance.py`: exact McNemar (binomial on discordant pairs), permutation-paired test, bootstrap CIs (10k resamples, seeded RNG) for accuracy/F1 deltas, and Holm correction for the ablation family (5 comparisons). CLI: `scripts/stats_significance.py --run-a <dir> --run-b <dir>` reading the two `system_*_results.json` raw files and emitting a JSON report.
- **Validation:** unit tests against hand-computed cases (e.g., 4 discordant pairs → p=0.625 one-sided exact binomial = the proposal's number); property tests (symmetry, seeded determinism).
- **Expected impact:** every roadmap comparison becomes a defensible statistic; required by BM-1 step 4.
- **Effort / Priority:** S / P0.
- **Dependencies / Risks:** none.

### BM-4. Multi-seed run protocol for LLM variance

- **Current state:** all frozen runs are single-run at temperature 0.0; run-to-run variance documented (COMP-003/COMP-011 changed failure modes across M8 runs, `M8_FINAL_EXPERIMENT_REPORT.md` §14.2; A1's shuffled error mix, `M9_ABLATION_RESULTS.md` §3).
- **Gap:** No protocol quantifies variance; headline deltas of 1–2 cases are uninterpretable without it.
- **Improvement:** Protocol: every headline v3 configuration runs k=3 seeds (`--seed {1,2,3}` flag added to the runner; seeds perturb only sampling-related parameters where the provider supports them — with temperature 0.0 the seed primarily matters for provider-side nondeterminism, so k runs also serve as *replicates*; document that Gemini/Groq nondeterminism is the object being measured). Report per-case decision agreement (Fleiss' kappa across seeds) + mean±sd accuracy; the significance harness (BM-3) uses seed-pooled predictions.
- **Implementation sketch:** `scripts/run_m9_experimental_evaluation.py`: `--seed` + `--replicate-of` recorded in config/output; aggregation merges replicates.
- **Validation:** 3 replicates of the frozen M9 config on v2 (36 D-cases ≈ 126 LLM calls — within one Gemini key day at flash-lite tier; verify quota first) establishing the variance baseline *before* v3.
- **Expected impact:** quantifies the ±1–2 case noise band definitively; makes "within variance" claims data-backed.
- **Effort / Priority:** S code / M quota / P0.
- **Dependencies / Risks:** provider quota (§8); if quota blocks k=3 on all systems, do k=3 for System D only and state it.

### BM-5. Retrieval→decision causal bridge measurement

- **Current state:** retrieval metrics (gold v1) and decision metrics (benchmark v2) live in separate experiments; the v2-corpus experiment (`m9_v2corpus_v1`, 83.3% = same as v1 corpus, avg LLM calls 3.50→2.58) is the only corpus-side comparison on record *(recomputed from its aggregated summary)*.
- **Gap:** Nobody has measured how much a retrieval delta (e.g., R@10 +0.10) moves decision accuracy — the pipeline's raison d'être. The v2-corpus null result (corpus +10 units → same accuracy) suggests headroom analysis is needed: how often does D's first retrieval already contain the decisive clause? (Frozen M9: avg 1.25 retrievals/case, resolution rate 50%.)
- **Improvement:** Add a per-run retrieval-log analysis (needs WA-1 capture): for each case, was the ground-truth `applicable_clauses` entry present in the retrieved context (and at what rank)? Correlate with decision correctness. Then R-8's end-to-end run quantifies ΔR@10 → Δaccuracy directly.
- **Validation:** recompute the "decisive-clause-in-context" rate on frozen `m9_final_v2` (requires the retrieval log — if absent in frozen artifacts, add capture and measure on the next v2 run; never re-run frozen configs destructively).
- **Expected impact:** converts §2 from "retrieval got better" to "retrieval got better and here is the decision-level effect" — the strongest possible thesis linkage.
- **Effort / Priority:** M / P1.
- **Dependencies / Risks:** WA-1 instrumentation; frozen artifacts may lack the needed log (measure what exists first).

---

## 8. Cross-provider / model strategy

### PR-1. Provider/model matrix (systematic)

- **Current state:** Two completed provider datapoints (Gemini 3.5-flash-lite: D 83.3%; Groq qwen3.8-27b: D 58.3%, `GROQ_PROVIDER_INTEGRATION.md` §3), one partial (gemini-3.5-flash pilot: 3/4 diagnostic cases), two quota-blocked strong-model attempts with preserved partial artifacts (`M9_ABLATION_RESULTS.md` §6), Cerebras payment-required, Ollama excluded by directive (`PROJECT_MASTER_CONTEXT.md` §37).
- **Gap:** The provider story is opportunistic (quota-driven), not systematic; the thesis needs a defensible tier matrix, not anecdotes.
- **Improvement:** Define tiers: T0 stub (determinism ceiling), T1 small-flash (flash-lite, gpt-oss-20b), T2 mid (flash, qwen-27b — already have), T3 strong (gemini-3.6-flash / gpt-oss-120b post-compaction). Target matrix: {B, C, D} × {T1, T2, T3} on benchmark v3 (A is provider-free). Resume the T3 attempt using the documented resume options (`M9_ABLATION_RESULTS.md` §6): re-scope to B+C first (~23 calls fits a 20/day key), then D.
- **Implementation sketch:** no code changes needed (transports exist: `llm/gemini_transport.py`, `llm/groq_transport.py`, `llm/openai_compat_transport.py`, `llm/cerebras_transport.py`); one config per cell (`data/experiments/provider_matrix_<tier>.json`); a `PROVIDER_MATRIX.md` results document.
- **Validation:** BM-3 significance for D-vs-B/C within tier; cross-tier deltas reported with the "architecture amplifies capability" framing already established.
- **Expected impact:** the cross-provider claim ("safety transfers, quality scales with model") gets n=3 tiers instead of n=2.
- **Effort / Priority:** M (mostly quota/time) / P1.
- **Dependencies / Risks:** quota engineering (next item); never unfreeze completed runs — partial artifacts stay partial.

### PR-2. Key/quota engineering playbook (institutionalize the lessons)

- **Current state:** Hard-won operational knowledge is scattered in `GROQ_PROVIDER_INTEGRATION.md` §2 (TPM = input + reserved completion tokens; reservation 8192→2000; per-model daily quotas enable bucket rotation; Cloudflare rejects python-urllib User-Agent), `M9_IMPLEMENTATION_CHANGE_REPORT.md` §7b (quota-classification precedence fix), `M9_ABLATION_RESULTS.md` §6 (free-tier 20/day per model on Gemini flash).
- **Gap:** This knowledge is not operational: no run-planning calculator, no per-run cost/latency accounting in artifacts, no documented multi-key policy.
- **Improvement:** (1) `docs/QUOTA_PLAYBOOK.md` (or extend the provider doc): per-provider budget tables, run-sizing formulas (calls per system per case: A=0, B=1, C=1, D≈3.5 measured — `m9_final_v2` avg), rotation rules, TPM-reservation settings. (2) Record per-call token usage in run artifacts: extend transports to return `{input_tokens, output_tokens, latency_ms, model}` per call (OpenAI-compat `usage` field; Gemini `usageMetadata`), aggregated per case in the raw results (`token_usage` key — additive). (3) Cost estimator: `scripts/estimate_run_cost.py --config <cfg>` → call count, token estimate, per-provider quota feasibility.
- **Validation:** run one stub + one live case verifying usage capture; unit tests on the estimator's arithmetic.
- **Expected impact:** no more burned buckets (the gpt-oss-120b TPM burn, `GROQ_PROVIDER_INTEGRATION.md` §2.4, becomes preventable); thesis gets real cost/latency tables.
- **Effort / Priority:** S / P1.
- **Dependencies / Risks:** additive artifact schema only.

### PR-3. Cost/latency tracking in every artifact (thesis-grade efficiency tables)

- **Current state:** latency and LLM-call counts are recorded per case (`latency_seconds`, `llm_calls` keys verified in raw results); token counts are not.
- **Gap:** Efficiency comparisons (D 10.9 s vs B 1.2 s, `M8_FINAL_EXPERIMENT_REPORT.md` §11) lack token/cost normalization; free-tier studies can't report $ but can report tokens.
- **Improvement:** part of PR-2(2); plus aggregation: mean/median/p95 tokens per system per case in `m9_aggregated_summary.json` (new keys, additive).
- **Expected impact:** completes the operational-efficiency thesis section.
- **Effort / Priority:** S / P1 (same work as PR-2).

---

## 9. Web application

### WA-1. Run-detail depth: persist and surface the full agent trace

- **Current state:** `evaluation/system_d_agentic_rag.py:641–654` returns a slim dict (decision, identified clauses/parameters, iterations, termination_reason, traceability, hallucination, llm_calls, retrieval_calls, latency). The webapp stores that JSONB in `runs.result` (`webapp/db.py:183–192`) and shows a summary (decision, termination, clauses, parameters, verification summary, `README.md` §5). The agent controller internally keeps `self._trace` (`agent/controller.py:101,1798–1814`) but System D's slim result discards the detail.
- **Gap:** Users (and the thesis demo) cannot inspect *why*: no per-iteration retrieval queries/results, no M5 requirement/criterion JSON, no M5.7 issues, no M7 verification records, no M3 evaluation trace.
- **Improvement:** (1) Additive `detail` block in the result contract: `{iterations: [{proposal, actions, retrievals: [{strategy, query, top_units}], reasoning_output, validation_issues, evidence_verification, computability_states, m3_trace}], provenance_graph (EV-1), token_usage (PR-2)}` — behind a config flag `include_detail` default ON for webapp runs, OFF for frozen-experiment reproduction configs. (2) Webapp Evaluate view renders it as a collapsible per-iteration timeline; API `/api/runs/<id>` returns it.
- **Implementation sketch:** `evaluation/system_d_agentic_rag.py` accumulates the detail dict alongside the loop (data already passes through every stage); `webapp/backend.py` run handler passes the whole payload to storage; `webapp/static/app.js` timeline rendering (vanilla JS, no build step — keep it).
- **Validation:** `test/test_webapp_backend.py` extension (detail round-trip); end-to-end stub-provider run shows a complete timeline; frozen configs produce byte-identical slim results (regression test).
- **Expected impact:** turns the console into a genuine research-inspection tool; unblocks AG-2 instrumentation and BM-5.
- **Effort / Priority:** M / P1 (P0 as *instrumentation* for the research even if UI is deferred).
- **Dependencies / Risks:** JSONB size (a trace is ~50–200 kB — fine for Neon); never let detail capture change decisions (pure observation).

### WA-2. Benchmark job history persistence + resume

- **Current state:** benchmark jobs run in background threads with in-memory job state (`webapp/backend.py:971–1179`, `get_benchmark_job` deep-copies a snapshot); individual case runs are archived, but the job object (progress, per-case outcomes, metrics) is lost on restart; no resume.
- **Gap:** A 60-case v3 job dying at case 47 (server restart / provider quota) cannot resume; job metrics are not comparable over time.
- **Improvement:** Persist job state: new table `benchmark_jobs (job_id, user_id, config_json, status, cases_total, cases_done, results_json, metrics_json, created_at, updated_at)` + per-case rows reuse `runs`; on startup, mark interrupted jobs `abandoned`; add resume endpoint that continues from `cases_done` (idempotent per case — runner already flushes per-case, `M9_IMPLEMENTATION_CHANGE_REPORT.md` §1.2).
- **Validation:** webapp tests with a stub provider: kill/restart mid-job → resume completes; job list survives restart.
- **Expected impact:** v3 jobs become operationally survivable (quota interruptions are the norm per §8 evidence).
- **Effort / Priority:** M / P1.
- **Dependencies / Risks:** DB migration is additive (`CREATE TABLE IF NOT EXISTS` pattern already used, `webapp/db.py:155`).

### WA-3. Multi-user run quotas

- **Current state:** any authenticated user can start unlimited benchmark jobs (`webapp/backend.py` start_benchmark_job has no quota); keys are per-user encrypted (`provider_keys`).
- **Gap:** Multi-user deployment (a lab share) lets one user consume another's quota window via server-level env keys and starves CPU (corpus + embeddings per worker).
- **Improvement:** Per-user limits: max N concurrent jobs (1) and max M benchmark runs/day (configurable, default 3) enforced at job start; a visible quota indicator; env-key usage attributed per user in run records.
- **Implementation sketch:** `webapp/backend.py` job-start guard (count active jobs + today's jobs per user from DB); `429`-style error to the UI.
- **Validation:** webapp tests for the guard (start second job → rejected; reset at day boundary).
- **Expected impact:** safe multi-user operation; prerequisite for any non-localhost deployment.
- **Effort / Priority:** S / P2.
- **Dependencies / Risks:** none.

### WA-4. Export: CSV + PDF report

- **Current state:** no export; the console displays results only; a thesis-chapter PDF generator exists for experiments (`scripts/generate_thesis_chapter_pdf.py`, reportlab pinned in `requirements.txt`).
- **Gap:** Compliance users need an auditable artifact per evaluation (the traceable decision is the product).
- **Improvement:** (1) CSV export of history runs (columns = slim result keys); (2) PDF report per run: decision banner, provenance graph (EV-1) rendered as nested list/table, criteria + evidence verification, clause citations with retrieved text — reuse reportlab from the existing script's patterns; (3) benchmark job metrics export (JSON/CSV).
- **Implementation sketch:** server-side generation endpoints `/api/runs/<id>/export.pdf|csv` (reportlab server-side; CSV stdlib); frontend download buttons.
- **Validation:** webapp tests assert content-type + a smoke-parse of the PDF; visual spot-check.
- **Expected impact:** completes the "auditable compliance product" story; thesis demo material.
- **Effort / Priority:** M / P2.
- **Dependencies / Risks:** WA-1 (trace detail) for a meaningful report.

### WA-5. Streaming evaluation progress (SSE)

- **Current state:** the frontend polls job status (implied by `get_benchmark_job` snapshot API; no SSE/websocket endpoints in `webapp/backend.py` route table).
- **Gap:** Polling gives chunky UX for multi-minute multi-case jobs; no per-case push events.
- **Improvement:** Server-Sent Events endpoint `/api/benchmark-jobs/<id>/events` (stdlib `http.server` supports chunked writes — the backend is stdlib-only by design, `README.md` §5; keep zero-dependency). Events: case-started, case-finished (decision + latency), job-completed (metrics). In-memory pub-sub between worker thread and SSE response; graceful fallback to existing polling for older clients.
- **Validation:** webapp test with a slow stub case asserting event ordering; connection-drop safety.
- **Expected impact:** substantially better v3 job UX (60 cases × ~10 s ≈ 10 min).
- **Effort / Priority:** S–M / P2.
- **Dependencies / Risks:** stdlib server threading — test under concurrent SSE connections; no external server dependency allowed by project convention.

### WA-6. Deployment: Docker, binding, HTTPS

- **Current state:** `start_webapp.sh` + `PYTHONPATH=. python webapp/backend.py` on `127.0.0.1:8765` (`README.md` §4); no Dockerfile, no HTTPS, auth is scrypt + 14-day httpOnly sessions over plaintext HTTP if exposed.
- **Gap:** Any shared deployment (thesis demo, lab use) currently requires manual hardening; session cookies over plain HTTP leak.
- **Improvement:** (1) `Dockerfile` (python:3.14-slim, copy repo + `.venv` recipe or pip install from `requirements.txt`, `HCI` corpus + embeddings baked as a build-time copy), `.dockerignore`, `docker-compose.yml` with env vars (`NEON_DATABASE_URL`, provider keys) and a healthcheck on `/api/health`; (2) `--bind`/`--port` CLI args with a documented reverse-proxy (Caddy/nginx) TLS recipe rather than implementing TLS in-process; (3) hardening checklist: rate-limit auth endpoints, session TTL config, secure + SameSite cookie flags when served over TLS.
- **Validation:** container starts, `/api/health` OK, offline stub evaluation completes in-container; `test_webapp_backend.py` unaffected.
- **Expected impact:** one-command demo deployment; safe non-localhost operation.
- **Effort / Priority:** M / P2.
- **Dependencies / Risks:** secrets via env (never baked); image size (torch dependency — use CPU wheel; document ~2–3 GB image, acceptable).

---

## 10. Infrastructure / quality

### INF-1. CI: GitHub Actions running the full suite

- **Current state:** no CI config (verified: no `.github/` directory); 854 tests run only locally in ~3.5–8 s (`M9_IMPLEMENTATION_CHANGE_REPORT.md` §6 records 3.49 s at 648 tests); git repo with 17 commits, data artifacts tracked (79 files under `data/`, `git ls-files` verified).
- **Gap:** Nothing prevents regressions on other machines; frozen-artifact integrity is enforced only by convention + local hash checks.
- **Improvement:** `.github/workflows/ci.yml`: matrix Python 3.13/3.14 × OS (macos + ubuntu); steps: pip install -r requirements.txt (cache), `PYTHONPATH=. python -m pytest test/ -q`, plus an integrity job: `python scripts/verify_frozen_manifests.py` (new tiny script recomputing SHA-256 of every file listed in `data/benchmarks/compliance_benchmark_v2_manifest.json` and `M9_FINAL_INTEGRITY_FREEZE.md` §3's manifest — codify the manifest as `data/benchmarks/frozen_artifact_manifest.json` if not already machine-readable) failing the build on any mismatch.
- **Validation:** CI green on the current tree; deliberately corrupt a copy in a scratch branch to prove the integrity job fires (never on main).
- **Expected impact:** regression + tamper protection for every future change; cheapest item in this roadmap.
- **Effort / Priority:** S / **P0 (phase 0)**.
- **Dependencies / Risks:** model download in CI (MiniLM ~90 MB) — cache `~/.cache/huggingface` or run embedding-dependent tests with a fixture matrix (already partly cached per test design; verify which tests hit the network).

### INF-2. Pre-commit + formatting/lint baseline

- **Current state:** no `.pre-commit-config.yaml`, no formatter config (verified absent); code style is consistent by convention (docstring-heavy, explicit).
- **Gap:** Drift over a long handoff (tabs/spaces, unused imports, long lines) creates diff noise exactly where integrity matters.
- **Improvement:** `ruff` (lint + format) with a permissive initial config (line-length 100, select E/F/W plus isort), `.pre-commit-config.yaml` (ruff, ruff-format, end-of-file-fixer), one mechanical formatting commit clearly labeled as non-semantic (reviewable by `git diff --ignore-whitespace`).
- **Validation:** pre-commit run --all-files passes; full test suite unchanged after the formatting commit.
- **Effort / Priority:** S / P2.
- **Dependencies / Risks:** do the formatting commit BEFORE other branches start, to avoid rebase pain.

### INF-3. Type checking

- **Current state:** annotations are pervasive (`from __future__ import annotations` + typed dataclasses throughout, e.g., `retrieval/hybrid_retriever.py`); no mypy/pyright config (verified absent).
- **Gap:** Annotations are unchecked; refactors across the M5.7/M7/M3 contracts (VAL-*, EV-*) risk silent type drift.
- **Improvement:** `mypy` (or `pyright`) in strict-ish mode on the core packages first (`retrieval/`, `evaluation/`, `evidence/`, `agent/`, `llm/`), allowlist for legacy modules; CI job (extends INF-1).
- **Validation:** mypy clean on core packages; new code requires clean types (enforced in CI).
- **Effort / Priority:** M / P2.
- **Dependencies / Risks:** torch/sentence-transformers stubs may need `ignore_missing_imports`.

### INF-4. Test-speed and fixture hygiene

- **Current state:** full suite ~3.5–8 s (fast already); corpus + embeddings load ~10 s at webapp startup (`README.md` §15); `test/` has 59 files; some suites construct retrievers repeatedly (implied by corpus loading notes).
- **Gap:** Retrieval tests rebuilding the 1,483-unit index per test will multiply as §2 adds retriever variants; startup cost repeats in the webapp and every experiment runner.
- **Improvement:** (1) A session-scoped pytest fixture (`test/conftest.py`) building the lexical index + loading the frozen `.npz` embeddings once, plus a tiny 20-unit synthetic corpus for unit tests; (2) an on-disk lexical-index cache (pickle next to the npz, keyed by units SHA-256) loaded by `LexicalRetriever` and the webapp singleton (`webapp/backend.py:279` lazy singletons).
- **Validation:** suite time before/after (target: stays <10 s with reranker tests added); webapp startup time before/after.
- **Effort / Priority:** S / P2.
- **Dependencies / Risks:** cache invalidation keyed by content hash (never serve a stale index against a changed corpus — the v1/v2 corpus coexistence makes this essential).

### INF-5. Dependency & environment audit

- **Current state:** `requirements.txt` fully pinned (63 packages, exact versions — verified); `.venv/` shipped inside the checkout (`README.md` §4 "venv included"); `.gitignore` excludes `.venv/` (so the shipped copy is a convenience, not tracked); Python 3.14.
- **Gap:** No lockfile provenance (pip freeze is the lock), no SBOM, no documented upgrade policy; heavy pins (torch 2.14, transformers 5.17) mean silent incompatibilities if anyone re-resolves.
- **Improvement:** (1) `pip freeze > requirements.txt` discipline documented + a `make lock` target; (2) `pip-audit` in CI (fail on known CVEs, allowlist with expiry); (3) document the minimal runtime subset (webapp offline mode needs torch only for embeddings — consider a lazy-import so auth-only deployments skip it).
- **Validation:** pip-audit clean or annotated; offline webapp start without torch importable (if lazy-import implemented).
- **Effort / Priority:** S / P2.
- **Dependencies / Risks:** none.

### INF-6. Frozen-artifact backup: hash manifest + optional git-lfs

- **Current state:** frozen benchmarks + results are git-tracked (79 files under `data/`); hash manifests exist in prose form (`M8.3_FORENSIC_VALIDATION.md` §3, `M9_FINAL_INTEGRITY_FREEZE.md` §3); repo is local-only (17 commits; no remote configured — verify with `git remote -v` before relying on this).
- **Gap:** A single-disk repo holding the ONLY copy of every frozen experiment is an existential research risk; manifests are in markdown, not machine-checkable.
- **Improvement:** (1) `data/benchmarks/frozen_artifact_manifest.json` — machine-readable `{path, sha256, size, frozen_date}` for every frozen file, generated by `scripts/make_frozen_manifest.py` and verified by the CI integrity job (INF-1); (2) push the repo to a private remote (GitHub/GitLab) — artifacts total ~20 MB (data/ 14 MB + embeddings 4.2 MB *(measured via du)*), comfortably under git-lfs thresholds; lfs unnecessary unless models are committed (R-4 cache dir stays gitignored).
- **Validation:** `scripts/make_frozen_manifest.py --verify` exits 0; remote contains all frozen files (CI checkout passes integrity).
- **Expected impact:** the irreproducible-if-lost corpus of this thesis becomes durable.
- **Effort / Priority:** S / **P0 (phase 0)**.
- **Dependencies / Risks:** never rewrite history once pushed (manifests pin content).

---

## 11. Thesis / publishing artifacts

### TH-1. Regenerate the results chapter with M9 + Groq + ablations + v3

- **Current state:** `Chapter_X_Results_and_Discussion.pdf` exists (regenerated by `scripts/generate_thesis_chapter_pdf.py`); it predates at least the Groq and v2-corpus results (file at repo root; M8/M9 docs dated 2026-09-12..20).
- **Gap:** The chapter must ingest: M9 4-system table, ablation table (A1/A2/A3), Groq cross-provider table, v2-corpus experiment, M10 + v3 results as they land — all from frozen artifacts only.
- **Improvement:** Make the chapter generator artifact-driven: read `data/experiments/results/*/aggregated/*.json` + the significance reports (BM-3) and emit tables programmatically (extend the existing script; no hand-typed numbers). Add the ablation and provider sections; after v3, regenerate as the definitive record.
- **Validation:** every number in the regenerated PDF traces to an artifact path (spot-check 10 random cells).
- **Effort / Priority:** M / P1 (after v3: regenerate again).
- **Dependencies / Risks:** BM-1/PR-1 outputs; freeze dates respected (never regenerate from modified artifacts — impossible if INF-6 holds).

### TH-2. Reproducibility package

- **Current state:** reproduction instructions exist per experiment (`GROQ_PROVIDER_INTEGRATION.md` §5, `M9_IMPLEMENTATION_CHANGE_REPORT.md` §7, `README.md` §9–10); `--aggregate-only` mode rebuilds summaries without API calls; `PROJECT_MASTER_CONTEXT.md` §108–109 document preservation + reproducibility metadata.
- **Gap:** No single "reproduce the thesis tables" entry point; an examiner must piece together commands.
- **Improvement:** `scripts/reproduce_all.sh`: (1) run test suite; (2) verify frozen manifests (INF-6); (3) rebuild every aggregated summary from raw files (`--aggregate-only` per results dir); (4) recompute retrieval metrics from gold v1 + corpus (offline); (5) regenerate significance reports (BM-3); (6) regenerate the chapter PDF (TH-1). Plus `REPRODUCIBILITY.md` mapping each thesis table → command → artifact. Optionally: stub-provider end-to-end demo (no keys).
- **Validation:** run on a clean checkout with no API keys — everything except live-LLM tables must reproduce bit-identically (aggregates are deterministic recomputations).
- **Effort / Priority:** S–M / P1.
- **Dependencies / Risks:** INF-6; determinism of aggregation code paths.

### TH-3. Threats-to-validity section inputs

- **Current state:** threats documented across `M8_EXPERIMENTAL_VALIDITY_AUDIT.md` §8 (n=12, schema sensitivity, conservative bias), `M8_FINAL_EXPERIMENT_REPORT.md` §14, `M9_ABLATION_RESULTS.md` §4 (statistical honesty), `BENCHMARK_V3_DESIGN_PROPOSAL.md` §6 (ground-truth independence).
- **Gap:** Scattered; several known threats lack measured bounds (variance band, retrieval→decision linkage, gold-author bias).
- **Improvement:** Consolidate into a threats matrix: {threat, evidence file, mitigation status, residual risk}, fed by BM-4 (variance band), BM-5 (retrieval linkage), R-9 (gold split), BM-1 step 1 (independence protocol). Write as `THREATS_TO_VALIDITY.md` and mirror into the thesis chapter.
- **Effort / Priority:** S / P1.
- **Dependencies / Risks:** none (writing + consolidation).

### TH-4. Paper-target packaging

- **Current state:** the project has conference-shaped contributions (agentic RAG + deterministic verification; 0% false certainty; safety-ablation evidence) but no paper draft.
- **Improvement:** After v3: distill into a paper outline — claims: (1) verification architecture preserves safety across models/providers (evidence: A3 ablation, Groq run); (2) architecture amplifies rather than substitutes model capability (provider matrix); (3) necessity/computability controls cut unnecessary abstention (M8→M9 delta, powered on v3); (4) retrieval quality → decision accuracy bridge (BM-5). Target venues: NLP/ACL system demonstrations, JMLR applications track, or metrology journals (OIML Bulletin / Measurement).
- **Effort / Priority:** L / P2.
- **Dependencies / Risks:** BM-1, BM-3, BM-4, PR-1 complete first.

---

## 12. Handoff guide

### 12.1 Read order (first day)

1. `README.md` — 295 lines; the whole system in one pass (architecture §2, headline results §3, integrity rules §14, known limitations §16).
2. `PROJECT_MASTER_CONTEXT.md` — §1–8 (project identity, research question, why-LLM/why-RAG/why-deterministic rationales), §14–20 (expression system, three-valued logic, M3/M4 details + retrieval benchmark), §95–97 (what's active / next / NOT to do), §100 (research story).
3. `M9_IMPLEMENTATION_CHANGE_REPORT.md` — the current architecture's last delta (controls, tests, results §7b).
4. `M9_POST_EXPERIMENT_ERROR_ANALYSIS.md` — the two remaining misses + the two M10 candidate controls (this roadmap's M5-1).
5. `M9_ABLATION_RESULTS.md` + `GROQ_PROVIDER_INTEGRATION.md` — what is load-bearing (M7) and what is model-dependent.
6. This document — pick up the phase plan (§1.4).

### 12.2 Run order (first week, no API keys needed)

```bash
cd "/Volumes/It's Mine Too ,MF/OIML"        # quote the path — space + apostrophe
source .venv/bin/activate
PYTHONPATH=. python -m pytest test/ -q       # 854 tests, <10 s — must be green
PYTHONPATH=. python scripts/run_compliance_query.py --provider stub   # offline full pipeline
PYTHONPATH=. python webapp/backend.py        # console at http://127.0.0.1:8765
# rebuild any aggregated summary without API calls:
PYTHONPATH=. python scripts/run_m9_experimental_evaluation.py --aggregate-only \
    --output-dir data/experiments/results/m9_final_v2
```

Live runs need `GEMINI_API_KEY` / `GROQ_API_KEY` (env or Settings tab; `README.md` §7). Read `M9_ABLATION_RESULTS.md` §6 and `GROQ_PROVIDER_INTEGRATION.md` §2 BEFORE planning any live experiment — quota arithmetic first (PR-2).

### 12.3 Artifact map (where everything lives)

| Artifact | Path | Integrity |
|---|---|---|
| Compliance benchmark v2 (frozen) | `data/benchmarks/compliance_benchmark_v2.json` (+`_manifest.json`) | SHA-256 `4cd227df…80c23f3`, never modify |
| Retrieval gold v1 (frozen) | `data/benchmarks/retrieval_gold_v1.json` (40 queries) | frozen; author v2 per R-9 |
| Retrieval metrics (frozen) | `data/benchmarks/{hybrid_baseline,relationship_expansion,evaluation}_v1.json` | frozen baseline for §2 deltas |
| Corpora | `data/knowledge_base/retrieval_units_v1.json` (1,473) / `_v2.json` (1,483) / `r76_structure.json` | v1 frozen; v2 used by `m9_v2corpus_v1` |
| Embeddings | `data/embeddings/semantic_all-MiniLM-L6-v2_{v1,v2}.npz` | regenerate per model (R-4) into v3+ |
| Frozen experiment results | `data/experiments/results/{m8_final_v2, m9_final_v2, m9_ablation_*_v1, m9_groq_v1, m9_v2corpus_v1, m9_pilot_v2, m9_strong_model_*}` (+ `raw/`, `aggregated/`, manifests) | never modify; new runs → new dirs |
| Experiment configs | `data/experiments/*.json` (config-change logs in-file) | version, never overwrite |
| Raw per-case results | `<results-dir>/raw/system_{a,b,c,d}_*_results.json` (keys: case_id, predicted_decision, termination_reason, iterations, llm_calls, latency_seconds, …) | source of truth for `--aggregate-only` |
| Reports (M8/M9/…) | repo-root `M8_*.md`, `M9_*.md`, `GROQ_PROVIDER_INTEGRATION.md`, `BENCHMARK_V3_DESIGN_PROPOSAL.md` | append-only discipline |
| Webapp runtime data | `webapp/data/` (gitignored: db_url.txt, master.key, runs) | secrets — never commit |
| Tests | `test/` (59 files, 854 tests; `test_no_case_hardcoding.py` = leakage audit) | every change adds/updates tests |

### 12.4 Integrity rules (the five commandments, enforced)

1. Frozen benchmarks/results/configs are immutable; improvements are **versioned experiments** in new output directories (`M9_IMPLEMENTATION_CHANGE_REPORT.md` §1.3 pattern).
2. No case-specific production logic — `test/test_no_case_hardcoding.py` audits; extend it whenever a new benchmark file exists (BM-1 step 2).
3. The LLM never decides numbers (M3 evaluates / M7 verifies / M5.7 validates; `README.md` §1 design principle). New capabilities (VAL-3 table lookup, VAL-1 conversions) move numeric authority *into* deterministic code, never out.
4. Missing/conflicting evidence never yields PASS (A3 ablation shows what happens without this: 14.3% false PASS, `M9_ABLATION_RESULTS.md` §3). Any new conflict/partial logic (EV-2/EV-3) must be ablated on the benchmark before being claimed safe.
5. Report with bounded language: "reduces unnecessary abstention", never "eliminates hallucination" (`M9_IMPLEMENTATION_CHANGE_REPORT.md` §7b language discipline; `M8.6_FINAL_INTEGRITY_CHECK.md` §6).

### 12.5 30 / 60 / 90-day plan

**Days 1–30 (protect + measure + offline retrieval):**
- INF-1 CI, INF-6 manifest + remote backup (phase 0, ~2 days).
- R-10 candidate-ceiling recomputation (1 day) → informs whether R-1 or R-4/R-5 is the bigger lever.
- R-9 gold v2 authoring + freeze (~1 week elapsed, part-time).
- BM-3 significance harness + BM-2 per-class aggregation + BM-4 replicate protocol; run k=3 D-only replicates on v2 if quota allows (~126 calls).
- R-1 reranker + R-2 BM25 + R-3 sweep + R-4 embeddings on the dev split; freeze a hybrid-v2 config; held-out test report.
- Exit criteria: CI green; gold v2 frozen; hybrid v2 beats frozen hybrid on held-out R@10 by ≥ +0.05; variance band for v2 documented.

**Days 31–60 (M10 + benchmark v3):**
- M5-1 structure controls + M5-2 operator convention + M5-3 exemplars; versioned `m10_v1/` run on v2 (safety: 0% false rates preserved).
- VAL-1 unit registry (VAL-4 optional).
- BM-1 v3 authoring with derivation records (the long pole — start tooling week 5); validation gates; owner spot-check; freeze.
- First v3 runs: frozen M9 config all-systems + `m10` config.
- Exit criteria: m10 ≥ m9 on v2 with safety intact; v3 frozen (SHA-256) with 60/60 recompute pass; first v3 aggregates + McNemar table exist.

**Days 61–90 (definitive experiments + product + thesis):**
- Ablations A1/A2/A3 + retrieval-v2 (R-8) + Groq (PR-1) on v3; BM-5 bridge analysis; EV-1 provenance graph; AG-3 no-progress stop.
- TH-1 chapter regeneration + TH-2 reproducibility package + TH-3 threats matrix.
- WA-1 trace detail (+UI), WA-2 job persistence, WA-6 Docker; INF-2/3/4 as capacity allows.
- Exit criteria: statistically powered results table across ≥ 2 providers; reproducibility script runs keyless end-to-end; deployed console demo; the roadmap's remaining P2 items (AG-4, EV-2, M5-4, WA-4/5) become the clearly-scoped backlog for the next iteration.

---

## Appendix A. Item index

| ID | Section | Title | Effort | Priority |
|---|---|---|---|---|
| R-1 | §2 | Cross-encoder reranking | S | P0 |
| R-2 | §2 | BM25 lexical channel | S | P1 |
| R-3 | §2 | Weight/K/normalization sweep | S | P0 |
| R-4 | §2 | Embedding model upgrade | S | P0 |
| R-5 | §2 | Structural scoring + cross-references | M | P1 |
| R-6 | §2 | Adaptive K + multi-query RRF | M | P1 |
| R-7 | §2 | Hard negatives + calibration | S | P1 |
| R-8 | §2 | Hybrid-v2 consolidated experiment | S | P1 |
| R-9 | §2 | Retrieval gold v2 (dev/test split) | S–M | P0 |
| R-10 | §2 | Candidate-ceiling reporting | S | P0 |
| M5-1 | §3 | M10 structure-emission controls | S | P0 |
| M5-2 | §3 | Operator convention (eq/gte) | S | P1 |
| M5-3 | §3 | Few-shot exemplars | S | P1 |
| M5-4 | §3 | Self-consistency sampling | S | P2 |
| M5-5 | §3 | Reasoning-effort settings + model guidance | S | P2 |
| VAL-1 | §4 | Unit-aware quantities | S–M | P1 |
| VAL-2 | §4 | Interval arithmetic | M | P2 |
| VAL-3 | §4 | Table-driven criteria (R76 tables) | M | P1 |
| VAL-4 | §4 | Expression coverage extensions | S | P2 |
| VAL-5 | §4 | M5.7 reachability + unit lint | S | P2 |
| AG-1 | §5 | Query synthesis from parameters | S–M | P1 |
| AG-2 | §5 | Statistical strategy routing | M | P1 |
| AG-3 | §5 | Confidence stopping + adaptive budgets | S–M | P1 |
| AG-4 | §5 | Multi-requirement orchestration | M | P2 |
| EV-1 | §6 | Evidence-graph provenance | M | P1 |
| EV-2 | §6 | Conflict-resolution policy ladder | M | P2 |
| EV-3 | §6 | Partial-evidence scoring | S | P2 |
| BM-1 | §7 | Benchmark v3 execution plan | M–L | P0 |
| BM-2 | §7 | Per-error-class metrics | S | P0 |
| BM-3 | §7 | McNemar/bootstrap harness | S | P0 |
| BM-4 | §7 | Multi-seed run protocol | S/M | P0 |
| BM-5 | §7 | Retrieval→decision bridge | M | P1 |
| PR-1 | §8 | Provider/model matrix | M | P1 |
| PR-2 | §8 | Quota playbook + usage capture | S | P1 |
| PR-3 | §8 | Cost/latency tracking | S | P1 |
| WA-1 | §9 | Run-detail trace persistence + UI | M | P1 |
| WA-2 | §9 | Benchmark job persistence + resume | M | P1 |
| WA-3 | §9 | Multi-user quotas | S | P2 |
| WA-4 | §9 | CSV/PDF export | M | P2 |
| WA-5 | §9 | SSE progress streaming | S–M | P2 |
| WA-6 | §9 | Docker + TLS deployment | M | P2 |
| INF-1 | §10 | GitHub Actions CI + integrity job | S | P0 |
| INF-2 | §10 | Pre-commit + ruff | S | P2 |
| INF-3 | §10 | Type checking | M | P2 |
| INF-4 | §10 | Test fixtures + index caching | S | P2 |
| INF-5 | §10 | Dependency audit | S | P2 |
| INF-6 | §10 | Frozen-artifact manifest + remote backup | S | P0 |
| TH-1 | §11 | Chapter regeneration | M | P1 |
| TH-2 | §11 | Reproducibility package | S–M | P1 |
| TH-3 | §11 | Threats-to-validity matrix | S | P1 |
| TH-4 | §11 | Paper packaging | L | P2 |

## Appendix B. Recomputed-evidence provenance

All *(recomputed)* figures in this roadmap were derived on 2026-09-20 with `.venv/bin/python` (Python 3.14) directly from:
- `data/benchmarks/hybrid_baseline_results_v1.json` — per-method overall + `by_query_type` metrics; zero-recall type identification.
- `data/benchmarks/retrieval_gold_v1.json` — query-type and difficulty distributions.
- `data/benchmarks/relationship_expansion_results_v1.json` — per-K aggregates (improved/unchanged/degraded counts).
- `data/knowledge_base/retrieval_units_v{1,2}.json` — unit counts and type distributions (v1: 1,473 = 911 context/422 procedure/69 table/45 note/26 requirement; v2: 1,483).
- `data/experiments/results/{m9_final_v2,m9_ablation_*,m9_groq_v1,m9_v2corpus_v1}/raw/system_d_agentic_rag_results.json` — termination-reason distributions (Gemini M9: 2× `no_actionable_retrieval_plans`; Groq: 5× `no_actionable_retrieval_plans` + 2× `reasoning_generation_error`; gate-off: 3× `iteration_budget_exhausted`).
- `data/experiments/results/m9_v2corpus_v1/aggregated/m9_aggregated_summary.json` — v2-corpus run (83.3%, avg 2.58 LLM calls, 10.5 s).
- `PYTHONPATH=. .venv/bin/python -m pytest test/ --collect-only -q` — 854 tests collected.

No frozen file was modified during the preparation of this roadmap. Scratch computations were run in-memory from the JSON artifacts.
