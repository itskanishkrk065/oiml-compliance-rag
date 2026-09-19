# BENCHMARK V3 — DESIGN PROPOSAL (for approval before authoring)

Date: 2026-09-19
Status: DRAFT — awaiting experiment-owner approval. Nothing in this document modifies the frozen v2 benchmark or any frozen experiment.

---

## 1. Motivation

The frozen 12-case benchmark cannot establish statistical significance: M9-D 10/12 vs M8-D 8/12 gives McNemar p ≈ 0.63 (4 discordant pairs). The M8 validity audit (§8) and M8 final report (§14) both call for 50+ cases. Benchmark v3 is the designated experiment for that.

## 2. Design principles (unchanged from v2 discipline)

1. Ground truth is derived **from the regulation text** (OIML R 76-1:2006, `r76_structure.json`), not from any system's output.
2. Every case's expected decision must be independently recomputable (auditable derivation: clause → formula → criterion → decision from case inputs).
3. Cases are synthetic/controlled so failure modes can be deliberately planted one at a time.
4. Authored as `compliance_benchmark_v3.json` + SHA-256 freeze manifest; v2 remains untouched.
5. No production logic may reference v3 case IDs or contents (enforced by the existing `test_no_case_hardcoding.py`, extended to the v3 file's presence).

## 3. Proposed case matrix (n = 60)

| Dimension | Categories | Count |
|---|---|---|
| Correct-compliance PASS | boundary equality (error = MPE exactly), eccentricity n>4 and n≤4, warm-up, multi-requirement chains | 15 |
| Correct-violation FAIL | MPE exceeded by margin, insufficient support load, n≤4 applicability, tare-effect variants | 15 |
| Operator-convention traps | **over-applied support load (applied > required — distinguishes `eq` vs `gte` readings of §3.6.2.2; found in live demo 2026-09-20)**, equality-boundary MPE, tolerance-band cases | 4 |
| Necessary INSUFFICIENT_DATA | missing single required parameter, missing evidence record, conflicting evidence, null values | 12 |
| Applicability traps | wrong accuracy class (II/IIII), n boundary (n=4 vs n=5), clause not applicable | 6 |
| Structure traps for LLMs | computable FALSE with tempting extra-data request (COMP-005 class), conjunctive readings (COMP-011 class), criteria needing definition lookup (3.x/5.x cross-references) | 8 |
| Multi-clause chains | 3+ clauses, one failing link (FAIL), all passing (PASS) | 4 |

Coverage requirements:
- Every `Param`/clause family already exercised by v2 stays represented (comparability).
- ≥ 20% of cases reuse v2 categories with different values (regression continuity).
- Difficulty labels (easy/medium/hard) balanced within each row.
- Instrument variety: Max ∈ {6, 15, 30, 50, 100, 300 kg}, e ∈ {0.001 … 0.05}, classes III (majority) + IIII + II minority, n ∈ {3, 4, 5, 6, 8}.

## 4. Ground-truth derivation protocol

For each case, a deterministic derivation record is authored alongside the ground truth:

```text
case inputs → applicable clause(s) (from regulation text)
            → formula (quoted from r76_structure clause text)
            → computed values (arithmetic shown)
            → criterion outcome (TRUE/FALSE/UNRESOLVED)
            → expected decision + expected unresolved conditions
```

Validation pass (independent of authoring):
1. Script check: all PASS/FAIL ground truths recomputed by the deterministic rule table (System A's evaluator logic, extended where needed) must match the authored expectation.
2. Manual spot-check of ≥ 20% of cases by the experiment owner.
3. Freeze: SHA-256 manifest, then never mutated (version v3.1, v3.2… for genuine semantic changes).

## 5. Execution plan (after authoring + freeze)

- Configs: `m9_benchmark_v3_config.json` (M9-D, frozen controls, `gemini-3.5-flash-lite`) + optionally the strong-model variant; isolated output `results/m9_benchmark_v3_v1/`.
- Primary analysis: McNemar's test on paired M8-architecture vs M9-architecture predictions (M8-behavior obtained via the existing gate-off ablation, not by unfreezing M8) + per-class F1s, safety metrics, abstention precision/recall as secondary.
- Sample size: n=60 gives ≈ 80% power to detect a 15–20 percentage-point paired difference at α=0.05 when discordant pairs are ≈ one third of cases (verified with an exact binomial calculation before authoring final n).

## 6. Risks / decisions needed from you

1. **Authoring effort**: ~60 cases with derivation records — I draft, you spot-check (recommended), or you author and I validate.
2. **Ground-truth independence**: I authored/modified system code; independent verification of ground truth by you (or a third pass) is what makes the independence claim defensible in the thesis.
3. **n and mix**: approve or adjust the matrix above (e.g., more structure-trap cases if the structure-emission failure class is the thesis focus).
4. **Which systems run on v3**: M9-D only (cheap, primary question), or all four systems (full comparison, ~5× the API cost).
