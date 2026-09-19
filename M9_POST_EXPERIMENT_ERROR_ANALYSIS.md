# M9 POST-EXPERIMENT ERROR ANALYSIS

Date: 2026-09-19
Scope: root-cause analysis of the two remaining System D misses in the frozen M9 main experiment (`m9_final_v2/`): **COMP-003** and **COMP-012**. Both are conservative `INSUFFICIENT_DATA` abstentions on `PASS` ground truth. Diagnostic only — per project discipline, nothing is patched in the frozen experiment.

---

## 1. Raw evidence

| Case | Category | Expected | Predicted | Termination reason | Iters / LLM / Retrieval | Identified clauses / params |
|---|---|---|---|---|---|---|
| COMP-003 | boundary_mpe | PASS | INSUFFICIENT_DATA | `no_actionable_retrieval_plans` | 1 / 2 / 1 | **empty / empty** |
| COMP-012 | multi_clause_chain | PASS | INSUFFICIENT_DATA | `no_actionable_retrieval_plans` | 2 / 3 / 1 | **empty / empty** |

Both cases supply everything the criteria need (COMP-003: `observed_error=0.01`, `MPE=0.01`, clause 3.5.1; COMP-012: scale intervals 3000 within Class III limits and `observed_error=0.012 ≤ MPE=0.015` across 3.1.1/3.1.2/3.5.1). The criteria were computable in principle — M3 never got the chance to evaluate them.

## 2. Root cause (shared failure class)

`identified_clauses` and `identified_parameters` are empty for both cases: **M5 never emitted a structured requirement in any reasoning pass.** The decision-relevant reasoning stayed in free-text fields and/or unresolved items.

Reconstruction from termination reasons and call accounting:

- **COMP-003** (1 iteration, 2 LLM calls = 1 action proposal + 1 reasoning): the M5 output contained no requirements but at least one unresolved item that survived the spurious filter (i.e., it was not merely a claimed-missing-but-available parameter), and the retrieval planner could derive **no legal plan** for it (no structured parameter/clause references and no plannable prose) → `no_actionable_retrieval_plans` → safe abstention. Because an unresolved item existed, the adapter's structural re-ask did not fire — by design, outputs carrying unresolved items are treated as legitimate insufficient-data reports, not formatting failures.
- **COMP-012** (2 iterations, 3 LLM calls = 1 proposal + 2 reasonings): the corrective loop-level re-ask DID engage (iteration 2 was a forced re-reason with the criteria-formation guidance), and the second M5 output still contained no structured requirements, ending in the same unplannable-unresolved abstention. The bounded corrective mechanism was exercised and exhausted as designed.

Error classification: **LLM_REASONING_ERROR (structure-emission failure)** — the model expressed the case reasoning in prose/unresolved items instead of the structured `requirements` array. Both terminations are conservative, bounded, fully traceable (`hallucination_rate 0.0`, `traceability 1.0`), and made no unsafe decision.

## 3. Why this differs from the pilot

The 4-case pilot ran on `gemini-3.5-flash`, which structured COMP-003 correctly (PASS, `computable_criterion_true_supported`). The main experiment ran on `gemini-3.5-flash-lite` (the M8-identical baseline model), which did not. This is consistent with the run-to-run output variability at temperature 0.0 already documented in M8 §14.2 (COMP-003 and COMP-011 changed failure modes across M8 runs on the same model): the structure-emission failure class is model- and prompt-sensitive. The stronger-model ablation directly probes this hypothesis.

## 4. Relation to documented limitations

This is precisely residual limitation §8.1/§8.2 of `M9_IMPLEMENTATION_CHANGE_REPORT.md`: the controls *reduce unnecessary abstention* and *prevent retrieval past computable criteria*, but they cannot synthesize structure the LLM never emits. The M9 controls behaved exactly as specified in these two cases: they bounded the loop (1–2 iterations, no retrieval spiral), applied the corrective re-ask where eligible, and abstained safely rather than guessing.

## 5. Candidate generic controls for a future iteration (documented, NOT implemented)

These are architecture-level candidates for a versioned follow-up experiment (e.g. M10). Neither was implemented in M9 and neither may be patched into the frozen experiment:

1. **Extend structural re-ask to "requirements-empty with unplannable unresolved items."** Currently the bounded re-ask fires only for fully-empty outputs (no requirements AND no unresolved items). An output with requirements empty, no criteria, and unresolved items that the planner cannot act on is equally structurally unproductive; a bounded corrective re-ask (same budget discipline, guidance instructing structured requirement formulation) is a generic, non-case-specific control.
2. **Planner fallback for under-specified unresolved items.** When an unresolved item lacks structured references (no parameter/clause IDs) and matches no strategy keywords, deriving a HYBRID_SEARCH plan from the item description/query (instead of no plan) gives retrieval one bounded chance to ground the requirement before abstaining.

Expected effect: converts a subset of this abstention class into structured reasoning passes. Expected risk: additional LLM calls and iterations on genuinely-unanswerable cases — must be measured, not assumed.

## 6. Thesis-facing summary

- 10/12 (83.3%) with 0% false PASS / false FAIL / false certainty, hallucination 0.0, traceability 1.000.
- All four necessary abstentions correct (abstention recall 100%).
- Both misses share one root cause (structure emission), are conservative, and are bounded — the system failed safely, exactly as designed.

---

## 7. Addendum (2026-09-20): criterion-formulation ambiguity exposed by the live demo

A live end-to-end demonstration run (new §3.6.2.2 case: Max=30, tare=0, n=6 → required load 6.0; applied load **8.0**) produced FAIL via `computable_criterion_false`. Root cause inspection of the raw M5 output showed the model formulated the correct calculation chain (`(Max + tare)/(n−1)`) but chose criterion operator **`eq`** (applied load shall equal the required fraction — the most literal reading of §3.6.2.2) instead of the `gte` convention used by the benchmark ground truth.

Why this matters:

1. **Not a bug and not patchable within discipline** — both readings are defensible interpretations of the regulation; the system's deterministic layers faithfully evaluated the formulated criterion, which is exactly the designed behavior.
2. **Invisible to the frozen benchmark** — COMP-004 (6.0 = 6.0) and COMP-005 (8.0 < 10.0) yield identical outcomes under `eq` and `gte`. An *over-applied* load case (applied > required) is the only shape that distinguishes them, and the benchmark contains none.
3. **Actionable for benchmark v3** — an "over-applied support load" case category has been added to `BENCHMARK_V3_DESIGN_PROPOSAL.md`; the ground truth must state the applicable operator convention explicitly (with regulatory justification).

The demonstration case shipped in `scripts/run_compliance_query.py` was changed to the boundary value (applied = 6.0 = required), which yields PASS under both readings, so the demo is robust to either formulation.
