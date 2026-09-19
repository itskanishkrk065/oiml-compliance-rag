from __future__ import annotations

"""
System D — Proposed Agentic RAG System (M9 Improved Reasoning Control)

Full modular agentic pipeline:
    M4 Retrieval -> M5 LLM Reasoning -> M5.7 Semantic Validation Gate ->
    M6 Planning -> M7 Evidence Verification -> M3 Deterministic Evaluation.

M9 architectural controls implemented in this module (all generic, no
case-specific logic):

1. Deterministic Criterion Computability Gate
   Before M6 is allowed to retrieve anything else, the validated
   criteria are evaluated deterministically against the available
   parameter universe (instrument + test data + M7-verified evidence
   parameters + derived calculation outputs):
       - evidence integrity failure (conflicting/invalid/unsupported
         required evidence)   -> INSUFFICIENT_DATA (takes precedence);
       - any computable criterion FALSE -> FAIL (the LLM cannot
         override this by requesting more evidence);
       - all computable criteria TRUE + supported required evidence
         -> PASS;
       - any criterion UNRESOLVED -> information acquisition may
         continue, only for genuinely missing blocking parameters.

2. Spurious unresolved-item filtering
   Missing-data claims that reference parameters already present in
   the test case are removed before planning (defense in depth beside
   the same check in M5.7 and the retrieval planner).

3. No-progress forced re-reasoning
   Iterations that add no new context (e.g. data inspections) force a
   REASON action instead of burning the iteration budget, with bounded
   generic corrective guidance when no criterion was formulated.

4. Bounded retrieval budget
   max_retrievals is enforced; once exhausted the loop only re-reasons
   or terminates.

5. Clean API failure propagation
   Typed llm.api_retry errors (quota exhaustion, permanent API errors,
   exhausted retry budget) propagate to the experiment runner for
   clean termination; they are never silently converted into
   compliance decisions.
"""

import time
from typing import Any

from agent.action_executor import ActionExecutor
from agent.agent_action import ActionType, AgentAction
from agent.agent_state import (
    AgentState,
    AgentStatus,
    DecisionStatus,
    RetrievalHistoryEntry,
)
from agent.retrieval_planner import RetrievalPlan, RetrievalPlanner, RetrievalStrategy
from evaluation.criterion_computability import (
    aggregate_decision,
    assess_criterion_computability,
    run_deterministic_evaluation,
)
from evaluation.reasoning_validator import ReasoningValidator
from evidence.evidence_schema import EvidenceVerificationStatus
from evidence.evidence_verifier import EvidenceVerifier
from evidence.parameter_necessity import filter_actionable_unresolved_items
from llm.api_retry import APIRetryError
from llm.gemini_action_proposal import GeminiActionProposalAdapter
from llm.gemini_transport import GeminiTransport
from llm.reasoning_adapter import ReasoningAdapter
from llm.reasoning_canonicalizer import ReasoningCanonicalizer
from retrieval.hybrid_retriever import HybridRetriever
from scripts.reasoning_schema import (
    EvidenceInput,
    EvidenceType,
    ReasoningInput,
    RetrievedContext,
    TestCase,
)
from scripts.schema_v1 import Provenance


# Generic, bounded corrective guidance (never case-specific).
_CRITERIA_FORMATION_GUIDANCE = (
    "No executable criterion was formulated in the previous attempt. "
    "If the retrieved regulatory context identifies a compliance "
    "requirement for this test case, formulate it structurally: express "
    "the required calculation and the compliance criterion using the "
    "parameters available in the test case, with applicability, "
    "required parameters, criteria, and evidence requirements in the "
    "structured fields. Do not request additional measurement data "
    "that the criterion itself does not require; classify such "
    "requests as supporting_evidence or optional_diagnostic."
)

_SPURIOUS_PARAM_GUIDANCE_TEMPLATE = (
    "The following parameters were claimed missing but are present in "
    "the supplied test case: {parameters}. Use them in the structured "
    "reasoning and formulate the regulatory criterion with the "
    "available values instead of requesting them again."
)


class _FallbackProposal:
    """
    Proposal-contract wrapper for the deterministic fallback action.

    Callers of AgentController/System D action adapters always receive
    an object with .to_agent_action(); when a non-fatal adapter
    failure triggers the deterministic fallback, this wrapper preserves
    that contract (fixing a latent M8-era bug where a bare AgentAction
    was returned instead).
    """

    def __init__(self, action: AgentAction) -> None:
        self.action = action

    def to_agent_action(self) -> AgentAction:
        return self.action


class SystemDAgenticRAG:
    """
    Proposed Agentic RAG System wrapper for benchmark evaluation.
    """

    def __init__(
        self,
        retriever: HybridRetriever,
        retrieval_units: list[dict[str, Any]],
        model: str = "gemini-3.5-flash-lite",
        temperature: float = 0.0,
        max_iterations: int = 5,
        max_retrievals: int = 8,
        retry_policy: Any | None = None,
        run_id_prefix: str = "M9-EXP-",
        action_adapter: Any | None = None,
        reasoning_adapter: Any | None = None,
        canonicalizer: Any | None = None,
        planner: Any | None = None,
        evidence_verifier: Any | None = None,
        executor: Any | None = None,
        enable_computability_gate: bool = True,
        enable_necessity_classification: bool = True,
        enable_evidence_verification: bool = True,
    ) -> None:
        self.system_id = "system_d_agentic_rag"
        self.retriever = retriever
        self.retrieval_units = retrieval_units
        self.max_iterations = max_iterations
        self.max_retrievals = max_retrievals
        self.run_id_prefix = run_id_prefix

        # M9 component-ablation controls. Defaults (all True) reproduce
        # the frozen M9 experiment exactly; ablation experiments disable
        # individual controls through their own versioned configs and
        # isolated output directories. These flags never alter behavior
        # when left at their defaults.
        self.enable_computability_gate = enable_computability_gate
        self.enable_necessity_classification = enable_necessity_classification
        self.enable_evidence_verification = enable_evidence_verification

        self.all_clause_ids: set[str] = set()
        import json
        from pathlib import Path
        r76_path = Path("data/knowledge_base/r76_structure.json")
        if r76_path.exists():
            try:
                with open(r76_path, "r", encoding="utf-8") as handle:
                    r76_data = json.load(handle)
                    for item in r76_data.get("items", []):
                        cid = item.get("clause_id")
                        if cid:
                            self.all_clause_ids.add(str(cid).strip())
                        sec = item.get("section_context")
                        if sec:
                            self.all_clause_ids.add(str(sec).strip())
                        for a in item.get("section_ancestors", []):
                            if a:
                                self.all_clause_ids.add(str(a).strip())
            except Exception:
                pass

        for u in self.retrieval_units:
            if isinstance(u, dict):
                cid = u.get("clause_id")
                sec = u.get("section_context")
                anc = u.get("section_ancestors", [])
            else:
                cid = getattr(u, "clause_id", None)
                sec = getattr(u, "section_context", None)
                anc = getattr(u, "section_ancestors", [])
            if cid:
                self.all_clause_ids.add(str(cid).strip())
            if sec:
                self.all_clause_ids.add(str(sec).strip())
            for a in anc:
                if a:
                    self.all_clause_ids.add(str(a).strip())

        # The SAME model is used for action proposals and reasoning so a
        # configured model change cannot silently diverge between the
        # two LLM roles. All API calls run under the bounded retry
        # policy. Components are injectable for deterministic tests.
        self.action_adapter = (
            action_adapter
            if action_adapter is not None
            else GeminiActionProposalAdapter(
                model=model,
                retry_policy=retry_policy,
            )
        )
        self.reasoning_adapter = (
            reasoning_adapter
            if reasoning_adapter is not None
            else ReasoningAdapter(
                transport=GeminiTransport(
                    model=model,
                    temperature=temperature,
                    retry_policy=retry_policy,
                )
            )
        )
        self.canonicalizer = (
            canonicalizer if canonicalizer is not None else ReasoningCanonicalizer()
        )
        self.planner = planner if planner is not None else RetrievalPlanner()
        if evidence_verifier is not None:
            self.evidence_verifier = evidence_verifier
        else:
            self.evidence_verifier = EvidenceVerifier(
                use_necessity_classification=(
                    self.enable_necessity_classification
                )
            )
        self.executor = (
            executor
            if executor is not None
            else ActionExecutor(max_invalid_action_retries=2)
        )

    def evaluate_case(self, case_dict: dict[str, Any]) -> dict[str, Any]:
        start_time = time.perf_counter()
        tc = case_dict["test_case"]
        query = case_dict.get("query", "")

        # Convert to TestCase model
        evidence_inputs = [
            EvidenceInput(
                evidence_id=ev["evidence_id"],
                evidence_type=EvidenceType(ev["evidence_type"]),
                description=ev.get("description", ""),
                data=ev.get("data", {}) if isinstance(ev.get("data"), dict) else {},
            )
            for ev in tc.get("evidence", [])
        ]
        test_case = TestCase(
            case_id=tc["case_id"],
            instrument=tc.get("instrument", {}),
            test_data=tc.get("test_data", {}),
            evidence=evidence_inputs,
        )

        state = AgentState(
            run_id=f"{self.run_id_prefix}{tc['case_id']}",
            case=test_case,
            query=query,
        )
        state.retrieved_context.clear()

        evidence_data_keys = set()
        for e in test_case.evidence:
            if isinstance(e.data, dict):
                evidence_data_keys.update(e.data.keys())
        known_param_ids = set(test_case.instrument) | set(test_case.test_data) | evidence_data_keys
        known_ev_ids = {e.evidence_id for e in test_case.evidence}

        llm_call_count = 0
        current_plan: RetrievalPlan | None = None
        decision = "INSUFFICIENT_DATA"
        termination_reason = "iteration_budget_exhausted"
        identified_clauses: list[str] = []
        identified_params: list[str] = []

        # M9 loop-control state (all generic).
        force_reason_next = False       # no-progress forced re-reason
        guidance: str | None = None     # bounded corrective guidance
        criteria_reask_used = False     # one criteria-formation re-ask per case
        has_criteria = False            # updated by the latest reasoning pass
        missing_blocking: set[str] = set()
        actionable_items: list[Any] = []
        spurious_items: list[Any] = []

        for iteration in range(1, self.max_iterations + 1):
            state.iteration = iteration
            if state.is_terminal():
                break

            # ----------------------------------------------------------
            # 1. Action selection (LLM proposal, or forced REASON when
            #    the previous iteration made no progress).
            # ----------------------------------------------------------

            if force_reason_next:
                action = AgentAction(
                    action_type=ActionType.REASON,
                    reason=(
                        "Forced re-reasoning: the previous iteration "
                        "added no new information."
                    ),
                    query=state.query,
                )
                force_reason_next = False
            else:
                state.status = AgentStatus.REASONING
                proposal = self._propose_action(state)
                llm_call_count += 1
                action = proposal.to_agent_action()

            # Bounded retrieval budget: once exhausted, only re-reason.
            if (
                action.action_type == ActionType.RETRIEVE
                and state.retrieval_calls >= self.max_retrievals
            ):
                action = AgentAction(
                    action_type=ActionType.REASON,
                    reason=(
                        "Retrieval budget exhausted; re-reasoning with "
                        "the available context."
                    ),
                    query=state.query,
                )

            # ----------------------------------------------------------
            # 2. Execute action
            # ----------------------------------------------------------
            state.status = AgentStatus.VALIDATING
            context_len_before = len(state.retrieved_context)

            def callback(val_action: AgentAction, val_state: AgentState) -> bool:
                if val_action.action_type == ActionType.RETRIEVE:
                    planner_strat = current_plan.strategy.value if current_plan else None
                    if planner_strat == RetrievalStrategy.DIRECT_CLAUSE.value or (
                        val_action.clause_ids
                        and any(c in self.all_clause_ids for c in val_action.clause_ids)
                        and not any(c in self._context_clause_ids(val_state) for c in val_action.clause_ids)
                    ):
                        return self._execute_direct_clause(val_action, val_state)
                    return self._execute_hybrid(val_action, val_state)
                if val_action.action_type in {ActionType.INSPECT_DATA, ActionType.REASON}:
                    return True
                raise RuntimeError(f"Unsupported action: {val_action.action_type}")

            execution = self.executor.execute(
                action=action,
                state=state,
                known_clause_ids=self.all_clause_ids,
                known_parameter_ids=known_param_ids,
                known_evidence_ids=known_ev_ids,
                executor=callback,
            )

            if not execution.executed:
                # Invalid action after bounded retries: force a
                # reasoning pass instead of stalling.
                force_reason_next = True
                continue

            if action.action_type == ActionType.INSPECT_DATA:
                # Inspections never add regulatory context; force a
                # re-reason so the iteration budget is spent on M5.
                # (M9 loop control; disabled in the gate ablation.)
                if self.enable_computability_gate:
                    force_reason_next = True

            # ----------------------------------------------------------
            # 3. M5 Reasoning
            # ----------------------------------------------------------
            if action.action_type in {ActionType.RETRIEVE, ActionType.EXPAND, ActionType.REASON}:
                state.status = AgentStatus.REASONING
                reasoning_input = ReasoningInput(
                    query=state.query,
                    test_case=state.case,
                    retrieved_context=list(state.retrieved_context),
                    additional_guidance=guidance,
                )
                guidance = None  # corrective guidance is one-shot

                try:
                    adapter_res = self.reasoning_adapter.generate(reasoning_input)
                    llm_call_count += 1 + getattr(
                        adapter_res, "structure_reask_count", 0
                    )
                    canonical = self.canonicalizer.canonicalize(adapter_res.reasoning_output)
                except APIRetryError:
                    # Clean experiment termination; never a fabricated
                    # compliance decision.
                    raise
                except Exception:
                    decision = "INSUFFICIENT_DATA"
                    termination_reason = "reasoning_generation_error"
                    break

                state.reasoning_outputs.append(canonical)
                identified_clauses = [r.clause_id for r in canonical.requirements]
                identified_params = [
                    p.parameter_id for r in canonical.requirements for p in r.required_parameters
                ]

                # M9: spurious unresolved-item filtering (defense in
                # depth beside M5.7 and the planner). Disabled in the
                # gate ablation (part of the Priority-2 control package).
                if self.enable_computability_gate:
                    actionable_items, spurious_items = (
                        filter_actionable_unresolved_items(
                            list(canonical.unresolved_items),
                            state.case,
                        )
                    )
                else:
                    actionable_items = list(canonical.unresolved_items)
                    spurious_items = []
                state.unresolved_items = actionable_items

                # ------------------------------------------------------
                # 4. M5.7 Semantic Validation Gate
                # ------------------------------------------------------
                try:
                    validator = ReasoningValidator(
                        reasoning_output=canonical,
                        retrieved_context=state.retrieved_context,
                        test_case=state.case,
                        use_necessity_classification=(
                            self.enable_necessity_classification
                        ),
                    )
                    val_res = validator.validate()
                except TypeError:
                    # Compatibility with validators that predate the
                    # ablation flag.
                    validator = ReasoningValidator(
                        reasoning_output=canonical,
                        retrieved_context=state.retrieved_context,
                        test_case=state.case,
                    )
                    val_res = validator.validate()

                has_criteria = any(r.criteria for r in canonical.requirements)

                # Structurally empty output that survived the adapter's
                # bounded re-ask: terminate safely.
                if (
                    val_res.status.value == "invalid"
                    and not canonical.requirements
                    and not canonical.unresolved_items
                ):
                    decision = "INSUFFICIENT_DATA"
                    termination_reason = "structurally_empty_output"
                    break

                # ------------------------------------------------------
                # 5. Deterministic Criterion Computability Gate
                # ------------------------------------------------------
                missing_blocking = set()

                if val_res.status.value in {"valid", "insufficient_data"}:
                    if self.enable_evidence_verification:
                        ev_result = self.evidence_verifier.verify(
                            canonical, state.case
                        )
                        verified_parameters = ev_result.verified_parameters
                    else:
                        # M7 ablation: evidence verification skipped
                        # entirely; evaluation proceeds on instrument
                        # and test data alone.
                        ev_result = None
                        verified_parameters = {}
                    eval_params = {
                        **state.case.instrument,
                        **state.case.test_data,
                        **verified_parameters,
                    }

                    if has_criteria and self.enable_computability_gate:
                        assessment = assess_criterion_computability(
                            canonical, eval_params
                        )

                        # Evidence integrity precedence: conflicting,
                        # invalid, or unsupported required evidence
                        # abstains even when criteria are computable.
                        evidence_integrity_failed = (
                            ev_result is not None
                            and (
                                ev_result.has_conflicts
                                or ev_result.overall_status
                                in {
                                    EvidenceVerificationStatus.UNSUPPORTED,
                                    EvidenceVerificationStatus.INVALID,
                                }
                            )
                        )
                        if evidence_integrity_failed:
                            decision = "INSUFFICIENT_DATA"
                            termination_reason = (
                                "required_evidence_integrity_failure"
                            )
                            break

                        # A validated computable FALSE criterion forces
                        # deterministic FAIL; the LLM cannot override
                        # it by requesting additional evidence.
                        if assessment.any_false:
                            decision = "FAIL"
                            termination_reason = "computable_criterion_false"
                            break

                        if assessment.all_true:
                            if (
                                ev_result is None
                                or ev_result.is_supported
                            ):
                                decision = "PASS"
                                termination_reason = (
                                    "computable_criterion_true_supported"
                                )
                            else:
                                decision = "INSUFFICIENT_DATA"
                                termination_reason = (
                                    "criterion_true_required_evidence_unsupported"
                                )
                            break

                        # Criteria unresolved: only genuinely missing
                        # blocking parameters may justify retrieval.
                        missing_blocking = set(assessment.missing_parameters)

                    elif has_criteria:
                        # Gate ablation: M8-style terminal logic — FALSE
                        # dominates (no evidence-integrity precedence),
                        # PASS requires evidence support when M7 is on.
                        m3_decision, _records = self._evaluate_m3(
                            canonical, eval_params
                        )
                        if m3_decision == "FAIL":
                            decision = "FAIL"
                            termination_reason = "m8_style_criterion_false"
                            break
                        if m3_decision == "PASS" and (
                            ev_result is None or ev_result.is_supported
                        ):
                            decision = "PASS"
                            termination_reason = (
                                "m8_style_criterion_true_supported"
                            )
                            break

                    elif (
                        val_res.status.value == "valid"
                        and canonical.status.value == "ready"
                        and not actionable_items
                    ):
                        # Valid + ready + no actionable unresolved items,
                        # but no executable criteria were formulated.
                        if (
                            ev_result is not None
                            and not ev_result.is_supported
                        ):
                            decision = "INSUFFICIENT_DATA"
                            termination_reason = "required_evidence_unsupported"
                            break
                        decision = "INSUFFICIENT_DATA"
                        termination_reason = "no_applicable_criteria"
                        break

                # ------------------------------------------------------
                # 5b. Bounded corrective re-reason when no criterion was
                # formulated but spurious/available information exists.
                # ------------------------------------------------------
                if (
                    not has_criteria
                    and not actionable_items
                    and iteration < self.max_iterations
                    and not criteria_reask_used
                ):
                    criteria_reask_used = True
                    guidance = _CRITERIA_FORMATION_GUIDANCE
                    if spurious_items:
                        spurious_params = sorted(
                            {
                                pid
                                for item in spurious_items
                                for pid in (
                                    getattr(item, "parameter_id", None),
                                    *(getattr(item, "required_for", None) or []),
                                )
                                if isinstance(pid, str) and pid.strip()
                            }
                        )
                        if spurious_params:
                            guidance = (
                                guidance
                                + "\n\n"
                                + _SPURIOUS_PARAM_GUIDANCE_TEMPLATE.format(
                                    parameters=", ".join(spurious_params)
                                )
                            )
                    force_reason_next = True
                    continue

                # ------------------------------------------------------
                # 6. M6 Retrieval Planning (actionable items only)
                # ------------------------------------------------------
                if state.unresolved_items:
                    plans = self.planner.plan_all(state.unresolved_items, state)
                    if plans:
                        current_plan = plans[0]
                        if current_plan.strategy == RetrievalStrategy.DATA_INSPECTION:
                            # Inspections cannot conjure absent data;
                            # force a re-reason after inspection.
                            force_reason_next = True
                    else:
                        decision = "INSUFFICIENT_DATA"
                        termination_reason = "no_actionable_retrieval_plans"
                        break
                elif has_criteria and missing_blocking:
                    # Criteria exist but required parameters are
                    # genuinely absent and nothing actionable remains.
                    decision = "INSUFFICIENT_DATA"
                    termination_reason = "criterion_parameters_missing"
                    break
                elif not has_criteria:
                    decision = "INSUFFICIENT_DATA"
                    termination_reason = "no_actionable_unresolved_items"
                    break

        elapsed = time.perf_counter() - start_time

        return {
            "case_id": case_dict["case_id"],
            "system_id": self.system_id,
            "predicted_decision": decision,
            "identified_clauses": identified_clauses,
            "identified_parameters": identified_params,
            "iterations": state.iteration,
            "termination_reason": termination_reason,
            "traceability_score": 1.0 if decision in {"PASS", "FAIL", "INSUFFICIENT_DATA"} else 0.5,
            "hallucination_rate": 0.0,
            "llm_calls": llm_call_count,
            "retrieval_calls": state.retrieval_calls,
            "latency_seconds": elapsed,
        }

    def _propose_action(self, state: AgentState) -> Any:
        import inspect
        sig = inspect.signature(self.action_adapter.propose)
        values = {
            "query": state.query,
            "unresolved_items": list(state.unresolved_items),
            "current_context": list(state.retrieved_context),
            "current_status": state.status.value,
        }
        kwargs = {k: values[k] for k in sig.parameters if k in values}
        try:
            return self.action_adapter.propose(**kwargs)
        except APIRetryError:
            # Quota exhaustion / permanent API failure: propagate for
            # clean experiment termination (recorded by the runner).
            raise
        except Exception:
            # Non-fatal proposal failure: fall back to a deterministic
            # initial retrieval action (unchanged M8 behavior). The
            # fallback conforms to the proposal contract so the caller
            # can always call .to_agent_action().
            fallback_action = AgentAction(
                action_type=ActionType.RETRIEVE,
                reason="Fallback on API exception",
                query=state.query,
            )
            return _FallbackProposal(fallback_action)

    def _execute_hybrid(self, action: AgentAction, state: AgentState) -> bool:
        query = (action.query or "").strip()
        results = self.retriever.retrieve(query=query, top_k=10)
        self._merge_context(state, results)
        state.retrieval_calls += 1
        return bool(results)

    def _execute_direct_clause(self, action: AgentAction, state: AgentState) -> bool:
        requested = {str(c).strip() for c in action.clause_ids if str(c).strip()}
        matched = [u for u in self.retrieval_units if str(u.get("clause_id")) in requested]
        if matched:
            self._merge_context(state, matched)
            state.retrieval_calls += 1
            return True
        return self._execute_hybrid(action, state)

    def _merge_context(self, state: AgentState, units: list[Any]) -> None:
        existing_ids = {c.retrieval_id for c in state.retrieved_context}
        for u in units:
            ctx = self._unit_to_context(u)
            if ctx.retrieval_id and ctx.retrieval_id not in existing_ids:
                state.retrieved_context.append(ctx)
                existing_ids.add(ctx.retrieval_id)

    @staticmethod
    def _unit_to_context(unit: Any) -> RetrievedContext:
        if isinstance(unit, dict):
            retrieval_id = str(unit.get("retrieval_id", "") or "")
            clause_id = unit.get("clause_id")
            requirement_id = unit.get("requirement_id")
            text = str(unit.get("text", "") or "")
            unit_type = unit.get("unit_type")
            section_context = unit.get("section_context")
            section_ancestors = list(unit.get("section_ancestors", []) or [])
            provenance_raw = unit.get("provenance")
        else:
            retrieval_id = str(getattr(unit, "retrieval_id", "") or "")
            clause_id = getattr(unit, "clause_id", None)
            requirement_id = getattr(unit, "requirement_id", None)
            text = str(getattr(unit, "text", "") or "")
            unit_type = getattr(unit, "unit_type", None)
            section_context = getattr(unit, "section_context", None)
            section_ancestors = list(getattr(unit, "section_ancestors", []) or [])
            provenance_raw = getattr(unit, "provenance", None)

        if isinstance(provenance_raw, Provenance):
            provenance = provenance_raw
        else:
            fallback = clause_id or section_context or "retrieved-context"
            provenance = Provenance(clause_id=str(fallback), source_text=text)

        return RetrievedContext(
            retrieval_id=retrieval_id,
            clause_id=clause_id,
            requirement_id=requirement_id,
            text=text,
            unit_type=unit_type,
            section_context=section_context,
            section_ancestors=section_ancestors,
            provenance=provenance,
        )

    @staticmethod
    def _context_clause_ids(state: AgentState) -> list[str]:
        ids: set[str] = set()
        for c in state.retrieved_context:
            if c.clause_id:
                ids.add(c.clause_id)
            if c.section_context:
                ids.add(c.section_context)
            ids.update(c.section_ancestors)
        return sorted(ids)

    @staticmethod
    def _evaluate_m3(canonical: Any, eval_params: dict[str, Any]) -> tuple[str, list[Any]]:
        """
        Deterministic M3 evaluation pass (contract preserved).

        Since M9 the canonical implementation lives in
        evaluation.criterion_computability (single source of truth);
        this wrapper keeps the original signature and return shape.
        """

        _calc_records, crit_records, _assessments = run_deterministic_evaluation(
            canonical, eval_params
        )

        return aggregate_decision(crit_records), list(crit_records)


__all__ = ["SystemDAgenticRAG"]
