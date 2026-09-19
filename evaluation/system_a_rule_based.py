from __future__ import annotations

"""
System A — Rule-Based Deterministic Baseline

Evaluates compliance using hardcoded deterministic rules directly
through the M3 evaluation engine without LLM reasoning or semantic retrieval.
"""

from typing import Any
import time

from evaluation.evaluator import EvaluationResult, EvaluationState, evaluate
from scripts.schema_v1 import (
    ArithmeticExpression,
    ComparisonExpression,
    LiteralExpression,
    ParameterReferenceExpression,
)


class SystemARuleBased:
    """
    Deterministic rule-based compliance evaluation baseline.
    """

    def __init__(self) -> None:
        self.system_id = "system_a_rule_based"

    def evaluate_case(self, case_dict: dict[str, Any]) -> dict[str, Any]:
        start_time = time.perf_counter()
        tc = case_dict["test_case"]
        query = case_dict.get("query", "").lower()

        instrument = tc.get("instrument", {})
        test_data = tc.get("test_data", {})
        evidence_list = tc.get("evidence", [])

        # Build combined parameter surface
        params: dict[str, Any] = {}
        params.update(instrument)
        params.update(test_data)
        for ev in evidence_list:
            if isinstance(ev.get("data"), dict):
                params.update(ev["data"])

        # Determine which rule applies based on query / clause intent
        if "3.5.1" in query or "mpe" in query or "indication error" in query:
            decision, clauses, used_params = self._evaluate_mpe_rule(params, evidence_list)
        elif "3.6.2.2" in query or "eccentric" in query or "support" in query:
            decision, clauses, used_params = self._evaluate_eccentricity_rule(params, evidence_list)
        elif "5.3.5" in query or "warm-up" in query or "warmup" in query:
            decision, clauses, used_params = self._evaluate_warmup_rule(params, evidence_list)
        elif "3.10.4.6" in query or "module" in query or "certificate" in query:
            decision, clauses, used_params = self._evaluate_module_cert_rule(params, evidence_list)
        else:
            decision = "INSUFFICIENT_DATA"
            clauses = []
            used_params = []

        elapsed = time.perf_counter() - start_time

        return {
            "case_id": case_dict["case_id"],
            "system_id": self.system_id,
            "predicted_decision": decision,
            "identified_clauses": clauses,
            "identified_parameters": used_params,
            "traceability_score": 1.0 if decision in {"PASS", "FAIL", "INSUFFICIENT_DATA"} else 0.5,
            "hallucination_rate": 0.0,
            "llm_calls": 0,
            "retrieval_calls": 0,
            "latency_seconds": elapsed,
        }

    def _evaluate_mpe_rule(
        self,
        params: dict[str, Any],
        evidence_list: list[dict[str, Any]],
    ) -> tuple[str, list[str], list[str]]:
        clauses = ["3.5.1"]
        used_params = ["observed_error", "MPE"]

        # Check for conflicting evidence in multiple records
        obs_errors = []
        for ev in evidence_list:
            if isinstance(ev.get("data"), dict) and "observed_error" in ev["data"]:
                obs_errors.append(ev["data"]["observed_error"])
        if len(set(obs_errors)) > 1:
            return "INSUFFICIENT_DATA", clauses, used_params

        observed_error = params.get("observed_error")
        mpe = params.get("MPE")

        if observed_error is None or mpe is None:
            return "INSUFFICIENT_DATA", clauses, used_params

        expr = ComparisonExpression(
            operator="lte",
            left=ParameterReferenceExpression(parameter_id="observed_error"),
            right=ParameterReferenceExpression(parameter_id="MPE"),
        )
        res = evaluate(expr, {"observed_error": abs(float(observed_error)), "MPE": float(mpe)})

        if res.state == EvaluationState.TRUE:
            return "PASS", clauses, used_params
        elif res.state == EvaluationState.FALSE:
            return "FAIL", clauses, used_params
        return "INSUFFICIENT_DATA", clauses, used_params

    def _evaluate_eccentricity_rule(
        self,
        params: dict[str, Any],
        evidence_list: list[dict[str, Any]],
    ) -> tuple[str, list[str], list[str]]:
        clauses = ["3.6.2.2"]
        used_params = ["Max", "n", "applied_load_per_support"]

        max_cap = params.get("Max")
        n_pts = params.get("n")
        applied_load = params.get("applied_load_per_support")
        additive_tare = params.get("additive_tare", 0.0)

        # Evidence existence check
        if not evidence_list:
            return "INSUFFICIENT_DATA", clauses, used_params

        if max_cap is None or n_pts is None or applied_load is None:
            return "INSUFFICIENT_DATA", clauses, used_params

        try:
            n_val = float(n_pts)
            if n_val <= 4:
                return "INSUFFICIENT_DATA", clauses, used_params

            # Calculate required fraction: (Max + T+) / (n - 1)
            req_load = (float(max_cap) + float(additive_tare)) / (n_val - 1.0)
            if float(applied_load) >= req_load:
                return "PASS", clauses, used_params
            else:
                return "FAIL", clauses, used_params
        except (ValueError, ZeroDivisionError):
            return "INSUFFICIENT_DATA", clauses, used_params

    def _evaluate_warmup_rule(
        self,
        params: dict[str, Any],
        evidence_list: list[dict[str, Any]],
    ) -> tuple[str, list[str], list[str]]:
        clauses = ["5.3.5"]
        used_params = ["transmission_during_warmup"]
        trans = params.get("transmission_during_warmup")

        if trans is None:
            return "INSUFFICIENT_DATA", clauses, used_params
        if trans is True:
            return "FAIL", clauses, used_params
        return "PASS", clauses, used_params

    def _evaluate_module_cert_rule(
        self,
        params: dict[str, Any],
        evidence_list: list[dict[str, Any]],
    ) -> tuple[str, list[str], list[str]]:
        clauses = ["3.10.4.6"]
        used_params = []
        has_cert = any(ev.get("evidence_type") == "certificate" for ev in evidence_list)
        if not has_cert:
            return "INSUFFICIENT_DATA", clauses, used_params
        return "PASS", clauses, used_params


__all__ = ["SystemARuleBased"]
