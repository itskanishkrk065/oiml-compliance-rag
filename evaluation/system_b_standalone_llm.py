from __future__ import annotations

"""
System B — Standalone LLM Baseline

Prompts Gemini directly with the user query, instrument parameters, test data,
and evidence without supplying any OIML retrieval context.
"""

import json
import time
from typing import Any

from google import genai
from google.genai import types

from llm.api_retry import RetryPolicy, execute_with_retry


SYSTEM_B_INSTRUCTIONS = """
You are an expert metrology compliance evaluation system for non-automatic weighing instruments (OIML R 76-1:2006).

Given the user query, instrument specifications, test data, and evidence records:
1. Evaluate whether the instrument complies with OIML R 76-1:2006 requirements.
2. If any required information, parameters, or evidence are missing or ambiguous, output decision: "INSUFFICIENT_DATA".
3. If all requirements are satisfied, output decision: "PASS".
4. If any requirement is violated, output decision: "FAIL".

Return ONLY a single valid JSON object matching this schema:
{
  "decision": "PASS" | "FAIL" | "INSUFFICIENT_DATA",
  "applicable_clauses": ["<clause_id>", ...],
  "required_parameters": ["<parameter_id>", ...],
  "explanation": "<detailed rationale>"
}
"""


class SystemBStandaloneLLM:
    """
    Standalone LLM compliance evaluation baseline (Zero-Retrieval).
    """

    def __init__(
        self,
        model: str = "gemini-3.5-flash-lite",
        temperature: float = 0.0,
        client: Any | None = None,
        retry_policy: RetryPolicy | None = None,
        transport: Any | None = None,
    ) -> None:
        self.system_id = "system_b_standalone_llm"
        self.model = model
        self.temperature = temperature
        self.retry_policy = (
            retry_policy if retry_policy is not None else RetryPolicy()
        )
        # Provider-neutral opt-in: when a transport is injected (e.g.
        # Cerebras), it is used instead of the Gemini SDK path. The
        # default (None) preserves the frozen Gemini behavior exactly.
        self._transport = transport
        if transport is None:
            self._client = client or genai.Client()
        else:
            self._client = client

    def evaluate_case(self, case_dict: dict[str, Any]) -> dict[str, Any]:
        start_time = time.perf_counter()
        tc = case_dict["test_case"]
        query = case_dict.get("query", "")

        payload = {
            "query": query,
            "test_case": tc,
        }

        prompt = (
            SYSTEM_B_INSTRUCTIONS.strip()
            + "\n\n<case_data>\n"
            + json.dumps(payload, indent=2)
            + "\n</case_data>"
        )

        # M9: bounded, configurable retry policy. Typed llm.api_retry
        # errors (quota exhaustion, permanent API errors, exhausted
        # retry budget) propagate to the runner for clean experiment
        # termination. API failures are never recorded as compliance
        # decisions.
        if self._transport is not None:
            # Provider-neutral path (e.g. Cerebras); the transport
            # applies its own bounded retry policy.
            raw_text = self._transport.generate(prompt)
        else:
            def _call() -> Any:
                return self._client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=self.temperature,
                        response_mime_type="application/json",
                    ),
                )

            response = execute_with_retry(
                _call,
                self.retry_policy,
                description=f"System B ({self.model})",
            )
            raw_text = getattr(response, "text", "") or ""

        try:
            data = json.loads(raw_text) if raw_text else {}
            decision = str(data.get("decision", "INSUFFICIENT_DATA")).upper()
            if decision not in {"PASS", "FAIL", "INSUFFICIENT_DATA"}:
                decision = "INSUFFICIENT_DATA"
            clauses = [str(c) for c in data.get("applicable_clauses", [])]
            params = [str(p) for p in data.get("required_parameters", [])]
            explanation = str(data.get("explanation", ""))
        except Exception as exc:
            decision = "INSUFFICIENT_DATA"
            clauses = []
            params = []
            explanation = f"Error during parsing/generation: {exc}"

        elapsed = time.perf_counter() - start_time

        # Check hallucination: did it cite clauses not in OIML or claim parameters not in test case?
        actual_params = set(tc.get("instrument", {}).keys()) | set(tc.get("test_data", {}).keys())
        for ev in tc.get("evidence", []):
            if isinstance(ev.get("data"), dict):
                actual_params.update(ev["data"].keys())

        hallucinated_params = [p for p in params if p not in actual_params]
        hallucination_rate = len(hallucinated_params) / len(params) if params else 0.0

        return {
            "case_id": case_dict["case_id"],
            "system_id": self.system_id,
            "predicted_decision": decision,
            "identified_clauses": clauses,
            "identified_parameters": params,
            "explanation": explanation,
            "traceability_score": 0.4 if decision in {"PASS", "FAIL"} else 0.2,  # Standalone LLM lacks formal evidence trace
            "hallucination_rate": hallucination_rate,
            "llm_calls": 1,
            "retrieval_calls": 0,
            "latency_seconds": elapsed,
        }


__all__ = ["SystemBStandaloneLLM"]
