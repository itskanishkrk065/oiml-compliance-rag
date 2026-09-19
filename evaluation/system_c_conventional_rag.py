from __future__ import annotations

"""
System C — Conventional RAG Baseline

Single-shot hybrid retrieval (K=10) from M4 followed by single-shot Gemini reasoning.
Does not include iterative agentic loops, M5.7 semantic validation gates, or M7 evidence verification.
"""

import json
import time
from typing import Any

from google import genai
from google.genai import types

from llm.api_retry import RetryPolicy, execute_with_retry
from retrieval.hybrid_retriever import HybridRetriever


SYSTEM_C_INSTRUCTIONS = """
You are an expert metrology compliance evaluation system for non-automatic weighing instruments (OIML R 76-1:2006).

You are supplied with:
1. User query
2. Instrument specifications, test data, and evidence records
3. Retrieved OIML R 76-1:2006 regulatory context

Your task:
- Evaluate whether the instrument complies with the retrieved OIML requirements.
- Base your judgment strictly on the supplied regulatory context and test case data.
- If required information, parameters, or evidence are missing or ambiguous, output decision: "INSUFFICIENT_DATA".
- If all requirements are satisfied, output decision: "PASS".
- If any requirement is violated, output decision: "FAIL".

Return ONLY a single valid JSON object matching this schema:
{
  "decision": "PASS" | "FAIL" | "INSUFFICIENT_DATA",
  "applicable_clauses": ["<clause_id>", ...],
  "required_parameters": ["<parameter_id>", ...],
  "explanation": "<detailed rationale>"
}
"""


class SystemCConventionalRAG:
    """
    Conventional Single-Shot RAG baseline.
    """

    def __init__(
        self,
        retriever: HybridRetriever,
        model: str = "gemini-3.5-flash-lite",
        temperature: float = 0.0,
        top_k: int = 10,
        client: Any | None = None,
        retry_policy: RetryPolicy | None = None,
        transport: Any | None = None,
    ) -> None:
        self.system_id = "system_c_conventional_rag"
        self.retriever = retriever
        self.model = model
        self.temperature = temperature
        self.top_k = top_k
        self.retry_policy = (
            retry_policy if retry_policy is not None else RetryPolicy()
        )
        # Provider-neutral opt-in (see System B).
        self._transport = transport
        if transport is None:
            self._client = client or genai.Client()
        else:
            self._client = client

    def evaluate_case(self, case_dict: dict[str, Any]) -> dict[str, Any]:
        start_time = time.perf_counter()
        tc = case_dict["test_case"]
        query = case_dict.get("query", "")

        # 1. Single-shot Hybrid Retrieval
        retrieved_results = self.retriever.retrieve(query=query, top_k=self.top_k)
        retrieved_units = [
            {
                "clause_id": getattr(r, "clause_id", None),
                "text": getattr(r, "text", ""),
                "unit_type": getattr(r, "unit_type", None),
            }
            for r in retrieved_results
        ]

        payload = {
            "query": query,
            "test_case": tc,
            "retrieved_oiml_context": retrieved_units,
        }

        prompt = (
            SYSTEM_C_INSTRUCTIONS.strip()
            + "\n\n<case_and_context>\n"
            + json.dumps(payload, indent=2)
            + "\n</case_and_context>"
        )

        # M9: bounded, configurable retry policy. Typed llm.api_retry
        # errors propagate to the runner for clean experiment
        # termination; API failures are never recorded as compliance
        # decisions.
        if self._transport is not None:
            # Provider-neutral path (e.g. Cerebras).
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
                description=f"System C ({self.model})",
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

        # Check grounding against retrieved clauses
        retrieved_clause_ids = {
            str(getattr(r, "clause_id")) for r in retrieved_results if getattr(r, "clause_id", None)
        }
        ungrounded_clauses = [c for c in clauses if c not in retrieved_clause_ids]
        hallucination_rate = len(ungrounded_clauses) / len(clauses) if clauses else 0.0

        return {
            "case_id": case_dict["case_id"],
            "system_id": self.system_id,
            "predicted_decision": decision,
            "identified_clauses": clauses,
            "identified_parameters": params,
            "retrieved_clause_count": len(retrieved_results),
            "explanation": explanation,
            "traceability_score": 0.6 if decision in {"PASS", "FAIL"} else 0.3,
            "hallucination_rate": hallucination_rate,
            "llm_calls": 1,
            "retrieval_calls": 1,
            "latency_seconds": elapsed,
        }


__all__ = ["SystemCConventionalRAG"]
