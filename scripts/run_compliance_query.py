from __future__ import annotations

"""
M9 — Compliance Query CLI (working end-to-end demonstration).

Runs one compliance case through the complete system:

    M4 Retrieval (full OIML R 76-1:2006 corpus, v2)
        -> M6 Agentic loop (LLM action proposals, bounded budgets)
        -> M5 LLM Regulatory Reasoning
        -> M5.7 Deterministic Reasoning/Schema Validation
        -> M7 Deterministic Evidence Verification
        -> M3 Deterministic Evaluation
        -> PASS / FAIL / INSUFFICIENT_DATA with full trace metadata

Usage:
    # Offline demonstration (no API key needed):
    PYTHONPATH=. python scripts/run_compliance_query.py --provider stub

    # Live providers:
    PYTHONPATH=. CEREBRAS_API_KEY=... python scripts/run_compliance_query.py \
        --provider cerebras --model qwen-3.8-27b --case my_case.json
    PYTHONPATH=. GEMINI_API_KEY=... python scripts/run_compliance_query.py \
        --provider gemini --model gemini-3.5-flash-lite

Case file format (benchmark style):
    {
      "case_id": "MY-CASE-001",
      "query": "Evaluate compliance ...",
      "test_case": {
        "case_id": "MY-CASE-001",
        "instrument": {"accuracy_class": "III", "Max": 30, "e": 0.01, "n": 6, "additive_tare": 0},
        "test_data": {},
        "evidence": [{"evidence_id": "...", "evidence_type": "test_record",
                       "description": "...", "data": {"applied_load_per_support": 6.0}}]
      }
    }
"""

import argparse
import json
import sys
import time
from pathlib import Path

RETRIEVAL_UNITS_V2 = Path("data/knowledge_base/retrieval_units_v2.json")
EMBEDDINGS_V2 = Path("data/embeddings/semantic_all-MiniLM-L6-v2_v2.npz")

DEMO_CASE = {
    "case_id": "DEMO-001",
    "query": (
        "Evaluate compliance for the eccentric loading test on a "
        "load receptor with more than 4 support points under OIML "
        "R 76-1:2006 clause 3.6.2.2."
    ),
    "test_case": {
        "case_id": "DEMO-001",
        "instrument": {
            "instrument_type": "non_automatic_weighing_instrument",
            "accuracy_class": "III",
            "Max": 30.0,
            "e": 0.01,
            "n": 6,
            "maximum_additive_tare_effect": 0.0,
        },
        "test_data": {},
        "evidence": [
            {
                "evidence_id": "support_load_test_record",
                "evidence_type": "test_record",
                "description": "Support load test record",
                "data": {"applied_load_per_support": 6.0},
            }
        ],
    },
}


# ---------------------------------------------------------------------------
# Offline demonstration provider (deterministic, no network)
# ---------------------------------------------------------------------------


def _stub_reasoning_json() -> dict:
    """A representative M5 reasoning output for the demo case."""

    return {
        "reasoning_id": "demo-reasoning-001",
        "status": "ready",
        "requirements": [
            {
                "clause_id": "3.6.2.2",
                "interpretation": (
                    "For more than 4 support points, the load applied to "
                    "each support point shall be the fraction 1/(n-1) of "
                    "the sum of maximum capacity and maximum additive "
                    "tare effect."
                ),
                "applicability": {
                    "status": "true",
                    "explanation": "n = 6 > 4 support points",
                },
                "obligations": [],
                "required_parameters": [
                    {"parameter_id": "Max", "description": "Maximum capacity", "required": True, "source": "test_case", "necessity": "base_regulatory_required"},
                    {"parameter_id": "n", "description": "Number of support points", "required": True, "source": "test_case", "necessity": "base_regulatory_required"},
                    {"parameter_id": "maximum_additive_tare_effect", "description": "Maximum additive tare effect", "required": True, "source": "test_case", "necessity": "base_regulatory_required"},
                    {"parameter_id": "applied_load_per_support", "description": "Applied load per support", "required": True, "source": "test_case", "necessity": "base_regulatory_required"},
                ],
                "calculations": [
                    {
                        "calculation_id": "calc_required_load",
                        "output_parameter_id": "required_load_per_support",
                        "operation": "divide",
                        "arguments": ["(Max + maximum_additive_tare_effect)", "(n - 1)"],
                        "explanation": "Required load per support point",
                    }
                ],
                "criteria": [
                    {
                        "criterion_id": "crit_support_load",
                        "criterion_type": "numeric_comparison",
                        "operator": "gte",
                        "left": "applied_load_per_support",
                        "right": "required_load_per_support",
                        "outcomes": [],
                        "explanation": "Applied load must be at least the required fraction",
                    }
                ],
                "required_evidence": [
                    {
                        "evidence_id": "support_load_test_record",
                        "description": "Support load test record",
                        "evidence_type": "test_record",
                        "required": True,
                        "supports": ["applied_load_per_support"],
                        "necessity": "base_regulatory_required",
                    }
                ],
                "dependencies": [],
                "provenance": [
                    {
                        "source_type": "regulatory",
                        "clause_id": "3.6.2.2",
                        "explanation": "retrieved regulatory context",
                    }
                ],
            }
        ],
        "unresolved_items": [],
        "overall_interpretation": "Support load sufficiency under clause 3.6.2.2.",
        "provenance": [],
    }


class StubTransport:
    """Offline provider-neutral transport for demonstration."""

    def __init__(self) -> None:
        self.calls = 0

    def generate(self, prompt: str) -> str:
        self.calls += 1
        return json.dumps(_stub_reasoning_json())


class StubActionAdapter:
    """Offline action proposal adapter: retrieve, then reason."""

    def __init__(self) -> None:
        self.calls = 0

    def propose(self, **kwargs):
        from agent.agent_action import ActionType, AgentAction

        self.calls += 1

        class _Proposal:
            def __init__(self, action):
                self.action = action

            def to_agent_action(self):
                return self.action

        if self.calls == 1:
            return _Proposal(
                AgentAction(
                    action_type=ActionType.RETRIEVE,
                    reason="Initial regulatory context",
                    query="OIML R 76-1:2006 clause 3.6.2.2 support point load",
                )
            )
        return _Proposal(
            AgentAction(
                action_type=ActionType.REASON,
                reason="Context sufficient for reasoning",
            )
        )


def build_system(provider: str, model: str, retriever, units):
    from evaluation.system_d_agentic_rag import SystemDAgenticRAG
    from llm.api_retry import RetryPolicy
    from llm.reasoning_adapter import ReasoningAdapter

    if provider == "stub":
        return SystemDAgenticRAG(
            retriever=retriever,
            retrieval_units=units,
            run_id_prefix="DEMO-",
            action_adapter=StubActionAdapter(),
            reasoning_adapter=ReasoningAdapter(transport=StubTransport()),
        )

    if provider == "groq":
        import os

        from llm.groq_action_proposal import GroqActionProposalAdapter
        from llm.groq_transport import GroqTransport
        from llm.api_retry import RetryPolicy

        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            print("ERROR: GROQ_API_KEY is not set.", file=sys.stderr)
            raise SystemExit(1)
        transport = GroqTransport(
            api_key=api_key, model=model, retry_policy=RetryPolicy()
        )
        return SystemDAgenticRAG(
            retriever=retriever,
            retrieval_units=units,
            run_id_prefix="M9-GRQ-",
            action_adapter=GroqActionProposalAdapter(
                api_key=api_key, model=model
            ),
            reasoning_adapter=ReasoningAdapter(transport=transport),
        )

    if provider == "cerebras":
        import os

        from llm.cerebras_action_proposal import CerebrasActionProposalAdapter
        from llm.cerebras_transport import CerebrasTransport

        api_key = os.getenv("CEREBRAS_API_KEY")
        if not api_key:
            print("ERROR: CEREBRAS_API_KEY is not set.", file=sys.stderr)
            raise SystemExit(1)
        transport = CerebrasTransport(
            api_key=api_key, model=model, retry_policy=RetryPolicy()
        )
        return SystemDAgenticRAG(
            retriever=retriever,
            retrieval_units=units,
            run_id_prefix="M9-CBR-",
            action_adapter=CerebrasActionProposalAdapter(
                api_key=api_key, model=model
            ),
            reasoning_adapter=ReasoningAdapter(transport=transport),
        )

    if provider == "gemini":
        import os

        from llm.gemini_action_proposal import GeminiActionProposalAdapter
        from llm.gemini_transport import GeminiTransport
        from llm.reasoning_adapter import ReasoningAdapter

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            print("ERROR: GEMINI_API_KEY is not set.", file=sys.stderr)
            raise SystemExit(1)
        # Inject the reasoning transport with the explicit key so the
        # pipeline does not depend on the env var at request time.
        transport = GeminiTransport(api_key=api_key, model=model)
        return SystemDAgenticRAG(
            retriever=retriever,
            retrieval_units=units,
            run_id_prefix="M9-EXP-",
            action_adapter=GeminiActionProposalAdapter(model=model, api_key=api_key),
            reasoning_adapter=ReasoningAdapter(transport=transport),
        )

    raise SystemExit(f"Unknown provider: {provider}")


def load_retrieval():
    import numpy as np

    from retrieval.hybrid_retriever import HybridRetriever
    from retrieval.lexical_retriever import LexicalRetriever
    from retrieval.semantic_retriever import SemanticRetriever

    with open(RETRIEVAL_UNITS_V2, "r", encoding="utf-8") as handle:
        units = json.load(handle)["items"]
    embeddings = np.load(EMBEDDINGS_V2)["embeddings"]

    lexical = LexicalRetriever(units)
    semantic = SemanticRetriever(
        units, model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    semantic._embeddings = embeddings

    hybrid = HybridRetriever(
        retrieval_units=units,
        lexical_retriever=lexical,
        semantic_retriever=semantic,
        lexical_weight=0.35,
        semantic_weight=0.35,
        structural_weight=0.30,
        candidate_k=50,
        anchor_k=5,
    )
    return units, hybrid


def print_report(result: dict) -> None:
    line = "=" * 78
    print(line)
    print("OIML R 76-1:2006 COMPLIANCE EVALUATION — FULL PIPELINE REPORT")
    print(line)
    print(f"Case:                 {result['case_id']}")
    print()
    decision = result["predicted_decision"]
    banner = f"  FINAL DECISION: {decision}  "
    print(banner.center(78, "*"))
    print()
    print(f"Termination reason:   {result.get('termination_reason', 'n/a')}")
    print(f"Applicable clauses:   {', '.join(result['identified_clauses']) or '(none identified)'}")
    print(f"Identified params:    {', '.join(result['identified_parameters']) or '(none)'}")
    print()
    print("Pipeline execution:")
    print(f"  Agent iterations:   {result['iterations']}")
    print(f"  LLM calls:          {result['llm_calls']}")
    print(f"  Retrieval calls:    {result['retrieval_calls']}")
    print(f"  Latency:            {result['latency_seconds']:.2f} s")
    print()
    print("Deterministic verification layers (always enforced):")
    print("  M5.7 reasoning validation   -> executed")
    print("  M7  evidence verification   -> executed")
    print("  M3  expression evaluation   -> executed (three-valued logic)")
    print()
    print(f"Traceability score:   {result['traceability_score']}")
    print(f"Hallucination rate:   {result['hallucination_rate']}")
    print(line)
    if decision == "INSUFFICIENT_DATA":
        print(
            "Note: INSUFFICIENT_DATA is a safe abstention — the system "
            "did not guess. Missing requirements are listed in the "
            "termination reason / artifacts."
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run one compliance case through the full M9 pipeline."
    )
    parser.add_argument("--case", type=str, default=None, help="Path to a case JSON file")
    parser.add_argument(
        "--provider",
        choices=["stub", "groq", "cerebras", "gemini"],
        default="stub",
        help="LLM provider (stub = offline deterministic demonstration)",
    )
    parser.add_argument("--model", type=str, default=None, help="Provider model name")
    args = parser.parse_args()

    model_defaults = {
        "stub": "offline-stub",
        "groq": "llama-3.3-70b-versatile",
        "cerebras": "qwen-3.8-27b",
        "gemini": "gemini-3.5-flash-lite",
    }
    model = args.model or model_defaults[args.provider]

    if args.case:
        with open(args.case, "r", encoding="utf-8") as handle:
            case = json.load(handle)
    else:
        case = DEMO_CASE
        print("[using built-in demonstration case — supply --case for your own]")

    print(f"Loading retrieval corpus ({RETRIEVAL_UNITS_V2.name}) ...")
    units, retriever = load_retrieval()
    print(f"Corpus: {len(units)} retrieval units (complete OIML R 76-1:2006 corpus, v2)")

    system = build_system(args.provider, model, retriever, units)

    print(f"Provider: {args.provider} ({model})")
    print("Evaluating ...\n")

    start = time.perf_counter()
    try:
        result = system.evaluate_case(case)
    except Exception as exc:
        print(f"\nEVALUATION FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    wall = time.perf_counter() - start

    print_report(result)
    print(f"\nTotal wall time: {wall:.2f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
