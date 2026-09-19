from __future__ import annotations

"""
M8.4 — Controlled Pilot Evaluation Script

Evaluates the diagnostic pilot cases (COMP-001, COMP-003, COMP-005, COMP-010, COMP-011)
from frozen compliance_benchmark_v2.json using System D (and baseline references).
"""

import json
import os
import sys
import time
from pathlib import Path

from scripts.run_m8_experimental_evaluation import load_retrieval_infrastructure
from evaluation.system_d_agentic_rag import SystemDAgenticRAG
from evaluation.system_a_rule_based import SystemARuleBased

BENCHMARK_PATH = Path("data/benchmarks/compliance_benchmark_v2.json")
PILOT_CASE_IDS = ["COMP-001", "COMP-003", "COMP-005", "COMP-010", "COMP-011"]


def main():
    if not os.getenv("GEMINI_API_KEY"):
        print("ERROR: GEMINI_API_KEY is not set.", file=sys.stderr)
        return 1

    with open(BENCHMARK_PATH, "r", encoding="utf-8") as handle:
        benchmark_data = json.load(handle)

    cases_by_id = {c["case_id"]: c for c in benchmark_data["cases"]}
    pilot_cases = [cases_by_id[cid] for cid in PILOT_CASE_IDS if cid in cases_by_id]

    print("=" * 80)
    print("M8.4 — CONTROLLED PILOT EVALUATION (DIAGNOSTIC CASES)")
    print(f"Benchmark: {BENCHMARK_PATH}")
    print(f"Cases ({len(pilot_cases)}): {PILOT_CASE_IDS}")
    print("=" * 80)

    units, hybrid_retriever = load_retrieval_infrastructure()
    system_a = SystemARuleBased()
    system_d = SystemDAgenticRAG(retriever=hybrid_retriever, retrieval_units=units)

    results = []

    for idx, case_item in enumerate(pilot_cases, start=1):
        cid = case_item["case_id"]
        expected = case_item["ground_truth"]["expected_decision"]
        print(f"\n[{idx}/{len(pilot_cases)}] Evaluating {cid} (expected={expected})...")

        # System A reference
        res_a = system_a.evaluate_case(case_item)
        print(f"  System A (Rule-Based): {res_a['predicted_decision']}")

        # System D evaluation
        time.sleep(2)
        res_d = system_d.evaluate_case(case_item)
        print(f"  System D (Agentic RAG): {res_d['predicted_decision']} ({res_d['latency_seconds']:.2f}s, steps={res_d['iterations']})")
        print(f"    Identified Clauses: {res_d.get('identified_clauses')}")
        print(f"    Identified Parameters: {res_d.get('identified_parameters')}")
        print(f"    Traceability: {res_d.get('traceability_score')}")

        results.append({
            "case_id": cid,
            "expected_decision": expected,
            "system_a_predicted": res_a["predicted_decision"],
            "system_d_predicted": res_d["predicted_decision"],
            "system_d_iterations": res_d["iterations"],
            "system_d_latency": res_d["latency_seconds"],
            "system_d_clauses": res_d.get("identified_clauses"),
            "system_d_parameters": res_d.get("identified_parameters"),
            "system_d_traceability": res_d.get("traceability_score"),
        })

    print("\n" + "=" * 80)
    print("PILOT EVALUATION SUMMARY")
    print("=" * 80)
    print(f"{'Case ID':<10} | {'Expected':<18} | {'System D Prediction':<20} | {'Match':<8} | {'Steps':<6}")
    print("-" * 75)
    for r in results:
        match = "YES" if r["expected_decision"] == r["system_d_predicted"] else "NO"
        print(f"{r['case_id']:<10} | {r['expected_decision']:<18} | {r['system_d_predicted']:<20} | {match:<8} | {r['system_d_iterations']:<6}")


if __name__ == "__main__":
    main()
