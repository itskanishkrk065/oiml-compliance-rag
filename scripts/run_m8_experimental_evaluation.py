from __future__ import annotations

"""
M8 — Experimental Evaluation Runner

Runs the 4 comparative systems (System A, System B, System C, System D)
and the M7-ablation across the frozen compliance benchmark.
Computes confusion matrices, safety metrics, traceability, and efficiency.
"""

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

from evaluation.compliance_metrics import evaluate_system_results
from evaluation.system_a_rule_based import SystemARuleBased
from evaluation.system_b_standalone_llm import SystemBStandaloneLLM
from evaluation.system_c_conventional_rag import SystemCConventionalRAG
from evaluation.system_d_agentic_rag import SystemDAgenticRAG
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.lexical_retriever import LexicalRetriever
from retrieval.semantic_retriever import SemanticRetriever


DEFAULT_CONFIG_PATH = Path("data/experiments/m8_experiment_config_v2.json")
RETRIEVAL_UNITS_PATH = Path("data/knowledge_base/retrieval_units_v1.json")
EMBEDDINGS_PATH = Path("data/embeddings/semantic_all-MiniLM-L6-v2_v1.npz")
DEFAULT_OUTPUT_DIR = Path("data/experiments/results/m8_final_v2")


def load_retrieval_infrastructure():
    import numpy as np
    with open(RETRIEVAL_UNITS_PATH, "r", encoding="utf-8") as handle:
        units = json.load(handle)["items"]
    data = np.load(EMBEDDINGS_PATH)
    embeddings = data["embeddings"]

    lexical = LexicalRetriever(units)
    semantic = SemanticRetriever(units, model_name="sentence-transformers/all-MiniLM-L6-v2")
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Run M8 Experimental Benchmark Evaluation")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH), help="Path to experiment config file")
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR), help="Path to output results directory")
    parser.add_argument("--pilot", action="store_true", help="Run pilot mode on subset of cases (first 4 cases)")
    parser.add_argument("--system", choices=["all", "a", "b", "c", "d"], default="all", help="System(s) to run")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    raw_results_dir = output_dir / "raw"
    aggregated_results_dir = output_dir / "aggregated"

    if not os.getenv("GEMINI_API_KEY") and args.system != "a":
        print("ERROR: GEMINI_API_KEY environment variable is not set.", file=sys.stderr)
        return 1

    config_path = Path(args.config)
    with open(config_path, "r", encoding="utf-8") as handle:
        config = json.load(handle)

    benchmark_file = Path(config["benchmark_file"])
    with open(benchmark_file, "r", encoding="utf-8") as handle:
        benchmark_data = json.load(handle)

    cases = benchmark_data["cases"]
    if args.pilot:
        print("\n[PILOT MODE ACTIVE] Running evaluation on 4 pilot benchmark cases...")
        cases = cases[:4]

    print("=" * 80)
    print("M8 — EXPERIMENTAL EVALUATION BENCHMARK")
    print(f"Config: {config_path} | Benchmark: {benchmark_file}")
    print(f"Total benchmark cases: {len(cases)} | Pilot: {args.pilot}")
    print("=" * 80)

    units, hybrid_retriever = load_retrieval_infrastructure()

    system_a = SystemARuleBased()
    system_b = SystemBStandaloneLLM()
    system_c = SystemCConventionalRAG(retriever=hybrid_retriever)
    system_d = SystemDAgenticRAG(retriever=hybrid_retriever, retrieval_units=units)

    systems_to_run = []
    if args.system in {"all", "a"}:
        systems_to_run.append(("System A (Rule-Based)", system_a))
    if args.system in {"all", "b"}:
        systems_to_run.append(("System B (Standalone LLM)", system_b))
    if args.system in {"all", "c"}:
        systems_to_run.append(("System C (Conventional RAG)", system_c))
    if args.system in {"all", "d"}:
        systems_to_run.append(("System D (Proposed Agentic RAG)", system_d))

    raw_results_dir.mkdir(parents=True, exist_ok=True)
    aggregated_results_dir.mkdir(parents=True, exist_ok=True)

    all_system_metrics = []

    for sys_name, sys_runner in systems_to_run:
        print(f"\nEvaluating {sys_name} on {len(cases)} cases...")
        case_results = []

        for idx, case_item in enumerate(cases, start=1):
            case_id = case_item["case_id"]
            expected = case_item["ground_truth"]["expected_decision"]
            print(f"  [{idx}/{len(cases)}] {case_id} (expected={expected})...", end=" ", flush=True)

            res = sys_runner.evaluate_case(case_item)
            res["expected_decision"] = expected
            case_results.append(res)
            print(f"predicted={res['predicted_decision']} ({res['latency_seconds']:.2f}s)")
            time.sleep(2)

        # Save raw results
        raw_file = raw_results_dir / f"{sys_runner.system_id}_results.json"
        with open(raw_file, "w", encoding="utf-8") as handle:
            json.dump(case_results, handle, indent=2)

        metrics = evaluate_system_results(sys_runner.system_id, case_results)
        all_system_metrics.append((sys_name, metrics))

    # Print Summary Tables
    print("\n" + "=" * 80)
    print("M8 BENCHMARK RESULTS SUMMARY")
    print("=" * 80)

    print("\nTable 1: Overall System Performance")
    print(f"{'System':<32} | {'Accuracy':<8} | {'PASS F1':<8} | {'FAIL F1':<8} | {'ID F1':<8}")
    print("-" * 75)
    for name, m in all_system_metrics:
        p_f1 = m.class_metrics['PASS'].f1
        f_f1 = m.class_metrics['FAIL'].f1
        id_f1 = m.class_metrics['INSUFFICIENT_DATA'].f1
        print(f"{name:<32} | {m.overall_accuracy:<8.1%} | {p_f1:<8.3f} | {f_f1:<8.3f} | {id_f1:<8.3f}")

    print("\nTable 2: Safety & Reliability Metrics")
    print(f"{'System':<32} | {'False PASS Rate':<16} | {'False FAIL Rate':<16} | {'False Certainty Rate':<20}")
    print("-" * 92)
    for name, m in all_system_metrics:
        s = m.safety
        print(f"{name:<32} | {s.false_pass_rate:<16.1%} | {s.false_fail_rate:<16.1%} | {s.incorrect_certainty_rate:<20.1%}")

    print("\nTable 3: Efficiency & Grounding")
    print(f"{'System':<32} | {'Avg Latency':<12} | {'Avg LLM Calls':<14} | {'Avg Retrievals':<14} | {'Traceability':<12}")
    print("-" * 92)
    for name, m in all_system_metrics:
        print(f"{name:<32} | {m.average_latency_seconds:<12.2f}s | {m.average_llm_calls:<14.2f} | {m.average_retrieval_calls:<14.2f} | {m.average_traceability_score:<12.3f}")

    # Save aggregated summary
    summary_data = {
        "benchmark_file": str(benchmark_file),
        "pilot_mode": args.pilot,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "systems": [
            {
                "system_name": name,
                "overall_accuracy": m.overall_accuracy,
                "pass_f1": m.class_metrics["PASS"].f1,
                "fail_f1": m.class_metrics["FAIL"].f1,
                "insufficient_data_f1": m.class_metrics["INSUFFICIENT_DATA"].f1,
                "confusion_matrix": m.confusion_matrix.matrix,
                "false_pass_rate": m.safety.false_pass_rate,
                "false_fail_rate": m.safety.false_fail_rate,
                "incorrect_certainty_rate": m.safety.incorrect_certainty_rate,
                "average_traceability": m.average_traceability_score,
                "average_llm_calls": m.average_llm_calls,
                "average_retrieval_calls": m.average_retrieval_calls,
                "average_latency_seconds": m.average_latency_seconds,
            }
            for name, m in all_system_metrics
        ]
    }
    with open(aggregated_results_dir / "m8_aggregated_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary_data, handle, indent=2)

    print(f"\nArtifacts saved to {raw_results_dir} and {aggregated_results_dir}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
