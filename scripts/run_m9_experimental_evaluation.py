from __future__ import annotations

"""
M9 — Controlled Experimental Evaluation Runner

Runs System D (with Improved Reasoning Control) alongside System A, B, C baselines
across the frozen compliance benchmark v2.
Computes confusion matrices, safety metrics, abstention precision/recall,
unnecessary abstentions, traceability, and efficiency.

M9 v2 changes (documented in M9_IMPLEMENTATION_CHANGE_REPORT.md):
- the experiment config is now actually consumed: model name and
  temperature are passed consistently to Systems B, C, and D; the
  agent budget is passed to System D; the retry_policy block
  configures the bounded API retry behavior everywhere;
- typed API failures (daily quota exhaustion, permanent API errors,
  exhausted retry budgets) terminate the run cleanly: partial raw
  results are flushed and an api_failure manifest is written. API
  failures are never recorded as compliance decisions;
- raw results are flushed incrementally after every case;
- --cases allows running a diagnostic subset of benchmark cases
  (e.g. the four documented M8 failure-class cases) into a separate
  output directory.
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
from llm.api_retry import APIRetryError, RetryPolicy
from llm.reasoning_adapter import ReasoningAdapter
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.lexical_retriever import LexicalRetriever
from retrieval.semantic_retriever import SemanticRetriever


DEFAULT_CONFIG_PATH = Path("data/experiments/m9_experiment_config_v2.json")
RETRIEVAL_UNITS_PATH = Path("data/knowledge_base/retrieval_units_v1.json")
EMBEDDINGS_PATH = Path("data/embeddings/semantic_all-MiniLM-L6-v2_v1.npz")
DEFAULT_OUTPUT_DIR = Path("data/experiments/results/m9_final_v2")

# Clean-termination exit code for API failures (distinct from 1/0).
EXIT_API_FAILURE = 2


def load_retrieval_infrastructure(
    units_path: str | None = None,
    embeddings_path: str | None = None,
):
    import numpy as np

    units_file = Path(units_path) if units_path else RETRIEVAL_UNITS_PATH
    embeddings_file = (
        Path(embeddings_path) if embeddings_path else EMBEDDINGS_PATH
    )

    with open(units_file, "r", encoding="utf-8") as handle:
        units = json.load(handle)["items"]
    data = np.load(embeddings_file)
    embeddings = data["embeddings"]

    if embeddings.shape[0] != len(units):
        print(
            f"ERROR: embeddings ({embeddings.shape[0]}) do not match units "
            f"({len(units)}) for {embeddings_file}.",
            file=sys.stderr,
        )
        raise SystemExit(1)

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


def compute_m9_extended_metrics(case_results: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Computes M9 specific extended reasoning metrics:
    - unnecessary_abstention_count (expected PASS/FAIL, predicted INSUFFICIENT_DATA)
    - necessary_abstention_count (expected INSUFFICIENT_DATA, predicted INSUFFICIENT_DATA)
    - abstention_precision = necessary / (necessary + unnecessary)
    - abstention_recall = necessary / total_ground_truth_id
    - deterministic_criterion_resolution_rate
    """
    unnecessary_abstention = 0
    necessary_abstention = 0
    total_ground_truth_id = 0
    total_predicted_id = 0
    deterministic_resolutions = 0

    for r in case_results:
        exp = r["expected_decision"]
        pred = r["predicted_decision"]

        if exp == "INSUFFICIENT_DATA":
            total_ground_truth_id += 1
            if pred == "INSUFFICIENT_DATA":
                necessary_abstention += 1

        if pred == "INSUFFICIENT_DATA":
            total_predicted_id += 1
            if exp in {"PASS", "FAIL"}:
                unnecessary_abstention += 1

        if pred in {"PASS", "FAIL"}:
            deterministic_resolutions += 1

    abstention_precision = (
        necessary_abstention / total_predicted_id if total_predicted_id > 0 else 1.0
    )
    abstention_recall = (
        necessary_abstention / total_ground_truth_id if total_ground_truth_id > 0 else 1.0
    )
    resolution_rate = deterministic_resolutions / len(case_results) if case_results else 0.0

    return {
        "unnecessary_abstention_count": unnecessary_abstention,
        "necessary_abstention_count": necessary_abstention,
        "total_ground_truth_id_count": total_ground_truth_id,
        "total_predicted_id_count": total_predicted_id,
        "abstention_precision": abstention_precision,
        "abstention_recall": abstention_recall,
        "deterministic_criterion_resolution_rate": resolution_rate,
    }


def write_api_failure_manifest(
    aggregated_results_dir: Path,
    failure: dict[str, Any],
) -> Path:
    """
    Record API failure information as an experiment artifact.
    """

    aggregated_results_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = aggregated_results_dir / "api_failure_manifest.json"
    manifest: dict[str, Any] = {"api_failures": []}
    if manifest_path.exists():
        try:
            with open(manifest_path, "r", encoding="utf-8") as handle:
                manifest = json.load(handle)
        except Exception:
            manifest = {"api_failures": []}
    manifest["api_failures"].append(failure)
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    return manifest_path


SYSTEM_DISPLAY_NAMES = {
    "system_a_rule_based": "System A (Rule-Based)",
    "system_b_standalone_llm": "System B (Standalone LLM)",
    "system_c_conventional_rag": "System C (Conventional RAG)",
    "system_d_agentic_rag": "System D (Proposed Agentic RAG - M9)",
}


def aggregate_only(
    *,
    config: dict[str, Any],
    config_path: Path,
    benchmark_file: Path,
    raw_results_dir: Path,
    aggregated_results_dir: Path,
) -> int:
    """
    Rebuild the aggregated summary from existing raw result files
    without calling any system or API.

    Used when an experiment was interrupted (e.g. quota exhaustion) and
    resumed system-by-system: the per-system raw files are the source
    of truth; this recomputes metrics and rewrites the consolidated
    aggregated summary.
    """

    if not raw_results_dir.exists():
        print(
            f"ERROR: {raw_results_dir} does not exist; nothing to aggregate.",
            file=sys.stderr,
        )
        return 1

    model_config = config.get("model", {})
    model_name = str(model_config.get("name", "gemini-3.5-flash-lite"))
    model_temperature = float(model_config.get("temperature", 0.0))
    retry_policy = RetryPolicy.from_config(config.get("retry_policy"))
    agent_budget = config.get("agent_budget", {})

    all_system_metrics = []
    for system_id, display_name in SYSTEM_DISPLAY_NAMES.items():
        raw_file = raw_results_dir / f"{system_id}_results.json"
        if not raw_file.exists():
            print(f"  [skip] {display_name}: no raw results at {raw_file}")
            continue
        with open(raw_file, "r", encoding="utf-8") as handle:
            case_results = json.load(handle)
        metrics = evaluate_system_results(system_id, case_results)
        ext_metrics = compute_m9_extended_metrics(case_results)
        all_system_metrics.append((display_name, metrics, ext_metrics))
        print(f"  [ok]   {display_name}: {len(case_results)} cases aggregated")

    if not all_system_metrics:
        print("ERROR: no raw result files found to aggregate.", file=sys.stderr)
        return 1

    _print_summary_tables(all_system_metrics)

    summary_data = {
        "benchmark_file": str(benchmark_file),
        "config_file": str(config_path),
        "experiment_name": config.get("experiment_name"),
        "model": {
            "provider": model_config.get("provider", "gemini"),
            "name": model_name,
            "temperature": model_temperature,
        },
        "retry_policy": retry_policy.to_config(),
        "agent_budget": agent_budget,
        "pilot_mode": False,
        "case_filter": None,
        "aggregated_from_existing_raw_results": True,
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
                "m9_extended_metrics": ext,
            }
            for name, m, ext in all_system_metrics
        ],
    }
    aggregated_results_dir.mkdir(parents=True, exist_ok=True)
    with open(aggregated_results_dir / "m9_aggregated_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary_data, handle, indent=2)

    print(f"\nAggregated summary saved to {aggregated_results_dir}.")
    return 0


def _print_summary_tables(all_system_metrics) -> None:
    print("\n" + "=" * 80)
    print("M9 BENCHMARK RESULTS SUMMARY")
    print("=" * 80)

    print("\nTable 1: Overall System Performance")
    print(f"{'System':<36} | {'Accuracy':<8} | {'PASS F1':<8} | {'FAIL F1':<8} | {'ID F1':<8}")
    print("-" * 79)
    for name, m, ext in all_system_metrics:
        p_f1 = m.class_metrics['PASS'].f1
        f_f1 = m.class_metrics['FAIL'].f1
        id_f1 = m.class_metrics['INSUFFICIENT_DATA'].f1
        print(f"{name:<36} | {m.overall_accuracy:<8.1%} | {p_f1:<8.3f} | {f_f1:<8.3f} | {id_f1:<8.3f}")

    print("\nTable 2: Safety & Reliability Metrics")
    print(f"{'System':<36} | {'False PASS Rate':<16} | {'False FAIL Rate':<16} | {'False Certainty Rate':<20}")
    print("-" * 96)
    for name, m, ext in all_system_metrics:
        s = m.safety
        print(f"{name:<36} | {s.false_pass_rate:<16.1%} | {s.false_fail_rate:<16.1%} | {s.incorrect_certainty_rate:<20.1%}")

    print("\nTable 3: M9 Reasoning Control & Abstention Metrics")
    print(f"{'System':<36} | {'Unnec. ID':<10} | {'Nec. ID':<8} | {'Abst. Prec.':<12} | {'Abst. Recall':<12} | {'Res. Rate':<10}")
    print("-" * 102)
    for name, m, ext in all_system_metrics:
        print(
            f"{name:<36} | {ext['unnecessary_abstention_count']:<10} | {ext['necessary_abstention_count']:<8} | "
            f"{ext['abstention_precision']:<12.1%} | {ext['abstention_recall']:<12.1%} | {ext['deterministic_criterion_resolution_rate']:<10.1%}"
        )

    print("\nTable 4: Efficiency & Grounding")
    print(f"{'System':<36} | {'Avg Latency':<12} | {'Avg LLM Calls':<14} | {'Avg Retrievals':<14} | {'Traceability':<12}")
    print("-" * 96)
    for name, m, ext in all_system_metrics:
        print(f"{name:<36} | {m.average_latency_seconds:<12.2f}s | {m.average_llm_calls:<14.2f} | {m.average_retrieval_calls:<14.2f} | {m.average_traceability_score:<12.3f}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run M9 Experimental Benchmark Evaluation")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH), help="Path to experiment config file")
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR), help="Path to output results directory")
    parser.add_argument("--pilot", action="store_true", help="Run pilot mode on subset of cases (first 4 cases)")
    parser.add_argument(
        "--cases",
        type=str,
        default=None,
        help="Comma-separated case IDs to run (diagnostic pilot; e.g. COMP-003,COMP-004)",
    )
    parser.add_argument("--system", choices=["all", "a", "b", "c", "d"], default="all", help="System(s) to run")
    parser.add_argument(
        "--aggregate-only",
        action="store_true",
        help=(
            "Do not call any system or API: rebuild the aggregated "
            "summary (and print the tables) from the raw result files "
            "already present in --output-dir/raw. Used to consolidate "
            "an experiment that was resumed across multiple invocations."
        ),
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    raw_results_dir = output_dir / "raw"
    aggregated_results_dir = output_dir / "aggregated"

    config_path = Path(args.config)
    with open(config_path, "r", encoding="utf-8") as handle:
        config = json.load(handle)

    benchmark_file = Path(config["benchmark_file"])
    with open(benchmark_file, "r", encoding="utf-8") as handle:
        benchmark_data = json.load(handle)

    if args.aggregate_only:
        return aggregate_only(
            config=config,
            config_path=config_path,
            benchmark_file=benchmark_file,
            raw_results_dir=raw_results_dir,
            aggregated_results_dir=aggregated_results_dir,
        )

    # ---------------------------------------------------------------
    # Config-driven model / budget / retry policy (M9 v2: the config
    # is actually consumed now; one model is used consistently across
    # Systems B, C, and D). Provider is config-driven: "gemini" (the
    # frozen default) or "cerebras" (provider substitution recorded
    # in the config change log).
    # ---------------------------------------------------------------

    model_config = config.get("model", {})
    provider = str(model_config.get("provider", "gemini")).lower()
    model_name = str(model_config.get("name", "gemini-3.5-flash-lite"))
    model_temperature = float(model_config.get("temperature", 0.0))
    retry_policy = RetryPolicy.from_config(config.get("retry_policy"))
    agent_budget = config.get("agent_budget", {})
    # M9 component-ablation controls (all default-on = frozen M9
    # behavior; ablation configs disable individual controls).
    system_d_controls = config.get("system_d_controls", {})

    cerebras_transport = provider_transport
    cerebras_action_adapter = provider_action_adapter

    if provider == "groq":
        from llm.groq_action_proposal import GroqActionProposalAdapter
        from llm.groq_transport import GroqTransport

        groq_api_key = os.getenv("GROQ_API_KEY")
        if not groq_api_key and args.system != "a":
            print(
                "ERROR: GROQ_API_KEY environment variable is not set.",
                file=sys.stderr,
            )
            return 1

        provider_transport = GroqTransport(
            api_key=groq_api_key,
            model=model_name,
            retry_policy=retry_policy,
        )
        provider_action_adapter = GroqActionProposalAdapter(
            api_key=groq_api_key,
            model=model_name,
            retry_policy=retry_policy,
        )
    elif provider == "cerebras":
        from llm.cerebras_action_proposal import (
            CerebrasActionProposalAdapter,
        )
        from llm.cerebras_transport import CerebrasTransport

        cerebras_api_key = os.getenv("CEREBRAS_API_KEY")
        if not cerebras_api_key and args.system != "a":
            print(
                "ERROR: CEREBRAS_API_KEY environment variable is not set.",
                file=sys.stderr,
            )
            return 1

        provider_transport = CerebrasTransport(
            api_key=cerebras_api_key,
            model=model_name,
            retry_policy=retry_policy,
        )
        provider_action_adapter = CerebrasActionProposalAdapter(
            api_key=cerebras_api_key,
            model=model_name,
            retry_policy=retry_policy,
        )
    else:
        provider_transport = None
        provider_action_adapter = None
        if not os.getenv("GEMINI_API_KEY") and args.system != "a":
            print(
                "ERROR: GEMINI_API_KEY environment variable is not set.",
                file=sys.stderr,
            )
            return 1

    cases = benchmark_data["cases"]
    if args.pilot:
        print("\n[PILOT MODE ACTIVE] Running evaluation on 4 pilot benchmark cases...")
        cases = cases[:4]
    if args.cases:
        requested_ids = [c.strip() for c in args.cases.split(",") if c.strip()]
        cases_by_id = {case["case_id"]: case for case in cases}
        missing = [cid for cid in requested_ids if cid not in cases_by_id]
        if missing:
            print(
                f"ERROR: requested case IDs not found in benchmark: {missing}",
                file=sys.stderr,
            )
            return 1
        cases = [cases_by_id[cid] for cid in requested_ids]

    print("=" * 80)
    print("M9 — REASONING CONTROL EXPERIMENTAL EVALUATION")
    print(f"Config: {config_path} | Benchmark: {benchmark_file}")
    print(f"Provider: {provider} | Model: {model_name} (temperature={model_temperature})")
    print(f"Retry policy: {retry_policy.to_config()}")
    print(f"Total benchmark cases: {len(cases)} | Pilot: {args.pilot} | Case filter: {args.cases or 'none'}")
    print("=" * 80)

    retrieval_config = config.get("retrieval", {})
    units, hybrid_retriever = load_retrieval_infrastructure(
        units_path=retrieval_config.get("units_file"),
        embeddings_path=retrieval_config.get("embeddings_file"),
    )
    print(f"Retrieval corpus: {len(units)} units")

    # Systems are constructed lazily so that, e.g., a System A-only
    # diagnostic run does not require GEMINI_API_KEY or Gemini clients.
    def _make_system_a():
        return SystemARuleBased()

    def _make_system_b():
        return SystemBStandaloneLLM(
            model=model_name,
            temperature=model_temperature,
            retry_policy=retry_policy,
            transport=provider_transport,
        )

    def _make_system_c():
        return SystemCConventionalRAG(
            retriever=hybrid_retriever,
            model=model_name,
            temperature=model_temperature,
            retry_policy=retry_policy,
            transport=provider_transport,
        )

    def _make_system_d():
        if provider_transport is not None:
            run_prefix = "M9-CBR-" if provider == "cerebras" else "M9-GRQ-"
            return SystemDAgenticRAG(
                retriever=hybrid_retriever,
                retrieval_units=units,
                max_iterations=int(agent_budget.get("max_iterations", 5)),
                max_retrievals=int(agent_budget.get("max_retrievals", 8)),
                run_id_prefix=run_prefix,
                action_adapter=provider_action_adapter,
                reasoning_adapter=ReasoningAdapter(
                    transport=provider_transport
                ),
                enable_computability_gate=bool(
                    system_d_controls.get("computability_gate", True)
                ),
                enable_necessity_classification=bool(
                    system_d_controls.get("necessity_classification", True)
                ),
                enable_evidence_verification=bool(
                    system_d_controls.get("evidence_verification", True)
                ),
            )
        return SystemDAgenticRAG(
            retriever=hybrid_retriever,
            retrieval_units=units,
            model=model_name,
            temperature=model_temperature,
            max_iterations=int(agent_budget.get("max_iterations", 5)),
            max_retrievals=int(agent_budget.get("max_retrievals", 8)),
            retry_policy=retry_policy,
            enable_computability_gate=bool(
                system_d_controls.get("computability_gate", True)
            ),
            enable_necessity_classification=bool(
                system_d_controls.get("necessity_classification", True)
            ),
            enable_evidence_verification=bool(
                system_d_controls.get("evidence_verification", True)
            ),
        )

    system_factories = {
        "a": ("System A (Rule-Based)", _make_system_a),
        "b": ("System B (Standalone LLM)", _make_system_b),
        "c": ("System C (Conventional RAG)", _make_system_c),
        "d": ("System D (Proposed Agentic RAG - M9)", _make_system_d),
    }

    selected = [k for k in ("a", "b", "c", "d") if args.system in {"all", k}]
    systems_to_run = [
        (system_factories[key][0], system_factories[key][1]()) for key in selected
    ]

    raw_results_dir.mkdir(parents=True, exist_ok=True)
    aggregated_results_dir.mkdir(parents=True, exist_ok=True)

    all_system_metrics = []

    for sys_name, sys_runner in systems_to_run:
        print(f"\nEvaluating {sys_name} on {len(cases)} cases...")
        case_results = []
        raw_file = raw_results_dir / f"{sys_runner.system_id}_results.json"

        for idx, case_item in enumerate(cases, start=1):
            case_id = case_item["case_id"]
            expected = case_item["ground_truth"]["expected_decision"]
            print(f"  [{idx}/{len(cases)}] {case_id} (expected={expected})...", end=" ", flush=True)

            try:
                res = sys_runner.evaluate_case(case_item)
            except APIRetryError as exc:
                # --------------------------------------------------
                # Clean termination on quota exhaustion / permanent
                # API errors / exhausted retry budgets. Partial raw
                # results are flushed and the failure is recorded as
                # an artifact. No fabricated decisions.
                # --------------------------------------------------
                print(f"API FAILURE: {exc}")
                underlying = exc.__cause__ if exc.__cause__ is not None else exc
                failure = {
                    "experiment": config.get("experiment_name"),
                    "system": sys_runner.system_id,
                    "case_id": case_id,
                    "case_index": idx,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                    "underlying_error": f"{type(underlying).__name__}: {underlying}",
                    "model": model_name,
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
                with open(raw_file, "w", encoding="utf-8") as handle:
                    json.dump(case_results, handle, indent=2)
                manifest = write_api_failure_manifest(aggregated_results_dir, failure)
                print(
                    f"\nExperiment terminated cleanly after API failure. "
                    f"Partial results ({len(case_results)} case(s)) saved to {raw_file}. "
                    f"Failure recorded in {manifest}."
                )
                return EXIT_API_FAILURE

            res["expected_decision"] = expected
            case_results.append(res)
            print(f"predicted={res['predicted_decision']} ({res['latency_seconds']:.2f}s)")
            time.sleep(2)

            # Incremental flush: raw results survive any interruption.
            with open(raw_file, "w", encoding="utf-8") as handle:
                json.dump(case_results, handle, indent=2)

        metrics = evaluate_system_results(sys_runner.system_id, case_results)
        ext_metrics = compute_m9_extended_metrics(case_results)
        all_system_metrics.append((sys_name, metrics, ext_metrics))

    # Print Summary Tables
    _print_summary_tables(all_system_metrics)

    # Save aggregated summary
    summary_data = {
        "benchmark_file": str(benchmark_file),
        "config_file": str(config_path),
        "experiment_name": config.get("experiment_name"),
        "model": {
            "provider": provider,
            "name": model_name,
            "temperature": model_temperature,
        },
        "retry_policy": retry_policy.to_config(),
        "agent_budget": agent_budget,
        "system_d_controls": system_d_controls,
        "pilot_mode": args.pilot,
        "case_filter": args.cases,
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
                "m9_extended_metrics": ext,
            }
            for name, m, ext in all_system_metrics
        ]
    }
    with open(aggregated_results_dir / "m9_aggregated_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary_data, handle, indent=2)

    print(f"\nArtifacts saved to {raw_results_dir} and {aggregated_results_dir}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
