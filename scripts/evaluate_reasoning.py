from __future__ import annotations

import json
from pathlib import Path

from evaluation.reasoning_metrics import (
    aggregate_reasoning_metrics,
)
from scripts.reasoning_schema import (
    ReasoningOutput,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

GOLD_PATH = (
    PROJECT_ROOT
    / "data"
    / "benchmarks"
    / "reasoning_gold_v1.json"
)


def load_gold() -> dict:
    with GOLD_PATH.open(
        "r",
        encoding="utf-8",
    ) as handle:
        return json.load(handle)


def main() -> None:
    gold = load_gold()

    cases = gold["cases"]

    print("=" * 80)
    print("M5.8 — REASONING EVALUATION INFRASTRUCTURE")
    print("=" * 80)

    print(f"Gold cases : {len(cases)}")
    print()
    print(
        "Evaluation infrastructure loaded successfully."
    )
    print(
        "Actual model execution will be connected in the "
        "next M5 stage."
    )
    print()

    # This runner intentionally does not fabricate model outputs.
    #
    # Once an LLM adapter exists, each case will produce a
    # ReasoningOutput which will be passed to:
    #
    #     evaluate_reasoning_case(...)
    #
    # and the resulting case metrics will be aggregated.

    print("M5.8 STATUS: READY")
    print("=" * 80)


if __name__ == "__main__":
    main()