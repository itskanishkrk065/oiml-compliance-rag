from __future__ import annotations

import json
from pathlib import Path

from evaluation.reasoning_validator import ReasoningValidator
from llm.ollama_transport import OllamaTransport
from llm.reasoning_adapter import ReasoningAdapter
from scripts.reasoning_schema import (
    ReasoningInput,
    RetrievedContext,
    TestCase,
)
from scripts.schema_v1 import Provenance


ROOT = Path(__file__).resolve().parents[1]

GOLD_PATH = (
    ROOT
    / "data"
    / "benchmarks"
    / "reasoning_gold_v1.json"
)


def load_m5_001() -> dict:
    """Load the frozen M5-001 benchmark case."""

    with GOLD_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        benchmark = json.load(file)

    for case in benchmark["cases"]:
        if case["case_id"] == "M5-001":
            return case

    raise RuntimeError(
        "M5-001 was not found in the frozen reasoning benchmark."
    )


def build_test_case(case: dict) -> TestCase:
    """Convert frozen benchmark test data into the M5 TestCase model."""

    return TestCase(
        case_id=case["case_id"],
        instrument=case["test_case"]["instrument"],
        test_data=case["test_case"]["test_data"],
        evidence=[],
    )


def build_retrieved_context() -> list[RetrievedContext]:
    """
    Build controlled regulatory context for M5-001.

    This deliberately bypasses M4 retrieval so that this experiment
    measures reasoning rather than retrieval quality.
    """

    return [
        RetrievedContext(
            retrieval_id="controlled_3.5.1",
            clause_id="3.5.1",
            text=(
                "For initial verification, the maximum permissible "
                "errors (MPE) are specified according to the accuracy "
                "class and the load expressed in verification scale "
                "intervals. The MPE is determined using the applicable "
                "accuracy class and the number of verification scale "
                "intervals at the load under consideration."
            ),
            unit_type="context",
            section_context="3.5",
            section_ancestors=["3.5", "3"],
            provenance=Provenance(
                clause_id="3.5.1",
            ),
        ),
        RetrievedContext(
            retrieval_id="controlled_3.1.1",
            clause_id="3.1.1",
            text=(
                "The accuracy classes of non-automatic weighing "
                "instruments are defined by the applicable accuracy "
                "class designation."
            ),
            unit_type="context",
            section_context="3.1",
            section_ancestors=["3.1", "3"],
            provenance=Provenance(
                clause_id="3.1.1",
            ),
        ),
        RetrievedContext(
            retrieval_id="controlled_3.1.2",
            clause_id="3.1.2",
            text=(
                "The verification scale interval is used to determine "
                "the number of verification scale intervals from the "
                "load and the verification scale interval."
            ),
            unit_type="context",
            section_context="3.1",
            section_ancestors=["3.1", "3"],
            provenance=Provenance(
                clause_id="3.1.2",
            ),
        ),
    ]


def build_reasoning_input(case: dict) -> ReasoningInput:
    """Construct the complete controlled M5 reasoning input."""

    test_case = build_test_case(case)
    retrieved_context = build_retrieved_context()

    return ReasoningInput(
        query=case["query"],
        test_case=test_case,
        retrieved_context=retrieved_context,
    )


def print_validation(validation) -> None:
    """Print the deterministic M5.7 validation result."""

    print(
        f"Status: {validation.status.value}"
    )

    if not validation.issues:
        print("Issues: none")
        return

    print("Issues:")

    for issue in validation.issues:
        print(
            f"  [{issue.category.value}] "
            f"{issue.message}"
        )


def main() -> None:
    case = load_m5_001()

    reasoning_input = build_reasoning_input(case)

    transport = OllamaTransport(
        model="gemma4:12b",
        temperature=0.0,
    )

    adapter = ReasoningAdapter(
        transport=transport,
    )

    print("=" * 72)
    print("M5.11 — FIRST REAL GEMMA 4 12B REGULATORY REASONING RUN")
    print("=" * 72)

    print()
    print(f"Case        : {case['case_id']}")
    print(f"Category    : {case['category']}")
    print(f"Difficulty  : {case['difficulty']}")
    print(f"Context     : {case['context_mode']}")
    print(f"Model       : {transport.model}")
    print(f"Temperature : {transport.temperature}")
    print()

    print("Query:")
    print(reasoning_input.query)
    print()

    print(
        "Controlled regulatory context:"
    )

    for context in reasoning_input.retrieved_context:
        print(
            f"  - {context.clause_id}"
        )

    print()
    print("Sending request to Gemma 4 12B...")
    print()

    result = adapter.generate(
        reasoning_input
    )

    reasoning_output = result.reasoning_output

    print("-" * 72)
    print("RAW MODEL RESPONSE")
    print("-" * 72)

    print(result.raw_response)

    print()
    print("-" * 72)
    print("PARSED REASONING OUTPUT")
    print("-" * 72)

    print(
        reasoning_output.model_dump_json(
            indent=2
        )
    )

    print()
    print("-" * 72)
    print("M5.7 DETERMINISTIC VALIDATION")
    print("-" * 72)

    validator = ReasoningValidator(
        reasoning_output=reasoning_output,
        retrieved_context=reasoning_input.retrieved_context,
        test_case=reasoning_input.test_case,
    )

    validation = validator.validate()

    print_validation(validation)

    print()
    print("=" * 72)
    print("M5.11 COMPLETE")
    print("=" * 72)


if __name__ == "__main__":
    main()