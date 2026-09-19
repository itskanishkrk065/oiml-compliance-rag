"""Run the first real M5 reasoning case through Gemini."""

from __future__ import annotations

import json
from pathlib import Path

from llm.gemini_transport import GeminiTransport
from llm.reasoning_adapter import ReasoningAdapter
from scripts.reasoning_schema import (
    EvidenceInput,
    ReasoningInput,
    RetrievedContext,
    TestCase,
)
from scripts.schema_v1 import Provenance


GOLD_PATH = Path("data/benchmarks/reasoning_gold_v1.json")


CONTROLLED_CONTEXT = [
    RetrievedContext(
        retrieval_id="controlled_3.5.1",
        clause_id="3.5.1",
        text=(
            "Maximum permissible errors (MPEs) for an instrument are "
            "specified according to the accuracy class and the load range. "
            "The applicable MPE shall be determined for the instrument "
            "under test."
        ),
        unit_type="context",
        section_context="3.5",
        section_ancestors=["3.5", "3"],
        provenance=Provenance(clause_id="3.5.1"),
    ),
    RetrievedContext(
        retrieval_id="controlled_3.1.1",
        clause_id="3.1.1",
        text=(
            "Accuracy classes are designated by the symbols I, II, III "
            "and IIII. The accuracy class determines the applicable "
            "metrological requirements, including maximum permissible "
            "errors."
        ),
        unit_type="context",
        section_context="3.1",
        section_ancestors=["3.1", "3"],
        provenance=Provenance(clause_id="3.1.1"),
    ),
    RetrievedContext(
        retrieval_id="controlled_3.1.2",
        clause_id="3.1.2",
        text=(
            "The verification scale interval e and the number of "
            "verification scale intervals n are used in determining "
            "the metrological characteristics applicable to an "
            "instrument."
        ),
        unit_type="context",
        section_context="3.1",
        section_ancestors=["3.1", "3"],
        provenance=Provenance(clause_id="3.1.2"),
    ),
]


def load_case() -> dict:
    """Load M5-001 from the frozen reasoning gold benchmark."""

    with GOLD_PATH.open("r", encoding="utf-8") as file:
        benchmark = json.load(file)

    for case in benchmark["cases"]:
        if case["case_id"] == "M5-001":
            return case

    raise RuntimeError(
        "M5-001 was not found in the reasoning gold benchmark."
    )


def build_reasoning_input(case: dict) -> ReasoningInput:
    """Convert the frozen benchmark case into M5 reasoning input."""

    test_case_data = case["test_case"]

    evidence = [
        EvidenceInput(
            evidence_id="accuracy_class",
            evidence_type="test_record",
            description="Instrument accuracy class.",
        ),
        EvidenceInput(
            evidence_id="e",
            evidence_type="test_record",
            description="Verification scale interval.",
        ),
        EvidenceInput(
            evidence_id="load",
            evidence_type="test_record",
            description="Test load.",
        ),
        EvidenceInput(
            evidence_id="observed_error",
            evidence_type="test_record",
            description="Observed weighing error.",
        ),
    ]

    test_case = TestCase(
        case_id=case["case_id"],
        instrument=test_case_data["instrument"],
        test_data=test_case_data["test_data"],
        evidence=evidence,
    )

    return ReasoningInput(
        query=case["query"],
        test_case=test_case,
        retrieved_context=CONTROLLED_CONTEXT,
    )


def main() -> None:
    case = load_case()
    reasoning_input = build_reasoning_input(case)

    transport = GeminiTransport()
    adapter = ReasoningAdapter(transport)

    print("=" * 72)
    print("M5.11 — GEMINI REASONING RUN")
    print("=" * 72)
    print(f"Case       : {case['case_id']}")
    print(f"Category   : {case['category']}")
    print(f"Difficulty : {case['difficulty']}")
    print(f"Model      : {transport.model}")
    print("Context    : controlled")
    print("Temperature: 0.0")
    print()

    print("Generating reasoning...")
    print()

    result = adapter.generate(reasoning_input)

    print("=" * 72)
    print("LLM REASONING OUTPUT")
    print("=" * 72)

    print(result.reasoning_output.model_dump_json(indent=2))

    print()
    print("=" * 72)
    print("RAW GEMINI RESPONSE")
    print("=" * 72)

    print(result.raw_response)

    print()
    print("=" * 72)
    print("M5.11 STATUS: SUCCESS")
    print("=" * 72)


if __name__ == "__main__":
    main()