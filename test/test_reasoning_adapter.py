from __future__ import annotations

import json

import pytest

from llm.reasoning_adapter import (
    FunctionTransport,
    ReasoningAdapter,
    ReasoningJSONError,
    ReasoningSchemaError,
)
from scripts.reasoning_schema import (
    ReasoningInput,
    ReasoningStatus,
    TestCase,
)


def make_input() -> ReasoningInput:
    return ReasoningInput(
        query="Determine whether the requirement applies.",
        test_case=TestCase(
            case_id="M5.9-001",
            instrument={
                "accuracy_class": "III",
            },
            test_data={
                "load": 5,
            },
        ),
        retrieved_context=[],
    )


def make_valid_output() -> dict:
    # M9: a structurally COMPLETE valid output. Under the improved
    # reasoning control, a schema-valid but structurally empty output
    # (no requirements and no unresolved items) triggers a bounded
    # corrective re-ask, so the "called once" contract requires an
    # output that actually expresses a requirement.
    return {
        "reasoning_id": "M5.9-001",
        "status": "ready",
        "requirements": [
            {
                "clause_id": "3.5.1",
                "interpretation": "Errors of indication shall not exceed the MPE.",
                "applicability": {
                    "status": "true",
                    "explanation": "Applies to the accuracy test.",
                },
                "obligations": [],
                "required_parameters": [
                    {
                        "parameter_id": "observed_error",
                        "description": "Observed error of indication.",
                        "required": True,
                        "source": "test_case",
                    }
                ],
                "calculations": [],
                "criteria": [],
                "required_evidence": [],
                "dependencies": [],
                "provenance": [],
            }
        ],
        "unresolved_items": [],
        "overall_interpretation": (
            "The supplied context is sufficient to construct "
            "a verification plan."
        ),
        "provenance": [],
    }


def test_prompt_contains_query():
    reasoning_input = make_input()

    transport = FunctionTransport(
        lambda prompt: json.dumps(
            make_valid_output()
        )
    )

    adapter = ReasoningAdapter(
        transport
    )

    prompt = adapter.build_prompt(
        reasoning_input
    )

    assert (
        "Determine whether the requirement applies."
        in prompt
    )

    assert "<regulatory_context_and_test_case>" in prompt
    assert "<reasoning_output_schema>" in prompt


def test_valid_json_becomes_reasoning_output():
    expected = make_valid_output()

    transport = FunctionTransport(
        lambda prompt: json.dumps(expected)
    )

    adapter = ReasoningAdapter(
        transport
    )

    result = adapter.generate(
        make_input()
    )

    assert result.reasoning_output.reasoning_id == (
        "M5.9-001"
    )

    assert result.reasoning_output.status == (
        ReasoningStatus.READY
    )

    assert result.raw_response == json.dumps(
        expected
    )


def test_extra_fields_are_dropped_without_altering_content():
    # Providers in JSON-object mode occasionally emit harmless extra
    # or misplaced keys (observed live on Groq: 'unresolved_items'
    # inside a requirement). The sanitizer removes ONLY forbidden
    # keys; accepted content is never altered.
    output = make_valid_output()
    output["requirements"][0]["unresolved_items"] = [
        {"item_id": "u1", "category": "missing_data", "description": "x"}
    ]
    output["requirements"][0]["extra_note"] = "harmless extra"

    adapter = ReasoningAdapter(
        FunctionTransport(lambda prompt: json.dumps(output))
    )

    result = adapter.generate(make_input())

    assert len(result.reasoning_output.requirements) == 1
    req = result.reasoning_output.requirements[0]
    # Accepted content is intact.
    assert req.clause_id == "3.5.1"
    assert req.required_parameters[0].parameter_id == "observed_error"


def test_truly_invalid_output_is_still_rejected():
    # Sanitization must not turn genuinely malformed output into an
    # accepted one: a requirement missing its mandatory applicability
    # stays rejected.
    output = make_valid_output()
    output["requirements"][0].pop("applicability")
    output["requirements"][0]["unresolved_items"] = []  # extra field present too

    adapter = ReasoningAdapter(
        FunctionTransport(lambda prompt: json.dumps(output))
    )

    with pytest.raises(ReasoningSchemaError):
        adapter.generate(make_input())


def test_provider_transport_is_called_once():
    calls: list[str] = []

    def fake_generate(prompt: str) -> str:
        calls.append(prompt)

        return json.dumps(
            make_valid_output()
        )

    adapter = ReasoningAdapter(
        FunctionTransport(fake_generate)
    )

    adapter.generate(
        make_input()
    )

    assert len(calls) == 1
    assert calls[0]


def test_empty_response_is_rejected():
    adapter = ReasoningAdapter(
        FunctionTransport(
            lambda prompt: ""
        )
    )

    with pytest.raises(ReasoningJSONError):
        adapter.generate(
            make_input()
        )


def test_invalid_json_is_rejected():
    adapter = ReasoningAdapter(
        FunctionTransport(
            lambda prompt: "not json"
        )
    )

    with pytest.raises(ReasoningSchemaError):
        adapter.generate(
            make_input()
        )


def test_valid_json_with_invalid_schema_is_rejected():
    invalid_output = {
        "reasoning_id": "M5.9-INVALID",
        "status": "not_a_real_status",
    }

    adapter = ReasoningAdapter(
        FunctionTransport(
            lambda prompt: json.dumps(
                invalid_output
            )
        )
    )

    with pytest.raises(ReasoningSchemaError):
        adapter.generate(
            make_input()
        )


def test_fenced_json_is_supported():
    output = json.dumps(
        make_valid_output()
    )

    response = (
        "```json\n"
        f"{output}\n"
        "```"
    )

    adapter = ReasoningAdapter(
        FunctionTransport(
            lambda prompt: response
        )
    )

    result = adapter.generate(
        make_input()
    )

    assert result.reasoning_output.reasoning_id == (
        "M5.9-001"
    )


def test_arbitrary_prose_around_json_is_rejected():
    output = json.dumps(
        make_valid_output()
    )

    response = (
        "Here is the result:\n"
        f"{output}"
    )

    adapter = ReasoningAdapter(
        FunctionTransport(
            lambda prompt: response
        )
    )

    with pytest.raises(ReasoningSchemaError):
        adapter.generate(
            make_input()
        )


def test_generate_reasoning_result_contains_raw_response():
    expected = make_valid_output()
    raw = json.dumps(expected)

    adapter = ReasoningAdapter(
        FunctionTransport(
            lambda prompt: raw
        )
    )

    result = adapter.generate(
        make_input()
    )

    assert result.raw_response == raw
    # exclude_none: optional M9 necessity fields default to None and
    # are omitted from fixtures; None never carries information.
    assert result.reasoning_output.model_dump(
        mode="json",
        exclude_none=True,
    ) == expected