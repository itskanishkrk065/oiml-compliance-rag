"""Minimal real Gemini structured-output smoke test."""

from __future__ import annotations

import json

from llm.gemini_transport import GeminiTransport


def main() -> None:
    transport = GeminiTransport()

    schema = {
        "type": "object",
        "properties": {
            "answer": {
                "type": "string",
            }
        },
        "required": ["answer"],
    }

    response = transport.generate(
        prompt=(
            'Return JSON with exactly one field named "answer". '
            'The value must be "READY".'
        ),
        response_schema=schema,
    )

    print("Gemini model:", transport.model)
    print("Raw response:")
    print(response)

    parsed = json.loads(response)

    if parsed.get("answer") != "READY":
        raise RuntimeError(
            f"Unexpected Gemini response: {parsed}"
        )

    print()
    print("GEMINI SMOKE TEST: PASS")


if __name__ == "__main__":
    main()