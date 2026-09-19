from __future__ import annotations

import json
from pathlib import Path
from collections import Counter


PROJECT_ROOT = Path(__file__).resolve().parent.parent

RETRIEVAL_UNITS_PATH = (
    PROJECT_ROOT
    / "data"
    / "knowledge_base"
    / "retrieval_units_v1.json"
)

GOLD_PATH = (
    PROJECT_ROOT
    / "data"
    / "benchmarks"
    / "retrieval_gold_v1.json"
)


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_target_index(
    retrieval_items: list[dict],
) -> dict[str, list[dict]]:
    """
    Build an index of regulatory targets that can be retrieved.

    A target may be represented by:
      1. an explicit requirement clause_id, or
      2. a section_context.

    Section ancestry is also indexed so that a retrieval unit
    can be associated with all containing regulatory sections.
    """

    index: dict[str, list[dict]] = {}

    for item in retrieval_items:
        clause_id = item.get("clause_id")

        if clause_id:
            index.setdefault(clause_id, []).append(item)

        context = item.get("context", {})

        section_context = context.get("section_context")

        if section_context:
            index.setdefault(section_context, []).append(item)

        for ancestor in context.get("section_ancestors", []):
            if ancestor:
                index.setdefault(ancestor, []).append(item)

    return index


def build_target_metadata(
    retrieval_items: list[dict],
) -> dict[str, dict]:
    """
    Describe how each regulatory target is represented.
    """

    metadata: dict[str, dict] = {}

    for item in retrieval_items:
        clause_id = item.get("clause_id")

        if clause_id:
            entry = metadata.setdefault(
                clause_id,
                {
                    "target": clause_id,
                    "representations": set(),
                    "retrieval_ids": [],
                },
            )

            entry["representations"].add(
                item.get("unit_type")
            )

            entry["retrieval_ids"].append(
                item.get("retrieval_id")
            )

        section_context = item.get(
            "context",
            {}
        ).get("section_context")

        if section_context:
            entry = metadata.setdefault(
                section_context,
                {
                    "target": section_context,
                    "representations": set(),
                    "retrieval_ids": [],
                },
            )

            entry["representations"].add(
                item.get("unit_type")
            )

            entry["retrieval_ids"].append(
                item.get("retrieval_id")
            )

    return metadata


def validate_query_shape(query: dict) -> list[str]:
    errors = []

    required_fields = {
        "query_id",
        "query",
        "query_type",
        "difficulty",
        "required_sections",
        "supporting_sections",
    }

    missing = required_fields - query.keys()

    if missing:
        errors.append(
            f"missing fields: {sorted(missing)}"
        )

    if not isinstance(
        query.get("required_sections"),
        list,
    ):
        errors.append(
            "required_sections must be a list"
        )

    if not isinstance(
        query.get("supporting_sections"),
        list,
    ):
        errors.append(
            "supporting_sections must be a list"
        )

    if not query.get("required_sections"):
        errors.append(
            "required_sections must not be empty"
        )

    if not isinstance(
        query.get("query"),
        str,
    ) or not query.get("query").strip():
        errors.append(
            "query must be a non-empty string"
        )

    if query.get("query_type") == "":
        errors.append(
            "query_type must not be empty"
        )

    if query.get("difficulty") not in {
        "easy",
        "medium",
        "hard",
    }:
        errors.append(
            "difficulty must be easy, medium, or hard"
        )

    return errors


def main() -> None:
    print("=" * 72)
    print("M4.3 — Gold Retrieval Benchmark Validation")
    print("=" * 72)

    retrieval_data = load_json(
        RETRIEVAL_UNITS_PATH
    )

    gold_data = load_json(
        GOLD_PATH
    )

    retrieval_items = retrieval_data["items"]
    queries = gold_data["queries"]

    target_index = build_target_index(
        retrieval_items
    )

    target_metadata = build_target_metadata(
        retrieval_items
    )

    print(
        f"Retrieval units loaded : "
        f"{len(retrieval_items)}"
    )

    print(
        f"Gold queries loaded    : "
        f"{len(queries)}"
    )

    print(
        f"Indexed regulatory targets : "
        f"{len(target_index)}"
    )

    print()

    errors: list[str] = []
    seen_query_ids: set[str] = set()

    query_types = Counter()
    difficulties = Counter()

    for query in queries:
        query_id = query.get(
            "query_id",
            "<missing>",
        )

        # ---------------------------------------------------------
        # Query ID validation
        # ---------------------------------------------------------

        if query_id in seen_query_ids:
            errors.append(
                f"{query_id}: duplicate query_id"
            )

        seen_query_ids.add(query_id)

        # ---------------------------------------------------------
        # Shape validation
        # ---------------------------------------------------------

        shape_errors = validate_query_shape(
            query
        )

        for error in shape_errors:
            errors.append(
                f"{query_id}: {error}"
            )

        query_types[
            query.get(
                "query_type",
                "<missing>",
            )
        ] += 1

        difficulties[
            query.get(
                "difficulty",
                "<missing>",
            )
        ] += 1

        # ---------------------------------------------------------
        # Regulatory target validation
        #
        # The benchmark currently calls these
        # "required_sections", but they may actually refer to:
        #
        #   - a structural section
        #   - an explicit requirement clause
        #
        # Both are valid regulatory targets.
        # ---------------------------------------------------------

        required_targets = query.get(
            "required_sections",
            [],
        )

        supporting_targets = query.get(
            "supporting_sections",
            [],
        )

        all_targets = (
            required_targets
            + supporting_targets
        )

        for target in all_targets:
            if target not in target_index:
                errors.append(
                    f"{query_id}: regulatory target "
                    f"'{target}' does not exist in "
                    f"retrieval representation"
                )

        # ---------------------------------------------------------
        # Required/supporting overlap
        # ---------------------------------------------------------

        overlap = (
            set(required_targets)
            &
            set(supporting_targets)
        )

        if overlap:
            errors.append(
                f"{query_id}: target(s) appear in both "
                f"required_sections and supporting_sections: "
                f"{sorted(overlap)}"
            )

    print("Query types:")

    for query_type, count in sorted(
        query_types.items()
    ):
        print(
            f"  {query_type:<22} {count}"
        )

    print()

    print("Difficulty:")

    for difficulty, count in sorted(
        difficulties.items()
    ):
        print(
            f"  {difficulty:<22} {count}"
        )

    print()

    if errors:
        print("VALIDATION: FAIL")
        print("-" * 72)

        for error in errors:
            print(
                f"ERROR: {error}"
            )

        print()

        raise SystemExit(1)

    # -------------------------------------------------------------
    # Representation statistics
    # -------------------------------------------------------------

    representation_counts = Counter()

    for metadata in target_metadata.values():
        for representation in metadata[
            "representations"
        ]:
            representation_counts[
                representation
            ] += 1

    print("Regulatory target representations:")

    for representation, count in sorted(
        representation_counts.items()
    ):
        print(
            f"  {representation:<22} {count}"
        )

    print()

    print("VALIDATION: PASS")
    print("-" * 72)

    print(
        "All query IDs are unique."
    )

    print(
        "All required fields are present."
    )

    print(
        "All required regulatory targets exist."
    )

    print(
        "All supporting regulatory targets exist."
    )

    print(
        "No target is simultaneously required "
        "and supporting."
    )

    print()

    print(
        "Gold benchmark is structurally valid."
    )


if __name__ == "__main__":
    main()