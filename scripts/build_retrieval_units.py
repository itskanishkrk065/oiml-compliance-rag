"""
M4.2 — Build Retrieval Units

Transforms the authoritative M1 structural model:

    data/knowledge_base/r76_structure_v3_2.json

into a deterministic retrieval layer:

    data/knowledge_base/retrieval_units_v1.json

Design principles
-----------------
1. M1 remains authoritative and is never modified.
2. Regulatory text is preserved verbatim in `text`.
3. `retrieval_text` is search-oriented metadata + regulatory text.
4. Explicit requirements become coherent regulatory units.
5. Requirement continuations are merged across PDF page noise.
6. Repeated document headers are removed as layout noise.
7. Notes remain separate units.
8. Standalone tables remain table units.
9. Procedure classification is conservative and structural.
10. PDF artifacts/page numbers are never retrieval content.
11. Exact M1 provenance is preserved for semantic source content.
12. Structural relationships are preserved.
13. Section ancestry is deterministically derived from M1.
14. No LLM, embeddings, or vector database is used.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


# ============================================================================
# Paths
# ============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "knowledge_base"
    / "r76_structure_v3_2.json"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "knowledge_base"
    / "retrieval_units_v1.json"
)


# ============================================================================
# Constants
# ============================================================================

DOCUMENT_NAME = "OIML R 76-1:2006"

SOURCE_PDF = "data/raw/r076-1-e06.pdf"

BUILDER_VERSION = "v1.4"

SUPPORTED_UNIT_TYPES = {
    "requirement",
    "context",
    "table",
    "procedure",
    "note",
}


# These are PDF/layout/parser artifacts and must never become retrieval
# content.
IGNORED_TYPES = {
    "page_number",
    "artifact",
    "unclassified_clause",
}


# These M1 types may continue a requirement.
CONTINUATION_TYPES = {
    "body",
    "table",
    "reference",
}


# Repeated PDF header emitted by the source document.
#
# M1 faithfully preserves this header as a `body` item because it is
# technically text on the PDF page. M4.2 removes it because it is document
# layout rather than regulatory content.
DOCUMENT_HEADER_TEXT = "OIML R 76-1: 2006 (E)"


# These M1 items are considered procedural when they occur inside
# Annexes A-E.
PROCEDURAL_ANNEXES = {
    "A",
    "B",
    "C",
    "D",
    "E",
}


# ============================================================================
# JSON
# ============================================================================


def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON object."""

    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    if not isinstance(data, dict):
        raise ValueError(
            f"Expected JSON object in {path}, "
            f"got {type(data).__name__}"
        )

    return data


def save_json(
    path: Path,
    data: dict[str, Any],
) -> None:
    """Write readable deterministic JSON."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open("w", encoding="utf-8") as handle:
        json.dump(
            data,
            handle,
            indent=2,
            ensure_ascii=False,
        )
        handle.write("\n")


# ============================================================================
# Text
# ============================================================================


def normalize_whitespace(text: str) -> str:
    """
    Normalize whitespace for retrieval_text only.

    Authoritative regulatory text is never normalized.
    """

    return re.sub(
        r"\s+",
        " ",
        text,
    ).strip()


def clean_text(value: Any) -> str:
    """Convert a value to text safely."""

    if value is None:
        return ""

    return str(value)


# ============================================================================
# Clause helpers
# ============================================================================


def clause_sort_key(
    clause_id: str | None,
) -> tuple:
    """Natural sorting for clause identifiers."""

    if not clause_id:
        return (999999,)

    parts = str(clause_id).split(".")

    result: list[tuple[int, Any]] = []

    for part in parts:

        if part.isdigit():
            result.append(
                (0, int(part))
            )
        else:
            result.append(
                (1, part.lower())
            )

    return tuple(result)


def clause_prefix(
    clause_id: str | None,
) -> str | None:
    """Return top-level clause component."""

    if not clause_id:
        return None

    return str(clause_id).split(".")[0]


def clause_parent(
    clause_id: str | None,
) -> str | None:
    """
    Derive the immediate hierarchical parent from a clause identifier.

    Examples:

        3.6.2.1 -> 3.6.2
        3.6.2   -> 3.6
        3.6     -> 3
        3        -> None
        A.4.4.3 -> A.4.4
    """

    if not clause_id:
        return None

    parts = str(clause_id).split(".")

    if len(parts) <= 1:
        return None

    return ".".join(parts[:-1])


# ============================================================================
# M1 item helpers
# ============================================================================


def item_type(
    item: dict[str, Any],
) -> str | None:

    value = item.get("type")

    if value is None:
        return None

    return str(value)


def item_id(
    item: dict[str, Any],
) -> str | None:

    value = item.get("item_id")

    if value is None:
        return None

    value = str(value).strip()

    return value if value else None


def item_clause_id(
    item: dict[str, Any],
) -> str | None:

    value = item.get("clause_id")

    if value is None:
        return None

    value = str(value).strip()

    return value if value else None


def item_section_context(
    item: dict[str, Any],
) -> str | None:

    value = item.get("section_context")

    if value is None:
        return None

    value = str(value).strip()

    return value if value else None


def item_parent_clause(
    item: dict[str, Any],
) -> str | None:

    value = item.get("parent_clause")

    if value is None:
        return None

    value = str(value).strip()

    return value if value else None


def item_page(
    item: dict[str, Any],
) -> int | None:

    page = item.get("page")

    if isinstance(page, int):
        return page

    source = item.get("source")

    if isinstance(source, dict):

        page = source.get("page")

        if isinstance(page, int):
            return page

    return None


def item_block_id(
    item: dict[str, Any],
) -> int | None:

    block_id = item.get("block_id")

    if isinstance(block_id, int):
        return block_id

    source = item.get("source")

    if isinstance(source, dict):

        block_id = source.get("block_id")

        if isinstance(block_id, int):
            return block_id

    return None


# ============================================================================
# M1 type checks
# ============================================================================


def is_requirement(
    item: dict[str, Any],
) -> bool:

    return item_type(item) == "requirement"


def is_note(
    item: dict[str, Any],
) -> bool:

    return item_type(item) == "note"


def is_section(
    item: dict[str, Any],
) -> bool:

    return item_type(item) == "section"


def is_table(
    item: dict[str, Any],
) -> bool:

    return item_type(item) == "table"


def is_body(
    item: dict[str, Any],
) -> bool:

    return item_type(item) == "body"


def is_reference(
    item: dict[str, Any],
) -> bool:

    return item_type(item) == "reference"


# ============================================================================
# Layout/document noise
# ============================================================================


def is_document_header(
    item: dict[str, Any],
) -> bool:
    """
    Identify the repeated OIML document header.

    The M1 inspection established that the header is consistently emitted
    as:

        type     = body
        block_id = 0
        text     = "OIML R 76-1: 2006 (E)"

    The block_id condition deliberately makes this structural rather than
    merely deleting arbitrary occurrences of the same text.
    """

    if not is_body(item):
        return False

    if item_block_id(item) != 0:
        return False

    text = clean_text(
        item.get("text")
    ).strip()

    return text == DOCUMENT_HEADER_TEXT


def is_noise(
    item: dict[str, Any],
) -> bool:
    """
    Determine whether an item is layout/parser noise.

    Noise is deliberately separate from semantic content.
    """

    if item_type(item) in IGNORED_TYPES:
        return True

    if is_document_header(item):
        return True

    return not clean_text(
        item.get("text")
    ).strip()


# ============================================================================
# Procedure classification
# ============================================================================


def is_procedural_annex_context(
    section_context: str | None,
) -> bool:
    """
    Determine whether content belongs to Annex A-E.

    This is structural rather than keyword-based.
    """

    if not section_context:
        return False

    prefix = clause_prefix(
        section_context
    )

    return prefix in PROCEDURAL_ANNEXES


def is_procedure_candidate(
    item: dict[str, Any],
) -> bool:
    """
    Conservatively classify procedural content.

    Requirements and notes are never converted to procedures.
    """

    if is_requirement(item):
        return False

    if is_note(item):
        return False

    return is_procedural_annex_context(
        item_section_context(item)
    )


# ============================================================================
# Standalone unit classification
# ============================================================================


def classify_standalone_unit_type(
    item: dict[str, Any],
) -> str | None:

    if is_noise(item):
        return None

    if is_requirement(item):
        return "requirement"

    if is_note(item):
        return "note"

    if is_table(item):
        return "table"

    if is_procedure_candidate(item):
        return "procedure"

    if is_section(item):
        return "context"

    if is_body(item):
        return "context"

    if is_reference(item):
        return "context"

    return None


# ============================================================================
# Requirement continuation
# ============================================================================


def should_attach_to_requirement(
    requirement: dict[str, Any],
    candidate: dict[str, Any],
) -> bool:
    """
    Determine whether candidate is continuation content.

    Structural rules:

    - body/table/reference can continue a requirement
    - notes remain separate
    - sections terminate continuation
    - new requirements terminate continuation
    - PDF noise does not terminate continuation
    - document headers do not terminate continuation
    - section context must remain the same
    """

    candidate_kind = item_type(candidate)

    if candidate_kind not in CONTINUATION_TYPES:
        return False

    requirement_section = item_section_context(
        requirement
    )

    candidate_section = item_section_context(
        candidate
    )

    if requirement_section != candidate_section:
        return False

    return True


def collect_requirement_group(
    items: list[dict[str, Any]],
    start_index: int,
) -> tuple[
    list[dict[str, Any]],
    int,
]:
    """
    Collect one complete requirement across PDF layout noise.

    Example:

        requirement
        body
        page_number
        header
        body
        note
        next requirement

    becomes:

        requirement + body + body

    The page_number/header is ignored.
    The note remains separate.
    """

    requirement = items[start_index]

    group = [
        requirement
    ]

    index = start_index + 1

    while index < len(items):

        candidate = items[index]

        # ---------------------------------------------------------------
        # IMPORTANT:
        #
        # PDF/layout noise is skipped rather than terminating the
        # requirement. This prevents page breaks from truncating
        # regulatory text.
        #
        # This includes the repeated document header, which is represented
        # in M1 as a body item.
        # ---------------------------------------------------------------

        if is_noise(candidate):
            index += 1
            continue

        # A new explicit requirement always terminates the group.
        if is_requirement(candidate):
            break

        # A section boundary terminates the group.
        if is_section(candidate):
            break

        # A note is semantically independent.
        if is_note(candidate):
            break

        # Valid continuation content is absorbed.
        if should_attach_to_requirement(
            requirement=requirement,
            candidate=candidate,
        ):
            group.append(candidate)
            index += 1
            continue

        # Anything else terminates the group.
        break

    return (
        group,
        index,
    )


# ============================================================================
# Section hierarchy
# ============================================================================


def build_section_index(
    source_items: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """
    Build an index of structural section nodes from M1.

    Only actual M1 `section` items are indexed.

    The index is used to derive deterministic ancestry without changing M1.
    """

    sections: dict[str, dict[str, Any]] = {}

    for item in source_items:

        if not is_section(item):
            continue

        clause_id = item_clause_id(item)

        if not clause_id:
            continue

        if clause_id in sections:
            raise ValueError(
                f"Duplicate section clause_id in M1: "
                f"{clause_id}"
            )

        sections[clause_id] = item

    return sections


def build_section_ancestry(
    section_context: str | None,
    section_index: dict[str, dict[str, Any]],
) -> list[str]:
    """
    Derive the section ancestry for a retrieval unit.

    The nearest section is first.

    Examples:

        3.6.1
        -> ["3.6.1", "3.6"]

        3.6.2
        -> ["3.6.2", "3.6"]

        A.4.4.3
        -> ["A.4.4.3", "A.4.4", "A.4"]

    Only structural sections actually present in M1 are included.

    The traversal primarily follows M1's explicit parent_clause
    relationship. If that relationship is absent, the identifier hierarchy
    is used as a deterministic fallback.
    """

    if not section_context:
        return []

    ancestry: list[str] = []

    current = section_context

    visited: set[str] = set()

    while current:

        if current in visited:
            raise ValueError(
                "Cycle detected in section ancestry: "
                + " -> ".join(
                    ancestry + [current]
                )
            )

        visited.add(current)

        if current not in section_index:
            # The current context may occasionally refer to a structural
            # context that was not represented as a section node. Stop
            # safely rather than inventing a regulatory node.
            break

        ancestry.append(current)

        section_item = section_index[current]

        explicit_parent = item_parent_clause(
            section_item
        )

        if explicit_parent:
            current = explicit_parent
        else:
            current = clause_parent(
                current
            )

    return ancestry


def validate_section_ancestry(
    units: list[dict[str, Any]],
    section_index: dict[str, dict[str, Any]],
) -> None:
    """
    Validate section ancestry invariants.

    This ensures ancestry is:

    - deterministic
    - non-empty when section_context exists
    - rooted in actual M1 section nodes
    - free of duplicates/cycles
    """

    errors: list[str] = []

    for unit in units:

        context = unit.get(
            "context"
        )

        if not isinstance(
            context,
            dict,
        ):
            continue

        section_context = context.get(
            "section_context"
        )

        ancestry = context.get(
            "section_ancestors"
        )

        if not isinstance(
            ancestry,
            list,
        ):
            errors.append(
                f"{unit.get('retrieval_id')}: "
                "section_ancestors must be a list"
            )
            continue

        if section_context:

            if not ancestry:
                errors.append(
                    f"{unit.get('retrieval_id')}: "
                    "section_context exists but "
                    "section_ancestors is empty"
                )
                continue

            if ancestry[0] != section_context:
                errors.append(
                    f"{unit.get('retrieval_id')}: "
                    "section_ancestors must begin with "
                    "section_context"
                )

            if len(ancestry) != len(
                set(ancestry)
            ):
                errors.append(
                    f"{unit.get('retrieval_id')}: "
                    "duplicate section in ancestry"
                )

            for clause_id in ancestry:
                if clause_id not in section_index:
                    errors.append(
                        f"{unit.get('retrieval_id')}: "
                        f"ancestry references non-section "
                        f"{clause_id}"
                    )

    if errors:
        raise ValueError(
            "Section ancestry validation failed:\n"
            + "\n".join(
                f"- {error}"
                for error in errors
            )
        )


# ============================================================================
# IDs
# ============================================================================


def safe_identifier(
    value: str,
) -> str:

    value = re.sub(
        r"[^A-Za-z0-9]+",
        "_",
        value,
    )

    value = value.strip("_")

    return value or "unknown"


def make_requirement_retrieval_id(
    clause_id: str,
) -> str:

    return (
        "r76_requirement_"
        + safe_identifier(clause_id)
    )


def make_item_retrieval_id(
    unit_type: str,
    item: dict[str, Any],
    sequence: int,
) -> str:

    original_item_id = item_id(item)

    if original_item_id:
        return (
            f"r76_{unit_type}_"
            f"{safe_identifier(original_item_id)}"
        )

    clause_id = item_clause_id(item)

    if clause_id:
        return (
            f"r76_{unit_type}_"
            f"{safe_identifier(clause_id)}"
        )

    return (
        f"r76_{unit_type}_"
        f"{sequence:06d}"
    )


# ============================================================================
# Requirement text
# ============================================================================


def build_requirement_text(
    group: list[dict[str, Any]],
) -> str:
    """
    Combine authoritative text from all M1 semantic items in the group.

    Layout noise has already been removed by the grouping stage.

    No semantic rewriting occurs.
    """

    parts: list[str] = []

    for item in group:

        # Defensive check:
        #
        # Even though collect_requirement_group() already filters noise,
        # this prevents future changes from accidentally allowing a
        # document header into authoritative requirement text.
        if is_noise(item):
            continue

        text = clean_text(
            item.get("text")
        )

        if text.strip():
            parts.append(text)

    return "\n".join(parts)


# ============================================================================
# Provenance
# ============================================================================


def build_provenance(
    source_items: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Preserve provenance for contributing semantic M1 items.

    Layout noise is excluded from provenance because it does not contribute
    regulatory meaning.
    """

    source_item_ids: list[str] = []
    pages: list[int] = []
    block_ids: list[int] = []

    for item in source_items:

        if is_noise(item):
            continue

        source_id = item_id(item)

        if source_id is not None:
            source_item_ids.append(
                source_id
            )

        page = item_page(item)

        if page is not None and page not in pages:
            pages.append(page)

        block_id = item_block_id(item)

        if (
            block_id is not None
            and block_id not in block_ids
        ):
            block_ids.append(block_id)

    return {
        "source_pdf": SOURCE_PDF,
        "source_item_ids": source_item_ids,
        "pages": pages,
        "block_ids": block_ids,
    }


# ============================================================================
# Relationships
# ============================================================================


def build_relationships(
    primary_item: dict[str, Any],
    source_items: list[dict[str, Any]],
) -> dict[str, Any]:

    references: list[str] = []

    for item in source_items:

        if is_noise(item):
            continue

        if not is_reference(item):
            continue

        clause_id = item_clause_id(item)

        if (
            clause_id
            and clause_id not in references
        ):
            references.append(
                clause_id
            )

    return {
        "parent": item_parent_clause(
            primary_item
        ),
        "previous_sibling": primary_item.get(
            "previous_sibling"
        ),
        "next_sibling": primary_item.get(
            "next_sibling"
        ),
        "section_context": item_section_context(
            primary_item
        ),
        "references": references,
    }


# ============================================================================
# Context
# ============================================================================


def build_context(
    primary_item: dict[str, Any],
    section_index: dict[str, dict[str, Any]],
) -> dict[str, Any]:

    section_context = item_section_context(
        primary_item
    )

    section_ancestors = build_section_ancestry(
        section_context,
        section_index,
    )

    return {
        "section_context": section_context,
        "parent_clause": item_parent_clause(
            primary_item
        ),
        "section_ancestors": section_ancestors,
    }


# ============================================================================
# Retrieval text
# ============================================================================


def build_retrieval_text(
    primary_item: dict[str, Any],
    unit_type: str,
    authoritative_text: str,
    section_index: dict[str, dict[str, Any]],
) -> str:
    """
    Create search-oriented text.

    The authoritative text remains untouched.
    """

    parts = [
        f"Document: {DOCUMENT_NAME}",
        f"Unit type: {unit_type}",
    ]

    clause_id = item_clause_id(
        primary_item
    )

    if clause_id:
        parts.append(
            f"Clause: {clause_id}"
        )

    section_context = item_section_context(
        primary_item
    )

    if section_context:
        parts.append(
            f"Section context: {section_context}"
        )

        ancestry = build_section_ancestry(
            section_context,
            section_index,
        )

        if ancestry:
            parts.append(
                "Section ancestry: "
                + " > ".join(
                    ancestry
                )
            )

    parent_clause = item_parent_clause(
        primary_item
    )

    if parent_clause:
        parts.append(
            f"Parent clause: {parent_clause}"
        )

    parts.append(
        "Regulatory text: "
        + normalize_whitespace(
            authoritative_text
        )
    )

    return "\n".join(parts)


# ============================================================================
# Unit construction
# ============================================================================


def build_requirement_unit(
    group: list[dict[str, Any]],
    section_index: dict[str, dict[str, Any]],
) -> dict[str, Any]:

    primary_item = group[0]

    clause_id = item_clause_id(
        primary_item
    )

    if clause_id is None:
        raise ValueError(
            "Requirement has no clause_id."
        )

    authoritative_text = (
        build_requirement_text(group)
    )

    return {
        "retrieval_id": (
            make_requirement_retrieval_id(
                clause_id
            )
        ),
        "document": DOCUMENT_NAME,
        "unit_type": "requirement",
        "clause_id": clause_id,
        "requirement_id": clause_id,
        "text": authoritative_text,
        "context": build_context(
            primary_item,
            section_index,
        ),
        "relationships": build_relationships(
            primary_item,
            group,
        ),
        "retrieval_text": (
            build_retrieval_text(
                primary_item,
                "requirement",
                authoritative_text,
                section_index,
            )
        ),
        "provenance": build_provenance(
            group
        ),
    }


def build_standalone_unit(
    item: dict[str, Any],
    sequence: int,
    section_index: dict[str, dict[str, Any]],
) -> dict[str, Any] | None:

    unit_type = (
        classify_standalone_unit_type(item)
    )

    if unit_type is None:
        return None

    authoritative_text = clean_text(
        item.get("text")
    )

    clause_id = item_clause_id(
        item
    )

    requirement_id = (
        clause_id
        if unit_type == "requirement"
        else None
    )

    return {
        "retrieval_id": (
            make_item_retrieval_id(
                unit_type,
                item,
                sequence,
            )
        ),
        "document": DOCUMENT_NAME,
        "unit_type": unit_type,
        "clause_id": clause_id,
        "requirement_id": requirement_id,
        "text": authoritative_text,
        "context": build_context(
            item,
            section_index,
        ),
        "relationships": build_relationships(
            item,
            [item],
        ),
        "retrieval_text": (
            build_retrieval_text(
                item,
                unit_type,
                authoritative_text,
                section_index,
            )
        ),
        "provenance": build_provenance(
            [item]
        ),
    }


# ============================================================================
# Validation
# ============================================================================


def validate_unit(
    unit: dict[str, Any],
) -> list[str]:

    errors: list[str] = []

    required_fields = {
        "retrieval_id",
        "document",
        "unit_type",
        "clause_id",
        "requirement_id",
        "text",
        "context",
        "relationships",
        "retrieval_text",
        "provenance",
    }

    missing = (
        required_fields
        - set(unit.keys())
    )

    if missing:
        errors.append(
            f"missing fields: {sorted(missing)}"
        )

    if unit.get(
        "unit_type"
    ) not in SUPPORTED_UNIT_TYPES:
        errors.append(
            "invalid unit_type: "
            f"{unit.get('unit_type')!r}"
        )

    if not isinstance(
        unit.get("text"),
        str,
    ):
        errors.append(
            "text must be a string"
        )

    if not unit.get(
        "text",
        "",
    ).strip():
        errors.append(
            "text must not be empty"
        )

    if not isinstance(
        unit.get("retrieval_text"),
        str,
    ):
        errors.append(
            "retrieval_text must be a string"
        )

    context = unit.get(
        "context"
    )

    if not isinstance(
        context,
        dict,
    ):
        errors.append(
            "context must be an object"
        )
    else:

        if not isinstance(
            context.get(
                "section_ancestors"
            ),
            list,
        ):
            errors.append(
                "context.section_ancestors "
                "must be a list"
            )

    provenance = unit.get(
        "provenance"
    )

    if not isinstance(
        provenance,
        dict,
    ):
        errors.append(
            "provenance must be an object"
        )
    else:

        if not provenance.get(
            "source_pdf"
        ):
            errors.append(
                "source_pdf missing"
            )

        for field in (
            "source_item_ids",
            "pages",
            "block_ids",
        ):
            if not isinstance(
                provenance.get(field),
                list,
            ):
                errors.append(
                    f"{field} must be a list"
                )

    relationships = unit.get(
        "relationships"
    )

    if not isinstance(
        relationships,
        dict,
    ):
        errors.append(
            "relationships must be an object"
        )

    if unit.get(
        "unit_type"
    ) == "requirement":

        if not unit.get(
            "clause_id"
        ):
            errors.append(
                "requirement missing clause_id"
            )

        if not unit.get(
            "requirement_id"
        ):
            errors.append(
                "requirement missing requirement_id"
            )

    return errors


def validate_all_units(
    units: list[dict[str, Any]],
) -> None:

    errors: list[str] = []

    seen_ids: set[str] = set()

    for index, unit in enumerate(units):

        retrieval_id = unit.get(
            "retrieval_id"
        )

        if retrieval_id in seen_ids:
            errors.append(
                f"duplicate retrieval_id: "
                f"{retrieval_id}"
            )

        seen_ids.add(
            retrieval_id
        )

        unit_errors = validate_unit(
            unit
        )

        for error in unit_errors:
            errors.append(
                f"unit {index} "
                f"({retrieval_id}): "
                f"{error}"
            )

    if errors:
        raise ValueError(
            "Retrieval unit validation failed "
            f"with {len(errors)} error(s):\n"
            + "\n".join(
                f"- {error}"
                for error in errors
            )
        )


# ============================================================================
# Requirement coverage
# ============================================================================


def validate_requirement_coverage(
    source_items: list[dict[str, Any]],
    units: list[dict[str, Any]],
) -> None:
    """
    Verify that every explicit M1 requirement appears exactly once.
    """

    source_requirements = {
        item_clause_id(item)
        for item in source_items
        if (
            is_requirement(item)
            and item_clause_id(item)
        )
    }

    retrieval_requirements = {
        unit.get("requirement_id")
        for unit in units
        if (
            unit.get("unit_type")
            == "requirement"
            and unit.get("requirement_id")
        )
    }

    missing = (
        source_requirements
        - retrieval_requirements
    )

    extra = (
        retrieval_requirements
        - source_requirements
    )

    if missing:
        raise ValueError(
            "Missing requirements: "
            + str(
                sorted(
                    missing,
                    key=clause_sort_key,
                )
            )
        )

    if extra:
        raise ValueError(
            "Unexpected requirements: "
            + str(
                sorted(
                    extra,
                    key=clause_sort_key,
                )
            )
        )

    if len(source_requirements) != len(
        retrieval_requirements
    ):
        raise ValueError(
            "Requirement count mismatch."
        )


# ============================================================================
# Layout normalization validation
# ============================================================================


def validate_no_document_headers(
    units: list[dict[str, Any]],
) -> None:
    """
    Verify that the repeated document header has not leaked into any
    retrieval unit or its provenance.
    """

    errors: list[str] = []

    for unit in units:

        text = clean_text(
            unit.get("text")
        )

        retrieval_text = clean_text(
            unit.get("retrieval_text")
        )

        if DOCUMENT_HEADER_TEXT in text:
            errors.append(
                f"{unit.get('retrieval_id')}: "
                "document header found in text"
            )

        if DOCUMENT_HEADER_TEXT in retrieval_text:
            errors.append(
                f"{unit.get('retrieval_id')}: "
                "document header found in retrieval_text"
            )

    if errors:
        raise ValueError(
            "Document header normalization failed:\n"
            + "\n".join(
                f"- {error}"
                for error in errors
            )
        )


# ============================================================================
# Statistics
# ============================================================================


def build_statistics(
    source_items: list[dict[str, Any]],
    units: list[dict[str, Any]],
) -> dict[str, Any]:

    source_type_counts = Counter(
        item_type(item)
        for item in source_items
    )

    unit_type_counts = Counter(
        unit.get("unit_type")
        for unit in units
    )

    requirement_units = [
        unit
        for unit in units
        if unit.get("unit_type")
        == "requirement"
    ]

    grouped_requirement_count = sum(
        1
        for unit in requirement_units
        if len(
            unit.get(
                "provenance",
                {},
            ).get(
                "source_item_ids",
                [],
            )
        ) > 1
    )

    grouped_source_item_count = sum(
        len(
            unit.get(
                "provenance",
                {},
            ).get(
                "source_item_ids",
                [],
            )
        )
        for unit in requirement_units
    )

    requirement_clause_ids = [
        unit.get("requirement_id")
        for unit in requirement_units
        if unit.get("requirement_id")
    ]

    document_header_count = sum(
        1
        for item in source_items
        if is_document_header(item)
    )

    ancestry_lengths = [
        len(
            unit.get(
                "context",
                {},
            ).get(
                "section_ancestors",
                [],
            )
        )
        for unit in units
    ]

    return {
        "source_item_count": len(
            source_items
        ),
        "retrieval_unit_count": len(
            units
        ),
        "source_type_counts": dict(
            sorted(
                source_type_counts.items(),
                key=lambda pair: str(
                    pair[0]
                ),
            )
        ),
        "retrieval_unit_types": dict(
            sorted(
                unit_type_counts.items(),
                key=lambda pair: pair[0],
            )
        ),
        "requirement_count": len(
            requirement_units
        ),
        "grouped_requirement_count": (
            grouped_requirement_count
        ),
        "grouped_requirement_source_items": (
            grouped_source_item_count
        ),
        "document_header_items_removed": (
            document_header_count
        ),
        "section_ancestry": {
            "enabled": True,
            "units_with_section_context": sum(
                1
                for unit in units
                if unit.get(
                    "context",
                    {},
                ).get(
                    "section_context"
                )
            ),
            "max_depth": (
                max(ancestry_lengths)
                if ancestry_lengths
                else 0
            ),
        },
        "requirement_clause_ids": sorted(
            requirement_clause_ids,
            key=clause_sort_key,
        ),
    }


# ============================================================================
# Main
# ============================================================================


def build() -> dict[str, Any]:

    print("=" * 72)
    print("M4.2 — Retrieval Unit Builder")
    print("=" * 72)

    print(
        f"Input : {INPUT_PATH}"
    )

    print(
        f"Output: {OUTPUT_PATH}"
    )

    print()

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"M1 structural model not found:\n"
            f"{INPUT_PATH}"
        )

    source = load_json(
        INPUT_PATH
    )

    items = source.get(
        "items"
    )

    if not isinstance(
        items,
        list,
    ):
        raise ValueError(
            "M1 model does not contain "
            "a valid items list."
        )

    print(
        f"Loaded M1 items: {len(items)}"
    )

    # --------------------------------------------------------------------
    # Build deterministic section index from M1.
    # --------------------------------------------------------------------

    section_index = build_section_index(
        items
    )

    print(
        f"M1 structural sections: "
        f"{len(section_index)}"
    )

    units: list[
        dict[str, Any]
    ] = []

    index = 0

    while index < len(items):

        item = items[index]

        if is_noise(item):
            index += 1
            continue

        # ---------------------------------------------------------------
        # Explicit requirement
        # ---------------------------------------------------------------

        if is_requirement(item):

            group, next_index = (
                collect_requirement_group(
                    items,
                    index,
                )
            )

            units.append(
                build_requirement_unit(
                    group,
                    section_index,
                )
            )

            index = next_index

            continue

        # ---------------------------------------------------------------
        # Standalone content
        # ---------------------------------------------------------------

        unit = build_standalone_unit(
            item,
            index,
            section_index,
        )

        if unit is not None:
            units.append(
                unit
            )

        index += 1

    # --------------------------------------------------------------------
    # Validation
    # --------------------------------------------------------------------

    validate_all_units(
        units
    )

    validate_requirement_coverage(
        source_items=items,
        units=units,
    )

    validate_no_document_headers(
        units
    )

    validate_section_ancestry(
        units=units,
        section_index=section_index,
    )

    statistics = build_statistics(
        source_items=items,
        units=units,
    )

    # --------------------------------------------------------------------
    # Output
    # --------------------------------------------------------------------

    output = {
        "document": DOCUMENT_NAME,

        "source_pdf": SOURCE_PDF,

        "builder_version": BUILDER_VERSION,

        "source_model": {
            "path": str(
                INPUT_PATH.relative_to(
                    PROJECT_ROOT
                )
            ),
            "parser_version": source.get(
                "parser_version"
            ),
            "structure_model": source.get(
                "structure_model",
                {},
            ),
            "validation": source.get(
                "validation",
                {},
            ),
        },

        "retrieval_model": {
            "version": "v1",

            "unit_types": [
                "requirement",
                "context",
                "table",
                "procedure",
                "note",
            ],

            "authoritative_text_field": (
                "text"
            ),

            "search_text_field": (
                "retrieval_text"
            ),

            "relationships": [
                "parent",
                "previous_sibling",
                "next_sibling",
                "section_context",
                "references",
            ],

            "context_fields": [
                "section_context",
                "parent_clause",
                "section_ancestors",
            ],

            "deterministic": True,

            "llm_generated": False,

            "requirement_grouping": {
                "enabled": True,

                "strategy": (
                    "structural_continuation"
                ),

                "continuation_types": sorted(
                    CONTINUATION_TYPES
                ),

                "layout_noise_skipped": True,

                "document_header_removed": True,

                "document_header_text": (
                    DOCUMENT_HEADER_TEXT
                ),

                "document_header_detection": (
                    "body_text_exact_match"
                    "_plus_block_id_zero"
                ),

                "notes_separate": True,

                "section_boundary_stops": True,

                "new_requirement_stops": True,
            },

            "section_ancestry": {
                "enabled": True,

                "strategy": (
                    "m1_parent_clause_with_"
                    "identifier_fallback"
                ),

                "nearest_section_first": True,

                "source_authority": (
                    "m1_structural_sections"
                ),
            },

            "procedure_classification": {
                "strategy": (
                    "structural_annex_context"
                ),

                "annexes": sorted(
                    PROCEDURAL_ANNEXES
                ),

                "keyword_based": False,
            },
        },

        "statistics": statistics,

        "items": units,
    }

    save_json(
        OUTPUT_PATH,
        output,
    )

    # --------------------------------------------------------------------
    # Report
    # --------------------------------------------------------------------

    print()
    print("BUILD SUCCESS")
    print("-" * 72)

    print(
        f"Source items       : "
        f"{statistics['source_item_count']}"
    )

    print(
        f"Retrieval units    : "
        f"{statistics['retrieval_unit_count']}"
    )

    print(
        f"Requirements       : "
        f"{statistics['requirement_count']}"
    )

    print(
        f"Grouped requirements: "
        f"{statistics['grouped_requirement_count']}"
    )

    print(
        f"Grouped source items: "
        f"{statistics['grouped_requirement_source_items']}"
    )

    print(
        f"Document headers removed: "
        f"{statistics['document_header_items_removed']}"
    )

    print(
        f"Structural sections: "
        f"{len(section_index)}"
    )

    print(
        "Section ancestry: PASS"
    )

    print()
    print("Retrieval unit types:")

    for unit_type, count in (
        statistics[
            "retrieval_unit_types"
        ].items()
    ):
        print(
            f"  {unit_type:<15} {count}"
        )

    print()
    print(
        "Requirement coverage: PASS"
    )

    print(
        "Document header normalization: PASS"
    )

    print()
    print(
        f"Output written to:\n"
        f"{OUTPUT_PATH}"
    )

    return output


def main() -> None:
    build()


if __name__ == "__main__":
    main()