from pathlib import Path
import json
import re
from collections import Counter


# ============================================================
# CONFIG
# ============================================================

INPUT = Path("data/extracted/r76_pages.json")

OUTPUT_DIR = Path("data/knowledge_base")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

STRUCTURE_OUT = OUTPUT_DIR / "r76_structure_v3_2.json"
UNCLASSIFIED_OUT = OUTPUT_DIR / "r76_unclassified_v3_2.json"

DOCUMENT_NAME = "OIML R 76-1:2006"

MIN_CONTENT_PAGE = 25

MAIN_MARGIN_X = 110

PAGE_NUMBER_RE = re.compile(r"^\d+$")

CLAUSE_ID_RE = re.compile(
    r"^(?:"
    r"\d+(?:\.\d+)*"
    r"|"
    r"[A-Z]\.\d+(?:\.\d+)*"
    r")$"
)


# ============================================================
# BASIC TEXT HELPERS
# ============================================================

def normalize(text):

    return re.sub(
        r"\s+",
        " ",
        text
    ).strip()


def is_clause_id(text):

    return bool(
        CLAUSE_ID_RE.fullmatch(
            normalize(text)
        )
    )


def clause_level(clause_id):

    parts = clause_id.split(".")

    if parts[0].isalpha():
        return len(parts) - 1

    return len(parts) - 1


def parent_id(clause_id):

    parts = clause_id.split(".")

    if len(parts) <= 1:
        return None

    return ".".join(parts[:-1])


# ============================================================
# BLOCK / SPAN ACCESS
# ============================================================

def get_lines(block):

    result = []

    for line in block.get("lines", []):

        spans = line.get("spans", [])

        text = "".join(
            span.get("text", "")
            for span in spans
        )

        result.append({
            "text": text,
            "spans": spans
        })

    return result


def flatten_block_text(block):

    lines = get_lines(block)

    return normalize(
        " ".join(
            line["text"]
            for line in lines
        )
    )


def first_nonempty_span(block):

    for line in block.get("lines", []):

        for span in line.get("spans", []):

            text = normalize(
                span.get("text", "")
            )

            if text:
                return span

    return None


def first_line(block):

    lines = get_lines(block)

    if not lines:
        return None

    return lines[0]


def first_line_spans(block):

    line = first_line(block)

    if not line:
        return []

    return line["spans"]


# ============================================================
# CLAUSE ID DETECTION
# ============================================================

def find_clause_id(block):

    """
    Find a structural clause ID at the beginning
    of the block.

    We inspect individual spans.

    Example:

        span 0 -> "3.6.2.2"
        span 1 -> "On an instrument..."

    returns:

        3.6.2.2
    """

    for span in first_line_spans(block):

        text = normalize(
            span.get("text", "")
        )

        if not text:
            continue

        if is_clause_id(text):
            return text

        # Structural IDs must occur first.
        break

    return None


def clause_id_span(block):

    for span in first_line_spans(block):

        text = normalize(
            span.get("text", "")
        )

        if not text:
            continue

        if is_clause_id(text):
            return span

        break

    return None


# ============================================================
# TYPOGRAPHY
# ============================================================

def font_is_bold(span):

    flags = span.get("flags", 0)

    if flags & 16:
        return True

    font = span.get("font", "")

    return "bold" in font.lower()


def font_is_italic(span):

    flags = span.get("flags", 0)

    if flags & 2:
        return True

    font = span.get("font", "")

    return "italic" in font.lower()


# ============================================================
# GEOMETRY
# ============================================================

def block_x(block):

    bbox = block.get("bbox")

    if not bbox:
        return None

    return bbox[0]


def starts_at_main_margin(block):

    x = block_x(block)

    if x is None:
        return False

    return x < MAIN_MARGIN_X


# ============================================================
# TEXT AFTER CLAUSE ID
# ============================================================

def text_after_clause_id(block):

    """
    Reconstruct all text appearing after the
    structural clause ID.

    This works across wrapped lines.
    """

    found = False
    parts = []

    for line in block.get("lines", []):

        for span in line.get("spans", []):

            text = normalize(
                span.get("text", "")
            )

            if not text:
                continue

            if not found:

                if is_clause_id(text):
                    found = True

                continue

            parts.append(text)

    return normalize(
        " ".join(parts)
    )


# ============================================================
# RAW PROVENANCE
# ============================================================

def source_metadata(
    page_number,
    block_index,
    block
):

    first_span = first_nonempty_span(block)

    data = {
        "document": DOCUMENT_NAME,
        "page": page_number,
        "block_id": block_index,
        "bbox": block.get("bbox"),
        "x": block_x(block)
    }

    if first_span:

        data.update({
            "font": first_span.get("font"),
            "size": first_span.get("size"),
            "flags": first_span.get("flags")
        })

    return data


def raw_span_data(block):

    result = []

    for line_index, line in enumerate(
        block.get("lines", [])
    ):

        for span_index, span in enumerate(
            line.get("spans", [])
        ):

            result.append({
                "line": line_index,
                "span": span_index,
                "text": span.get("text", ""),
                "bbox": span.get("bbox"),
                "font": span.get("font"),
                "size": span.get("size"),
                "flags": span.get("flags")
            })

    return result


# ============================================================
# PAGE NUMBER
# ============================================================

def is_page_number(block):

    text = flatten_block_text(block)

    return bool(
        PAGE_NUMBER_RE.fullmatch(text)
    )


# ============================================================
# NOTE
# ============================================================

def is_note(block):

    span = first_nonempty_span(block)

    if not span:
        return False

    text = normalize(
        span.get("text", "")
    )

    return (
        text.lower() == "note:"
        or text.lower().startswith("note:")
    )


# ============================================================
# REFERENCE DETECTION
# ============================================================

REFERENCE_HINTS = [
    "following requirements apply",
    "following requirements",
    "requirements apply",
    "applicable requirements",
    "see",
    "refer to"
]


def extract_clause_ids(block):

    ids = []

    for line in block.get("lines", []):

        for span in line.get("spans", []):

            text = normalize(
                span.get("text", "")
            )

            if is_clause_id(text):

                ids.append(text)

    return ids


def unique(items):

    seen = set()
    result = []

    for item in items:

        if item not in seen:

            seen.add(item)
            result.append(item)

    return result


def looks_like_reference(block):

    text = flatten_block_text(block)

    ids = unique(
        extract_clause_ids(block)
    )

    if len(ids) < 2:
        return False

    lower = text.lower()

    if any(
        hint in lower
        for hint in REFERENCE_HINTS
    ):
        return True

    standalone = 0

    for line in get_lines(block):

        if is_clause_id(
            normalize(line["text"])
        ):

            standalone += 1

    return standalone >= 3


# ============================================================
# TABLE DETECTION
# ============================================================

def x_positions(block):

    positions = []

    for line in block.get("lines", []):

        for span in line.get("spans", []):

            text = normalize(
                span.get("text", "")
            )

            if not text:
                continue

            bbox = span.get("bbox")

            if bbox:

                positions.append(
                    round(
                        bbox[0],
                        1
                    )
                )

    return positions


def looks_like_table(block):

    positions = x_positions(block)

    if len(positions) < 8:
        return False

    counts = Counter(positions)

    repeated_columns = [
        p
        for p, count in counts.items()
        if count >= 3
    ]

    return len(repeated_columns) >= 2


# ============================================================
# KNOWN ARTIFACT
# ============================================================

def is_known_artifact(block):

    """
    Detects the checklist/report artifact containing:

        9 Remarks on the tests...
        10 Measuring results...
        11 Technical requirements...

    IMPORTANT:
    No PDF page number is used here.

    This is deliberately content-based so that the
    parser is independent of printed/extracted page
    numbering.
    """

    text = flatten_block_text(block)

    if not text:
        return False

    lower = text.lower()

    # Exact structural artifact headings.
    artifact_patterns = [
        r"^9\s+remarks on the tests",
        r"^10\s+measuring results",
        r"^11\s+technical requirements"
    ]

    for pattern in artifact_patterns:

        if re.search(
            pattern,
            lower
        ):
            return True

    # Defensive content matching.
    #
    # These phrases are specific enough to identify
    # the known checklist/report artifact without
    # depending on its PDF page number.

    if (
        "remarks on the tests" in lower
        or "measuring results" in lower
    ):
        return True

    if (
        "technical requirements" in lower
        and (
            lower.startswith("11 ")
            or lower.startswith("11.")
        )
    ):
        return True

    return False


# ============================================================
# HEADING DETECTOR
# ============================================================

def detect_section(
    page_number,
    block_index,
    block
):

    clause_id = find_clause_id(block)

    if not clause_id:
        return None

    if not starts_at_main_margin(block):
        return None

    id_span = clause_id_span(block)

    if not id_span:
        return None

    # OIML structural headings use bold IDs.
    if not font_is_bold(id_span):
        return None

    title = text_after_clause_id(block)

    if not title:
        return None

    return {
        "clause_id": clause_id,
        "title": title,
        "type": "section",
        "level": clause_level(clause_id),
        "source": source_metadata(
            page_number,
            block_index,
            block
        ),
        "raw_spans": raw_span_data(block)
    }


# ============================================================
# REQUIREMENT DETECTOR
# ============================================================

def detect_requirement(
    page_number,
    block_index,
    block
):

    clause_id = find_clause_id(block)

    if not clause_id:
        return None

    if not starts_at_main_margin(block):
        return None

    id_span = clause_id_span(block)

    if not id_span:
        return None

    # OIML numbered requirements use italic IDs.
    if not font_is_italic(id_span):
        return None

    text = text_after_clause_id(block)

    if not text:
        return None

    return {
        "clause_id": clause_id,
        "text": text,
        "type": "requirement",
        "level": clause_level(clause_id),
        "source": source_metadata(
            page_number,
            block_index,
            block
        ),
        "raw_spans": raw_span_data(block)
    }


# ============================================================
# REFERENCE
# ============================================================

def detect_reference(
    page_number,
    block_index,
    block
):

    if not looks_like_reference(block):
        return None

    ids = unique(
        extract_clause_ids(block)
    )

    return {
        "type": "reference",
        "targets": ids,
        "text": flatten_block_text(block),
        "source": source_metadata(
            page_number,
            block_index,
            block
        ),
        "raw_spans": raw_span_data(block)
    }


# ============================================================
# TABLE
# ============================================================

def detect_table(
    page_number,
    block_index,
    block
):

    if not looks_like_table(block):
        return None

    return {
        "type": "table",
        "text": flatten_block_text(block),
        "source": source_metadata(
            page_number,
            block_index,
            block
        ),
        "raw_spans": raw_span_data(block)
    }


# ============================================================
# BLOCK CLASSIFICATION
# ============================================================

def classify_block(
    page_number,
    block_index,
    block
):

    # --------------------------------------------------------
    # Page number
    # --------------------------------------------------------

    if is_page_number(block):

        return {
            "type": "page_number",
            "source": source_metadata(
                page_number,
                block_index,
                block
            )
        }

    # --------------------------------------------------------
    # Known PDF artifact
    # --------------------------------------------------------

    if is_known_artifact(block):

        return {
            "type": "artifact",
            "text": flatten_block_text(block),
            "source": source_metadata(
                page_number,
                block_index,
                block
            ),
            "raw_spans": raw_span_data(block)
        }

    # --------------------------------------------------------
    # Reference
    # --------------------------------------------------------

    reference = detect_reference(
        page_number,
        block_index,
        block
    )

    if reference:
        return reference

    # --------------------------------------------------------
    # Table
    # --------------------------------------------------------

    table = detect_table(
        page_number,
        block_index,
        block
    )

    if table:
        return table

    # --------------------------------------------------------
    # Section
    # --------------------------------------------------------

    section = detect_section(
        page_number,
        block_index,
        block
    )

    if section:
        return section

    # --------------------------------------------------------
    # Requirement
    # --------------------------------------------------------

    requirement = detect_requirement(
        page_number,
        block_index,
        block
    )

    if requirement:
        return requirement

    # --------------------------------------------------------
    # Note
    # --------------------------------------------------------

    if is_note(block):

        return {
            "type": "note",
            "text": flatten_block_text(block),
            "source": source_metadata(
                page_number,
                block_index,
                block
            ),
            "raw_spans": raw_span_data(block)
        }

    # --------------------------------------------------------
    # Clause-like but unknown
    # --------------------------------------------------------

    ids = unique(
        extract_clause_ids(block)
    )

    if ids:

        return {
            "type": "unclassified_clause",
            "clause_ids": ids,
            "text": flatten_block_text(block),
            "source": source_metadata(
                page_number,
                block_index,
                block
            ),
            "raw_spans": raw_span_data(block)
        }

    # --------------------------------------------------------
    # Normal body
    # --------------------------------------------------------

    return {
        "type": "body",
        "text": flatten_block_text(block),
        "source": source_metadata(
            page_number,
            block_index,
            block
        ),
        "raw_spans": raw_span_data(block)
    }


# ============================================================
# STRUCTURAL CONTEXT
# ============================================================

def assign_section_context(items):

    """
    Associate every content item with the nearest
    preceding structural section.

    This does NOT change the classification.

    It only adds context.

    Example:

        section 3.6.2
        body
        requirement 3.6.2.1
        body

    becomes:

        section 3.6.2
        body             -> section_context 3.6.2
        requirement      -> section_context 3.6.2
        body             -> section_context 3.6.2
    """

    current_section = None

    for item in items:

        item_type = item.get("type")

        if item_type == "section":

            current_section = item.get(
                "clause_id"
            )

            item["section_context"] = (
                current_section
            )

        else:

            item["section_context"] = (
                current_section
            )

    return items


# ============================================================
# HIERARCHY
# ============================================================

def build_hierarchy(items):

    structural = [
        item
        for item in items
        if item.get("type") in {
            "section",
            "requirement"
        }
    ]

    known_ids = {
        item["clause_id"]
        for item in structural
    }

    for item in structural:

        cid = item["clause_id"]

        parent = parent_id(cid)

        if parent in known_ids:

            item["parent_clause"] = parent

        else:

            item["parent_clause"] = None

    return items


# ============================================================
# STRUCTURAL RELATIONSHIPS
# ============================================================

def build_relationships(items):

    """
    Add explicit document-order and sibling relationships.

    Every item receives:

        content_order

    Structural items additionally receive:

        previous_sibling
        next_sibling

    Siblings are determined within the same
    parent/section context.
    """

    # --------------------------------------------------------
    # Content order
    # --------------------------------------------------------

    for order, item in enumerate(items):

        item["content_order"] = order

        # Stable unique identifier for relationships.
        item["item_id"] = (
            f"item_{order:06d}"
        )

    # --------------------------------------------------------
    # Structural siblings
    # --------------------------------------------------------

    groups = {}

    for item in items:

        if item.get("type") not in {
            "section",
            "requirement"
        }:
            continue

        parent = item.get(
            "parent_clause"
        )

        key = parent

        groups.setdefault(
            key,
            []
        ).append(item)

    # Initialize relationship fields.
    for item in items:

        if item.get("type") in {
            "section",
            "requirement"
        }:

            item["previous_sibling"] = None
            item["next_sibling"] = None

    # Assign relationships.
    for siblings in groups.values():

        for index, item in enumerate(
            siblings
        ):

            if index > 0:

                item["previous_sibling"] = (
                    siblings[index - 1]["item_id"]
                )

            if index < len(siblings) - 1:

                item["next_sibling"] = (
                    siblings[index + 1]["item_id"]
                )

    return items


# ============================================================
# VALIDATE STRUCTURAL RELATIONSHIPS
# ============================================================

def validate_relationships(items):

    """
    Basic sanity checks.

    This does not modify the data.
    """

    structural = [
        item
        for item in items
        if item.get("type") in {
            "section",
            "requirement"
        }
    ]

    item_ids = {
        item["item_id"]
        for item in items
    }

    errors = []

    for item in structural:

        parent = item.get(
            "parent_clause"
        )

        if parent is not None:

            parent_exists = any(
                other.get("clause_id") == parent
                and other.get("type") in {
                    "section",
                    "requirement"
                }
                for other in structural
            )

            if not parent_exists:

                errors.append(
                    (
                        "Missing parent",
                        item.get("clause_id"),
                        parent
                    )
                )

        previous = item.get(
            "previous_sibling"
        )

        next_item = item.get(
            "next_sibling"
        )

        if previous is not None:
            if previous not in item_ids:
                errors.append(
                    (
                        "Missing previous sibling",
                        item.get("clause_id"),
                        previous
                    )
                )

        if next_item is not None:
            if next_item not in item_ids:
                errors.append(
                    (
                        "Missing next sibling",
                        item.get("clause_id"),
                        next_item
                    )
                )

    return errors


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "Loading:",
        INPUT
    )

    with INPUT.open(
        "r",
        encoding="utf-8"
    ) as f:

        pages = json.load(f)

    all_items = []
    unclassified = []

    for page in pages:

        page_number = page.get("page")

        if page_number is None:
            continue

        if page_number < MIN_CONTENT_PAGE:
            continue

        for block_index, block in enumerate(
            page.get("blocks", [])
        ):

            result = classify_block(
                page_number,
                block_index,
                block
            )

            result["page"] = page_number
            result["block_id"] = block_index

            all_items.append(result)

            if (
                result["type"]
                == "unclassified_clause"
            ):

                unclassified.append(result)

    # --------------------------------------------------------
    # Deduplicate only actual clauses
    # --------------------------------------------------------

    seen = set()
    final_items = []

    for item in all_items:

        item_type = item.get("type")

        if item_type in {
            "section",
            "requirement"
        }:

            key = (
                item["clause_id"],
                item_type
            )

            if key in seen:
                continue

            seen.add(key)

        final_items.append(item)

    # --------------------------------------------------------
    # Assign section context
    # --------------------------------------------------------

    final_items = assign_section_context(
        final_items
    )

    # --------------------------------------------------------
    # Build structural hierarchy
    # --------------------------------------------------------

    final_items = build_hierarchy(
        final_items
    )

    # --------------------------------------------------------
    # Build explicit relationships
    # --------------------------------------------------------

    final_items = build_relationships(
        final_items
    )

    # --------------------------------------------------------
    # Validate
    # --------------------------------------------------------

    validation_errors = validate_relationships(
        final_items
    )

    # --------------------------------------------------------
    # Statistics
    # --------------------------------------------------------

    counts = Counter(
        item.get("type")
        for item in final_items
    )

    structural = [
        item
        for item in final_items
        if item.get("type") in {
            "section",
            "requirement"
        }
    ]

    sections = [
        item
        for item in structural
        if item["type"] == "section"
    ]

    requirements = [
        item
        for item in structural
        if item["type"] == "requirement"
    ]

    # --------------------------------------------------------
    # Save main structure
    # --------------------------------------------------------

    output = {
        "document": DOCUMENT_NAME,
        "source_pdf": "data/raw/r076-1-e06.pdf",
        "parser_version": "v3.2",
        "content_start_page": MIN_CONTENT_PAGE,

        "structure_model": {
            "section_context": True,
            "parent_clause": True,
            "previous_sibling": True,
            "next_sibling": True,
            "content_order": True
        },

        "validation": {
            "relationship_errors": len(
                validation_errors
            )
        },

        "items": final_items
    }

    with STRUCTURE_OUT.open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            output,
            f,
            indent=2,
            ensure_ascii=False
        )

    # --------------------------------------------------------
    # Save unclassified
    # --------------------------------------------------------

    with UNCLASSIFIED_OUT.open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            unclassified,
            f,
            indent=2,
            ensure_ascii=False
        )

    # --------------------------------------------------------
    # Console output
    # --------------------------------------------------------

    print()
    print("=" * 60)
    print("V3.2 PARSER RESULTS")
    print("=" * 60)

    for key, value in sorted(
        counts.items()
    ):

        print(
            f"{key:<25} {value}"
        )

    print()
    print(
        "Structural clauses:",
        len(structural)
    )

    print(
        "  Sections:",
        len(sections)
    )

    print(
        "  Requirements:",
        len(requirements)
    )

    print()
    print(
        "Unclassified clauses:",
        len(unclassified)
    )

    print()
    print(
        "Relationship validation errors:",
        len(validation_errors)
    )

    if validation_errors:

        print()
        print("First validation errors:")

        for error in validation_errors[:10]:

            print(
                " ",
                error
            )

    print()
    print("Saved:")
    print(" ", STRUCTURE_OUT)
    print(" ", UNCLASSIFIED_OUT)


if __name__ == "__main__":
    main()