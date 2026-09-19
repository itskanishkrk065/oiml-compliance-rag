from __future__ import annotations

"""
Build retrieval_units_v2.json — the complete-corpus retrieval index.

v2 = frozen retrieval_units_v1.json (1,473 units, UNTOUCHED)
   + recovered units from r76_unclassified_v3_2.json fragments that
     contain substantive regulatory content (deterministic selection
     criteria below).

Selection criteria (auditable, no case-specific logic):
    - fragment type 'unclassified_clause'
    - text length > 200 characters
    - contains regulatory vocabulary (shall/must/maximum/minimum/
      class/load/error/test)
    - carries a valid section_context anchor

Each recovered unit keeps the fragment's section_context as its
clause_id anchor so M5.7 grounding works, and records explicit
provenance (source: unclassified_v3_2_recovery, page, block_id).

Also writes a fresh embedding cache for the v2 corpus
(semantic_all-MiniLM-L6-v2_v2.npz) so the semantic retriever stays
aligned with the unit list.

Outputs (new files only; v1 artifacts are never modified):
    data/knowledge_base/retrieval_units_v2.json
    data/embeddings/semantic_all-MiniLM-L6-v2_v2.npz
"""

import json
import re
import sys
from pathlib import Path

UNCLASSIFIED_PATH = Path("data/knowledge_base/r76_unclassified_v3_2.json")
V1_PATH = Path("data/knowledge_base/retrieval_units_v1.json")
V2_PATH = Path("data/knowledge_base/retrieval_units_v2.json")
EMBEDDINGS_V2_PATH = Path("data/embeddings/semantic_all-MiniLM-L6-v2_v2.npz")

REGULATORY_VOCABULARY = re.compile(
    r"shall|must|maximum|minimum|class|load|error|test", re.IGNORECASE
)


def select_substantive_fragments(unclassified: list[dict]) -> list[dict]:
    selected = []
    for fragment in unclassified:
        text = str(fragment.get("text", "")).strip()
        section = str(fragment.get("section_context", "") or "").strip()
        if (
            fragment.get("type") == "unclassified_clause"
            and len(text) > 200
            and REGULATORY_VOCABULARY.search(text)
            and section
        ):
            selected.append(fragment)
    return selected


def build_recovered_unit(fragment: dict, index: int) -> dict:
    section = str(fragment.get("section_context")).strip()
    text = str(fragment.get("text", "")).strip()

    return {
        "retrieval_id": f"ru-v2-recovered-{index:03d}-{section.replace('.', '-')}",
        "document": "OIML R 76-1:2006",
        "unit_type": "context",
        "clause_id": section,
        "requirement_id": None,
        "text": text,
        "context": {
            "section_context": section,
            "section_ancestors": [],
            "recovery_reason": (
                "Substantive regulatory text present in the source PDF "
                "that the M1 classifier placed in unclassified_v3_2; "
                "recovered into the retrieval corpus in v2 with its "
                "section_context anchor."
            ),
        },
        "relationships": {
            "section_context": section,
            "parent": None,
            "previous_sibling": None,
            "next_sibling": None,
        },
        "retrieval_text": text,
        "provenance": {
            "source": "unclassified_v3_2_recovery",
            "item_id": fragment.get("item_id"),
            "page": fragment.get("page"),
            "block_id": fragment.get("block_id"),
        },
    }


def main() -> int:
    with open(UNCLASSIFIED_PATH, "r", encoding="utf-8") as handle:
        unclassified = json.load(handle)
    with open(V1_PATH, "r", encoding="utf-8") as handle:
        v1 = json.load(handle)

    selected = select_substantive_fragments(unclassified)

    recovered = [
        build_recovered_unit(fragment, index)
        for index, fragment in enumerate(selected, start=1)
    ]

    v2 = dict(v1)
    v2["items"] = list(v1["items"]) + recovered
    v2["retrieval_model"] = (
        str(v1.get("retrieval_model", "v1"))
        + " + unclassified_v3_2_recovery("
        + str(len(recovered))
        + ")"
    )
    v2["statistics"] = dict(v1.get("statistics", {}))
    v2["statistics"]["v1_units"] = len(v1["items"])
    v2["statistics"]["recovered_units"] = len(recovered)
    v2["statistics"]["total_units"] = len(v2["items"])

    with open(V2_PATH, "w", encoding="utf-8") as handle:
        json.dump(v2, handle, indent=2, ensure_ascii=False)

    print(f"v1 units:  {len(v1['items'])} (unchanged)")
    print(f"recovered: {len(recovered)}")
    print(f"v2 total:  {len(v2['items'])}")
    print(f"wrote {V2_PATH}")

    # ---------------------------------------------------------------
    # Embedding cache for the v2 corpus.
    # ---------------------------------------------------------------
    import numpy as np
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    texts = [unit["retrieval_text"] for unit in v2["items"]]
    embeddings = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=False,
        normalize_embeddings=True,
    ).astype("float32")

    EMBEDDINGS_V2_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(EMBEDDINGS_V2_PATH, embeddings=embeddings)
    print(f"wrote {EMBEDDINGS_V2_PATH} shape={embeddings.shape}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
