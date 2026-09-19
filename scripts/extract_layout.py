import json
from pathlib import Path

import pymupdf


PDF_FILE = Path("data/raw/r076-1-e06.pdf")
OUTPUT_FILE = Path("data/extracted/r76_pages.json")


def extract_document():

    doc = pymupdf.open(PDF_FILE)

    pages = []

    for page_index, page in enumerate(doc):

        page_number = page_index + 1

        page_dict = page.get_text("dict")

        blocks = []

        for block_index, block in enumerate(
            page_dict["blocks"]
        ):

            # Ignore image blocks for now.
            if "lines" not in block:
                continue

            lines = []

            for line in block["lines"]:

                spans = []

                for span in line["spans"]:

                    text = span["text"]

                    if not text.strip():
                        continue

                    spans.append({
                        "text": text,
                        "font": span["font"],
                        "size": span["size"],
                        "flags": span["flags"],
                        "bbox": list(span["bbox"])
                    })

                if spans:
                    lines.append({
                        "spans": spans,
                        "bbox": list(line["bbox"])
                    })

            if lines:
                blocks.append({
                    "block_id": block_index,
                    "bbox": list(block["bbox"]),
                    "lines": lines
                })

        pages.append({
            "page": page_number,
            "blocks": blocks
        })

    return pages


def main():

    pages = extract_document()

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_FILE.open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            pages,
            f,
            indent=2,
            ensure_ascii=False
        )

    print(
        f"Extracted {len(pages)} pages."
    )

    print(
        f"Saved to {OUTPUT_FILE}"
    )


if __name__ == "__main__":
    main()
