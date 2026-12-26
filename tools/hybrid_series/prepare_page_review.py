"""Prepare source-only transcription tasks before scoring an independently sampled PDF page."""

import argparse
import hashlib
import json
from pathlib import Path

from docvortex.document.pdf import PDFDocument

from ..benchmark_lab import digest
from .common import GOLD_VERIFICATION_ROOT, read_json, write_json
from .reviewed_ocr.prepare_review import render_images


def selected_page(source: bytes, pages: int) -> int:
    return int.from_bytes(hashlib.sha256(b"mineru-page-v1" + source).digest(), "big") % pages + 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    root = args.folder
    plan = read_json(root / "sample.json")
    regions = read_json(root / "regions.json")
    if not plan or plan.keys() != regions.keys():
        raise ValueError("Each sampled PDF needs source regions")
    pack = GOLD_VERIFICATION_ROOT / "G11_journal_pages"
    images = pack / "images"
    images.mkdir(parents=True, exist_ok=False)
    tasks = []
    for slug, doc in plan.items():
        pdf = root / f"{slug}.pdf"
        if digest(pdf) != doc["sha256"]:
            raise ValueError("PDF changed")
        source = pdf.read_bytes()
        document = PDFDocument(source)
        try:
            if document.page_count != doc["pages"] or selected_page(source, document.page_count) != doc["page"]:
                raise ValueError("Unexpected page selection")
        finally:
            document.close()
        for name, box in regions[slug].items():
            x, y, right, bottom = box
            if not 0 <= x < right <= 1 or not 0 <= y < bottom <= 1:
                raise ValueError(box)
            index = len(tasks)
            crop, full = render_images(pdf, doc["page"], box, images, index + 1)
            tasks.append(
                {
                    "stable_id": f"G11:{doc['sha256']}:{doc['page']}:{name}:" + digest(root / "regions.json"),
                    "case_index": index,
                    "pack_id": pack.name,
                    "slug": slug,
                    "split": "pilot",
                    "sha256": doc["sha256"],
                    "page_1based": doc["page"],
                    "item_key": name,
                    "review_tier": 1,
                    "subtask": "verbatim",
                    "proposal_label": -1,
                    "proposal_rationale": "",
                    "normalized_bbox": box,
                    "crop_image_path": crop,
                    "full_page_image_path": full,
                    "evidence_summary": f"Physical page {doc['page']} · {name}",
                    "evidence_detail": "Include labels, numbers, punctuation and symbols. Join wrapped lines with one space. "
                    "Press F to check the page or V to see the crop. Press S to skip.",
                }
            )
    write_json(
        pack / "schema.json",
        {
            "pack_id": pack.name,
            "experiment_id": "independent01",
            "title": "Journal transcription",
            "question": "What exactly is printed inside the blue outline? Press C to type, Enter to finish, then 1 to save.",
            "default_show_text": True,
            "default_view": "crop",
            "requires_note": [1],
            "labels": {
                "1": {"name": "Transcribed in note", "badge": "TRANSCRIBED", "color": "#34D399"},
                "2": {"name": "Uncertain or illegible", "badge": "UNCERTAIN", "color": "#FBBF24"},
                "3": {"name": "Bad region", "badge": "REGION", "color": "#C4B5FD"},
            },
        },
    )
    with (pack / "tasks.jsonl").open("x", encoding="utf8") as stream:
        for task in tasks:
            print(json.dumps(task, ensure_ascii=False), file=stream)
    print(pack, len(tasks))


if __name__ == "__main__":
    main()
