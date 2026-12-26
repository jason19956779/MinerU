"""Build source-only development challenges from a manually inspected region manifest."""

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from docvortex.document.pdf import PDFDocument
from PIL import Image

from .common import BENCHPDF_DIR, DEFAULT_SPLITS_PATH, GOLD_VERIFICATION_ROOT, REPO_ROOT, read_json, sha256_file, write_json
from .reviewed_ocr.prepare_review import render_images

PACK = "G12_hybrid_source_checks"
QUESTIONS = {
    "value": (
        "Which cell owns the boxed number? Press C and enter value "
        "| row | full column path | unit | uncertainty. Enter, then 1.",
        "Include the sign and any ± value, interval or star. Include parent headings. Use none when a field is absent.",
    ),
    "space": (
        "What does the outlined table region represent? Choose blank, merged or printed.",
        "Blank means an empty cell. Merged means a shared row or column label covers it. Printed includes an explicit dash.",
    ),
    "punctuation": (
        "What follows the final digit in the box? Press C and type "
        "the number, all following marks and the next word. Enter, then 1.",
        "Include %, units, closing brackets and punctuation exactly "
        "as printed. Use a space before the next word if no mark appears. Use END if there is no following word.",
    ),
    "role": (
        "Should the outlined region appear in ordinary Markdown? Choose Yes or No.",
        "Keep substantive content, including references. Exclude page "
        "numbers and running furniture. Judge only the outlined region.",
    ),
    "join": (
        "Does the outlined reference continue the SAME citation from the previous page? Choose Yes or No.",
        "Press X for both pages. A new entry in the same bibliography "
        "is a No. A single entry split across the page break is a Yes.",
    ),
}
CHOICES = {"value": [1], "space": [6, 7, 8], "punctuation": [1], "role": [4, 5], "join": [4, 5]}
NAMES = ["Save note", "Uncertain", "Wrong region", "Yes", "No", "Blank", "Merged", "Printed"]
COLORS = ["#34D399", "#FBBF24", "#C4B5FD", "#34D399", "#FCA5A5", "#93C5FD", "#34D399", "#FCA5A5"]


def evidence(pdf: Path, row: dict[str, Any], folder: Path, index: int) -> dict[str, str]:
    page, box = row["page"], row["box"]
    crop, full = render_images(pdf, page, box, folder, index)
    context = folder / f"{index:02}_context.png"
    with Image.open(REPO_ROOT / full) as image:
        w, h = image.size
        kind = row["kind"]
        if kind in ("space", "value"):
            region = (0, 0, w, min(h, int(h * (box[3] + 0.10))))
        elif kind in ("inline", "edge"):
            region = (
                max(0, int((box[0] - 0.32) * w)),
                max(0, int((box[1] - 0.11) * h)),
                min(w, int((box[2] + 0.32) * w)),
                min(h, int((box[3] + 0.13) * h)),
            )
        else:
            region = (0, 0, w, h)
        with image.crop(region) as detail:
            detail.save(REPO_ROOT / crop)
        doc = PDFDocument(pdf.read_bytes())
        try:
            previous = kind in ("references", "margin") or page == doc.page_count
            neighbor = page - 2 if previous else page
            if neighbor < 0:
                image.save(context)
            else:
                with doc.render_page(neighbor, scale=240 / 72).pil_image as other:
                    pair = Image.new("RGB", (w + other.width + 24, max(h, other.height)), "#64748b")
                    left, right = (other, image) if previous else (image, other)
                    pair.paste(left, (0, 0))
                    pair.paste(right, (left.width + 24, 0))
                    pair.save(context)
                    pair.close()
        finally:
            doc.close()
    return {
        "crop_image_path": crop,
        "full_page_image_path": full,
        "context_image_path": context.relative_to(REPO_ROOT).as_posix(),
    }


def generate(source: Path) -> None:
    docs = {row["sha256"]: row for row in read_json(DEFAULT_SPLITS_PATH)["dev"]}
    excluded = {row["sha256"] for row in read_json(REPO_ROOT / "benchmark/archive/live01/input/plan.json")["cases"].values()}
    rows = read_json(source)
    seen = set()
    for row in rows:
        key = row["kind"], row["sha256"]
        doc = docs[row["sha256"]]
        x, y, r, b = row["box"]
        if (
            key in seen
            or key[1] in excluded
            or doc["slug"] != row["slug"]
            or not 1 <= row["page"] <= doc["page_count"]
            or not 0 <= x < r <= 1
            or not 0 <= y < b <= 1
            or key[0] not in {"space", "value", "edge", "inline", "references", "margin"}
        ):
            raise ValueError(key)
        seen.add(key)
    pack = GOLD_VERIFICATION_ROOT / PACK
    folder = pack / "images"
    folder.mkdir(parents=True, exist_ok=False)
    tasks = []
    for index, row in enumerate(rows):
        pdf = BENCHPDF_DIR / docs[row["sha256"]]["canonical_filename"]
        if sha256_file(pdf) != row["sha256"]:
            raise ValueError(pdf)
        paths = evidence(pdf, row, folder, index)
        hashes = {k: sha256_file(REPO_ROOT / v) for k, v in paths.items()}
        kinds = {"edge": ["punctuation"], "inline": ["punctuation"], "references": ["role", "join"], "margin": ["role"]}
        for kind in kinds.get(row["kind"], [row["kind"]]):
            question, detail = QUESTIONS[kind]
            allowed = [*CHOICES[kind], 2, 3]
            identity = [PACK, row["sha256"], row["page"], row["box"], kind, question, detail, allowed, hashes, NAMES]
            sid = PACK + ":" + hashlib.sha256(json.dumps(identity).encode()).hexdigest()
            tasks.append(
                {
                    "stable_id": sid,
                    "case_index": len(tasks),
                    "pack_id": PACK,
                    "slug": row["slug"],
                    "split": "dev",
                    "sha256": row["sha256"],
                    "page_1based": row["page"],
                    "item_key": f"source-{index}",
                    "review_tier": 1,
                    "subtask": kind,
                    "proposal_label": -1,
                    "proposal_rationale": "",
                    "normalized_bbox": row["box"],
                    "evidence_summary": "Blue outline · V detail · F page · X adjacent pages",
                    "question": question,
                    "evidence_detail": detail + " Use 2 if unsure, 3 for a misplaced box, S to skip.",
                    "allowed_labels": allowed,
                    "note_fields": ["value", "row", "column path", "unit", "uncertainty"] if kind == "value" else [],
                    "image_hashes": hashes,
                    **paths,
                }
            )
    write_json(
        pack / "schema.json",
        {
            "pack_id": PACK,
            "experiment_id": "source12",
            "title": "Hybrid source checks",
            "question": "Inspect the outlined source region.",
            "default_show_text": True,
            "default_view": "crop",
            "requires_note": [1],
            "instructions": "V detail · F full page · X adjacent pages · C note · S skip",
            "labels": {str(i): {"name": s, "badge": s.upper(), "color": COLORS[i - 1]} for i, s in enumerate(NAMES, 1)},
        },
    )
    (pack / "tasks.jsonl").write_bytes(b"".join(json.dumps(t, ensure_ascii=False).encode() + b"\n" for t in tasks))
    write_json(pack / "selection.json", rows)
    print(len(tasks), pack)


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
