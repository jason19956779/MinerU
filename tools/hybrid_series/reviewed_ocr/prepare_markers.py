"""Create a source-only development review of unreviewed page footnote markers."""

import argparse
import json
import random
from pathlib import Path

from PIL import Image

from .prepare_review import identity, render_images

from tools.hybrid_series.common import BENCHPDF_DIR, REPO_ROOT, SERIES_ROOT, read_json, sha256_file, write_json

PACK = "G09_hybrid_v2_footnote_markers"
DETAIL = (
    "Compare the blue box with the nearby columns, type size and footnote rule. "
    "A continuation is a footnote with no new marker. Count only a marker visible at the start of the box. "
    "If you cannot tell, press S to skip."
)


def write_schema(pack: Path) -> None:
    labels = ["No marker", "Digit 1", "Digit 2", "Digit 3", "Asterisk *", "Dagger †", "Other marker", "Body text"]
    colors = {0: "#CBD5E1", 6: "#FCD34D", 7: "#C4B5FD"}
    write_json(
        pack / "schema.json",
        {
            "pack_id": PACK,
            "experiment_id": "N07",
            "title": "Footnote markers",
            "question": "Is the text in the blue box a footnote? If so, which marker starts it?",
            "instructions": (
                "Choose 7 for body text or 0 for a footnote without a marker. "
                "For another symbol, press C to type it, then Enter and 6."
            ),
            "default_view": "context",
            "default_show_text": False,
            "labels": {
                str(i): {"name": label, "badge": label.upper(), "color": colors.get(i, "#93C5FD")}
                for i, label in enumerate(labels)
            },
        },
    )


def context_image(full: str, bbox: list[float]) -> str:
    """Keep both columns, the preceding body text and everything down to the page edge."""
    path = REPO_ROOT / full
    output = path.with_name(path.stem.removesuffix("_page") + "_context.png")
    with Image.open(path) as page:
        top = max(0, round((bbox[1] - 0.20) * page.height))
        with page.crop((0, top, page.width, page.height)) as context:
            context.save(output)
    return output.relative_to(REPO_ROOT).as_posix()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    args = parser.parse_args()
    reviews = SERIES_ROOT / "gold_verification"
    old = reviews / "G08_hybrid_v2_ocr_controls"
    if sha256_file(args.replay) != read_json(old / "candidate_key.json")["replay_sha256"]:
        raise ValueError("Use the reviewed development replay")
    replay = read_json(args.replay)
    docs = {d["sha256"]: d for d in replay["documents"]}
    seen = set()
    for previous in (reviews / "G07_hybrid_v2_ocr_review", old):
        for sid in read_json(previous / "candidate_key.json")["candidate_key"]:
            seen.add(sid.split(":", 1)[1])
    rows = [r for r in replay["rows"] if r["type"] == "page_footnote" and identity(r) not in seen]
    if not rows or len({identity(r) for r in rows}) != len(rows):
        raise ValueError("Empty or duplicate note selection")
    random.Random(20261223).shuffle(rows)
    for digest in {r["sha256"] for r in rows}:
        if sha256_file((BENCHPDF_DIR / Path((docs[digest]["source"]).replace(chr(92), "/")).name)) != digest:
            raise ValueError("Changed document")
    pack = reviews / PACK
    images = pack / "images"
    images.mkdir(parents=True, exist_ok=False)
    write_schema(pack)
    with (pack / "tasks.jsonl").open("x", encoding="utf-8") as output:
        for index, row in enumerate(rows):
            doc = docs[row["sha256"]]
            crop, full = render_images(
                (BENCHPDF_DIR / Path((doc["source"]).replace(chr(92), "/")).name), row["page"], row["bbox"], images, index + 1
            )
            task = {
                "stable_id": "G09:" + identity(row),
                "case_index": index,
                "pack_id": PACK,
                "sha256": row["sha256"],
                "page_1based": row["page"],
                "slug": doc["slug"],
                "split": "dev",
                "item_key": str(row["index"]),
                "review_tier": 1,
                "subtask": "footnote_marker",
                "proposal_label": -1,
                "proposal_rationale": "",
                "crop_image_path": crop,
                "full_page_image_path": full,
                "context_image_path": context_image(full, row["bbox"]),
                "evidence_summary": f"Physical PDF page {row['page']}",
                "evidence_detail": DETAIL,
                "normalized_bbox": row["bbox"],
            }
            output.write(json.dumps(task, ensure_ascii=False) + "\n")
    write_json(
        pack / "source.json", {"replay_sha256": sha256_file(args.replay), "tasks_sha256": sha256_file(pack / "tasks.jsonl")}
    )
    print(len(rows), "regions from", len({r["sha256"] for r in rows}), "documents")


if __name__ == "__main__":
    main()
