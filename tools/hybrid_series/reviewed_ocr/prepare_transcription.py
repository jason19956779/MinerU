"""Create a source-only recheck of the G07 and G08 rejected or mismatching transcripts."""

import json
import random
import shutil
from pathlib import Path

from ...benchmark_lab import ROOT, digest
from ..common import REPO_ROOT, GOLD_VERIFICATION_ROOT, read_json, write_json

PACK = "G10_source_transcription"


def main() -> None:
    results = ROOT / "archive/v2-review-01"
    packs = ROOT / "archive/legacy/hybrid_series/gold_verification"
    out = GOLD_VERIFICATION_ROOT / PACK
    images = out / "images"
    tasks = []
    provenance = {}
    for prefix, filename in (("G07", "score.json"), ("G08", "score_g08.json")):
        (source,) = packs.glob(prefix + "_*")
        score = read_json(results / filename)
        for key, expected in score["inputs"].items():
            if digest(source / key) != expected:
                raise ValueError("Source review changed")
        originals = {
            r["stable_id"]: r for r in map(json.loads, (source / "tasks.jsonl").read_text(encoding="utf8").splitlines())
        }
        for row in score["regions"]:
            if row["preferred"] and row.get("live", {}).get("exact", True):
                continue
            task = originals[row["stable_id"]]
            tasks.append((source, task))
            provenance[task["stable_id"]] = {
                "score": filename,
                "sha256": digest(results / filename),
                "task_digest": score["inputs"]["tasks.jsonl"],
            }
    if not tasks:
        raise ValueError("Empty review")
    random.Random(20261222).shuffle(tasks)
    images.mkdir(parents=True, exist_ok=False)
    write_json(
        out / "schema.json",
        {
            "pack_id": PACK,
            "experiment_id": "live01",
            "title": "Read the original PDF",
            "question": "What exactly is printed inside the outlined region? "
            "Press C, type the text, press Enter, then 1. Choose 2 if uncertain.",
            "instructions": "Preserve punctuation, symbols and spacing. "
            "Join wrapped lines with a space. F shows the page and V the crop.",
            "default_view": "crop",
            "default_show_text": True,
            "requires_note": [1],
            "labels": {
                "1": {"name": "Transcribed in note", "badge": "TRANSCRIBED", "color": "#34D399"},
                "2": {"name": "Uncertain or unreadable", "badge": "UNCERTAIN", "color": "#FBBF24"},
                "3": {"name": "Incorrect region", "badge": "REGION", "color": "#C4B5FD"},
            },
        },
    )
    with (out / "tasks.jsonl").open("x", encoding="utf8") as stream:
        for index, (source, original) in enumerate(tasks):
            item = {k: original[k] for k in ("sha256", "page_1based", "slug", "split", "item_key")}
            item.update(
                stable_id="G10:" + original["stable_id"],
                pack_id=PACK,
                case_index=index,
                review_tier=1,
                proposal_label=-1,
                proposal_rationale="",
                subtask="verbatim",
                evidence_summary=original["evidence_summary"],
                evidence_detail="Read the entire outlined text. Preserve numbers, symbols, dashes and punctuation. "
                "Join wrapped lines with a space. Use F for full page and V for the crop. Skip with S.",
            )
            for key in ("crop_image_path", "full_page_image_path"):
                src = source / "images" / Path(original[key]).name
                dst = images / f"{index:02}_{key}.png"
                shutil.copyfile(src, dst)
                item[key] = dst.relative_to(REPO_ROOT).as_posix()
                provenance[original["stable_id"]][key] = digest(dst)
            print(json.dumps(item, ensure_ascii=False), file=stream)
    write_json(out / "sources.json", provenance)
    print(out, len(tasks))


if __name__ == "__main__":
    main()
