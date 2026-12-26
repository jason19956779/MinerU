"""Prepare a four-case, source-only G12 citation adjudication without changing original answers."""

import hashlib
import json
import shutil
from pathlib import Path

from PIL import Image

from .common import GOLD_VERIFICATION_ROOT, REPO_ROOT, sha256_file, write_json

PACK = "G13_citation_boundaries"
ORIGINAL = "G12_hybrid_source_checks"
QUESTION = "Does the blue text finish the SAME reference that began on the previous page?"


def build(source: Path, dest: Path) -> None:
    tasks = [json.loads(line) for line in (source / "tasks.jsonl").read_bytes().splitlines()]
    original_hash = sha256_file(source / "gold.jsonl")
    folder = dest / "images"
    folder.mkdir(parents=True, exist_ok=False)
    rows = []
    for index, number in enumerate((38, 42, 46, 48)):
        task = tasks[number - 1]
        if task["case_index"] != number - 1 or task["subtask"] != "join":
            raise ValueError("Mismatched G12 task")
        paths = {}
        for kind in ("context", "full_page"):
            field = kind + "_image_path"
            image = source / "images" / Path(task[field]).name
            if sha256_file(image) != task["image_hashes"][field]:
                raise ValueError(image)
            target = folder / f"{index}-{kind}.png"
            shutil.copyfile(image, target)
            paths[field] = target.relative_to(REPO_ROOT).as_posix()
        detail = folder / f"{index}-crop.png"
        with (
            Image.open(REPO_ROOT / paths["context_image_path"]) as pair,
            Image.open(REPO_ROOT / paths["full_page_image_path"]) as final,
        ):
            width, height = final.size
            prior = pair.width - width - 24
            if prior != width or pair.height != height:
                raise ValueError("Check adjacent page dimensions")
            bottom = round(0.31 * height)
            top = round(0.26 * height)
            with Image.new("RGB", (width, bottom + top + 18), "#334155") as stack:
                stack.paste(pair.crop((0, height - bottom, width, height)), (0, 0))
                stack.paste(final.crop((0, 0, width, top)), (0, bottom + 18))
                stack.save(detail)
        paths["crop_image_path"] = detail.relative_to(REPO_ROOT).as_posix()
        hashes = {field: sha256_file(REPO_ROOT / path) for field, path in paths.items()}
        identity = [PACK, task["stable_id"], original_hash, QUESTION, hashes]
        rows.append(
            {
                **task,
                **paths,
                "pack_id": PACK,
                "case_index": index,
                "display_number": index + 1,
                "stable_id": PACK + ":" + hashlib.sha256(json.dumps(identity).encode()).hexdigest(),
                "parent_id": task["stable_id"],
                "parent_answers_sha256": original_hash,
                "image_hashes": hashes,
                "item_key": f"G12 case {number}",
                "question": QUESTION,
                "allowed_labels": [1, 2, 3, 4],
                "evidence_summary": f"Top shows page {task['page_1based'] - 1} ending. "
                f"Bottom shows page {task['page_1based']} beginning.",
                "evidence_detail": "Read the last reference above the dark divider, then the blue text below it. "
                "For multiple columns, look at the last column above and the first below.\n\n"
                "1 — Same reference. One entry breaks across the two pages, for example in the middle of a title.\n\n"
                "2 — New reference. The previous entry ends above. A different entry begins below, "
                "even if both are in the same bibliography.\n\n"
                "3 — Cannot tell.\n4 — Wrong region.\n\nX shows both full pages. V returns to this view. Use + to zoom.",
            }
        )
    labels = ["Same reference", "New reference", "Cannot tell", "Wrong region"]
    colors = ["#34D399", "#93C5FD", "#FBBF24", "#C4B5FD"]
    write_json(
        dest / "schema.json",
        {
            "pack_id": PACK,
            "experiment_id": "source12-adjudication",
            "title": "Citation boundaries",
            "question": QUESTION,
            "default_show_text": True,
            "default_view": "crop",
            "instructions": "Choose one answer to save and advance. X shows both full pages.",
            "labels": {str(i + 1): {"name": name, "badge": name.upper(), "color": colors[i]} for i, name in enumerate(labels)},
        },
    )
    (dest / "tasks.jsonl").write_bytes(b"".join(json.dumps(r, ensure_ascii=False).encode() + b"\n" for r in rows))


if __name__ == "__main__":
    build(REPO_ROOT / "benchmark/archive/g12-reviewed/gold_verification" / ORIGINAL, GOLD_VERIFICATION_ROOT / PACK)
