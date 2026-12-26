"""Reframe G14 wrong-region decisions with both sides of each citation boundary."""

import hashlib
import json

from .common import BENCHPDF_DIR, GOLD_VERIFICATION_ROOT, REPO_ROOT, read_json, sha256_file, write_json
from .prepare_repair_review import ARCHIVE
from .prepare_source_challenges import evidence

PACK = "G15_reference_pairs"
QUESTION = "Look inside the blue box. Do the author line and the year directly below it belong to the same citation?"
DETAIL = (
    "Same citation means the year starts details of the work by those authors. "
    "Choose Separate citations if the year begins a different work."
)
LABELS = {
    "1": {"name": "Same citation", "color": "#34D399"},
    "2": {"name": "Separate citations", "color": "#93C5FD"},
    "3": {"name": "Cannot tell", "color": "#FBBF24"},
    "4": {"name": "Wrong region", "color": "#C4B5FD"},
}


def generate() -> None:
    source = ARCHIVE / "g14-reviewed"
    parent = source / "gold.jsonl"
    answers = {v["stable_id"]: v for v in map(json.loads, parent.read_bytes().splitlines())}
    rows = read_json(source / "selection.json")
    pack = GOLD_VERIFICATION_ROOT / PACK
    folder = pack / "images"
    folder.mkdir(parents=True, exist_ok=False)
    tasks = []
    for raw, row in zip((source / "tasks.jsonl").read_bytes().splitlines(), rows, strict=True):
        t = json.loads(raw)
        if t["subtask"] != "reference" or answers[t["stable_id"]]["gold_label"] != 3:
            continue
        blocks = read_json(ARCHIVE / "source13-live/combined" / row["slug"] / "middle.json")["pages"][-1]["blocks"]
        by_index = {b["index"]: b["bbox"] for b in blocks}
        a, b = by_index[row["block"] - 1], by_index[row["block"]]
        if b != row["box"] or abs(a[0] - b[0]) > 0.02 or a[1] >= b[1]:
            raise ValueError(row)
        box = [min(a[0], b[0]) - 0.002, a[1], max(a[2], b[2]) + 0.002, b[3]]
        pdf = BENCHPDF_DIR / row["file"]
        if sha256_file(pdf) != t["sha256"]:
            raise ValueError(pdf)
        index = len(tasks)
        paths = evidence(pdf, {**row, "box": box}, folder, index)
        hashes = {k: sha256_file(REPO_ROOT / v) for k, v in paths.items()}
        original = t["stable_id"]
        identity = [PACK, original, sha256_file(parent), box, QUESTION, DETAIL, LABELS, hashes]
        sid = PACK + ":" + hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        tasks.append(
            {
                **t,
                **paths,
                "image_hashes": hashes,
                "pack_id": PACK,
                "case_index": index,
                "display_number": index + 1,
                "normalized_bbox": box,
                "question": QUESTION,
                "evidence_detail": DETAIL,
                "allowed_labels": [1, 2, 3, 4],
                "parent_id": original,
                "parent_answers_sha256": sha256_file(parent),
                "stable_id": sid,
            }
        )
    if len({t["stable_id"] for t in tasks}) != 8 or len(tasks) != 8:
        raise ValueError("Expected eight unresolved boundaries")
    write_json(
        pack / "schema.json",
        {
            "pack_id": PACK,
            "experiment_id": "g14-followup",
            "title": "Citation pairs",
            "question": QUESTION,
            "default_show_text": True,
            "default_view": "crop",
            "labels": LABELS,
            "instructions": "Choose once to save and advance. V detail · F full page · S skip",
        },
    )
    (pack / "tasks.jsonl").write_bytes(b"".join(json.dumps(t, ensure_ascii=False).encode() + b"\n" for t in tasks))


if __name__ == "__main__":
    generate()
