"""Prepare fresh regression questions and validate decisions against frozen evidence."""

import json
import sys
from collections import Counter
from pathlib import Path

from .common import GOLD_VERIFICATION_ROOT, REPO_ROOT, read_json, sha256_file
from .prepare_script_review import build_pack

PACK = "G18_hybrid_release"
WORK = GOLD_VERIFICATION_ROOT / PACK
ARCHIVE = REPO_ROOT / "benchmark/archive"
COUNTS = {"table": 15, "math": 12, "order": 10, "figure": 8, "measurement": 5}


def prepare(source: Path) -> None:
    rows = read_json(source / "selection.json")
    if Counter(r["side"] for r in rows) != COUNTS:
        raise ValueError("Unexpected coverage")
    known = read_json(REPO_ROOT / "benchmark/manifests/legacy.json")["files"]
    if len({(r["sha256"], r["page"], tuple(r["box"])) for r in rows}) != len(rows):
        raise ValueError("Repeated region")
    for r in rows:
        x, y, right, bottom = r["box"]
        if not (0 <= x < right <= 1 and 0 <= y < bottom <= 1 and r["page"] > 0):
            raise ValueError("Invalid source region")
        if known["benchpdf/" + r["file"]][1] != r["sha256"] or not r["prompt"].strip():
            raise ValueError("Check source identity or prompt")
    build_pack(WORK, rows, PACK, source.name, "Hybrid release review", source=ARCHIVE / "legacy/benchpdf", split="regression")


def records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def validate(tasks: list[dict], votes: list[dict]) -> Counter:
    pending = {t["stable_id"]: t for t in tasks}
    if len(pending) != len(tasks):
        raise ValueError("Duplicate task")
    counts = Counter()
    for v in votes:
        task = pending.pop(v["stable_id"], None)
        keys = ("pack_id", "case_index", "split", "sha256", "page_1based", "slug", "subtask", "item_key")
        if task is None or any(task[k] != v[k] for k in keys):
            raise ValueError("Duplicate or mismatched decision")
        label = v["gold_label"]
        if label not in task["allowed_labels"] or (label == 1 and not v["review_note"].strip()):
            raise ValueError("Invalid answer")
        counts[task["subtask"], label] += 1
    if pending:
        raise ValueError(f"{len(pending)} decisions outstanding")
    return counts


def verify(frozen: Path) -> None:
    for file in ("selection.json", "schema.json", "tasks.jsonl"):
        if (WORK / file).read_bytes() != (frozen / file).read_bytes():
            raise ValueError(file)
    tasks = records(frozen / "tasks.jsonl")
    for task in tasks:
        for field, digest in task["image_hashes"].items():
            path = (REPO_ROOT / task[field]).resolve()
            if path.parent != (WORK / "images").resolve() or sha256_file(path) != digest:
                raise ValueError(path)
    counts = validate(tasks, records(WORK / "gold.jsonl"))
    for kind in COUNTS:
        print(kind, {label: counts[kind, label] for label in (1, 2, 3)})


if __name__ == "__main__":
    action, snapshot = sys.argv[1:]
    {"prepare": prepare, "verify": verify}[action](ARCHIVE / snapshot)
