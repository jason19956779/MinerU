"""Validate source review evidence and count resolved G12 properties independently."""

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from .common import REPO_ROOT, sha256_file, write_json
from .prepare_join_review import ORIGINAL, PACK


def index(path: Path) -> dict[str, dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    data = {r["stable_id"]: r for r in rows}
    if len(rows) != len(data):
        raise ValueError(f"Duplicate review identity in {path}")
    return data


def verified(pack: Path, source: Path) -> list[tuple[dict, dict]]:
    if any(sha256_file(pack / name) != sha256_file(source / name) for name in ("tasks.jsonl", "schema.json")):
        raise ValueError("Changed source pack")
    tasks = index(pack / "tasks.jsonl")
    answers = index(pack / "gold.jsonl")
    if not tasks or tasks.keys() != answers.keys():
        raise ValueError("Incomplete answer set")
    result = []
    for sid, t in tasks.items():
        a = answers[sid]
        if any(a[k] != t[k] for k in ("sha256", "page_1based", "case_index", "subtask", "item_key", "pack_id", "split")):
            raise ValueError("Stale answer")
        if a["gold_label"] not in t["allowed_labels"]:
            raise ValueError("Invalid decision")
        for field, expected in t["image_hashes"].items():
            if sha256_file(pack / "images" / Path(t[field]).name) != expected:
                raise ValueError("Image changed")
        result.append((t, a))
    return result


def property_answer(t: dict, a: dict, followup: dict | None) -> tuple[str, Any]:
    number = t["case_index"] + 1
    label = a["gold_label"]
    text = a["review_note"].strip()
    if number == 1:
        return "user_excluded", None
    if label in (2, 3):
        return ("uncertain" if label == 2 else "wrong_region"), None
    if t["subtask"] == "join" and number in (38, 42, 46, 48):
        if not followup:
            return "awaiting_adjudication", None
        new = followup["gold_label"]
        if new in (3, 4):
            return ("uncertain" if new == 3 else "wrong_region"), None
        return "same_entry", new == 1
    if t["subtask"] == "punctuation":
        if label != 1 or text not in ("degree", "%"):
            return "needs_symbol_review", None
        return "adjacent_symbol", "°" if text == "degree" else "%"
    if t["subtask"] == "value":
        parts = [s.strip() for s in text.split("|")]
        if len(parts) != 5 or not all(parts[:3]):
            return "incomplete", None
        return "table_value", dict(zip(t["note_fields"], parts, strict=True))
    if t["subtask"] == "space":
        return "cell_occupancy", {6: "blank", 7: "merged", 8: "printed"}[label]
    return {"role": "included", "join": "same_entry"}[t["subtask"]], label == 4


def verify_parent(task: dict, parent: dict, original: str) -> None:
    if (
        task["parent_answers_sha256"] != original
        or task["parent_id"] != parent["stable_id"]
        or parent["subtask"] != "join"
        or task["item_key"] != f"G12 case {parent['case_index'] + 1}"
        or any(task[k] != parent[k] for k in ("sha256", "page_1based", "normalized_bbox", "subtask", "split"))
    ):
        raise ValueError("Adjudication does not match the original review region")


def references(archive: Path) -> list[dict]:
    pack = archive / "g12-reviewed/gold_verification" / ORIGINAL
    decisions = verified(pack, archive / "source12")
    original = sha256_file(pack / "gold.jsonl")
    adjudicated = {}
    second = archive / "g13-reviewed/gold_verification" / PACK
    if second.exists():
        parents = {t["stable_id"]: t for t, _ in decisions}
        for t, a in verified(second, archive / "source13"):
            if t["parent_id"] not in parents or t["parent_id"] in adjudicated:
                raise ValueError("Wrong parent")
            verify_parent(t, parents[t["parent_id"]], original)
            adjudicated[t["parent_id"]] = a
        if set(adjudicated) != {t["stable_id"] for t, a in decisions if t["case_index"] + 1 in (38, 42, 46, 48)}:
            raise ValueError("Unexpected adjudication set")
    rows = []
    for t, a in decisions:
        sid = t["stable_id"]
        follow = adjudicated.get(sid)
        field, answer = property_answer(t, a, follow)
        rows.append(
            {
                "stable_id": sid,
                "number": t["case_index"] + 1,
                "sha256": t["sha256"],
                "page": t["page_1based"],
                "bbox": t["normalized_bbox"],
                "property": field,
                "answer": answer,
                "review": (follow or a)["stable_id"],
            }
        )
    return rows


def citation_boundary(folder: Path, anchor: str, page: int) -> bool:
    """Check a reviewed, unique page-opening anchor against the delivered paragraph break."""
    doc = json.loads((folder / "middle.json").read_bytes())
    if [p["page_idx"] for p in doc["pages"]] != [page - 2, page - 1]:
        raise ValueError("Expected consecutive source pages")
    blocks = [
        block
        for block in doc["pages"][-1]["blocks"]
        if any(isinstance(span, dict) and str(span.get("content", "")).startswith(anchor) for span in block.get("content", []))
    ]
    md = (folder / "default.md").read_text(encoding="utf8")
    full = (folder / "full.md").read_text(encoding="utf8")
    if len(blocks) != 1 or md.count(anchor) != 1 or full.count(anchor) != 1:
        raise ValueError("Missing or ambiguous citation anchor, inspect manually")
    before = md.partition(anchor)[0]
    if not before.strip():
        raise ValueError("Previous page text missing")
    joined = not before.endswith("\n\n")
    if joined != bool(blocks[0].get("continues_prev") or blocks[0].get("continues_from")):
        raise ValueError("Structure and Markdown disagree on the citation boundary")
    return joined


def score(root: Path, rows: list[dict]) -> None:
    """Join manual evidence checks to actual output digests, never impute an uninspected result."""
    checks = index(root / "checks.jsonl")
    if set(checks) != {r["stable_id"] for r in rows if r["answer"] is not None}:
        raise ValueError("Missing or unexpected property check")
    metrics = []
    for arm in ("candidate", "combined"):
        counts = Counter()
        for row in rows:
            if row["answer"] is None:
                continue
            check = checks[row["stable_id"]]
            folder = root / arm / f"{row['sha256'][:12]}-{row['page']}"
            if check["review"] != row["review"] or check["answer"] != row["answer"]:
                raise ValueError("Reference changed")
            observation = check[arm]
            for name in ("default.md", "middle.json", "full.md"):
                if observation["hashes"][name] != sha256_file(folder / name):
                    raise ValueError("Output changed")
            status = observation["status"]
            if status not in ("match", "error", "missing", "unresolved") or not observation["reason"].strip():
                raise ValueError("Incomplete observation")
            counts[row["property"], status] += 1
        for field in sorted({f for f, _ in counts}):
            total = sum(n for (f, s), n in counts.items() if f == field and s != "unresolved")
            print(arm, field, {s: n for (f, s), n in counts.items() if field == f})
            if total:
                metrics.append(
                    {
                        "protocol": "g12-property-v1",
                        "arm": arm,
                        "split": "dev",
                        "metric": field,
                        "run": root.name,
                        "reference_sha256": sha256_file(root / "reference.json"),
                        "value": counts[field, "match"],
                        "denominator": total,
                        "unit": "matches",
                        "evidence": "checks.jsonl",
                    }
                )
    (root / "measurements.jsonl").write_bytes(b"".join(json.dumps(r).encode() + b"\n" for r in metrics))


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    rows = references(REPO_ROOT / "benchmark/archive")
    print(Counter(r["property"] for r in rows))
    if (folder / "checks.jsonl").is_file():
        if json.loads((folder / "reference.json").read_bytes()) != rows:
            raise ValueError("Reference revision changed")
        score(folder, rows)
    else:
        write_json(folder / "reference.json", rows)
