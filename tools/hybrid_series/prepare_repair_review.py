"""Build G14 from separately frozen regression evidence. No predictions are shown."""

import hashlib
import json
from pathlib import Path

from .common import BENCHPDF_DIR, GOLD_VERIFICATION_ROOT, REPO_ROOT, read_json, sha256_file, write_json
from .prepare_source_challenges import COLORS, evidence

PACK = "G14_hybrid_repairs"
LABELS = ["Save answer", "Cannot tell", "Wrong region", "Same reference", "New reference"]
ARCHIVE = REPO_ROOT / "benchmark/archive"
QUESTIONS = {
    "reference": "Does the first line inside the box continue the reference immediately above it in this column?",
    "comma": "What mark immediately follows 14.27 at the end of the column? Enter the mark alone, or NONE.",
    "close": "What mark immediately follows 4.1 in the age statistic? Enter the mark alone, or NONE.",
    "upper": "In equation 15, what is the upper limit above the right brace? Copy only that superscript.",
    "operator": "In equation 8, what digit follows the hyphen in Top-? Copy only that digit.",
    "panels": "How many separate miniature pages are inside the box? Count each page once, including pages with charts.",
}


def selection() -> list[dict]:
    plan = read_json(ARCHIVE / "combined01/input/plan.json")["cases"]
    cases = read_json(ARCHIVE / "source13-live/cases.json")
    key = "16501a6a6f77-37"
    blocks = read_json(ARCHIVE / "source13-live/combined" / key / "middle.json")["pages"][-1]["blocks"]
    by_index = {b["index"]: b for b in blocks}
    rows = []
    # Fixed order blends the eight tested joins and four same-column controls.
    for i in (1, 8, 11, 7, 18, 13, 22, 2, 15, 24, 26, 17):
        b = by_index[i]
        if b["type"] != "text" or abs(b["bbox"][0] - by_index[i - 1]["bbox"][0]) > 0.02:
            raise ValueError(i)
        rows.append(
            {
                "task": "reference",
                "slug": key,
                "sha256": cases[key]["sha256"],
                "page": 37,
                "box": b["bbox"],
                "kind": "inline",
                "file": cases[key]["file"],
                "block": i,
            }
        )
    for subtask, paper, page, source in (
        ("close", "native", 2, "native_close"),
        ("operator", "math", 4, "math_8"),
        ("comma", "spanning", 4, "spanning_comma"),
        ("upper", "math", 5, "math_15"),
    ):
        box = read_json(ARCHIVE / f"formula01/aligned/{source}.json")["box"]
        rows.append(
            {
                "task": subtask,
                "slug": paper,
                "sha256": plan[paper]["sha256"],
                "page": page,
                "box": [box[0] - 0.003, box[1] - 0.003, box[2] + 0.006, box[3] + 0.003],
                "kind": "inline",
            }
        )
    for box in ([0.127, 0.105, 0.87, 0.406], [0.127, 0.446, 0.87, 0.746]):
        rows.append(
            {"task": "panels", "slug": "math", "sha256": plan["math"]["sha256"], "page": 21, "box": box, "kind": "inline"}
        )
    return rows


def task(row: dict, index: int, paths: dict, hashes: dict) -> dict:
    kind = row["task"]
    binary = kind == "reference"
    fields = [] if binary else ["Your answer"]
    allowed = [4, 5, 2, 3] if binary else [1, 2, 3]
    detail = (
        "Choose Same reference if the entry continues, New reference if a different work begins."
        if binary
        else "Type the source answer in Your answer and submit. No explanation is needed."
    )
    detail += " Choose Cannot tell for ambiguity or Wrong region for a misplaced box."
    payload = {
        "case_index": index,
        "display_number": index + 1,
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
        "question": QUESTIONS[kind],
        "evidence_detail": detail,
        "allowed_labels": allowed,
        "note_fields": fields,
        "evidence_summary": "V detail · F full page · X adjacent pages",
        "image_hashes": hashes,
        **paths,
    }
    identity = [PACK, row["sha256"], row["page"], row["box"], kind, QUESTIONS[kind], detail, allowed, hashes, LABELS]
    payload["stable_id"] = PACK + ":" + hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return payload


def generate(pack: Path) -> None:
    rows = selection()
    folder = pack / "images"
    folder.mkdir(parents=True, exist_ok=False)
    tasks = []
    for i, row in enumerate(rows):
        pdf = BENCHPDF_DIR / row["file"] if "file" in row else ARCHIVE / "combined01/input" / (row["slug"] + ".pdf")
        if sha256_file(pdf) != row["sha256"]:
            raise ValueError(pdf)
        paths = evidence(pdf, row, folder, i)
        tasks.append(task(row, i, paths, {k: sha256_file(REPO_ROOT / v) for k, v in paths.items()}))
    if len({t["stable_id"] for t in tasks}) != len(tasks):
        raise ValueError("Duplicate evidence")
    write_json(
        pack / "schema.json",
        {
            "pack_id": PACK,
            "experiment_id": "formula01",
            "title": "Hybrid source review",
            "question": "Inspect the blue box.",
            "default_show_text": True,
            "default_view": "crop",
            "requires_note": [1],
            "instructions": "Choose an answer or submit one short field. F full page · X adjacent pages · S skip",
            "labels": {str(i): {"name": s, "badge": s.upper(), "color": COLORS[i - 1]} for i, s in enumerate(LABELS, 1)},
        },
    )
    write_json(pack / "selection.json", rows)
    (pack / "tasks.jsonl").write_bytes(b"".join(json.dumps(t, ensure_ascii=False).encode() + b"\n" for t in tasks))


if __name__ == "__main__":
    generate(GOLD_VERIFICATION_ROOT / PACK)
