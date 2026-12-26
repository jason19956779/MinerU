"""Build a source-only Golden Reviewer challenge for raised and lowered math characters."""

import hashlib
import json
from pathlib import Path

from .common import BENCHPDF_DIR, DEFAULT_SPLITS_PATH, GOLD_VERIFICATION_ROOT, REPO_ROOT, read_json, sha256_file, write_json
from .prepare_repair_review import ARCHIVE
from .prepare_source_challenges import COLORS, evidence

PACK = "G16_math_scripts"
LABELS = ["Save answer", "Cannot tell", "Wrong region"]
# One target per document plus four controls covering raised and lowered indices on the same base.
CASES = (
    ("280974", 3, 0, "upper", "closing brace", 0.009),
    ("2e4824", 5, 1, "upper", "X", 0.024),
    ("33e8e0", 2, 0, "lower", "M", 0.019),
    ("445646", 5, 0, "lower", "r", 0.003),
    ("4f3bb0", 4, 32, "upper", "closing brace", 0.019),
    ("5c8f57", 4, 0, "upper", "closing brace", 0.012),
    ("958237", 4, 0, "lower", "r", 0.003),
    ("c11665", 3, 0, "lower", "L", 0.003),
    ("c21128", 4, 0, "lower", "D", 0.021),
    ("c70dc0", 3, 0, "lower", "first P in parentheses", 0.018),
    ("2e4824", 5, 3, "upper", "closing brace", 0.003),
    ("4f3bb0", 4, 8, "upper", "closing brace", 0.011),
    ("4f3bb0", 5, 6, "lower", "closing brace", 0.019),
    ("5c8f57", 5, 0, "lower", "P", 0.026),
)


def selection() -> list[dict]:
    inventory = ARCHIVE / "script01/inventory.jsonl"
    pages = [json.loads(s) for s in inventory.read_bytes().splitlines()]
    docs = read_json(DEFAULT_SPLITS_PATH)["dev"]
    rows = []
    for prefix, n, i, side, anchor, extra in CASES:
        (doc,) = [v for v in docs if v["sha256"].startswith(prefix)]
        (page,) = [p for p in pages if p["sha256"] == doc["sha256"] and p["page"] == n]
        left, top, right, bottom = page["hits"][i]["box"]
        box = [left - 0.002, top - 0.001, right + extra, bottom + 0.003]
        rows.append(
            {
                "slug": doc["slug"],
                "file": doc["canonical_filename"],
                "sha256": doc["sha256"],
                "page": n,
                "hit": i,
                "side": side,
                "anchor": anchor,
                "box": box,
                "kind": "inline",
                "inventory": sha256_file(inventory),
            }
        )
    return rows


def question(side: str, anchor: str) -> str:
    description = {"upper": "superscript (upper right)", "lower": "subscript (lower right)"}[side]
    return f"What is the complete {description} of the boxed {anchor}? Enter only that script, or NONE if absent."


def generate(pack: Path) -> None:
    build_pack(pack, selection(), PACK, "script01", "Math scripts")


def build_pack(
    pack: Path, rows: list[dict], pack_id: str, study: str, title: str, *, source: Path = BENCHPDF_DIR, split: str = "dev"
) -> None:
    folder = pack / "images"
    folder.mkdir(parents=True, exist_ok=False)
    tasks = []
    for i, row in enumerate(rows):
        path = source / row["file"]
        if sha256_file(path) != row["sha256"]:
            raise ValueError(path)
        paths = evidence(path, row, folder, i)
        hashes = {k: sha256_file(REPO_ROOT / v) for k, v in paths.items()}
        prompt = row.get("prompt") or question(row["side"], row["anchor"])
        detail = row.get("detail") or (
            "Preserve case, digits and signs. Use plain text. For a nested subscript use an underscore, as in A_j. "
            "Do not include the base or the opposite script. Choose Cannot tell if unclear, Wrong region for a misplaced box."
        )
        allowed = [1, 2, 3]
        identity = [pack_id, row["sha256"], row["page"], row["box"], prompt, detail, allowed, LABELS, hashes]
        if split != "dev":
            identity.extend([split, row["side"]])
        sid = pack_id + ":" + hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        tasks.append(
            {
                "stable_id": sid,
                "case_index": i,
                "display_number": i + 1,
                "pack_id": pack_id,
                "slug": row["slug"],
                "split": split,
                "sha256": row["sha256"],
                "page_1based": row["page"],
                "item_key": f"source-{i}",
                "review_tier": 1,
                "subtask": row["side"],
                "proposal_label": -1,
                "proposal_rationale": "",
                "normalized_bbox": row["box"],
                "question": prompt,
                "evidence_detail": detail,
                "allowed_labels": allowed,
                "note_fields": ["Your answer"],
                "image_hashes": hashes,
                "evidence_summary": "V detail · F full page · X adjacent pages",
                **paths,
            }
        )
    if len({v["stable_id"] for v in tasks}) != len(tasks):
        raise ValueError("Duplicate evidence")
    write_json(pack / "selection.json", rows)
    write_json(
        pack / "schema.json",
        {
            "pack_id": pack_id,
            "experiment_id": study,
            "title": title,
            "question": "Inspect the boxed symbol." if split == "dev" else "Read the boxed source and answer the question.",
            "default_show_text": True,
            "default_view": "crop",
            "requires_note": [1],
            "instructions": "1 to enter · Enter to save and advance · F full page · X adjacent pages · S skip",
            "labels": {str(i): {"name": v, "badge": v.upper(), "color": COLORS[i - 1]} for i, v in enumerate(LABELS, 1)},
        },
    )
    (pack / "tasks.jsonl").write_bytes(b"".join(json.dumps(t, ensure_ascii=False).encode() + b"\n" for t in tasks))


if __name__ == "__main__":
    generate(GOLD_VERIFICATION_ROOT / PACK)
