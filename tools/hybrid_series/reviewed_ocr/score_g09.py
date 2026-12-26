"""Compare the reviewed G09 note markers and ordering with two live runs."""

import argparse
import html
import json
import re
from pathlib import Path
from typing import Any

from tools.hybrid_series.common import REPO_ROOT, read_json, sha256_file, write_json

Row = dict[str, Any]
# Freeze these interpretations to this exact review. Keys are zero-based GUI cases.
GOLD = "d91fd4023bc0e3b60da859758ae35860492854b3e6e936d10ef838d02597341f"
SEPARATORS = {0, 7}
FOLLOWS = {1: 0, 6: 9}
MARKERS = {0: "", 1: "1", 2: "2", 3: "3", 4: "*", 5: "†"}
LEAD = re.compile(r"^(?:\$?\^\{([0-9]+)\}\$?|([0-9]+|[¹²³*†‡'’‘]))\s*")


def split_marker(text: str) -> tuple[str, str]:
    text = " ".join(html.unescape(text).replace(r"\*", "*").split())
    match = LEAD.match(text)
    if not match:
        return "", text
    value = (match[1] or match[2]).translate(str.maketrans("¹²³", "123"))
    return value, text[match.end() :]


def inspect_run(run: Path, task: Row) -> Row:
    page = task["page_1based"]
    folder = run / f"{task['sha256'][:8]}-p{page}-1"
    pages = read_json(folder / "middle.json")["pages"]
    if len(pages) != 1 or pages[0]["page_idx"] != page - 1:
        raise ValueError(f"Page mismatch in {folder}")
    hits = [b for b in pages[0]["blocks"] if b["type"] == "page_footnote" and b["bbox"] == task["normalized_bbox"]]
    if len(hits) != 1:
        raise ValueError(f"Missing or duplicate note in {folder} for {task['stable_id']}")
    block = hits[0]
    text = "".join(span["content"] for span in block["content"])
    marker, body = split_marker(text)
    result = {"index": block["index"], "marker": marker, "body": body, "continues_from": block.get("continues_from")}
    for mode in ("full", "default"):
        md = (folder / f"{mode}.md").read_text(encoding="utf-8")
        notes = re.findall(r'<span [^>]*data-block-type="page_footnote"[^>]*>(.*?)</span>', md, re.S)
        matches = [i for i, note in enumerate(notes) if split_marker(note) == (marker, body)]
        if not body or len(matches) != 1:
            raise ValueError(f"Missing or duplicate rendered note in {mode} for {task['stable_id']}")
        result[mode] = matches[0]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--evidence", type=Path, default=REPO_ROOT / "benchmark/work/review")
    parser.add_argument("--out", type=Path, required=True, help="New result file outside the frozen archive")
    args = parser.parse_args()
    if args.out.exists() or (REPO_ROOT / "benchmark/archive") in args.out.resolve().parents:
        raise ValueError("Choose a new output outside the archive")

    pack = args.evidence / "hybrid_series" / "gold_verification/G09_hybrid_v2_footnote_markers"
    source = read_json(pack / "source.json")
    if sha256_file(pack / "gold.jsonl") != GOLD or sha256_file(pack / "tasks.jsonl") != source["tasks_sha256"]:
        raise ValueError("G09 changed. Recheck note interpretations.")
    tasks = [json.loads(s) for s in (pack / "tasks.jsonl").read_text(encoding="utf8").splitlines()]
    labels = [json.loads(s) for s in (pack / "gold.jsonl").read_text(encoding="utf8").splitlines()]
    gold = {r["stable_id"]: r for r in labels}
    if not (len(gold) == len(labels) == len(tasks) == len({t["stable_id"] for t in tasks})):
        raise ValueError("Incomplete or duplicate review")
    rows = []
    for i, task in enumerate(tasks):
        label = gold[task["stable_id"]]
        if (
            task["case_index"] != i
            or task["split"] != "dev"
            or any(task[k] != label[k] for k in ("sha256", "slug", "page_1based", "item_key", "split", "case_index", "pack_id"))
        ):
            raise ValueError("Changed review identity")
        case = {
            "case": i,
            "stable_id": task["stable_id"],
            "label": label["gold_label"],
            "note": label["review_note"],
            "expected": MARKERS.get(label["gold_label"]),
            "separator": i in SEPARATORS,
            "follows": FOLLOWS.get(i),
        }
        if i in SEPARATORS or i in FOLLOWS:
            case["expected"] = ""
        rows.append(case)
    summary = {}
    for name, run in (("before", args.before), ("after", args.after)):
        prov = read_json(run / "provenance.json")
        if prov["gold"] != GOLD or prov["tasks"] != source["tasks_sha256"] or set(prov["regions"]) != gold.keys():
            raise ValueError(f"Incompatible run {run}")
        for row, task in zip(rows, tasks, strict=True):
            row[name] = inspect_run(run, task)
        for i, prev in FOLLOWS.items():
            if any(tasks[i][k] != tasks[prev][k] for k in ("sha256", "page_1based")):
                raise ValueError("Expected same-page pair")
            rows[i][name]["in_order"] = all(
                rows[prev][name][field] + 1 == rows[i][name][field] for field in ("index", "full", "default")
            )
        summary[name] = {
            "run": run.name,
            "regions": len(rows),
            "explicit_correct": sum(r[name]["marker"] == r["expected"] for r in rows if r["expected"]),
            "explicit_total": sum(bool(r["expected"]) for r in rows),
            "unmarked_correct": sum(r[name]["marker"] == "" for r in rows if r["expected"] == ""),
            "unmarked_total": sum(r["expected"] == "" for r in rows),
            "order_correct": sum(rows[i][name]["in_order"] for i in FOLLOWS),
            "order_total": len(FOLLOWS),
            "unscored": [r["case"] for r in rows if r["expected"] is None],
        }
    changed = [row["case"] for row in rows if row["before"]["body"] != row["after"]["body"]]
    write_json(
        args.out,
        {"source": source, "gold_sha256": GOLD, "summary": summary, "changed_bodies": changed, "regions": rows},
    )
    print(summary, "Changed bodies", changed)
    if (
        changed
        or any(r["after"]["marker"] != r["expected"] for r in rows if r["expected"] is not None)
        or not all(rows[i]["after"]["in_order"] for i in FOLLOWS)
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
