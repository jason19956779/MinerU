"""Score G07 transcript choices against live outputs and the blinded candidate key."""

import argparse
import json
import re
from pathlib import Path
from typing import Any


from tools.hybrid_series.common import REPO_ROOT, read_json, sha256_file, write_json


def normalized(text: str) -> str:
    return " ".join(re.sub(r"\\([*$])", r"\1", text).split())


def _bbox_close(actual: Any, expected: Any, tol: float = 1e-4) -> bool:
    """Return True when two 4-element numeric bounding boxes match within tol."""
    if not isinstance(actual, (list, tuple)) or not isinstance(expected, (list, tuple)):
        return False
    if len(actual) != 4 or len(expected) != 4:
        return False
    try:
        return all(abs(float(a) - float(b)) <= tol for a, b in zip(actual, expected))
    except (TypeError, ValueError):
        return False


def score_region(folder: Path, page: int, box: list[float], targets: list[str]) -> dict[str, Any]:
    middle = read_json(folder / "middle.json")
    pages = middle["pages"]
    if len(pages) != 1 or pages[0]["page_idx"] != page - 1:
        raise ValueError(f"Page mismatch in {folder}")
    blocks = [b for b in pages[0]["blocks"] if _bbox_close(b.get("bbox"), box)]
    text = None
    if len(blocks) == 1:
        text = normalized("".join(s["content"] for s in blocks[0]["content"]))
    full = (folder / "full.md").read_text(encoding="utf-8")
    matched = text in targets and any(normalized(line) == text for line in full.splitlines())
    return {"matches_at_bbox": len(blocks), "transcript": text, "exact": matched if targets else None}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paired", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--evidence", type=Path, default=REPO_ROOT / "benchmark/work/review")
    parser.add_argument("--out", type=Path, required=True, help="New result file outside the frozen archive")
    args = parser.parse_args()
    if args.out.exists() or (REPO_ROOT / "benchmark/archive") in args.out.resolve().parents:
        raise ValueError("Choose a new output outside the archive")

    pack = args.evidence / "hybrid_series" / "gold_verification/G07_hybrid_v2_ocr_review"
    key = read_json(pack / "candidate_key.json")
    if sha256_file(args.evidence / Path(key["source_report"]).relative_to("experiment")) != key["source_report_sha256"]:
        raise ValueError("Source report changed")
    inputs = {name: sha256_file(pack / name) for name in ("gold.jsonl", "tasks.jsonl", "candidate_key.json")}
    tasks = [json.loads(line) for line in (pack / "tasks.jsonl").read_text(encoding="utf-8").splitlines()]
    gold = [json.loads(line) for line in (pack / "gold.jsonl").read_text(encoding="utf-8").splitlines()]
    decisions = {g["stable_id"]: g for g in gold}
    ids = set(key["candidate_key"])
    if not ids or not (ids == decisions.keys() == {t["stable_id"] for t in tasks} and len(tasks) == len(gold) == len(ids)):
        raise ValueError("Incomplete or duplicate review records")
    arms = {"before": (args.paired, "1"), "vlm": (args.paired, "0"), "candidate": (args.candidate, "1")}
    for run in (args.paired, args.candidate):
        if read_json(run / "provenance.json")["gold"] != inputs["gold.jsonl"]:
            raise ValueError(f"Review file changed since {run}")
    results = []
    for task in tasks:
        sid = task["stable_id"]
        record = decisions[sid]
        source = key["candidate_key"][sid]
        if sha256_file(args.evidence / Path(source["capture"]).relative_to("experiment")) != source["capture_sha256"]:
            raise ValueError(f"Capture changed for {sid}")
        if any(record[k] != task[k] for k in ("sha256", "page_1based", "item_key", "split")) or task["split"] != "dev":
            raise ValueError(f"Review identity mismatch for {sid}")
        a, b = task["evidence_detail"].removeprefix("Transcript A\n").split("\n\nTranscript B\n")
        transcripts = {"A": a, "B": b}
        selected = {0: "", 1: "A", 2: "B", 3: "AB"}[record["gold_label"]]
        targets = [normalized(transcripts[k]) for k in selected]
        page = task["page_1based"]
        region = {
            "stable_id": sid,
            "references": targets,
            "preferred": [source[k] for k in selected],
            "note": record["review_note"],
            "bbox": source["normalized_bbox"],
        }
        for name, (run, flag) in arms.items():
            folder = run / f"{task['sha256'][:8]}-p{page}-{flag}"
            region[name] = score_region(folder, page, region["bbox"], targets)
        results.append(region)
    summary = {arm: sum(row[arm]["exact"] is True for row in results) for arm in arms}
    count = sum(bool(row["references"]) for row in results)
    write_json(
        args.out,
        {"inputs": inputs, "paired_run": args.paired.name, "scorable": count, "exact": summary, "regions": results},
    )
    print(f"Reviewed {len(results)} regions, {count} with accepted transcripts. Exact matches {summary}")
    return 0 if count > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
