"""Compare G08 decisions with the frozen replay policies and a fresh live Hybrid run."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


from .score import normalized

from tools.hybrid_series.common import REPO_ROOT, read_json, sha256_file, write_json

Row = dict[str, Any]


def indexed(rows: list[Row]) -> dict[str, Row]:
    result = {row["stable_id"]: row for row in rows}
    if not rows or len(result) != len(rows):
        raise ValueError("Empty or duplicate records")
    return result


def replay_by_id(replay: Row) -> dict[str, Row]:
    return indexed([dict(r, stable_id=f"G08:{r['sha256']}:{r['page']}:{r['index']}") for r in replay["rows"]])


def route(row: Row) -> str:
    return "fast_ocr" if row["accepted"] else "vlm"


def live_result(run: Path, row: Row, targets: list[str]) -> Row:
    page = row["page"]
    folder = run / f"{row['sha256'][:8]}-p{page}-1"
    pages = read_json(folder / "middle.json")["pages"]
    if len(pages) != 1 or pages[0]["page_idx"] != page - 1:
        raise ValueError(f"Page mismatch in {folder}")
    blocks = list(pages[0]["blocks"])
    for parent in pages[0]["blocks"]:
        if parent["type"] in ("image", "table", "chart"):
            blocks.extend(parent["content"])
    hits = [b for b in blocks if b.get("bbox") == row["bbox"]]
    if len(hits) != 1:
        return {"hits": len(hits), "exact": False if targets else None}
    spans = hits[0]["content"]
    text = normalized("".join(s["content"] for s in spans))
    equations = [s["content"] for s in spans if s["type"] == "equation_inline"]
    markdown = (folder / "full.md").read_text(encoding="utf-8")
    paragraphs = [normalized(re.sub(r"^#{1,6} ", "", p).replace(r"\_", "_")) for p in markdown.split("\n\n")]
    return {
        "hits": 1,
        "text": text,
        "equations": equations,
        "middle_exact": text in targets if targets else None,
        "exact": text in targets and text in paragraphs if targets else None,
        "equations_in_full": ["$" + eq + "$" in markdown for eq in equations],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "g07", "g08", "live"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--evidence", type=Path, default=REPO_ROOT / "benchmark/work/review")
    parser.add_argument("--out", type=Path, required=True, help="New result file outside the frozen archive")
    args = parser.parse_args()
    if args.out.exists() or (REPO_ROOT / "benchmark/archive") in args.out.resolve().parents:
        raise ValueError("Choose a new output outside the archive")

    pack = args.evidence / "hybrid_series" / "gold_verification/G08_hybrid_v2_ocr_controls"
    mapping = read_json(pack / "candidate_key.json")
    inputs = {name: sha256_file(pack / name) for name in ("gold.jsonl", "tasks.jsonl", "candidate_key.json")}
    decisions, tasks = [
        indexed([json.loads(line) for line in (pack / name).read_text(encoding="utf-8").splitlines()])
        for name in ("gold.jsonl", "tasks.jsonl")
    ]
    key = mapping["candidate_key"]
    if not (key.keys() == decisions.keys() == tasks.keys()):
        raise ValueError("Incomplete G08 review")
    paths = {"baseline": args.baseline, "g07": args.g07, "g08": args.g08}
    digests = {name: sha256_file(folder / "replay.json") for name, folder in paths.items()}
    if digests["g07"] != mapping["replay_sha256"]:
        raise ValueError("Wrong reviewed replay")
    prov = read_json(args.live / "provenance.json")
    if prov["gold"] != inputs["gold.jsonl"] or set(prov["regions"]) != tasks.keys():
        raise ValueError("Live run does not match G08")
    if prov["router"] != read_json(args.g08 / "provenance.json")["router"]:
        raise ValueError("Different live and replay routers")
    raw = {name: read_json(folder / "replay.json") for name, folder in paths.items()}
    by_arm = {name: replay_by_id(data) for name, data in raw.items()}
    reviewed = by_arm["g07"]
    for name, rows in by_arm.items():
        if raw[name]["documents"] != raw["g07"]["documents"] or rows.keys() != reviewed.keys():
            raise ValueError(f"Changed replay coverage for {name}")
        for sid, row in rows.items():
            if any(row[field] != reviewed[sid][field] for field in ("type", "bbox", "vlm", "fast", "lines")):
                raise ValueError(f"Changed candidates in {name} on {sid}")
    docs = {doc["sha256"]: doc for doc in raw["g07"]["documents"]}
    for doc in docs.values():
        if sha256_file(args.evidence / "benchpdf" / Path(doc["source"].replace(chr(92), "/")).name) != doc["sha256"]:
            raise ValueError("Changed PDF")
        if sha256_file(args.evidence / "benchpdf-hybrid" / doc["slug"] / "model.json") != doc["capture_sha256"]:
            raise ValueError("Changed archived transcript source")
    results = []
    for sid, task in tasks.items():
        gold, source, row = decisions[sid], key[sid], reviewed[sid]
        if any(task[f] != gold[f] for f in ("item_key", "case_index", "split", "sha256", "page_1based", "pack_id")):
            raise ValueError(f"Mismatched review for {sid}")
        if task["split"] != "dev" or sid != f"G08:{task['sha256']}:{task['page_1based']}:{task['item_key']}":
            raise ValueError(f"Invalid dev identity for {sid}")
        if source["normalized_bbox"] != row["bbox"] or source["capture_sha256"] != docs[row["sha256"]]["capture_sha256"]:
            raise ValueError(f"Changed geometry or source for {sid}")
        texts = {"fast_ocr": normalized(row["fast"]), "vlm": normalized(row["vlm"])}
        expected = f"Transcript A\n{texts[source['A']]}\n\nTranscript B\n{texts[source['B']]}"
        if task["evidence_detail"] != expected or route(row) != source["route"] or {source["A"], source["B"]} != texts.keys():
            raise ValueError(f"Candidate mismatch on {sid}")
        choices = [source[letter] for letter in {0: "", 1: "A", 2: "B", 3: "AB"}[gold["gold_label"]]]
        targets = [texts[c] for c in choices]
        routes = {name: route(rows[sid]) for name, rows in by_arm.items()}
        results.append(
            {
                "stable_id": sid,
                "case": task["case_index"] + 1,
                "group": source["group"],
                "preferred": choices,
                "note": gold["review_note"],
                "routes": routes,
                "live": live_result(args.live, row, targets),
            }
        )
    changes = [
        {"stable_id": sid, "before": route(r), "after": route(by_arm["g08"][sid]), "type": r["type"]}
        for sid, r in reviewed.items()
        if route(r) != route(by_arm["g08"][sid])
    ]
    summary = {
        "reviewed": len(results),
        "accepted_reference": sum(bool(r["preferred"]) for r in results),
        "preferences": Counter(("+".join(sorted(r["preferred"])) or "neither") for r in results),
        "replay_matches": {name: sum(r["routes"][name] in r["preferred"] for r in results) for name in paths},
        "fast_coverage": {name: sum(row["accepted"] for row in rows.values()) for name, rows in by_arm.items()},
        "blocks": len(reviewed),
        "changed": len(changes),
        "live_exact": sum(r["live"]["exact"] is True for r in results),
        "live_mismatch": [r["case"] for r in results if r["live"]["exact"] is False],
        "missing_or_duplicate": [r["case"] for r in results if r["live"]["hits"] != 1],
    }
    write_json(
        args.out,
        {"inputs": inputs, "replays": digests, "summary": summary, "changes": changes, "regions": results},
    )
    print(summary)


if __name__ == "__main__":
    main()
