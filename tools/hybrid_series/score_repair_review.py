"""Check the reviewed G14 properties in both Markdown modes of the frozen trial."""

import json
import re
import sys
from pathlib import Path

from .common import read_json, sha256_file, write_json
from .prepare_repair_review import ARCHIVE


def extract(text: str, kind: str) -> str:
    patterns = {
        "close": r"27\.3,[^\n]{1,45}?4\.1([^$])",
        "comma": r"14\.27\$?([^$\s])",
        "operator": r"Top-(\d+)\} [^\n]*?\\tag\{8\}",
        "upper": r"F _ \{E\} = [^\n]*?\} _ \{s = 1\} \^ \{([^{}]+)\}\),\\tag\{15\}",
    }
    hits = re.findall(patterns[kind], text)
    if len(hits) > 1:
        raise ValueError("Ambiguous anchor")
    return hits[0] if hits else ""


def observed(folder: Path, mode: str, row: dict) -> str:
    text = (folder / mode).read_text(encoding="utf8")
    if row["task"] == "reference":
        b = next(b for b in read_json(folder / "middle.json")["pages"][-1]["blocks"] if b["index"] == row["block"])
        anchor = b["content"][0]["content"][:17]
        if text.count(anchor) != 1:
            raise ValueError(anchor)
        joined = not text.partition(anchor)[0].endswith("\n\n")
        if joined != bool(b.get("continues_prev") or b.get("continues_from")):
            raise ValueError("Structure disagrees with paragraph break")
        return "same" if joined else "new"
    if row["task"] == "panels":
        doc = read_json(folder / "middle.json")
        assets = doc["extensions"]["docvortex_asset_manifest"]["assets"]
        boxes = [
            child["bbox"]
            for b in doc["pages"][-1]["blocks"]
            if b["type"] == "image"
            for child in b["content"]
            if child["type"] == "image_body" and assets[child["image_path"]]["sha256"] and f"]({child['image_path']})" in text
        ]
        ys = (0.18, 0.335) if row["box"][1] < 0.3 else (0.525, 0.675)
        return str(
            sum(
                any(lft <= x <= r and t <= y <= bt for lft, t, r, bt in boxes)
                for x in (0.195, 0.35, 0.5, 0.65, 0.805)
                for y in ys
            )
        )
    return extract(text, row["task"])


def score(dest: Path, followup: bool = False) -> None:
    source = ARCHIVE / "g14-reviewed"
    gold = source / "gold.jsonl"
    decisions = {v["stable_id"]: v for v in map(json.loads, gold.read_bytes().splitlines())}
    revised = {}
    if followup:
        pairs = ARCHIVE / "g15-reviewed"
        votes = {v["stable_id"]: v for v in map(json.loads, (pairs / "gold.jsonl").read_bytes().splitlines())}
        for t in map(json.loads, (pairs / "tasks.jsonl").read_bytes().splitlines()):
            if t["parent_answers_sha256"] != sha256_file(gold) or decisions[t["parent_id"]]["gold_label"] != 3:
                raise ValueError("Wrong parent")
            revised[t["parent_id"]] = votes[t["stable_id"]]
        if len(revised) != 8 or len(votes) != 8:
            raise ValueError("Incomplete G15")
    history = {(v["name"], v["run"]): v for v in read_json(ARCHIVE / "repair04/summary.json")}
    outputs = []
    tasks = list(map(json.loads, (source / "tasks.jsonl").read_bytes().splitlines()))
    if len(decisions) != len(tasks) or len(tasks) != 18:
        raise ValueError("Incomplete G14")
    for task, row in zip(tasks, read_json(source / "selection.json"), strict=True):
        sid = task["stable_id"]
        vote = decisions[sid]
        if sid in revised:
            vote = revised[sid]
            answer = {1: "same", 2: "new"}.get(vote["gold_label"])
        elif row["task"] == "reference":
            answer = {4: "same", 5: "new"}.get(vote["gold_label"])
        else:
            answer = vote["review_note"].strip() if vote["gold_label"] == 1 else None
        result = {"case": task["display_number"], "kind": row["task"], "review": vote["stable_id"], "answer": answer}
        outputs.append(result)
        if not answer:
            continue
        name = row["slug"]
        for arm in ("combined", "repair04"):
            values = []
            for n in range(1 if row["task"] == "reference" else 10):
                candidate = ARCHIVE / f"repair04/{name}/{n}"
                base = ARCHIVE / f"combined01/runs/{name}/combined/{n // 5}/{n % 5}"
                if row["task"] == "reference":
                    base = ARCHIVE / "source13-live/combined" / name
                run = history[name, n]
                folder = candidate if arm == "repair04" and run["events"] else base
                hashes = run["after" if arm == "repair04" else "before"]
                if run["pdf_sha256"] != task["sha256"] or any(sha256_file(folder / k) != h for k, h in hashes.items()):
                    raise ValueError(f"Source or output changed for {folder}")
                default, full = [observed(folder, m, row) for m in ("default.md", "full.md")]
                if default != full:
                    raise ValueError((row, default, full))
                values.append(default)
            result[arm] = {"observed": values, "matches": values.count(answer)}
    dest.mkdir(parents=True, exist_ok=False)
    write_json(dest / "checks.json", outputs)
    write_json(dest / "reference.json", [{k: v[k] for k in ("case", "kind", "review", "answer")} for v in outputs])
    reference = sha256_file(dest / "reference.json")
    with (dest / "measurements.jsonl").open("x", encoding="utf8") as stream:
        for kind in sorted({v["kind"] for v in outputs}):
            subset = [v for v in outputs if v["kind"] == kind and v["answer"]]
            if not subset:
                continue
            for arm in ("combined", "repair04"):
                record = {
                    "protocol": "g14-properties-v1",
                    "reference_sha256": reference,
                    "metric": kind,
                    "split": "dev",
                    "unit": "matches",
                    "run": dest.name,
                    "arm": arm,
                    "value": sum(v[arm]["matches"] == len(v[arm]["observed"]) for v in subset),
                    "denominator": len(subset),
                    "evidence": "checks.json",
                }
                print(json.dumps(record), file=stream)


if __name__ == "__main__":
    score(Path(sys.argv[1]), "--followup" in sys.argv[2:])
