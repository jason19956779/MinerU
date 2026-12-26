"""Verify full expression ownership, separate from G16 single-script decisions."""

import json
import re
import sys
from pathlib import Path

from .common import read_json, sha256_file, write_json
from .prepare_repair_review import ARCHIVE


def canonical_assignment(value: str) -> tuple[str, str, str, str] | None:
    """Ignore optional braces on a single character and layout spaces only for this property."""
    text = value.strip().strip("$").rstrip(".,").replace(" ", "")
    text = re.sub(r"([_^])\{([A-Za-z0-9])\}", r"\1\2", text)
    hit = re.fullmatch(r"([A-Za-z])_([A-Za-z])\^([0-9])=([0-9]+)", text)
    if hit:
        return hit.groups()
    hit = re.fullmatch(r"([A-Za-z])\^([0-9])_([A-Za-z])=([0-9]+)", text)
    if hit:
        return hit[1], hit[3], hit[2], hit[4]
    return None


def extract_row(text: str) -> list[str]:
    anchor = "maximum numbers of attempts at stages"
    if text.count(anchor) != 1:
        raise ValueError("Inspect the assignment paragraph")
    right = text.partition(anchor)[2].partition(" are ")[2].partition("\n")[0]
    values = right.replace(", and ", ", ").split(", ")
    if len(values) != 4:
        raise ValueError("Inspect the row length")
    return values


def extract_distance(text: str, index: int) -> str | None:
    anchor = ("averaged scaling for ", "the ones for ")[index]
    if text.count(anchor) != 1:
        raise ValueError("Inspect distance anchor")
    equation = text.partition(anchor)[2]
    match = re.match(r"\$D_\{([a-z]+)\}\s*=\s*([0-9]+(?:\.[0-9]+)?)\\mathrm\{([a-z]+)\}\$", equation)
    if not match or match[1] != ("sim", "screen")[index]:
        return None
    return match[2] + match[3]


def decisions(pack: Path) -> list[dict]:
    tasks = list(map(json.loads, (pack / "tasks.jsonl").read_bytes().splitlines()))
    votes = list(map(json.loads, (pack / "gold.jsonl").read_bytes().splitlines()))
    by_id = {v["stable_id"]: v for v in votes}
    if len(votes) != len(by_id) or len(tasks) != 6 or not set(by_id) <= {t["stable_id"] for t in tasks}:
        raise ValueError("Mismatched G17 decisions")
    answers = []
    for task in tasks:
        vote = by_id.get(task["stable_id"])
        if not vote or vote["gold_label"] != 1:
            answers.append({"id": task["stable_id"], "value": None})
            continue
        if vote["sha256"] != task["sha256"] or vote["case_index"] != task["case_index"]:
            raise ValueError("Wrong source")
        if task["subtask"] == "assignment":
            value = canonical_assignment(vote["review_note"])
        else:
            value = vote["review_note"].replace(" ", "")
            if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?[A-Za-z]+", value):
                raise ValueError("Inspect measurement")
        if not value:
            raise ValueError("Inspect assignment")
        answers.append({"id": task["stable_id"], "value": value})
    return answers


def score(out: Path) -> None:
    pack = ARCHIVE / "g17-complete"
    for name in ("schema.json", "selection.json", "tasks.jsonl"):
        if sha256_file(pack / name) != sha256_file(ARCHIVE / "source17" / name):
            raise ValueError("Pack drift")
    refs = decisions(pack)
    digest = read_json(pack / "selection.json")[0]["sha256"][:12]
    modes = ("default.md", "full.md")
    checks = []
    for study in ("paper01", "paper02"):
        for process in range(2):
            for i in range(5):
                folder = ARCHIVE / study / "runs" / str(process) / str(i)
                results = read_json(folder / "result.json")
                for mode in modes:
                    if sha256_file(folder / mode) != results["hashes"][mode]:
                        raise ValueError("Output drift")
                    row = extract_row((folder / mode).read_text(encoding="utf8"))
                    for n, value in enumerate(row, 2):
                        if refs[n]["value"] is None:
                            continue
                        checks.append(
                            {
                                "arm": study,
                                "process": process,
                                "index": i,
                                "case": n + 1,
                                "mode": mode,
                                "text": value,
                                "match": canonical_assignment(value) == refs[n]["value"],
                            }
                        )
    for arm, folder in (("live", ARCHIVE / "scripts-live01" / digest), ("replay", ARCHIVE / "boundaries01" / digest / "0")):
        for mode in modes:
            text = (folder / mode).read_text(encoding="utf8")
            for n in range(2):
                if refs[n]["value"] is None:
                    continue
                value = extract_distance(text, n)
                checks.append({"arm": arm, "case": n + 1, "mode": mode, "text": value, "match": value == refs[n]["value"]})
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "references.json", refs)
    write_json(out / "checks.json", checks)
    with (out / "measurements.jsonl").open("x", encoding="utf8") as stream:
        for arm in ("paper01", "paper02", "live", "replay"):
            rows = [v for v in checks if v["arm"] == arm]
            numbers = sorted({r["case"] for r in rows})
            if not numbers:
                continue
            value = sum(all(v["match"] for v in rows if v["case"] == n) for n in numbers)
            print(
                json.dumps(
                    {
                        "run": out.name,
                        "protocol": "g17-assignment-v1",
                        "reference_sha256": sha256_file(out / "references.json"),
                        "metric": "assignments" if arm.startswith("paper") else "distance",
                        "arm": arm,
                        "split": "dev",
                        "value": value,
                        "denominator": len(numbers),
                        "unit": "matches",
                        "evidence": "checks.json",
                    }
                ),
                file=stream,
            )


if __name__ == "__main__":
    score(Path(sys.argv[1]))
