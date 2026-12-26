"""Score only the single reviewed script at each G16 location, in both delivered Markdown modes."""

import json
import re
import sys
from pathlib import Path

from .common import sha256_file, read_json, write_json
from .prepare_repair_review import ARCHIVE

# Location selectors describe the base and adjacent context. The script itself comes from the printed answers.
ANCHORS = {
    1: (r"^L=\\\{", r"\\\}"),
    2: (r"^X_\{i\}\^.*\\in\\\{0,1\\\}$", "X"),
    3: (r"27\.3", "M"),
    4: (r"\\iff", r"r(?=_(?:\{[^{}]+\}|[A-Za-z])\(\\mathcal)"),
    5: (r"\\tag\{10\}", r"\\\}"),
    6: (r"^\\mathcal\{P\}=", r"\\\}"),
    7: (r"\\dots", r"\\\{r"),
    8: (r"^L_", "L"),
    9: (r"^D_", "D"),
    10: (r"\\tag\{1\}", r"\(P"),
    11: (r"\\in\\\{0,1\\\}\^", r"\\\}"),
    12: (r"\\tag\{4\}", r"\\\}"),
    13: (r"\\tag\{15\}", r"\\\}"),
    14: (r"^p\\in", r"\\mathcal\{P\}"),
}


def argument(text: str) -> tuple[str, str]:
    if not text:
        raise ValueError("Missing script")
    if text[0] != "{":
        return text[0], text[1:]
    level = 0
    for i, char in enumerate(text):
        level += int(char == "{") - int(char == "}")
        if not level:
            return text[1:i], text[i + 1 :]
    raise ValueError("Unclosed script")


def plain(value: str) -> str:
    value = re.sub(r"\\mathrm\{([a-zA-Z]+)\}", r"\1", value)
    return re.sub(r"([_^])\{([A-Za-z0-9])\}", r"\1\2", value)


def position(tail: str, side: str, review: bool = False) -> str | None:
    wanted = {"lower": "_", "upper": "^"}[side]
    fields = {}
    while tail.startswith(("_", "^")):
        sign = tail[0]
        if sign in fields:
            raise ValueError("Repeated script")
        tail = tail[1:]
        if review and not tail.startswith("{"):
            match = re.match(r"[A-Za-z0-9]+", tail)
            if not match:
                raise ValueError("Ambiguous note")
            content = match[0]
            tail = tail[match.end() :]
        else:
            content, tail = argument(tail)
        fields[sign] = plain(content)
    if review and tail not in ("", ","):
        raise ValueError("Unparsed reviewer text")
    return fields.get(wanted)


def reviewed(note: str, side: str, anchor: str) -> str:
    note = "".join(note.split())
    base = {"closing brace": "}", "first P in parentheses": "P"}.get(anchor, anchor)
    if note.startswith(base + "_") or note.startswith(base + "^"):
        answer = position(note[len(base) :], side, True)
        if answer is None:
            raise ValueError("Only the other position was answered")
        return answer
    if not note or note.startswith(("\\", "}", "_", "^")):
        raise ValueError("Ambiguous answer")
    return plain(note)


def locate(doc: dict, task: dict) -> list[str]:
    x, y, r, t = task["normalized_bbox"]
    (page,) = [p for p in doc["pages"] if p["page_idx"] + 1 == task["page_1based"]]
    matches = []
    for b in page["blocks"]:
        if not b.get("bbox"):
            continue
        left, top, right, bottom = b["bbox"]
        if not left <= (x + r) / 2 <= right or not top <= (y + t) / 2 <= bottom:
            continue
        if b["type"] == "equation":
            matches.append(b["content"])
        if b["type"] == "text":
            if task["display_number"] == 9:
                for current, following in zip(b["content"], b["content"][1:], strict=False):
                    if (
                        current["type"] == "text"
                        and current["content"].rstrip().endswith("averaged scaling for")
                        and following["type"] == "equation_inline"
                    ):
                        matches.append(following["content"])
                continue
            matches.extend(s["content"] for s in b["content"] if s["type"] == "equation_inline")
    return matches


def extract(number: int, side: str, choices: list[str]) -> tuple[str | None, str | None]:
    anchor, base = ANCHORS[number]
    found = []
    for equation in choices:
        compact = "".join(equation.split())
        if not re.search(anchor, compact):
            continue
        for hit in re.finditer(base, compact):
            found.append((equation, position(compact[hit.end() :], side)))
    if len(found) > 1:
        raise ValueError(f"Ambiguous case {number}")
    return found[0] if found else (None, None)


def score(out: Path) -> None:
    source = ARCHIVE / "source16"
    reviewed_pack = ARCHIVE / "g16-reviewed"
    live = ARCHIVE / "scripts-live01"
    for name in ("selection.json", "schema.json", "tasks.jsonl"):
        if sha256_file(source / name) != sha256_file(reviewed_pack / name):
            raise ValueError("Pack changed")
    gold = list(map(json.loads, (reviewed_pack / "gold.jsonl").read_bytes().splitlines()))
    votes = {v["stable_id"]: v for v in gold}
    tasks = list(map(json.loads, (source / "tasks.jsonl").read_bytes().splitlines()))
    if len(gold) != len(votes) or set(votes) != {t["stable_id"] for t in tasks}:
        raise ValueError("Incomplete review")
    checks = []
    for number, (task, region) in enumerate(zip(tasks, read_json(source / "selection.json"), strict=True), 1):
        vote = votes[task["stable_id"]]
        if number != task["display_number"] or task["subtask"] != region["side"] or vote["sha256"] != task["sha256"]:
            raise ValueError(number)
        for field, digest in task["image_hashes"].items():
            if sha256_file(reviewed_pack / "images" / Path(task[field]).name) != digest:
                raise ValueError("Stale image")
        row = {
            "number": number,
            "sha256": task["sha256"],
            "page": region["page"],
            "position": region["side"],
            "stable_id": task["stable_id"],
            "status": "unresolved",
        }
        checks.append(row)
        if vote["gold_label"] != 1:
            continue
        answer = reviewed(vote["review_note"], region["side"], region["anchor"])
        folder = live / task["sha256"][:12]
        record = read_json(folder / "result.json")
        if record["sha256"] != task["sha256"] or any(sha256_file(folder / k) != v for k, v in record["hashes"].items()):
            raise ValueError(folder)
        formula, value = extract(number, region["side"], locate(read_json(folder / "middle.json"), task))
        modes = {m: bool(formula and formula in (folder / m).read_text(encoding="utf8")) for m in ("default.md", "full.md")}
        row.update(
            answer=answer,
            observed=value,
            formula=formula,
            present=modes,
            status="match" if value == answer and all(modes.values()) else "error",
        )
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "checks.json", checks)
    metrics = []
    for side in ("upper", "lower"):
        rows = [r for r in checks if r["position"] == side and r["status"] != "unresolved"]
        if rows:
            metrics.append(
                {
                    "protocol": "g16-scripts-v1",
                    "reference_sha256": sha256_file(reviewed_pack / "gold.jsonl"),
                    "metric": side,
                    "split": "dev",
                    "run": out.name,
                    "unit": "matches",
                    "arm": "adaptive",
                    "value": sum(r["status"] == "match" for r in rows),
                    "denominator": len(rows),
                    "evidence": "checks.json",
                }
            )
    (out / "measurements.jsonl").write_bytes(b"".join(json.dumps(m).encode() + b"\n" for m in metrics))


if __name__ == "__main__":
    score(Path(sys.argv[1]))
