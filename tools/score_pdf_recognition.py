"""Score fixed-region runs. Math verdicts are human-readable, result-bound annotations."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

from mineru.backend.analysis.pdf.inline_recognition import normalize_inline_text

Record = dict[str, Any]
TEXT = ("native", "ocr", "vlm_text")
MATH = (*TEXT, "mfr", "vlm_equation")


def visible_text(value: str) -> str:
    """Compare prose with simple inline math wrappers removed, retaining punctuation and case."""

    def unwrap(match: re.Match[str]) -> str:
        return match[1].strip().replace(r"\times", "×").replace(" ×", "×")

    return " ".join(re.sub(r"\\\((.*?)\\\)", unwrap, value).split())


def score_regions(report: Record, review: Record) -> Record:
    if tuple(review["order"]) != MATH:
        raise ValueError("Unexpected review column order")
    counts = defaultdict(Counter)
    failed = defaultdict(list)
    fallback = []
    seen = set()
    for region in report["regions"]:
        name, kind = region["name"], region["kind"]
        if name in seen or kind not in {"text", "inline", "display"}:
            raise ValueError(f"Invalid region {name}")
        for method in TEXT if kind == "text" else MATH:
            if not isinstance(region.get(method), str):
                raise ValueError(f"Missing result for {name} {method}")
        seen.add(name)
        if kind == "text":
            verdicts = {p: visible_text(region[p]) == visible_text(region["reference"]) for p in TEXT}
        else:
            if kind == "inline":
                try:
                    normalize_inline_text(region["vlm_text"])
                except ValueError:
                    fallback.append(name)
            if name in review["unresolved"]:
                continue
            verdicts = dict(zip(MATH, review["math"][name], strict=True))
        for provider, ok in verdicts.items():
            if type(ok) is not bool or (ok and not region[provider].strip()):
                raise ValueError(f"Invalid verdict for {name} {provider}")
            counts[kind][provider] += int(ok)
            if not ok:
                failed[f"{kind}/{provider}"].append(name)
        counts[kind]["total"] += 1
    expected = {r["name"] for r in report["regions"] if r["kind"] != "text"}
    graded = set(review["math"])
    unresolved = set(review["unresolved"])
    if not seen or graded & unresolved or graded | unresolved != expected:
        raise ValueError("Incomplete or conflicting review")
    return {"correct": counts, "failed": failed, "unresolved": review["unresolved"], "inline_fallback": fallback}


def score_table(html: str | None, reference: list[list[str]]) -> Record:
    """Strict positional scoring for simple rectangular tables, including headers."""
    if not reference or not reference[0] or any(len(row) != len(reference[0]) for row in reference):
        raise ValueError("Expected a rectangular reference table")
    total = sum(map(len, reference))
    if not html:
        return {"status": "empty", "total": total, "correct": 0}
    root = ElementTree.fromstring(html)
    if root.tag != "table" or root.findall(".//table") or root.findall(".//*[@colspan]") or root.findall(".//*[@rowspan]"):
        raise ValueError("Only flat tables without spans are supported")
    actual = [
        [" ".join("".join(cell.itertext()).split()) for cell in row if cell.tag in {"td", "th"}] for row in root.iter("tr")
    ]
    if list(map(len, actual)) != list(map(len, reference)):
        return {"status": "shape_mismatch", "widths": list(map(len, actual)), "total": total, "correct": 0}
    errors = [
        (i, j, cell, actual[i][j]) for i, row in enumerate(reference) for j, cell in enumerate(row) if cell != actual[i][j]
    ]
    numeric = [
        (i, j) for i, row in enumerate(reference) for j, value in enumerate(row) if re.fullmatch(r"[-+]?\d+(?:\.\d+)?%?", value)
    ]
    return {
        "status": "compared",
        "total": total,
        "correct": total - len(errors),
        "errors": errors,
        "numeric_total": len(numeric),
        "numeric_correct": sum(reference[i][j] == actual[i][j] for i, j in numeric),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    args = parser.parse_args()
    folder = args.review.parent
    spec = json.loads(args.review.read_bytes())
    outputs = {}
    for item in spec["runs"]:
        data = (folder / item["file"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != item["digest"]:
            raise ValueError("Review refers to different results")
        outputs[item["file"]] = score_regions(json.loads(data), {**spec, **item})
    for path in spec.get("tables", []):
        table = json.loads((folder / path).read_bytes())
        outputs[path] = {method: score_table(table[method], table["reference"]) for method in ("native", "vlm")}
    if not outputs:
        raise ValueError("No runs to score")
    print(json.dumps(outputs, indent=2))


if __name__ == "__main__":
    main()
