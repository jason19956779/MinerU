"""Compare a saved visual experiment against local annotations without loading models."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

Record = dict[str, Any]


def _table_rows(text: str) -> list[list[str]]:
    """Read simple numeric Markdown chart rows, excluding the header and rule."""
    rows = []
    for line in text.splitlines():
        if not line.strip().startswith("|"):
            continue
        cells = [s.strip() for s in line.strip().strip("|").split("|")]
        if len(cells) > 1 and all(re.fullmatch(r"~?-?\d+(?:\.\d+)?(?:s|%)?", s) for s in cells[1:]):
            rows.append(cells)
    return rows


def _chart(text: str, expected: list[list[str]]) -> Record:
    actual = _table_rows(text)
    result = {"rows": len(actual), "expected_rows": len(expected)}
    for key, cols in (("labels", slice(0, 1)), ("values", slice(1, None)), ("pairs", slice(None))):
        target = Counter(tuple(row[cols]) for row in expected)
        found = Counter(tuple(row[cols]) for row in actual)
        result[key] = {
            "hits": (target & found).total(),
            "missing": list((target - found).elements()),
            "extra": list((found - target).elements()),
        }
    return result


def _diagram(text: str, annotation: Record) -> Record:
    """Literal label and selected Mermaid ID checks, not a general graph parser."""
    missing = [label for label in annotation["labels"] if label.casefold() not in text.casefold()]
    edges = re.findall(r"^\s*(\w+)(?:\[[^\]\n]*\])?\s*(?:-->|-\.->)(?:\|[^|]*\|)?\s*(\w+)", text, re.M)
    required = [tuple(edge) for edge in annotation["edges"]]
    return {
        "missing_labels": missing,
        "label_count": len(annotation["labels"]),
        "missing_edges": [edge for edge in required if edge not in edges],
        "edge_count": len(required),
        "self_loops": [a for a, b in edges if a == b],
        "stage_edges": [[a, b] for a, b in edges if a.startswith("Stage")],
    }


def score(folder: Path, annotations: Record) -> Record:
    manifest = json.loads((folder / "manifest.json").read_bytes())
    if annotations["source"] != manifest["source"]:
        raise ValueError("Annotations refer to a different PDF")
    if not manifest["pages"] or len(set(manifest["pages"])) != len(manifest["pages"]):
        raise ValueError("Missing or duplicate input pages")
    results = {}
    for number in manifest["pages"]:
        page = json.loads((folder / f"page-{number}.json").read_bytes())
        if page["page"] != number:
            raise ValueError("Page identity mismatch")
        if not {"local", "vlm"} <= page["layouts"].keys():
            raise ValueError("Both layout sources are required")
        expected = annotations["pages"][str(number)]
        scores = {}
        for name, regions in page["layouts"].items():
            off = page["runs"][name + "-off"]
            on = page["runs"][name + "-on"]
            if off["requests"] or any(b["content"] for b in off["blocks"]):
                raise ValueError("Disabled control performed extraction")
            requested = [r["region"] for r in on["requests"]]
            if len(set(requested)) != len(requested) or any(not 0 <= i < len(regions) for i in requested):
                raise ValueError("Invalid inference request mapping")
            text = "\n".join(b["content"] or "" for b in on["blocks"])
            if text.strip() and not requested:
                raise ValueError("Untraced visual output")
            metrics = _chart(text, expected["rows"]) if "rows" in expected else _diagram(text, expected)
            scores[name] = {
                "requests": requested,
                "status": "no_regions"
                if not regions
                else "skipped"
                if not requested
                else "content"
                if text.strip()
                else "empty",
                "unrequested": sorted(set(range(len(regions))) - set(requested)),
                "seconds": round(on["seconds"], 3),
                "metrics": metrics,
            }
        results[str(number)] = scores
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    annotations = json.loads(args.annotations.read_bytes())
    print(json.dumps({str(folder): score(folder, annotations) for folder in args.folders}, indent=2))


if __name__ == "__main__":
    main()
