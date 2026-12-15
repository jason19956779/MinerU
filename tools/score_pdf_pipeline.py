"""Check the two Experiment F fixtures against their source digests, structure and rendered Markdown."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from docvortex.schema import MiddleJson, ModelJson

from mineru.parser.base import ParseResult
from tools.score_pdf_visuals import _chart

Record = dict[str, Any]
VISUALS = {"image", "chart"}
WRAPS = ("scale-based scores", "Nano Banana Pro (DeepMind, 2026a), and", "improving over PaperBanana", "keeps labels, symbols")


def _text(child: Record) -> str:
    return "".join(s.get("content", "") for s in child["content"])


def _paper(blocks: list[Record], md: str, rows: list[list[str]]) -> Record:
    visuals = [b for b in blocks if b["type"] in VISUALS]
    caps = [(b["index"], i, c) for b in visuals for i, c in enumerate(b["content"]) if c["type"].endswith("_caption")]
    linked = False
    if len(caps) == 2:
        owner, i, left = caps[0]
        right = caps[1][2]
        linked = (
            left["bbox"][2] <= right["bbox"][0]
            and _text(left).startswith("Fig. 6")
            and _text(right).startswith("most time-consuming")
            and right.get("continues_from") == {"page_idx": 14, "block_index": owner, "child_index": i}
        )
    charts = "\n".join(c["content"] for b in visuals for c in b["content"] if c["type"].endswith("_body"))
    return {
        "visuals": len(visuals),
        "linked_pair": linked,
        "rendered_pair": md.count("are the two most time-consuming") == 1,
        "body_separate": bool(re.search(r"\n\n\(31%\), necessitating", md)),
        "chart": _chart(charts, rows),
        "markdown_rows": _chart(md, rows)["pairs"]["hits"],
        "images": md.count("![]("),
    }


def _sci(pages: list[Record], md: str) -> Record:
    visuals = sorted((b for b in pages[0]["blocks"] if b["type"] in VISUALS), key=lambda b: b["bbox"][0])
    captions = [[_text(c) for c in b["content"] if c["type"].endswith("_caption")] for b in visuals]
    separate = len(captions) == 2 and all(
        len(group) == 1 and re.findall(r"Figure (\d+):", group[0]) == [str(i)] for i, group in enumerate(captions, 3)
    )
    tables = [b for b in pages[2]["blocks"] if b["type"] == "table"]
    table4 = [b for b in tables if any(c["type"] == "table_caption" and _text(c).startswith("Table 4:") for c in b["content"])]
    prose = re.sub(r"<table>.*?</table>", "", md, flags=re.S)
    tags = re.findall(r"\\tag\s*\{(\d+)\}", md)
    return {
        "captions": captions,
        "separate_owners": separate,
        "images": md.count("![]("),
        "separate_markdown": all(len(re.findall(rf"(?m)^Figure {i}:", md)) == 1 for i in (3, 4)),
        "wraps": [s in prose for s in WRAPS],
        "table4": len(table4) == 1 and table4[0] is tables[-1],
        "tags": tags,
        "rho": bool(re.search(r"\$\\rho\s*=\s*0\.05\s*\$", md)),
        "rho_tex": bool(re.search(r"\$\\rho\s*=\s*0\s*\.\s*0\s*5\s*\$", md)),
        "prose": [
            s in prose
            for s in ("pixels that differ sufficiently from the background:", "where CR is the standard WCAG contrast ratio.")
        ],
        "gap_join": bool(next(b for b in pages[-1]["blocks"] if b["type"] == "text").get("continues_prev")),
    }


def score(roots: list[Path]) -> Record:
    annotations = json.loads(Path("experiment/paperorchestrator/visual-annotations.json").read_bytes())
    regions = json.loads(Path("experiment/recognition-regions.json").read_bytes())
    sci = next(d for d in regions["documents"] if d["page"] == 21)
    fixtures = {"paper": (annotations["source"], [15]), "sci": (sci["sha256"], [5, 6, 7, 21])}
    result = {}
    versions = None
    for method in ("standard", "advanced", "candidate"):
        for mode in ("txt", "ocr"):
            name = f"{method}-{mode}"
            entry = {"seconds": 0.0, "peak_bytes": 0}
            for key, (digest, numbers) in fixtures.items():
                folder = next((r / f"{key}-{name}" for r in roots if (r / f"{key}-{name}").exists()), None)
                if not folder:
                    raise ValueError(f"Missing {key}-{name}")
                trace = json.loads((folder / "trace.json").read_bytes())
                versions = versions or trace["versions"]
                if (trace["sha256"], trace["pages"], trace["method"], trace["mode"], trace["versions"]) != (
                    digest,
                    numbers,
                    method,
                    mode,
                    versions,
                ):
                    raise ValueError(f"Unexpected inputs or versions in {folder}")
                model = ModelJson.model_validate_json((folder / "model.json").read_bytes())
                middle = MiddleJson.model_validate_json((folder / "middle.json").read_bytes())
                pages = middle.to_dict()["pages"]
                if model.page_index_map != [n - 1 for n in numbers]:
                    raise ValueError(f"Wrong model page mapping in {folder}")
                if [p["page_idx"] + 1 for p in pages] != numbers or [p["page"] for p in trace["windows"]] != numbers:
                    raise ValueError(f"Wrong pages in {folder}")
                md = (folder / "markdown.md").read_text(encoding="utf8")
                if ParseResult(middle).markdown().splitlines() != md.splitlines():
                    raise ValueError(f"Saved Markdown differs from replay in {folder}")
                entry["seconds"] += trace["seconds"]
                entry["peak_bytes"] = max(entry["peak_bytes"], trace["peak_working_set_bytes"])
                entry[key] = (
                    _sci(pages, md) if key == "sci" else _paper(pages[0]["blocks"], md, annotations["pages"]["15"]["rows"])
                )
                entry[key]["folder"] = str(folder)
            result[name] = entry
    return {"versions": versions, "results": result}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path, help="First existing directory per condition wins")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = score(args.roots)
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)
    for name, r in result["results"].items():
        print(
            name,
            round(r["seconds"], 1),
            round(r["peak_bytes"] / 2**20),
            r["paper"]["linked_pair"],
            r["paper"]["chart"]["pairs"]["hits"],
            r["sci"]["separate_owners"],
            sum(r["sci"]["wraps"]),
            len(r["sci"]["tags"]),
        )


if __name__ == "__main__":
    main()
