"""Replay real native PDF glyphs with saved visual boxes and reconstructed detector rows."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any
from uuid import uuid4
from zipfile import ZipFile

from docvortex.document.pdf import PDFDocument, PDFPageTextGeometry
from docvortex.postprocess.document import model_json_to_middle_json
from docvortex.schema import ModelJson

from mineru.backend.analysis.pdf.text.content import (
    _fill_native_pdf_text_spans,
    _group_page_spans_by_block,
    _lines_to_block_content,
    _split_adjacent_figure_captions,
)
from mineru.backend.analysis.pdf.text.models import _AnalyzeSpan

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT.parent / "DocVortex" / "tools" / "replay_pdf_segmentation.py"
DATA = ROOT / "experiment" / "paperorchestrator"
Record = dict[str, Any]


def _fixture(scifig: bool) -> tuple[Path, int, list[Record], list[float]]:
    name, idx, prefix = ("2026_scifig", 4, "scifig-") if scifig else ("PaperOrchestrator", 14, "")
    (pdf,) = ROOT.glob(name + "*.pdf")
    pages = json.loads((DATA / f"{prefix}before-standard-txt-pages.json").read_bytes())
    blocks = next(p["blocks"] for p in pages if p["page_idx"] == idx)
    visuals = [b for b in blocks if b["type"] in {"image", "chart"}]
    left, right = visuals
    caption = right["content"][-1]["bbox"].copy()
    if not scifig:
        # One numbered legend under two panels. Simulate a single detector region.
        tail = next(b for b in blocks if b["index"] == 6)["bbox"]
        caption[2] = tail[2]
        caption[3] = max(caption[3], tail[3])
    return pdf, idx, [{"type": v["type"], "bbox": v["bbox"]} for v in (left, right)], caption


def _ink(geometry: PDFPageTextGeometry, size: tuple[float, float], caption: list[float]) -> Record:
    w, h = size
    ink = []
    incomplete = False
    for char in geometry.chars:
        if char["char"].isspace():
            continue
        number = char["char_idx"]
        box = geometry.tight_bboxes.get(number)
        x0, y0, x1, y1 = box or char["bbox"]
        if not (caption[0] <= (x0 + x1) / (2 * w) <= caption[2] and caption[1] <= (y0 + y1) / (2 * h) <= caption[3]):
            continue
        if not box or char.get("rotation") or char.get("writing_angle") or char.get("origin") is None:
            incomplete = True
            continue
        ink.append(
            {"id": number, "box": [x0 / w, y0 / h, x1 / w, y1 / h], "baseline": char["origin"][1] / h, "char": char["char"]}
        )
    return {"ink": ink, "incomplete": incomplete}


def _reference() -> list[str]:
    with ZipFile(DATA / "scifig-after-standard-txt.zip") as bundle:
        pages = json.loads(bundle.read("middle_json.json"))["pages"]
    blocks = next(p["blocks"] for p in pages if p["page_idx"] == 4)
    return [
        "".join(s["content"] for s in c["content"])
        for b in blocks
        if b["type"] in {"image", "chart"}
        for c in b["content"]
        if c["type"].endswith("_caption")
    ]


def _extract(
    doc: PDFDocument,
    idx: int,
    geometry: PDFPageTextGeometry,
    boxes: list[list[float]],
    rows: list[list[float]],
    cut: float,
    visuals: list[Record],
) -> list[Record]:
    w, h = doc.page_size(idx)
    c = boxes[2]
    blocks = []
    spans = []
    for visual, box, x0, x1 in zip(visuals, boxes[:2], (c[0], cut), (cut, c[2]), strict=True):
        blocks.extend([{**visual, "bbox": box, "content": ""}, {"type": "caption", "bbox": [x0, c[1], x1, c[3]]}])
        spans.extend(_AnalyzeSpan("text", (x0 * w, y * h, x1 * w, end * h)) for y, end in rows)
    image = doc.render_page(idx, scale=1)
    try:
        filled = _fill_native_pdf_text_spans(doc[idx], spans, image.pil_image, 1, (w, h), page_text_geometry=geometry)
        lines = _group_page_spans_by_block(blocks, filled, (w, h), {"caption"})
        for i in (1, 3):
            blocks[i]["content"] = [{"type": "text", "content": _lines_to_block_content(lines[i], "caption")}]
    finally:
        image.pil_image.close()
    model = ModelJson(
        pages=[blocks],
        page_index_map=[idx],
        metadata={"file_suffix": "pdf", "producer": {"name": "mineru", "version": version("mineru")}},
    )
    projected = model_json_to_middle_json(model).to_dict()["pages"][0]
    return [
        {
            "owner": b["type"],
            "owner_bbox": b["bbox"],
            "bbox": child["bbox"],
            "text": "".join(span["content"] for span in child["content"]),
        }
        for b in projected["blocks"]
        if b["type"] in {"image", "chart"}
        for child in b["content"]
        if child["type"] == b["type"] + "_caption"
    ]


def _run(scifig: bool) -> Record:
    pdf, idx, visuals, caption = _fixture(scifig)
    data = pdf.read_bytes()
    with PDFDocument(data) as doc:
        size = doc.page_size(idx)
        w, h = size
        geometry = doc.get_page_chars_with_geometry(idx)
        source = _ink(geometry, size, caption)
        shifts = [0, -0.02, -0.01, 0.01, 0.02] if scifig else [0, 0.0465]
        cases = []
        for shift in shifts:
            a, b = [v["bbox"].copy() for v in visuals]
            a[2] += shift
            b[0] += shift
            if not scifig and shift:
                # Hard negative. Align the simulated panels with the two text columns.
                a[0], a[3], b[2] = caption[0], b[3], caption[2]
            cases.append({**source, "boxes": [a, b, caption]})
        proc = subprocess.run(
            [sys.executable, "-B", str(TOOL)], input=json.dumps(cases).encode(), stdout=subprocess.PIPE, check=True
        )
        plans = json.loads(proc.stdout)
        records = []
        for shift, case, plan in zip(shifts, cases, plans, strict=True):
            blocks = [{**v, "bbox": box} for v, box in zip(visuals, case["boxes"][:2], strict=True)]
            blocks.append({"type": "caption", "bbox": caption})
            spans = [_AnalyzeSpan("text", (caption[0] * w, y * h, caption[2] * w, end * h)) for y, end in plan["rows"]]
            _split_adjacent_figure_captions(blocks, spans, size, geometry)
            baseline = blocks[1]["bbox"][2] if len(blocks) == 4 else None
            cut = plan["cut"]
            midpoint = (case["boxes"][0][2] + case["boxes"][1][0]) / 2
            records.append(
                {
                    "shift": shift,
                    "baseline": baseline,
                    "boxes": case["boxes"],
                    "proposal": plan,
                    "midpoint_crossings": sum(g["box"][0] < midpoint < g["box"][2] for g in source["ink"]),
                }
            )
            if cut is not None:
                records[-1]["extracted"] = _extract(doc, idx, geometry, case["boxes"], plan["rows"], cut, visuals)
        return {"source_sha256": hashlib.sha256(data).hexdigest(), "page_idx": idx, "cases": records, **source}


def _verify(scifig: Record, shared: Record) -> None:
    reference = _reference()
    if len(reference) != 2 or not reference[0].startswith("Figure 3:") or not reference[1].startswith("Figure 4:"):
        raise ValueError("Expected independent SciFig captions in the saved TXT reference")
    expected = None
    for case in scifig["cases"]:
        proposal = case["proposal"]
        cut = proposal["cut"]
        if cut is None or proposal["labels"] != ["3", "4"]:
            raise ValueError(f"Failed SciFig split for shift {case['shift']}")
        if not case["shift"] and (case["baseline"] is None or abs(case["baseline"] - cut) > 1e-6):
            raise ValueError("Original visual gutter diverged from current TXT splitter")
        if [b["owner"] for b in case["extracted"]] != ["image", "chart"] or [b["text"] for b in case["extracted"]] != reference:
            raise ValueError("Caption extraction differs from saved TXT output")
        if [b["owner_bbox"] for b in case["extracted"]] != case["boxes"][:2]:
            raise ValueError("Wrong visual parent geometry")
        if expected is None:
            expected = proposal["members"]
        if proposal["members"] != expected:
            raise ValueError("Changed glyph membership after visual displacement")
        ids = [g["id"] for g in scifig["ink"]]
        left, right = proposal["members"]
        if sorted(left + right) != sorted(ids) or len(set(ids)) != len(ids):
            raise ValueError("Lost or duplicated native glyph")
        left_ids = set(left)
        if any((g["box"][2] > cut if g["id"] in left_ids else g["box"][0] < cut) for g in scifig["ink"]):
            raise ValueError("Glyph crosses caption boundary")
    for case in shared["cases"]:
        plan = case["proposal"]
        if plan["cut"] is not None or case["baseline"] is not None or plan["reason"] != "no_supported_gap":
            raise ValueError("Single caption under two panels was not preserved")
        if case["shift"] and not any(c["reason"] == "missing_or_ambiguous_label" for c in plan["candidates"]):
            raise ValueError("Negative control did not exercise the second label check")


def main() -> None:
    runs = [_run(True), _run(False)]
    output = DATA.parent / f"pdf-segmentation-{uuid4().hex}.json"
    with output.open("x", encoding="utf8") as stream:
        json.dump({"docvortex": version("docvortex"), "runs": runs}, stream, indent=2, allow_nan=False)
    print(output)
    for run in runs:
        for case in run["cases"]:
            print(run["page_idx"], case["shift"], case["baseline"], case["proposal"]["cut"], case["proposal"]["reason"])
    _verify(*runs)
    print("Verified caption content, source membership, owners and unsplit controls")


if __name__ == "__main__":
    main()
