# Copyright (c) Opendatalab. All rights reserved.
"""Production Hybrid PDF candidate inference (Option A layout rescue, visual guards, caption split)."""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import TYPE_CHECKING, Any

from docvortex.document.pdf import PDFDocument, PDFPageTextGeometry
from docvortex.postprocess.document import model_json_to_middle_json
from docvortex.postprocess.hybrid import plan_caption_split
from docvortex.schema import ModelJson
from loguru import logger
from PIL.Image import Image

from ....model.runtime.execution import local_model_stage
from ....model.vlm.contracts import VlmPredictor
from ....version import __version__ as mineru_version
from .layout_rescue import rescue_borderline_text_blocks
from .text.content import _fill_native_pdf_text_spans, _group_page_spans_by_block, _lines_to_block_content
from .text.models import _AnalyzeSpan
from .window import (
    _finish_pdf_window,
    _inference_options,
    _prepare_pdf_window,
    _prepare_window_result,
    _ProcessingWindow,
)

if TYPE_CHECKING:
    from ....model.runtime.hybrid import HybridLocalModelContext
    from ..contracts import ResolvedParseMode

Record = dict[str, Any]
_LABEL = re.compile(r"\bFig(?:ure)?\.?\s+(\d+[a-z]?)\s*[:|.]\s+", re.IGNORECASE)


def _inline(page: list[Record]) -> str | None:
    """Extract normalized inline LaTeX expression from an isolated equation crop response."""
    if len(page) != 1 or page[0].get("type") != "equation":
        return None
    value = (page[0].get("content") or "").strip()
    if not value.startswith(r"\[") or not value.endswith(r"\]"):
        return None
    body = value[2:-2].strip()
    return r"\(" + body + r"\)" if body and body != "[Non-Text]" else None


def _ink(geometry: PDFPageTextGeometry, size: tuple[float, float], caption: list[float]) -> Record:
    """Collect normalized visible glyph boxes and baselines inside a caption region."""
    w, h = size
    ink: list[Record] = []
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


def _extract(
    doc: PDFDocument,
    idx: int,
    geometry: PDFPageTextGeometry,
    boxes: list[list[float]],
    rows: list[list[float]],
    cut: float,
    visuals: list[Record],
) -> list[Record]:
    """Re-extract two split caption fragments cleanly from native PDF glyphs along a verified cut."""
    w, h = doc.page_size(idx)
    c = boxes[2]
    blocks: list[Record] = []
    spans: list[_AnalyzeSpan] = []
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
        metadata={"file_suffix": "pdf", "producer": {"name": "mineru", "version": mineru_version}},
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


def _segment(document: PDFDocument, index: int, layout: list[Record], blocks: list[Record]) -> list[Record]:
    """Split adjacent multi-figure TXT captions when an ink-free gutter corridor is confirmed."""
    decisions: list[Record] = []
    for i in reversed(range(2, len(layout))):
        a, b, c = layout[i - 2 : i + 1]
        if c["type"] != "caption" or any(v["type"] not in {"image", "chart"} for v in [a, b]):
            continue
        boxes = [v["bbox"] for v in (a, b, c)]
        geometry = document.get_page_chars_with_geometry(index)
        source = _ink(geometry, document.page_size(index), boxes[2])
        proposal = plan_caption_split({**source, "boxes": boxes})
        cut = proposal["cut"]
        decision: Record = {"boxes": boxes, "reason": proposal["reason"], "cut": cut, "applied": False}
        decisions.append(decision)
        if cut is None:
            continue
        # Only retry an intact, still-unsplit plain caption. Never overwrite math or styled spans.
        matches = [
            j
            for j in range(2, len(blocks))
            if [v["bbox"] for v in blocks[j - 2 : j + 1]] == boxes
            and [v["type"] for v in blocks[j - 2 : j + 1]] == [v["type"] for v in (a, b, c)]
        ]
        if len(matches) != 1:
            continue
        j = matches[0]
        caption = blocks[j]
        spans = caption.get("content")
        if (
            not isinstance(spans, list)
            or not spans
            or any(s.get("type") != "text" or set(s) - {"content", "type"} for s in spans)
        ):
            continue
        parts = _extract(document, index, geometry, boxes, proposal["rows"], cut, [a, b])
        if len(parts) != 2 or any(not p["text"].strip() for p in parts):
            continue
        original = "".join(s["content"] for s in spans)
        if sorted("".join(original.split())) != sorted("".join("".join(p["text"].split()) for p in parts)):
            continue
        left, right = [
            {"type": "caption", "bbox": p["bbox"], "content": [{"type": "text", "content": p["text"]}]} for p in parts
        ]
        blocks[j - 1 : j + 1] = [left, blocks[j - 1], right]
        decision["applied"] = True
    return decisions


def _gutter(image: Image, boxes: list[list[float]]) -> float | None:
    """Locate a unique white gutter near the visual boundary below two sibling figures."""
    import numpy as np

    a, b, c = boxes
    if not (
        0 <= b[0] - a[2] <= 0.06
        and abs(a[3] - b[3]) <= 0.025
        and 0 <= c[1] - max(a[3], b[3]) <= 0.03
        and abs(c[0] - a[0]) <= 0.04
        and abs(c[2] - b[2]) <= 0.04
    ):
        return None
    w, h = image.size
    mid = (a[2] + b[0]) / 2
    x0, x1 = round(c[0] * w), round(c[2] * w)
    with image.crop((x0, round(c[1] * h), x1, round(c[3] * h))) as crop, crop.convert("L") as gray:
        ink = np.flatnonzero((np.asarray(gray) < 185).any(axis=0)) + x0
    cuts = [
        float((left + right) / (2 * w))
        for left, right in zip(ink, ink[1:])
        if right - left - 1 >= 0.006 * w and abs((left + right) / (2 * w) - mid) <= 0.035
    ]
    return cuts[0] if len(cuts) == 1 else None


def _ocr_segment(predictor: VlmPredictor, image: Image, blocks: list[Record]) -> list[Record]:
    """Split adjacent multi-figure OCR captions when two distinct Figure labels confirm ownership."""
    decisions: list[Record] = []
    for i in reversed(range(2, len(blocks))):
        a, b, c = blocks[i - 2 : i + 1]
        if c.get("type") != "caption" or any(v.get("type") not in {"image", "chart"} for v in (a, b)) or c.get("angle"):
            continue
        original = c.get("content") or ""
        labels = list(_LABEL.finditer(original))
        if len(labels) != 2 or original[: labels[0].start()].strip() or labels[0][1] == labels[1][1]:
            continue
        boxes = [v["bbox"] for v in (a, b, c)]
        cut = _gutter(image, boxes)
        decision: Record = {"boxes": boxes, "cut": cut, "applied": False}
        decisions.append(decision)
        if cut is None:
            continue
        x, y, r, t = c["bbox"]
        targets = [[x, y, cut, t], [cut, y, r, t]]
        (parts,) = predictor.batch_extract_with_layout(
            [image], [[{"type": "caption", "bbox": box} for box in targets]], image_analysis=False
        )
        if len(parts) != 2 or any(p["type"] != "caption" or p["bbox"] != box for p, box in zip(parts, targets, strict=True)):
            continue
        texts = [(p.get("content") or "").strip() for p in parts]
        decision["crops"] = texts
        expected = [original[: labels[1].start()].strip(), original[labels[1].start() :].strip()]
        if all(
            _LABEL.match(text)
            and _LABEL.findall(text) == [label[1]]
            and SequenceMatcher(None, source, text, autojunk=False).ratio() >= 0.95
            for text, label, source in zip(texts, labels, expected, strict=True)
        ):
            # Keep the original transcription and use the second pass only to verify ownership.
            left, right = [{**c, "bbox": box, "content": text} for box, text in zip(targets, expected, strict=True)]
            blocks[i - 1 : i + 1] = [left, b, right]
            decision["applied"] = True
    return decisions


def _compact_panel_chart(image: Image, block: Record) -> bool:
    """Avoid decoding tiny side-by-side plots with several distinct vertical axes as one data series."""
    import numpy as np

    x0, y0, x1, y1 = block["bbox"]
    box = (x0 * image.width, y0 * image.height, x1 * image.width, y1 * image.height)
    width, height = box[2] - box[0], box[3] - box[1]
    if not (24 <= height <= 200 and width >= 3 * height):
        return False
    crop = np.asarray(image.crop(box).convert("L"))
    band = crop[len(crop) // 6 : 3 * len(crop) // 4]
    lines = np.flatnonzero((band < 215).mean(axis=0) >= 0.9)
    axes = [int(group[0]) for group in np.split(lines, np.flatnonzero(np.diff(lines) > 1) + 1) if 0 < len(group) <= 3]
    # Thin, evenly spaced spines distinguish a row of plots from isolated bars.
    for left, right in zip(axes, axes[1:]):
        step = right - left
        if step >= height * 0.5 and all(any(abs(x - left - n * step) <= step * 0.06 for x in axes) for n in (2, 3)):
            return True
    return False


def _dense_thumbnail(image: Image, block: Record) -> bool:
    """Keep a small text-heavy diagram as pixels when lettering is only a few pixels high."""
    import numpy as np

    x0, y0, x1, y1 = block["bbox"]
    box = (x0 * image.width, y0 * image.height, x1 * image.width, y1 * image.height)
    if not (96 <= box[2] - box[0] <= 320 and 96 <= box[3] - box[1] <= 240):
        return False
    crop = np.asarray(image.crop(box).convert("L"))
    transitions = np.diff(crop < 168, axis=1).mean(axis=1)
    return bool((crop > 235).mean() > 0.6 and (transitions > 0.09).mean() > 0.15)


def _process_single_hybrid_page(
    file_bytes: bytes,
    document: PDFDocument,
    page_idx: int,
    page_count: int,
    *,
    parse_mode: ResolvedParseMode,
    image_analysis: bool,
    hybrid_model: HybridLocalModelContext,
    vlm_predictor: VlmPredictor,
) -> list[Record]:
    """Process one PDF page through the Hybrid candidate extraction, rescue, and segmentation pipeline."""
    window = _ProcessingWindow(page_idx, page_count, page_idx, page_idx)
    with local_model_stage(hybrid_model.device):
        inputs = _prepare_pdf_window(
            file_bytes,
            document,
            window,
            page_count=page_count,
            effort="high",
            parse_mode=parse_mode,
            hybrid_model=hybrid_model,
        )
    try:
        with local_model_stage(hybrid_model.device):
            high_vlm_blocks, accepted_native_tables, rescued_records = rescue_borderline_text_blocks(
                document=document,
                page_idx=page_idx,
                mode=parse_mode,
                pil_image=inputs.images_pil_list[0],
                np_image_rgb=inputs.np_images[0],
                layout_model=hybrid_model.layout_model,
                ocr_model=hybrid_model.ocr_model,
                vl_blocks=inputs.vl_style_layout_blocks[0],
                high_vlm_blocks=inputs.high_vlm_blocks[0],
                accepted_native_tables=inputs.accepted_native_tables[0] if inputs.accepted_native_tables else [],
            )
        inputs.high_vlm_blocks[0] = high_vlm_blocks
        if inputs.accepted_native_tables:
            inputs.accepted_native_tables[0] = accepted_native_tables
        if rescued_records:
            logger.info(
                "Hybrid rescued {} borderline text block(s) on page {} [{}]",
                len(rescued_records),
                page_idx + 1,
                parse_mode,
            )

        options = _inference_options(inputs, "high", parse_mode, image_analysis)
        options["image_analysis"] = image_analysis
        layout_snapshot = [{"type": b["type"], "bbox": b["bbox"]} for b in inputs.high_vlm_blocks[0]]
        # The extractor filters entire types. Never skip a larger sibling of the same type.
        for kind, guard in (("chart", _compact_panel_chart), ("image", _dense_thumbnail)):
            visuals = [b for b in layout_snapshot if b["type"] == kind]
            if image_analysis and visuals and all(guard(inputs.images_pil_list[0], b) for b in visuals):
                options["not_extract_list"] = [*options.get("not_extract_list", []), kind]

        result = vlm_predictor.batch_extract_with_layout(**options)
        if parse_mode == "ocr":
            _ocr_segment(vlm_predictor, inputs.images_pil_list[0], result[0])
        result = _prepare_window_result(inputs, result, effort="high", parse_mode=parse_mode)
        batch = inputs.inline_recognition
        if batch is not None and batch.crops:
            images = batch.images
            responses = vlm_predictor.batch_extract_with_layout(
                images, [[{"type": "equation", "bbox": [0.0, 0.0, 1.0, 1.0]}] for _ in images], image_analysis=False
            )
            inputs.inline_outputs = [_inline(page) for page in responses]
        with local_model_stage(hybrid_model.device):
            pages = _finish_pdf_window(inputs, result, effort="high", parse_mode=parse_mode, hybrid_model=hybrid_model)
        if parse_mode == "txt":
            _segment(document, page_idx, layout_snapshot, pages[0])
        return pages[0]
    finally:
        inputs.close()


def process_hybrid_pdf_pages(
    file_bytes: bytes,
    document: PDFDocument,
    *,
    parse_mode: ResolvedParseMode,
    image_analysis: bool,
    hybrid_model: HybridLocalModelContext,
    vlm_predictor: VlmPredictor,
) -> list[list[Record]]:
    """Run Hybrid candidate inference page-by-page across an open PDFDocument."""
    page_count = document.page_count
    return [
        _process_single_hybrid_page(
            file_bytes,
            document,
            page_idx,
            page_count,
            parse_mode=parse_mode,
            image_analysis=image_analysis,
            hybrid_model=hybrid_model,
            vlm_predictor=vlm_predictor,
        )
        for page_idx in range(page_count)
    ]


__all__ = ["process_hybrid_pdf_pages"]
