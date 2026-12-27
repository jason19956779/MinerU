# Copyright (c) Opendatalab. All rights reserved.
"""Production Hybrid PDF candidate inference (Option A layout rescue, visual guards, caption split)."""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from difflib import SequenceMatcher
from typing import TYPE_CHECKING, Any

from docvortex.document.pdf import PDFDocument, PDFPageTextGeometry
from docvortex.document.pdf.layout import plan_caption_split
from docvortex.geometry import normalize_bbox
from loguru import logger
from PIL.Image import Image

from ....model.runtime.execution import local_model_stage
from ....model.runtime.memory import trim_process_heap
from ....model.vlm.contracts import VlmPredictor
from ....types import BlockType
from ....utils.async_utils import drain_future, run_sync
from ....utils.timing import stage_timer
from .corrupt_txt_escalation import (
    aio_escalate_corrupt_txt_blocks,
    corrupt_txt_vlm_escalation_enabled,
    escalate_corrupt_txt_blocks,
)
from .dual_tier_ocr import (
    BlockKey,
    FootnoteProbe,
    apply_fast_ocr_priority,
    footnote_images,
    restore_fast_ocr_blocks,
    restore_footnote_markers,
)
from .equation_retry import (
    _join_chars_geometrically,
    aio_retry_suspicious_equation_limits,
    equation_oracle_v2_enabled,
    extract_clean_native_equation_invariants,
    retry_suspicious_equation_limits,
)
from .inline_recognition import (
    crop_has_high_risk_native_chars,
    despace_unimernet_latex,
    exp_inline_mode,
    is_high_risk_inline_output,
    is_high_risk_inline_output_v2,
    normalize_inline_text_strict,
    repair_spaced_inline_macros,
    wrap_despaced_inline_v2,
)
from .table_retry import _extract_normalized_numbers, aio_retry_suspicious_tables, retry_suspicious_tables
from .images import get_document_render_session
from .layout_rescue import rescue_borderline_text_blocks
from .text.content import _fill_native_pdf_text_spans, _group_page_spans_by_block, _lines_to_block_content
from .text.models import _AnalyzeSpan
from .window import (
    _WindowInputs,
    _build_processing_windows,
    _finish_locked_window,
    _finish_pdf_window,
    _inference_options,
    _log_processing_window_plan,
    _prepare_pdf_window,
    _prepare_window_result,
    _ProcessingWindow,
    _run_window_prepare,
)

if TYPE_CHECKING:
    from ....model.runtime.hybrid import HybridLocalModelContext
    from ..contracts import ResolvedParseMode

Record = dict[str, Any]
_LABEL = re.compile(r"\bFig(?:ure)?\.?\s+(\d+[a-z]?)\s*[:|.]\s+", re.IGNORECASE)
_HYPHEN_CHARS = frozenset("-\u2010\u2011\u00ad")


def _ink(geometry: PDFPageTextGeometry, size: tuple[float, float], caption: list[float]) -> Record:
    """收集图注区域内归一化的可见字形框与基线位置。"""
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
    """沿已验证切分线从原生 PDF 字形中重新提取两段图注。"""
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
    pieces: list[Record] = []
    for vis_idx, cap_idx in ((0, 1), (2, 3)):
        text = "".join(span["content"] for span in blocks[cap_idx]["content"])
        if text:
            pieces.append(
                {
                    "owner": blocks[vis_idx]["type"],
                    "owner_bbox": blocks[vis_idx]["bbox"],
                    "bbox": blocks[cap_idx]["bbox"],
                    "text": text,
                }
            )
    return pieces


def _segment(
    document: PDFDocument,
    index: int,
    layout: list[Record],
    blocks: list[Record],
    *,
    geometry: PDFPageTextGeometry | None = None,
) -> list[Record]:
    """在确认存在无墨迹间隔走廊时拆分相邻多图 TXT 图注。"""
    decisions: list[Record] = []
    cached_geometry = geometry
    for i in reversed(range(2, len(layout))):
        a, b, c = layout[i - 2 : i + 1]
        if c["type"] != "caption" or any(v["type"] not in {"image", "chart"} for v in [a, b]):
            continue
        boxes = [v["bbox"] for v in (a, b, c)]
        if cached_geometry is None:
            cached_geometry = document.get_page_chars_with_geometry(index)
        source = _ink(cached_geometry, document.page_size(index), boxes[2])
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
            or any(
                s.get("type") != "text" or any(k not in {"content", "type", "styles"} for k in s) or bool(s.get("styles"))
                for s in spans
            )
        ):
            continue
        parts = _extract(document, index, cached_geometry, boxes, proposal["rows"], cut, [a, b])
        if len(parts) != 2 or any(not p["text"].strip() for p in parts):
            continue
        original = "".join(s["content"] for s in spans)
        orig_ns = "".join(original.split())
        parts_ns = "".join("".join(p["text"].split()) for p in parts)
        if (
            sorted(ch for ch in orig_ns if ch not in _HYPHEN_CHARS) != sorted(ch for ch in parts_ns if ch not in _HYPHEN_CHARS)
            or abs(sum(ch in _HYPHEN_CHARS for ch in orig_ns) - sum(ch in _HYPHEN_CHARS for ch in parts_ns))
            > len(proposal["rows"])
        ):
            continue
        left, right = [
            {"type": "caption", "bbox": p["bbox"], "content": [{"type": "text", "content": p["text"]}]} for p in parts
        ]
        blocks[j - 1 : j + 1] = [left, blocks[j - 1], right]
        decision["applied"] = True
    return decisions


def _gutter(image: Image, boxes: list[list[float]]) -> float | None:
    """在两张并排图片下方的图注区域内定位唯一空白间隔走廊。"""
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


def _ocr_note_number(text: str) -> int | None:
    """从 OCR 或 VLM 输出文本中识别显式数字脚注编号。"""
    marker = re.match(r"^(?:\\\(\s*\^\{([1-9][0-9]{0,2})\}\s*\\\)|([1-9][0-9]{0,2}))\s+", text)
    return int(marker[1] or marker[2]) if marker else None


def _correct_ocr_note_order(blocks: list[Record]) -> None:
    """当单条编号脚注跨栏时修正按行优先的布局排序结果。"""
    for i in range(len(blocks) - 2):
        tail, lead, following = blocks[i : i + 3]
        if any(b.get("type") != BlockType.PAGE_FOOTNOTE or b.get("angle") for b in (tail, lead, following)):
            continue
        rest, start, next_note = (str(b.get("content") or "").strip() for b in (tail, lead, following))
        number = _ocr_note_number(start)
        if number is None or _ocr_note_number(next_note) != number + 1:
            continue
        # Require an unfinished left-column sentence and an unmarked lowercase continuation.
        if not re.match(r"[a-z]{2}", rest) or not start[-1:].isalpha():
            continue
        right, left, below = (normalize_bbox(b.get("bbox")) for b in (tail, lead, following))
        if not left or not right or not below:
            continue
        if (
            left[2] < min(right[0], below[0])
            and right[1] < left[1] < right[3] + 0.02
            and abs(right[0] - below[0]) < 0.02
            and abs(right[3] - below[1]) < 0.02
            and abs(left[3] - below[3]) < 0.02
        ):
            blocks[i], blocks[i + 1] = lead, tail


def _ocr_segment(predictor: VlmPredictor, image: Image, blocks: list[Record]) -> list[Record]:
    """在 OCR 模式下修正布局顺序，并拆分已由双图号验证的相邻图注。"""
    _correct_ocr_note_order(blocks)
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


async def _aio_ocr_segment(predictor: VlmPredictor, image: Image, blocks: list[Record]) -> list[Record]:
    """_ocr_segment 的异步实现，使用 aio_batch_extract_with_layout 避免同步阻塞。"""
    await run_sync(_correct_ocr_note_order, blocks)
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
        cut = await run_sync(_gutter, image, boxes)
        decision: Record = {"boxes": boxes, "cut": cut, "applied": False}
        decisions.append(decision)
        if cut is None:
            continue
        x, y, r, t = c["bbox"]
        targets = [[x, y, cut, t], [cut, y, r, t]]
        (parts,) = await predictor.aio_batch_extract_with_layout(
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
            left, right = [{**c, "bbox": box, "content": text} for box, text in zip(targets, expected, strict=True)]
            blocks[i - 1 : i + 1] = [left, b, right]
            decision["applied"] = True
    return decisions


def _compact_panel_chart(image: Image, block: Record) -> bool:
    """避免将带多条竖直坐标轴的紧凑并排子图误解码为单条数据序列。"""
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
    """字高极小且文字密集的缩略图示保留像素原图而不送入视觉解析。"""
    import numpy as np

    x0, y0, x1, y1 = block["bbox"]
    box = (x0 * image.width, y0 * image.height, x1 * image.width, y1 * image.height)
    if not (96 <= box[2] - box[0] <= 320 and 96 <= box[3] - box[1] <= 240):
        return False
    crop = np.asarray(image.crop(box).convert("L"))
    transitions = np.diff(crop < 168, axis=1).mean(axis=1)
    return bool((crop > 235).mean() > 0.6 and (transitions > 0.09).mean() > 0.15)


def _is_guarded_visual_block(image: Image, block: Record) -> bool:
    """判断视觉块是否应跳过 VLM 图表/图片解析。"""
    kind = block.get("type")
    if kind == "chart":
        return _compact_panel_chart(image, block)
    if kind == "image":
        return _dense_thumbnail(image, block)
    return False


def _split_guarded_visual_blocks(
    image: Image,
    blocks: list[Record],
) -> tuple[list[Record], list[tuple[int, Record]]]:
    """将页块划分为送入 VLM 的活跃块和保留原位的受保护视觉块。"""
    active_blocks: list[Record] = []
    withheld: list[tuple[int, Record]] = []
    for idx, block in enumerate(blocks):
        if _is_guarded_visual_block(image, block):
            withheld.append((idx, block))
        else:
            active_blocks.append(block)
    return active_blocks, withheld


def _restore_guarded_visual_blocks(
    extracted_blocks: list[Record],
    withheld: list[tuple[int, Record]],
) -> list[Record]:
    """将受保护的视觉块以 content=None 按原始索引插回结果。"""
    restored = list(extracted_blocks)
    for orig_idx, block in sorted(withheld, key=lambda item: item[0]):
        restored.insert(min(orig_idx, len(restored)), {**block, "content": None})
    return restored


def _configured_hybrid_window_size(default: int = 8) -> int:
    """从环境变量解析 Hybrid 多页窗口大小，非法值回退默认正整数。"""
    raw_value = os.getenv("MINERU_HYBRID_WINDOW_SIZE") or os.getenv("MINERU_PROCESSING_WINDOW_SIZE")
    if raw_value is None:
        return default
    try:
        return max(1, int(raw_value))
    except ValueError:
        logger.warning(f"Invalid MINERU_HYBRID_WINDOW_SIZE value: {raw_value}, use default {default}")
        return default


def _apply_window_layout_rescue(
    document: PDFDocument,
    window: _ProcessingWindow,
    inputs: _WindowInputs,
    *,
    parse_mode: ResolvedParseMode,
    hybrid_model: HybridLocalModelContext,
) -> None:
    """在已准备窗口上复用缓存版面预测与字符执行边界 text 块召回。"""
    raw_preds_list = getattr(inputs, "raw_layout_preds", None)
    geoms = getattr(inputs, "page_text_geometries", None)
    snapshots = getattr(inputs, "page_snapshots", None)
    win_pages = getattr(inputs, "window_pages", ())
    for local_idx in range(len(inputs.images_pil_list)):
        page_idx = window.start + local_idx
        raw_preds = (
            raw_preds_list[local_idx]
            if raw_preds_list is not None and local_idx < len(raw_preds_list)
            else None
        )
        geom = geoms[local_idx] if geoms is not None and local_idx < len(geoms) else None
        if geom is None and snapshots is not None and local_idx < len(snapshots):
            snap = snapshots[local_idx]
            if snap is not None and getattr(snap, "table_geometry", None) is not None:
                geom = snap.table_geometry
        cached_chars = geom.chars if geom is not None else None
        cached_size = (
            tuple(float(v) for v in win_pages[local_idx].size)
            if geom is not None and local_idx < len(win_pages)
            else None
        )
        high_vlm_blocks, accepted_native_tables, rescued_records = rescue_borderline_text_blocks(
            document=document,
            page_idx=page_idx,
            mode=parse_mode,
            pil_image=inputs.images_pil_list[local_idx],
            np_image_rgb=inputs.np_images[local_idx],
            layout_model=hybrid_model.layout_model,
            ocr_model=hybrid_model.ocr_model,
            vl_blocks=inputs.vl_style_layout_blocks[local_idx],
            high_vlm_blocks=inputs.high_vlm_blocks[local_idx],
            accepted_native_tables=(
                inputs.accepted_native_tables[local_idx] if inputs.accepted_native_tables else []
            ),
            raw_preds=raw_preds,
            page_chars=cached_chars,
            page_size=cached_size,
        )
        inputs.high_vlm_blocks[local_idx] = high_vlm_blocks
        if inputs.accepted_native_tables:
            inputs.accepted_native_tables[local_idx] = accepted_native_tables
        if rescued_records:
            logger.info(
                "Hybrid rescued {} borderline text block(s) on page {} [{}]",
                len(rescued_records),
                page_idx + 1,
                parse_mode,
            )


def _prepare_window_vlm_dispatch(
    inputs: _WindowInputs,
    *,
    parse_mode: ResolvedParseMode,
    image_analysis: bool,
) -> tuple[
    list[tuple[list[int], dict[str, Any]]],
    list[list[Record]],
    list[list[tuple[int, Record]]],
]:
    """将窗口页面划分为共享批量 VLM 调度与全受保护单页调用。"""
    layout_snapshots = [
        [{"type": b["type"], "bbox": b["bbox"]} for b in blocks] for blocks in inputs.high_vlm_blocks
    ]
    n_pages = len(inputs.images_pil_list)
    withheld_by_page: list[list[tuple[int, Record]]] = [[] for _ in range(n_pages)]
    base_options = _inference_options(inputs, "high", parse_mode, image_analysis)
    base_options["image_analysis"] = image_analysis

    shared_indices: list[int] = []
    shared_images: list[Image] = []
    shared_blocks: list[list[Record]] = []
    solo_calls: list[tuple[list[int], dict[str, Any]]] = []

    for local_idx in range(n_pages):
        blocks = inputs.high_vlm_blocks[local_idx]
        if image_analysis:
            active_blocks, withheld = _split_guarded_visual_blocks(inputs.images_pil_list[local_idx], blocks)
            if withheld and not active_blocks:
                # Every block on this page was guarded; keep type-level filtering isolated to this page.
                existing_skip = list(base_options.get("not_extract_list", []))
                for _, blk in withheld:
                    kind = blk["type"]
                    if kind not in existing_skip:
                        existing_skip.append(kind)
                solo_opts: dict[str, Any] = {
                    "images": [inputs.images_pil_list[local_idx]],
                    "blocks_list": [blocks],
                    "image_analysis": image_analysis,
                    "not_extract_list": existing_skip,
                }
                solo_calls.append(([local_idx], solo_opts))
                continue
            if withheld:
                withheld_by_page[local_idx] = withheld
                blocks = active_blocks
        if not blocks and parse_mode == "ocr":
            continue
        shared_indices.append(local_idx)
        shared_images.append(inputs.images_pil_list[local_idx])
        shared_blocks.append(blocks)

    dispatch_plan: list[tuple[list[int], dict[str, Any]]] = []
    if shared_indices:
        shared_opts: dict[str, Any] = {
            "images": shared_images,
            "blocks_list": shared_blocks,
            "image_analysis": image_analysis,
        }
        if "not_extract_list" in base_options:
            shared_opts["not_extract_list"] = base_options["not_extract_list"]
        dispatch_plan.append((shared_indices, shared_opts))
    dispatch_plan.extend(solo_calls)
    return dispatch_plan, layout_snapshots, withheld_by_page


def _finalize_hybrid_window_post_vlm(
    document: PDFDocument,
    window: _ProcessingWindow,
    inputs: _WindowInputs,
    pages: list[list[Record]],
    layout_snapshots: list[list[Record]],
    *,
    parse_mode: ResolvedParseMode,
) -> list[list[Record]]:
    """复用窗口缓存文本几何执行 TXT 相邻图注拆分。"""
    if parse_mode == "txt":
        geoms = getattr(inputs, "page_text_geometries", None)
        for local_idx in range(len(pages)):
            geom = geoms[local_idx] if geoms is not None and local_idx < len(geoms) else None
            _segment(document, window.start + local_idx, layout_snapshots[local_idx], pages[local_idx], geometry=geom)
    return pages


def _collect_inline_native_char_lists(
    document: PDFDocument,
    window_start: int,
    batch: Any,
    page_sizes: list[tuple[int, int]],
    *,
    page_text_geometries: Any = None,
) -> list[list[dict[str, Any]]]:
    """收集每个行内公式裁剪框内的可见原生 PDF 字符字典列表。"""
    char_lists: list[list[dict[str, Any]]] = []
    char_cache: dict[int, tuple[float, float, list[dict[str, Any]]]] = {}
    for crop in batch.crops:
        if not hasattr(crop, "page_index") or not hasattr(crop, "bbox"):
            char_lists.append([])
            continue
        pidx = window_start + crop.page_index
        if pidx not in char_cache:
            geom = (
                page_text_geometries[crop.page_index]
                if page_text_geometries is not None and crop.page_index < len(page_text_geometries)
                else None
            )
            page = document[pidx]
            cached = getattr(geom, "chars", None) if geom is not None else None
            resolved_chars = list(cached) if cached is not None else page.get_chars()
            char_cache[pidx] = (float(page.size[0]), float(page.size[1]), resolved_chars)
        pw, ph, chars = char_cache[pidx]
        iw, ih = page_sizes[crop.page_index]
        formula = batch.formulas[crop.page_index][crop.formula_index]
        bbox = formula.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4 or iw <= 0 or ih <= 0 or pw <= 0 or ph <= 0:
            char_lists.append([])
            continue
        x0, y0, x1, y1 = float(bbox[0]) / iw, float(bbox[1]) / ih, float(bbox[2]) / iw, float(bbox[3]) / ih
        selected: list[dict[str, Any]] = []
        for ch_info in chars:
            if ch_info.get("text_render_mode") in (3, 7) or ch_info.get("text_is_visible") is False:
                continue
            rb = ch_info.get("bbox")
            if hasattr(rb, "bbox"):
                rb = rb.bbox
            if not isinstance(rb, (list, tuple)) or len(rb) != 4:
                continue
            cx = ((float(rb[0]) + float(rb[2])) / 2.0) / pw
            cy = ((float(rb[1]) + float(rb[3])) / 2.0) / ph
            if x0 <= cx <= x1 and y0 <= cy <= y1:
                selected.append(ch_info)
        char_lists.append(selected)
    return char_lists


def _collect_inline_native_texts(
    document: PDFDocument,
    window_start: int,
    batch: Any,
    page_sizes: list[tuple[int, int]],
    *,
    page_text_geometries: Any = None,
) -> list[str]:
    """按几何间距收集每个行内公式裁剪框内的可见原生 PDF 文本。"""
    char_lists = _collect_inline_native_char_lists(
        document, window_start, batch, page_sizes, page_text_geometries=page_text_geometries
    )
    return [_join_chars_geometrically(cl) for cl in char_lists]


def _inline_oracle_vetos_replacement(old: Any, cand: str, crop_chars: list[dict[str, Any]]) -> bool:
    """在启用 EquationOracle v2 时否决丢失已验证原生不变量的行内替换。"""
    if not isinstance(old, str):
        return False
    try:
        normalize_inline_text_strict(old)
    except ValueError:
        return False
    invariants = extract_clean_native_equation_invariants(crop_chars)
    if invariants is None or sum(invariants["nums"].values()) < 1:
        return False
    nat_nums = invariants["nums"]
    old_matched = sum((nat_nums & _extract_normalized_numbers(old)).values())
    cand_matched = sum((nat_nums & _extract_normalized_numbers(cand)).values())
    return cand_matched < old_matched


def _extract_equation_inline_sync(vlm_predictor: VlmPredictor, images: list[Image]) -> list[str]:
    """同步调用 VLM 行内公式提取接口批量识别裁剪图。"""
    if not images:
        return []
    blocks = [[{"type": "equation", "bbox": [0.0, 0.0, 1.0, 1.0]}] for _ in images]
    res = vlm_predictor.batch_extract_with_layout(images=images, blocks_list=blocks, image_analysis=False)
    return [
        "\n".join(str(b.get("content") or "") for b in page_res if isinstance(b, dict) and b.get("type") == "equation")
        for page_res in res
    ]


async def _extract_equation_inline_async(vlm_predictor: VlmPredictor, images: list[Image]) -> list[str]:
    """异步调用 VLM 行内公式提取接口批量识别裁剪图。"""
    if not images:
        return []
    blocks = [[{"type": "equation", "bbox": [0.0, 0.0, 1.0, 1.0]}] for _ in images]
    res = await vlm_predictor.aio_batch_extract_with_layout(images=images, blocks_list=blocks, image_analysis=False)
    return [
        "\n".join(str(b.get("content") or "") for b in page_res if isinstance(b, dict) and b.get("type") == "equation")
        for page_res in res
    ]


def _wrap_despaced_inline(raw: str) -> str:
    """去除 UniMERNet 空格并将结果包裹为行内数学分隔符。"""
    cleaned = despace_unimernet_latex(raw)
    return rf"\({cleaned}\)" if cleaned else ""


def _recognize_inline_sync(
    document: PDFDocument,
    window: _ProcessingWindow,
    inputs: _WindowInputs,
    vlm_predictor: VlmPredictor,
    *,
    parse_mode: ResolvedParseMode,
) -> list[Any]:
    """同步执行 Hybrid 行内公式批量识别与高风险路由重试。"""
    batch = inputs.inline_recognition
    mode = exp_inline_mode()
    if mode == "arm_b":
        eq_outs = _extract_equation_inline_sync(vlm_predictor, batch.images)
        wrapped = [_wrap_despaced_inline(o) for o in eq_outs]
        logger.info("exp.inline_mode mode=arm_b total={}", len(batch.crops))
        return wrapped
    outputs: list[Any] = list(vlm_predictor.batch_recognize_text(batch.images))
    if mode in {"arm_c", "arm_c_v2"}:
        if mode == "arm_c_v2":
            outputs = [repair_spaced_inline_macros(out) if isinstance(out, str) else out for out in outputs]
        native_char_lists = (
            _collect_inline_native_char_lists(
                document,
                window.start,
                batch,
                [im.size for im in inputs.images_pil_list],
                page_text_geometries=getattr(inputs, "page_text_geometries", None),
            )
            if parse_mode == "txt"
            else [[] for _ in batch.crops]
        )
        native_texts = [_join_chars_geometrically(cl) for cl in native_char_lists]
        route_idx = [
            i
            for i, (out, nat) in enumerate(zip(outputs, native_texts))
            if (
                is_high_risk_inline_output_v2(out, nat)
                if mode == "arm_c_v2"
                else (crop_has_high_risk_native_chars(nat) or is_high_risk_inline_output(out))
            )
        ]
        eq_accepted = 0
        wrapper = wrap_despaced_inline_v2 if mode == "arm_c_v2" else _wrap_despaced_inline
        use_oracle_v2 = equation_oracle_v2_enabled() and parse_mode == "txt"
        if route_idx:
            eq_outs = _extract_equation_inline_sync(vlm_predictor, [batch.images[i] for i in route_idx])
            for idx, raw_eq in zip(route_idx, eq_outs, strict=True):
                cand = wrapper(raw_eq)
                try:
                    normalize_inline_text_strict(cand)
                except ValueError:
                    continue
                if use_oracle_v2 and _inline_oracle_vetos_replacement(outputs[idx], cand, native_char_lists[idx]):
                    continue
                outputs[idx] = cand
                eq_accepted += 1
        logger.info(
            "exp.inline_mode mode={} total={} eq_routed={} eq_accepted={}",
            mode,
            len(batch.crops),
            len(route_idx),
            eq_accepted,
        )
    return outputs


async def _recognize_inline_async(
    document: PDFDocument,
    window: _ProcessingWindow,
    inputs: _WindowInputs,
    vlm_predictor: VlmPredictor,
    *,
    parse_mode: ResolvedParseMode,
) -> list[Any]:
    """异步执行 Hybrid 行内公式批量识别与高风险路由重试。"""
    batch = inputs.inline_recognition
    mode = exp_inline_mode()
    if mode == "arm_b":
        eq_outs = await _extract_equation_inline_async(vlm_predictor, batch.images)
        wrapped = [_wrap_despaced_inline(o) for o in eq_outs]
        logger.info("exp.inline_mode mode=arm_b total={}", len(batch.crops))
        return wrapped
    outputs: list[Any] = list(await vlm_predictor.aio_batch_recognize_text(batch.images))
    if mode in {"arm_c", "arm_c_v2"}:
        if mode == "arm_c_v2":
            outputs = [repair_spaced_inline_macros(out) if isinstance(out, str) else out for out in outputs]
        native_char_lists = (
            await run_sync(
                lambda: _collect_inline_native_char_lists(
                    document,
                    window.start,
                    batch,
                    [im.size for im in inputs.images_pil_list],
                    page_text_geometries=getattr(inputs, "page_text_geometries", None),
                )
            )
            if parse_mode == "txt"
            else [[] for _ in batch.crops]
        )
        native_texts = [_join_chars_geometrically(cl) for cl in native_char_lists]
        route_idx = [
            i
            for i, (out, nat) in enumerate(zip(outputs, native_texts))
            if (
                is_high_risk_inline_output_v2(out, nat)
                if mode == "arm_c_v2"
                else (crop_has_high_risk_native_chars(nat) or is_high_risk_inline_output(out))
            )
        ]
        eq_accepted = 0
        wrapper = wrap_despaced_inline_v2 if mode == "arm_c_v2" else _wrap_despaced_inline
        use_oracle_v2 = equation_oracle_v2_enabled() and parse_mode == "txt"
        if route_idx:
            eq_outs = await _extract_equation_inline_async(vlm_predictor, [batch.images[i] for i in route_idx])
            for idx, raw_eq in zip(route_idx, eq_outs, strict=True):
                cand = wrapper(raw_eq)
                try:
                    normalize_inline_text_strict(cand)
                except ValueError:
                    continue
                if use_oracle_v2 and _inline_oracle_vetos_replacement(outputs[idx], cand, native_char_lists[idx]):
                    continue
                outputs[idx] = cand
                eq_accepted += 1
        logger.info(
            "exp.inline_mode mode={} total={} eq_routed={} eq_accepted={}",
            mode,
            len(batch.crops),
            len(route_idx),
            eq_accepted,
        )
    return outputs


def _process_hybrid_window(
    file_bytes: bytes,
    document: PDFDocument,
    window: _ProcessingWindow,
    page_count: int,
    *,
    parse_mode: ResolvedParseMode,
    image_analysis: bool,
    hybrid_model: HybridLocalModelContext,
    vlm_predictor: VlmPredictor,
    layout_batch_size: int | None = None,
) -> list[list[Record]]:
    """使用缓存版面预测与批量 VLM 调度处理多页 Hybrid 窗口。"""
    with local_model_stage(hybrid_model.device):
        inputs = _prepare_pdf_window(
            file_bytes,
            document,
            window,
            page_count=page_count,
            effort="high",
            parse_mode=parse_mode,
            hybrid_model=hybrid_model,
            capture_raw_layout_preds=True,
            layout_batch_size=layout_batch_size,
        )
    try:
        accepted_fast_ocr: list[list[dict[str, Any]]] | None = None
        probes: list[FootnoteProbe] = []
        cached_ocr_det_by_page: list[list[dict[str, Any]]] | None = None
        cached_ocr_block_keys_by_page: list[set[BlockKey]] | None = None
        with local_model_stage(hybrid_model.device):
            _apply_window_layout_rescue(document, window, inputs, parse_mode=parse_mode, hybrid_model=hybrid_model)
            if parse_mode == "ocr":
                (
                    inputs.high_vlm_blocks,
                    accepted_fast_ocr,
                    cached_ocr_det_by_page,
                    cached_ocr_block_keys_by_page,
                ) = apply_fast_ocr_priority(
                    inputs.high_vlm_blocks,
                    inputs.images_layout_res,
                    inputs.np_images,
                    hybrid_model,
                    footnote_probes=probes,
                )

        dispatch_plan, layout_snapshots, withheld_by_page = _prepare_window_vlm_dispatch(
            inputs, parse_mode=parse_mode, image_analysis=image_analysis
        )
        result: list[Any] = [[] for _ in range(len(inputs.images_pil_list))]
        if dispatch_plan:
            with stage_timer("pdf.vlm"):
                for page_indices, call_opts in dispatch_plan:
                    batch_out = vlm_predictor.batch_extract_with_layout(**call_opts)
                    retry_suspicious_equation_limits(
                        file_bytes,
                        window.start,
                        page_indices,
                        batch_out,
                        inputs.images_pil_list,
                        vlm_predictor,
                        parse_mode=parse_mode,
                        page_text_geometries=getattr(inputs, "page_text_geometries", None),
                    )
                    retry_suspicious_tables(
                        file_bytes,
                        window.start,
                        page_indices,
                        batch_out,
                        inputs.images_pil_list,
                        vlm_predictor,
                        parse_mode=parse_mode,
                        page_text_geometries=getattr(inputs, "page_text_geometries", None),
                    )
                    for local_idx, page_res in zip(page_indices, batch_out, strict=True):
                        result[local_idx] = page_res

        if parse_mode == "txt" and corrupt_txt_vlm_escalation_enabled():
            escalate_corrupt_txt_blocks(
                document,
                window.start,
                result,
                inputs.images_pil_list,
                vlm_predictor,
                page_text_geometries=getattr(inputs, "page_text_geometries", None),
            )

        for local_idx, withheld in enumerate(withheld_by_page):
            if withheld:
                result[local_idx] = _restore_guarded_visual_blocks(result[local_idx], withheld)
        if parse_mode == "ocr":
            if probes:
                with footnote_images(probes) as crops:
                    restore_footnote_markers(result, probes, vlm_predictor.batch_recognize_text(crops))
            if accepted_fast_ocr is not None and any(accepted_fast_ocr):
                result = restore_fast_ocr_blocks(result, accepted_fast_ocr)
            for local_idx in range(len(result)):
                _ocr_segment(vlm_predictor, inputs.images_pil_list[local_idx], result[local_idx])

        result = _prepare_window_result(inputs, result, effort="high", parse_mode=parse_mode)
        batch = inputs.inline_recognition
        if batch is not None and batch.crops:
            with stage_timer("pdf.inline_vlm"):
                inputs.inline_outputs = _recognize_inline_sync(document, window, inputs, vlm_predictor, parse_mode=parse_mode)
        with local_model_stage(hybrid_model.device):
            pages = _finish_pdf_window(
                inputs,
                result,
                effort="high",
                parse_mode=parse_mode,
                hybrid_model=hybrid_model,
                cached_ocr_det_by_page=cached_ocr_det_by_page,
                cached_ocr_block_keys_by_page=cached_ocr_block_keys_by_page,
            )
        return _finalize_hybrid_window_post_vlm(
            document, window, inputs, pages, layout_snapshots, parse_mode=parse_mode
        )
    finally:
        inputs.close()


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
    """通过单页窗口封装执行单页 Hybrid 候选流水线。"""
    window = _ProcessingWindow(page_idx, page_count, page_idx, page_idx)
    return _process_hybrid_window(
        file_bytes,
        document,
        window,
        page_count,
        parse_mode=parse_mode,
        image_analysis=image_analysis,
        hybrid_model=hybrid_model,
        vlm_predictor=vlm_predictor,
    )[0]


def _build_regime_windows(
    page_count: int,
    window_size: int,
    default_mode: ResolvedParseMode,
    page_modes: Sequence[ResolvedParseMode] | None,
) -> list[tuple[ResolvedParseMode, _ProcessingWindow]]:
    """按连续相同 txt/ocr 模式切分处理窗口，确保每个窗口内模式一致。"""
    if page_modes is None or len(page_modes) != page_count or len(set(page_modes)) <= 1:
        return [(default_mode, w) for w in _build_processing_windows(page_count, window_size)]
    eff = max(1, window_size)
    specs: list[tuple[ResolvedParseMode, int, int]] = []
    start = 0
    while start < page_count:
        mode = page_modes[start]
        end = start
        while end + 1 < page_count and page_modes[end + 1] == mode and (end - start + 1) < eff:
            end += 1
        specs.append((mode, start, end))
        start = end + 1
    total = len(specs)
    return [(mode, _ProcessingWindow(index=idx, total=total, start=s, end=e)) for idx, (mode, s, e) in enumerate(specs)]


def process_hybrid_pdf_pages(
    file_bytes: bytes,
    document: PDFDocument,
    *,
    parse_mode: ResolvedParseMode,
    image_analysis: bool,
    hybrid_model: HybridLocalModelContext,
    vlm_predictor: VlmPredictor,
    window_size: int | None = None,
    layout_batch_size: int | None = None,
    page_modes: Sequence[ResolvedParseMode] | None = None,
) -> list[list[Record]]:
    """在已打开 PDFDocument 上按多页窗口运行 Hybrid 候选推理。"""
    page_count = document.page_count
    resolved_window_size = window_size if window_size is not None else _configured_hybrid_window_size(default=8)
    regime_windows = _build_regime_windows(page_count, resolved_window_size, parse_mode, page_modes)
    _log_processing_window_plan(page_count, resolved_window_size, len(regime_windows))
    model_list: list[list[Record]] = []
    for win_mode, window in regime_windows:
        try:
            model_list.extend(
                _process_hybrid_window(
                    file_bytes,
                    document,
                    window,
                    page_count,
                    parse_mode=win_mode,
                    image_analysis=image_analysis,
                    hybrid_model=hybrid_model,
                    vlm_predictor=vlm_predictor,
                    layout_batch_size=layout_batch_size,
                )
            )
        finally:
            trim_process_heap()
    return model_list


async def aio_process_hybrid_pdf_pages(
    file_bytes: bytes,
    document: PDFDocument,
    *,
    parse_mode: ResolvedParseMode,
    image_analysis: bool,
    hybrid_model: HybridLocalModelContext,
    vlm_predictor: VlmPredictor,
    window_size: int | None = None,
    layout_batch_size: int | None = None,
    page_modes: Sequence[ResolvedParseMode] | None = None,
) -> list[list[Record]]:
    """以原生异步 VLM 调度在多页窗口上运行 Hybrid 候选推理。"""
    import asyncio

    page_count = document.page_count
    resolved_window_size = window_size if window_size is not None else _configured_hybrid_window_size(default=8)
    regime_windows = _build_regime_windows(page_count, resolved_window_size, parse_mode, page_modes)
    _log_processing_window_plan(page_count, resolved_window_size, len(regime_windows))
    model_list: list[list[Record]] = []
    render_session = get_document_render_session(document) if regime_windows else None

    for win_mode, window in regime_windows:
        inputs: _WindowInputs | None = None
        try:
            holder: list[_WindowInputs] = []
            ocr_fast_state: list[Any] = [None, None, None]
            probes: list[FootnoteProbe] = []

            def prepare() -> None:
                """在线程锁内准备窗口数据、执行边界召回与 OCR 快速分流。"""
                with local_model_stage(hybrid_model.device):
                    prepared = _prepare_pdf_window(
                        file_bytes,
                        document,
                        window,
                        page_count=page_count,
                        effort="high",
                        parse_mode=win_mode,
                        hybrid_model=hybrid_model,
                        capture_raw_layout_preds=True,
                        layout_batch_size=layout_batch_size,
                    )
                    holder.append(prepared)
                    _apply_window_layout_rescue(
                        document, window, prepared, parse_mode=win_mode, hybrid_model=hybrid_model
                    )
                    if win_mode == "ocr":
                        (
                            prepared.high_vlm_blocks,
                            ocr_fast_state[0],
                            ocr_fast_state[1],
                            ocr_fast_state[2],
                        ) = apply_fast_ocr_priority(
                            prepared.high_vlm_blocks,
                            prepared.images_layout_res,
                            prepared.np_images,
                            hybrid_model,
                            footnote_probes=probes,
                        )

            try:
                await _run_window_prepare(prepare, render_session)
            finally:
                inputs = holder[0] if holder else None

            assert inputs is not None
            accepted_fast_ocr, cached_ocr_det_by_page, cached_ocr_block_keys_by_page = ocr_fast_state
            dispatch_plan, layout_snapshots, withheld_by_page = _prepare_window_vlm_dispatch(
                inputs, parse_mode=win_mode, image_analysis=image_analysis
            )
            result: list[Any] = [[] for _ in range(len(inputs.images_pil_list))]
            if dispatch_plan:
                with stage_timer("pdf.vlm"):
                    for page_indices, call_opts in dispatch_plan:
                        batch_out = await vlm_predictor.aio_batch_extract_with_layout(**call_opts)
                        await aio_retry_suspicious_equation_limits(
                            file_bytes,
                            window.start,
                            page_indices,
                            batch_out,
                            inputs.images_pil_list,
                            vlm_predictor,
                            parse_mode=win_mode,
                            page_text_geometries=getattr(inputs, "page_text_geometries", None),
                        )
                        await aio_retry_suspicious_tables(
                            file_bytes,
                            window.start,
                            page_indices,
                            batch_out,
                            inputs.images_pil_list,
                            vlm_predictor,
                            parse_mode=win_mode,
                            page_text_geometries=getattr(inputs, "page_text_geometries", None),
                        )
                        for local_idx, page_res in zip(page_indices, batch_out, strict=True):
                            result[local_idx] = page_res

            if win_mode == "txt" and corrupt_txt_vlm_escalation_enabled():
                await aio_escalate_corrupt_txt_blocks(
                    document,
                    window.start,
                    result,
                    inputs.images_pil_list,
                    vlm_predictor,
                    page_text_geometries=getattr(inputs, "page_text_geometries", None),
                )

            for local_idx, withheld in enumerate(withheld_by_page):
                if withheld:
                    result[local_idx] = _restore_guarded_visual_blocks(result[local_idx], withheld)
            if win_mode == "ocr":
                if probes:
                    with footnote_images(probes) as crops:
                        restore_footnote_markers(result, probes, await vlm_predictor.aio_batch_recognize_text(crops))
                if accepted_fast_ocr is not None and any(accepted_fast_ocr):
                    result = restore_fast_ocr_blocks(result, accepted_fast_ocr)
                for local_idx in range(len(result)):
                    await _aio_ocr_segment(vlm_predictor, inputs.images_pil_list[local_idx], result[local_idx])

            result = await run_sync(_prepare_window_result, inputs, result, effort="high", parse_mode=win_mode)
            batch = inputs.inline_recognition
            if batch is not None and batch.crops:
                with stage_timer("pdf.inline_vlm"):
                    inputs.inline_outputs = await _recognize_inline_async(
                        document, window, inputs, vlm_predictor, parse_mode=win_mode
                    )
            pages = await run_sync(
                _finish_locked_window,
                inputs,
                result,
                effort="high",
                parse_mode=win_mode,
                hybrid_model=hybrid_model,
                cached_ocr_det_by_page=cached_ocr_det_by_page,
                cached_ocr_block_keys_by_page=cached_ocr_block_keys_by_page,
            )
            pages = await run_sync(
                _finalize_hybrid_window_post_vlm,
                document,
                window,
                inputs,
                pages,
                layout_snapshots,
                parse_mode=win_mode,
            )
            model_list.extend(pages)
        except asyncio.CancelledError:
            if render_session is not None:
                cleanup = asyncio.create_task(asyncio.to_thread(render_session.cancel))
                await drain_future(cleanup)
            raise
        finally:
            if inputs is not None:
                await run_sync(inputs.close)
            await run_sync(trim_process_heap)
    return model_list


__all__ = ["process_hybrid_pdf_pages", "aio_process_hybrid_pdf_pages"]
