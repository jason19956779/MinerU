# Copyright (c) Opendatalab. All rights reserved.
"""Confidence-gated dual-tier ONNX OCR priority for scanned Hybrid OCR pages."""

from __future__ import annotations

import copy
import math
import os
import re
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from docvortex.content.text import merge_text_line_contents
from loguru import logger
from PIL import Image

from ....model.ocr.image import get_rotate_crop_image_for_text_rec, rgb_to_bgr
from ....types import RAW_CAPTION, RAW_FOOTNOTE, BlockType
from .constants import BATCH_RATIO, OCR_DET_BASE_BATCH_SIZE
from .images import crop_img
from .ocr import _normalize_batch_ocr_det_boxes

if TYPE_CHECKING:
    from ....model.runtime.hybrid import HybridLocalModelContext
    from ....model.vlm.text_recognition import TextRecognitionResult

_FAST_OCR_SOURCE_ORDER_KEY = "_fast_ocr_source_order"
_FAST_OCR_CROP_PASTE_PX = 50
_FAST_OCR_FORMULA_LAYOUT_LABELS = frozenset({"inline_formula", "display_formula", "formula_number"})
_FAST_OCR_ELIGIBLE_TYPES = frozenset(
    {
        BlockType.TEXT,
        BlockType.DOC_TITLE,
        BlockType.PARAGRAPH_TITLE,
        BlockType.HEADER,
        BlockType.FOOTER,
        BlockType.PAGE_NUMBER,
        BlockType.REF_TEXT,
        BlockType.PAGE_FOOTNOTE,
        RAW_CAPTION,
        RAW_FOOTNOTE,
    }
)
BlockKey = tuple[str, tuple[float, ...]]


def _dual_tier_ocr_enabled() -> bool:
    """判断双层 OCR 快速通道环境变量开关是否启用（默认关闭，仅显式开启）。"""
    raw = os.getenv("MINERU_DUAL_TIER_OCR")
    if raw is None:
        return False
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _configured_min_conf(default: float = 0.95) -> float:
    """读取双层 OCR 接受阈值配置，非法值回退至默认值。"""
    raw = os.getenv("MINERU_DUAL_TIER_OCR_MIN_CONF")
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        logger.warning(f"Invalid MINERU_DUAL_TIER_OCR_MIN_CONF value: {raw}, use default {default}")
        return default
    if not math.isfinite(value) or value <= 0.0 or value > 1.0:
        logger.warning(f"Out-of-range MINERU_DUAL_TIER_OCR_MIN_CONF value: {raw}, use default {default}")
        return default
    return value


def _ocr_block_key(block: dict[str, Any]) -> BlockKey | None:
    """构造用于跨阶段匹配缓存 OCR 检测框的稳定块键。"""
    raw_box = block.get("bbox")
    if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
        return None
    try:
        coords = tuple(round(float(v), 5) for v in raw_box)
    except (TypeError, ValueError):
        return None
    return str(block.get("type") or ""), coords


def _boxes_intersect(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    """判断两个矩形框是否存在正面积交集。"""
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


def _sort_boxes_by_visual_rows(dt_boxes: list[np.ndarray]) -> list[np.ndarray]:
    """按视觉行中心从上到下、同行从左到右排序检测四边形。"""
    if len(dt_boxes) <= 1:
        return dt_boxes
    annotated: list[tuple[float, float, float, np.ndarray]] = []
    for box in dt_boxes:
        arr = np.asarray(box, dtype=np.float32).reshape(-1, 2)
        cy = float((arr[:, 1].min() + arr[:, 1].max()) / 2.0)
        cx = float(arr[:, 0].min())
        bh = max(4.0, float(arr[:, 1].max() - arr[:, 1].min()))
        annotated.append((cy, cx, bh, box))
    annotated.sort(key=lambda item: (item[0], item[1]))
    rows: list[list[tuple[float, float, float, np.ndarray]]] = []
    for item in annotated:
        cy, _cx, bh, _box = item
        if rows:
            row = rows[-1]
            row_cy = sum(r[0] for r in row) / len(row)
            row_h = max(r[2] for r in row)
            if abs(cy - row_cy) <= 0.5 * max(row_h, bh):
                row.append(item)
                continue
        rows.append([item])
    ordered: list[np.ndarray] = []
    for row in rows:
        row.sort(key=lambda item: item[1])
        ordered.extend(item[3] for item in row)
    return ordered


def _check_uncovered_ink_guard(
    unpadded_rgb: np.ndarray,
    dt_boxes: Sequence[np.ndarray],
    paste_x: int,
    paste_y: int,
    *,
    expand_px: int = 4,
    ink_thresh: int = 190,
    min_ink_cov: float = 0.85,
) -> tuple[bool, str]:
    """拒绝存在显著未覆盖深色墨迹或左右宽幅墨迹溢出的检测结果。"""
    h, w = unpadded_rgb.shape[:2]
    if h == 0 or w == 0 or not dt_boxes:
        return False, "empty_crop_or_boxes"

    gray = (
        0.299 * unpadded_rgb[..., 0].astype(np.float32)
        + 0.587 * unpadded_rgb[..., 1].astype(np.float32)
        + 0.114 * unpadded_rgb[..., 2].astype(np.float32)
    )
    ink_mask = gray < ink_thresh
    if h > 10 and w > 10:
        ink_mask[:3, :] = False
        ink_mask[-3:, :] = False
        ink_mask[:, :3] = False
        ink_mask[:, -3:] = False

    total_ink = int(ink_mask.sum())
    if total_ink == 0:
        return False, "no_dark_ink"

    cov_mask = np.zeros((h, w), dtype=bool)
    box_heights: list[float] = []
    min_x0 = float("inf")
    max_x1 = float("-inf")
    for box in dt_boxes:
        arr = np.asarray(box, dtype=np.float32).reshape(-1, 2)
        bx0 = float(arr[:, 0].min()) - paste_x - expand_px
        by0 = float(arr[:, 1].min()) - paste_y - expand_px
        bx1 = float(arr[:, 0].max()) - paste_x + expand_px
        by1 = float(arr[:, 1].max()) - paste_y + expand_px
        box_heights.append(max(1.0, float(arr[:, 1].max() - arr[:, 1].min())))
        ix0 = max(0, min(w, int(math.floor(bx0))))
        iy0 = max(0, min(h, int(math.floor(by0))))
        ix1 = max(0, min(w, int(math.ceil(bx1))))
        iy1 = max(0, min(h, int(math.ceil(by1))))
        if ix1 > ix0 and iy1 > iy0:
            cov_mask[iy0:iy1, ix0:ix1] = True
            min_x0 = min(min_x0, float(arr[:, 0].min()) - paste_x)
            max_x1 = max(max_x1, float(arr[:, 0].max()) - paste_x)

    if not math.isfinite(min_x0) or not math.isfinite(max_x1):
        return False, "boxes_outside_crop"

    ink_cov = int((ink_mask & cov_mask).sum()) / total_ink
    if ink_cov < min_ink_cov:
        return False, f"low_ink_cov:{ink_cov:.3f}"

    sig_cols = np.flatnonzero(ink_mask.sum(axis=0) >= 2)
    if len(sig_cols) > 0:
        median_h = float(np.median(box_heights)) if box_heights else 12.0
        h_tol = max(12.0, 0.8 * median_h)
        left_gap = float(min_x0 - int(sig_cols[0]))
        right_gap = float(int(sig_cols[-1]) - max_x1)
        if left_gap > h_tol or right_gap > h_tol:
            return False, f"horizontal_overhang:L={left_gap:.1f},R={right_gap:.1f},tol={h_tol:.1f}"

    return True, "ok"


@dataclass
class FootnoteProbe:
    """First line of a note with a possible superscript read as an apostrophe."""

    page: int
    key: BlockKey
    prefix: str
    line: np.ndarray


def _footnote_probe_prefix(texts: list[str], line: np.ndarray) -> str | None:
    """Detect a possibly dropped or misread raised marker without guessing its value."""
    first = texts[0]
    if re.match(r"^['‘’]\s*[A-Z]", first) and not re.search(r"['’]", " ".join(texts)[1:]):
        return first[1:].lstrip()[:12]
    if not first[0].isupper():
        return None

    # A detached superscript may leave no trace in even a high-confidence OCR result.
    # Compare its vertical extent with the following word in the deskewed line.
    height = line.shape[0]
    ink = line[:, : 3 * height].mean(axis=2) < 155
    occupied = ink.any(axis=0)
    columns = np.flatnonzero(occupied)
    if not columns.size:
        return None
    start = int(columns[0])
    spaces = np.flatnonzero(~occupied[start:])
    if not spaces.size or spaces[0] > height / 2:
        return None
    end = start + int(spaces[0])
    mark = np.flatnonzero(ink[:, start:end].any(axis=1))
    word = np.flatnonzero(ink[:, end:].any(axis=1))
    if not word.size or mark[-1] - mark[0] + 1 < height / 5:
        return None
    if mark[-1] > word[-1] - height / 6 or mark[0] > word[0] + 1:
        return None
    return first[:12]


@contextmanager
def footnote_images(probes: list[FootnoteProbe]) -> Iterator[list[Image.Image]]:
    """Read the entire first line and its opening words with room above the baseline."""
    with ExitStack() as stack:
        images = []
        for probe in probes:
            height = probe.line.shape[0]
            pad = height // 2
            for line in (probe.line, probe.line[:, : 12 * height]):
                pixels = np.pad(line, ((pad, pad), (pad, pad), (0, 0)), constant_values=255)
                images.append(stack.enter_context(Image.fromarray(pixels)))
        yield images


def restore_footnote_markers(
    pages: list[list[dict[str, Any]]], probes: list[FootnoteProbe], outputs: list[TextRecognitionResult]
) -> None:
    """Add only an omitted superscript confirmed by both crops and matching note text."""
    from ....model.vlm.text_recognition import raise_unrecoverable_text_error

    if len(outputs) != 2 * len(probes):
        raise ValueError("Footnote recognition count mismatch")
    for output in outputs:
        if isinstance(output, Exception):
            raise_unrecoverable_text_error(output)
    for i, probe in enumerate(probes):
        matches = [block for block in pages[probe.page] if _ocr_block_key(block) == probe.key]
        if len(matches) != 1:
            continue
        block = matches[0]
        text = block.get("content")
        if not isinstance(text, str) or not text.lstrip().startswith(probe.prefix):
            continue
        readings = []
        for output in outputs[2 * i : 2 * i + 2]:
            if isinstance(output, str):
                match = re.match(r"^\s*\\\(\s*\^\{([0-9]{1,3})\}\s*\\\)\s*(.*)", output)
                if match and match[2].startswith(probe.prefix):
                    readings.append(match[1])
        if len(readings) == 2 and readings[0] == readings[1]:
            block["content"] = rf"\( ^{{{readings[0]}}} \) " + text.lstrip()


def _needs_vlm_transcription(block_type: str, texts: list[str]) -> bool:
    """Defer ambiguous text and possible inline math missed by formula detection."""
    # High character confidence can coexist with missing spaces in uppercase running heads.
    if block_type == BlockType.HEADER and len(texts) == 1 and texts[0].isupper():
        return True
    # An isolated Greek letter in Latin prose may be math, a subscript, or a misread Latin glyph.
    # Keep words in Greek on the normal OCR path.
    if block_type in (BlockType.TEXT, RAW_CAPTION) and any(
        re.search(r"[Α-Ωα-ω]", line) and re.search(r"[A-Za-z]{2}", line) and not re.search(r"[Α-Ωα-ω]{2}", line)
        for line in texts
    ):
        return True
    # Dates and counters typically end in digits. Embedded counts alone are weak evidence.
    if block_type == BlockType.TEXT and len(texts) == 1:
        text = texts[0]
        return bool(re.search(r"[A-Za-z]", text) and re.search(r"(?:[0-9]{2,}[.)]?$|:https?://)", text, re.IGNORECASE))
    # Removing a hard hyphen and keeping a discretionary one can both change the word.
    return any(left.endswith("-") and left[-2:-1].isupper() and right[0].isupper() for left, right in zip(texts, texts[1:]))


def _formula_pixel_boxes(layout_res: Sequence[dict[str, Any]]) -> list[tuple[float, float, float, float]]:
    """提取当前页公式类版面检测框的像素坐标列表。"""
    out: list[tuple[float, float, float, float]] = []
    for item in layout_res:
        label = str(item.get("label") or item.get("type") or "")
        if label not in _FAST_OCR_FORMULA_LAYOUT_LABELS:
            continue
        raw_box = item.get("bbox")
        if isinstance(raw_box, (list, tuple)) and len(raw_box) == 4:
            out.append((float(raw_box[0]), float(raw_box[1]), float(raw_box[2]), float(raw_box[3])))
    return out


def _box_to_page_det_entry(
    box: np.ndarray,
    paste_x: int,
    paste_y: int,
    origin_x: int,
    origin_y: int,
) -> dict[str, Any]:
    """将局部填充裁剪框还原为页面像素坐标下的 OCR 检测记录。"""
    arr = np.asarray(box, dtype=np.float32).reshape(-1, 2)
    px0 = float(arr[:, 0].min()) - paste_x + origin_x
    py0 = float(arr[:, 1].min()) - paste_y + origin_y
    px1 = float(arr[:, 0].max()) - paste_x + origin_x
    py1 = float(arr[:, 1].max()) - paste_y + origin_y
    return {
        "bbox": [px0, py0, px1, py1],
        "poly": [px0, py0, px1, py0, px1, py1, px0, py1],
        "text": "",
        "score": 1.0,
    }


def apply_fast_ocr_priority(
    high_vlm_blocks: list[list[dict[str, Any]]],
    images_layout_res: list[list[dict[str, Any]]],
    np_images: list[np.ndarray],
    local_model_context: HybridLocalModelContext,
    *,
    footnote_probes: list[FootnoteProbe] | None = None,
) -> tuple[
    list[list[dict[str, Any]]],
    list[list[dict[str, Any]]],
    list[list[dict[str, Any]]],
    list[set[BlockKey]],
]:
    """在 VLM 调度前对满足置信度与墨迹覆盖门槛的扫描块执行批量快速 ONNX OCR。"""
    n_pages = len(high_vlm_blocks)
    accepted_by_page: list[list[dict[str, Any]]] = [[] for _ in range(n_pages)]
    cached_ocr_det_by_page: list[list[dict[str, Any]]] = [[] for _ in range(n_pages)]
    cached_keys_by_page: list[set[BlockKey]] = [set() for _ in range(n_pages)]
    if not _dual_tier_ocr_enabled() or n_pages == 0:
        return high_vlm_blocks, accepted_by_page, cached_ocr_det_by_page, cached_keys_by_page

    ocr_model = getattr(local_model_context, "ocr_model", None)
    text_detector = getattr(ocr_model, "text_detector", None) if ocr_model is not None else None
    if ocr_model is None or text_detector is None or not callable(getattr(text_detector, "batch_predict", None)):
        return high_vlm_blocks, accepted_by_page, cached_ocr_det_by_page, cached_keys_by_page

    min_conf = _configured_min_conf(default=0.95)
    candidates: list[dict[str, Any]] = []
    det_bgr_batch: list[np.ndarray] = []

    for page_idx, (page_blocks, layout_res, np_img) in enumerate(
        zip(high_vlm_blocks, images_layout_res, np_images, strict=True)
    ):
        ih, iw = np_img.shape[:2]
        if ih <= 0 or iw <= 0:
            continue
        formula_boxes = _formula_pixel_boxes(layout_res)
        for source_order, block in enumerate(page_blocks):
            btype = block.get("type")
            if btype not in _FAST_OCR_ELIGIBLE_TYPES:
                continue
            if int(block.get("angle") or 0) != 0:
                continue
            raw_bbox = block.get("bbox")
            if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 4:
                continue
            x0 = max(0, int(math.floor(float(raw_bbox[0]) * iw)))
            y0 = max(0, int(math.floor(float(raw_bbox[1]) * ih)))
            x1 = min(iw, int(math.ceil(float(raw_bbox[2]) * iw)))
            y1 = min(ih, int(math.ceil(float(raw_bbox[3]) * ih)))
            if x1 <= x0 + 2 or y1 <= y0 + 2:
                continue
            pbox = (float(x0), float(y0), float(x1), float(y1))
            if any(_boxes_intersect(pbox, fbox) for fbox in formula_boxes):
                continue
            padded_rgb, useful = crop_img(
                {"bbox": [x0, y0, x1, y1]},
                np_img,
                crop_paste_x=_FAST_OCR_CROP_PASTE_PX,
                crop_paste_y=_FAST_OCR_CROP_PASTE_PX,
            )
            bgr_img = rgb_to_bgr(padded_rgb)
            candidates.append(
                {
                    "page_idx": page_idx,
                    "source_order": source_order,
                    "block": block,
                    "origin_x": x0,
                    "origin_y": y0,
                    "unpadded_rgb": np_img[y0:y1, x0:x1],
                    "bgr_img": bgr_img,
                    "paste_x": useful[0],
                    "paste_y": useful[1],
                }
            )
            det_bgr_batch.append(bgr_img)

    if not candidates:
        return high_vlm_blocks, accepted_by_page, cached_ocr_det_by_page, cached_keys_by_page

    det_batch_size = min(len(det_bgr_batch), BATCH_RATIO * OCR_DET_BASE_BATCH_SIZE)
    det_outputs = text_detector.batch_predict(
        det_bgr_batch,
        max_batch_size=det_batch_size,
        tqdm_enable=False,
    )
    if len(det_outputs) != len(candidates):
        logger.warning(
            "Hybrid fast OCR detector returned {} results for {} crops. Using VLM.", len(det_outputs), len(candidates)
        )
        return high_vlm_blocks, accepted_by_page, cached_ocr_det_by_page, cached_keys_by_page

    all_rec_crops: list[np.ndarray] = []
    crop_slices: list[tuple[int, int]] = []
    per_cand_boxes: list[list[np.ndarray]] = []
    for cand, (dt_boxes, _elapsed) in zip(candidates, det_outputs, strict=True):
        boxes = _normalize_batch_ocr_det_boxes(dt_boxes, [])
        boxes = _sort_boxes_by_visual_rows(boxes)
        per_cand_boxes.append(boxes)
        start = len(all_rec_crops)
        for box in boxes:
            crop = get_rotate_crop_image_for_text_rec(cand["bgr_img"], copy.deepcopy(box))
            if crop is not None:
                all_rec_crops.append(crop)
        crop_slices.append((start, len(all_rec_crops)))

    rec_all: list[tuple[str, float]] = []
    if all_rec_crops:
        rec_res = ocr_model.ocr(all_rec_crops, det=False, tqdm_enable=False)
        rec_all = rec_res[0] if rec_res and rec_res[0] else []
        if len(rec_all) != len(all_rec_crops):
            logger.warning(
                "Hybrid fast OCR recognizer returned {} results for {} lines. Using VLM.", len(rec_all), len(all_rec_crops)
            )
            return high_vlm_blocks, accepted_by_page, cached_ocr_det_by_page, cached_keys_by_page

    accepted_ids_by_page: list[set[int]] = [set() for _ in range(n_pages)]
    total_accepted = 0

    for cand, boxes, (rs, re_) in zip(candidates, per_cand_boxes, crop_slices, strict=True):
        if not boxes or re_ - rs != len(boxes):
            continue
        lines = [(str(text or "").strip(), float(score or 0.0)) for text, score in rec_all[rs:re_]]
        if any(not text or not min_conf <= score <= 1.0 for text, score in lines):
            continue
        texts = [text for text, _ in lines]
        if cand["block"]["type"] == BlockType.PAGE_FOOTNOTE:
            line = all_rec_crops[rs]
            prefix = _footnote_probe_prefix(texts, line)
            if prefix is not None:
                key = _ocr_block_key(cand["block"])
                if footnote_probes is not None and key and len(prefix) == 12 and line.shape[1] >= 13 * line.shape[0]:
                    footnote_probes.append(FootnoteProbe(cand["page_idx"], key, prefix, rgb_to_bgr(line)))
                continue
        if _needs_vlm_transcription(cand["block"]["type"], texts):
            continue
        guard_ok, _guard_reason = _check_uncovered_ink_guard(
            cand["unpadded_rgb"],
            boxes,
            cand["paste_x"],
            cand["paste_y"],
        )
        if not guard_ok:
            continue
        merged = merge_text_line_contents(texts)
        if not merged:
            continue

        page_idx = cand["page_idx"]
        accepted_block = {**cand["block"], "content": merged, _FAST_OCR_SOURCE_ORDER_KEY: cand["source_order"]}
        accepted_by_page[page_idx].append(accepted_block)
        accepted_ids_by_page[page_idx].add(id(cand["block"]))
        key = _ocr_block_key(cand["block"])
        if key is not None:
            cached_keys_by_page[page_idx].add(key)
        for box in boxes:
            cached_ocr_det_by_page[page_idx].append(
                _box_to_page_det_entry(box, cand["paste_x"], cand["paste_y"], cand["origin_x"], cand["origin_y"])
            )
        total_accepted += 1

    if total_accepted == 0:
        return high_vlm_blocks, accepted_by_page, cached_ocr_det_by_page, cached_keys_by_page

    remaining_by_page: list[list[dict[str, Any]]] = []
    for page_blocks, acc_ids in zip(high_vlm_blocks, accepted_ids_by_page, strict=True):
        if not acc_ids:
            remaining_by_page.append(page_blocks)
            continue
        rem: list[dict[str, Any]] = []
        for source_order, block in enumerate(page_blocks):
            if id(block) not in acc_ids:
                block[_FAST_OCR_SOURCE_ORDER_KEY] = source_order
                rem.append(block)
        remaining_by_page.append(rem)

    logger.debug(
        f"Hybrid dual-tier fast OCR accepted {total_accepted}/{len(candidates)} candidate block(s) (min_conf={min_conf:.2f})"
    )
    return remaining_by_page, accepted_by_page, cached_ocr_det_by_page, cached_keys_by_page


def restore_fast_ocr_blocks(
    vlm_results: list[Any],
    accepted_blocks_list: list[list[dict[str, Any]]],
) -> list[list[Any]]:
    """将快速 OCR 接受的块按原始源顺序插回 VLM 输出列表。"""
    if len(vlm_results) != len(accepted_blocks_list):
        raise ValueError("Hybrid dual-tier OCR result count does not match accepted block page count")

    restored_pages: list[list[Any]] = []
    for page_results, accepted_blocks in zip(vlm_results, accepted_blocks_list, strict=True):
        restored = list(page_results)
        for fast_block in sorted(accepted_blocks, key=lambda block: int(block[_FAST_OCR_SOURCE_ORDER_KEY])):
            source_order = int(fast_block[_FAST_OCR_SOURCE_ORDER_KEY])
            insert_at = len(restored)
            for idx, existing in enumerate(restored):
                existing_order = existing.get(_FAST_OCR_SOURCE_ORDER_KEY) if isinstance(existing, dict) else None
                if isinstance(existing_order, int) and existing_order > source_order:
                    insert_at = idx
                    break
            restored.insert(insert_at, fast_block)
        restored_pages.append(restored)
    return restored_pages


__all__ = ["FootnoteProbe", "apply_fast_ocr_priority", "footnote_images", "restore_fast_ocr_blocks", "restore_footnote_markers"]
