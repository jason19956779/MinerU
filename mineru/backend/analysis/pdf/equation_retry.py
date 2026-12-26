# Copyright (c) Opendatalab. All rights reserved.
"""Adaptive high-resolution second reading for malformed numeric superscripts on display equations."""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from typing import Any

from docvortex.document.pdf import PDFDocument
from loguru import logger

_INDEX_PATTERN = r"\\\}\s*_\s*\{\s*[A-Za-z]\s*=\s*([0-9]+)\s*\}\s*\^\s*\{\s*"
_BROKEN_LIMIT_RE = re.compile(_INDEX_PATTERN + r"(=\s*([0-9]+))\s*\}")
_VALID_LIMIT_RE = re.compile(_INDEX_PATTERN + r"([0-9])\s*\}")
_OPERATOR_CALL_RE = re.compile(r"\\(?:operatorname|mathrm)\{([A-Za-z]+)\}(?=\s*\()")


def _equation_retry_enabled() -> bool:
    """Return True unless MINERU_HYBRID_EQUATION_RETRY explicitly disables the pass."""
    raw = os.getenv("MINERU_HYBRID_EQUATION_RETRY")
    if raw is None:
        return True
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def is_suspicious_equation_limit(text: str) -> bool:
    """Detect a duplicated equality token inside a display-equation upper limit."""
    hits = list(_BROKEN_LIMIT_RE.finditer(text))
    return len(hits) == 1 and hits[0][1] == hits[0][3] and text.count(r"\}") == 1


def apply_corrected_equation_limit(original: str, second: str, digit: str) -> str:
    """Accept a single-digit superscript repair only when independently confirmed by the second pass."""
    bad = _BROKEN_LIMIT_RE.search(original)
    good = _VALID_LIMIT_RE.search(second)
    if not is_suspicious_equation_limit(original) or not bad or not good or good[2] != digit:
        return original
    candidate = original[: bad.start(2)] + digit + original[bad.end(2) :]
    if _OPERATOR_CALL_RE.sub(r"\\operatorname{\1}", candidate) != _OPERATOR_CALL_RE.sub(r"\\operatorname{\1}", second):
        return original
    return candidate


def _visible_chars_in_box(chars: list[dict[str, Any]], box: tuple[float, float, float, float]) -> list[dict[str, Any]]:
    left, top, right, bottom = box
    visible: list[dict[str, Any]] = []
    for c in chars:
        x, y, r, b = (float(v) for v in c["bbox"])
        if not (left <= (x + r) / 2.0 <= right and top <= (y + b) / 2.0 <= bottom) or not str(c["char"]).strip():
            continue
        if c.get("text_render_mode") in (3, 7) or c.get("text_is_visible") is False:
            continue
        visible.append(c)
    return visible


def extract_native_upper_digit(chars: list[dict[str, Any]]) -> str | None:
    """Extract a unique unrotated native superscript digit immediately above a closing brace."""
    if any(c.get("rotation") or c.get("writing_angle") or not c.get("origin") for c in chars):
        return None
    braces = [c for c in chars if c.get("char") == "}"]
    if len(braces) != 1:
        return None
    brace = braces[0]
    end = float(brace["bbox"][2])
    baseline = float(brace["origin"][1])
    height = float(brace["bbox"][3]) - float(brace["bbox"][1])
    if height <= 0:
        return None
    raised = [
        c
        for c in chars
        if end - 0.1 * height <= float(c["origin"][0]) <= end + 1.4 * height
        and 0.2 * height <= baseline - float(c["origin"][1]) <= height
    ]
    if len(raised) != 1 or not re.fullmatch("[0-9]", str(raised[0].get("char") or "")):
        return None
    digit = raised[0]
    if abs(float(digit["origin"][0]) - end) > 0.25 * height or digit.get("is_generated"):
        return None
    return str(digit["char"])


def _has_suspicious_equation(batch_out: Sequence[Sequence[dict[str, Any]]]) -> bool:
    return any(
        b.get("type") == "equation" and is_suspicious_equation_limit(str(b.get("content") or ""))
        for group in batch_out
        for b in group
    )


def _prepare_retry_crop(
    document: Any,
    page_idx: int,
    block: dict[str, Any],
    base_size: tuple[int, int],
) -> tuple[Any, str] | None:
    content = str(block.get("content") or "")
    box = block.get("bbox")
    if block.get("type") != "equation" or not content or not is_suspicious_equation_limit(content):
        return None
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    page = document[page_idx]
    if page.rotation or block.get("angle") or not all(0.0 <= float(v) <= 1.0 for v in box):
        return None
    width, height = page.size
    absolute = (float(box[0]) * width, float(box[1]) * height, float(box[2]) * width, float(box[3]) * height)
    digit = extract_native_upper_digit(_visible_chars_in_box(page.get_chars(), absolute))
    if not digit:
        return None
    if max(base_size) > 2500 or any(abs(n - p * 200.0 / 72.0) > 1.0 for n, p in zip(base_size, page.size, strict=True)):
        return None
    with document.render_page(page_idx, scale=400 / 72).pil_image as high:
        if high.size != (base_size[0] * 2, base_size[1] * 2):
            return None
        pixels = (
            2 * round(float(box[0]) * base_size[0]),
            2 * round(float(box[1]) * base_size[1]),
            2 * round(float(box[2]) * base_size[0]),
            2 * round(float(box[3]) * base_size[1]),
        )
        return high.crop(pixels), digit


def retry_suspicious_equation_limits(
    file_bytes: bytes,
    window_start: int,
    page_indices: Sequence[int],
    batch_out: Sequence[Sequence[dict[str, Any]]],
    images_pil_list: Sequence[Any],
    vlm_predictor: Any,
) -> int:
    """Synchronously retry suspicious display-equation limits at 400 DPI when native PDF glyphs agree."""
    if not _equation_retry_enabled() or not _has_suspicious_equation(batch_out):
        return 0
    accepted = 0
    document = PDFDocument(file_bytes, render_max_edge=5000)
    try:
        for local_idx, group in zip(page_indices, batch_out, strict=True):
            page_idx = window_start + local_idx
            base_size = images_pil_list[local_idx].size
            for block in group:
                prepared = _prepare_retry_crop(document, page_idx, block, base_size)
                if prepared is None:
                    continue
                crop, digit = prepared
                try:
                    layout = [[{"type": "equation", "bbox": [0.0, 0.0, 1.0, 1.0]}]]
                    (again,) = vlm_predictor.batch_extract_with_layout(images=[crop], blocks_list=layout, image_analysis=False)
                finally:
                    crop.close()
                if len(again) == 1 and again[0].get("type") == "equation":
                    old = str(block.get("content") or "")
                    updated = apply_corrected_equation_limit(old, str(again[0].get("content") or ""), digit)
                    if updated != old:
                        block["content"] = updated
                        accepted += 1
                        logger.debug("hybrid.equation_retry accepted: page_idx={}, digit={}", page_idx, digit)
    finally:
        document.close()
    return accepted


async def aio_retry_suspicious_equation_limits(
    file_bytes: bytes,
    window_start: int,
    page_indices: Sequence[int],
    batch_out: Sequence[Sequence[dict[str, Any]]],
    images_pil_list: Sequence[Any],
    vlm_predictor: Any,
) -> int:
    """Asynchronously retry suspicious display-equation limits at 400 DPI when native PDF glyphs agree."""
    if not _equation_retry_enabled() or not _has_suspicious_equation(batch_out):
        return 0
    accepted = 0
    document = PDFDocument(file_bytes, render_max_edge=5000)
    try:
        for local_idx, group in zip(page_indices, batch_out, strict=True):
            page_idx = window_start + local_idx
            base_size = images_pil_list[local_idx].size
            for block in group:
                prepared = _prepare_retry_crop(document, page_idx, block, base_size)
                if prepared is None:
                    continue
                crop, digit = prepared
                try:
                    layout = [[{"type": "equation", "bbox": [0.0, 0.0, 1.0, 1.0]}]]
                    (again,) = await vlm_predictor.aio_batch_extract_with_layout(
                        images=[crop], blocks_list=layout, image_analysis=False
                    )
                finally:
                    crop.close()
                if len(again) == 1 and again[0].get("type") == "equation":
                    old = str(block.get("content") or "")
                    updated = apply_corrected_equation_limit(old, str(again[0].get("content") or ""), digit)
                    if updated != old:
                        block["content"] = updated
                        accepted += 1
                        logger.debug("hybrid.equation_retry accepted: page_idx={}, digit={}", page_idx, digit)
    finally:
        document.close()
    return accepted


__all__ = [
    "aio_retry_suspicious_equation_limits",
    "apply_corrected_equation_limit",
    "extract_native_upper_digit",
    "is_suspicious_equation_limit",
    "retry_suspicious_equation_limits",
]
