"""Compatibility shim re-exporting mineru.backend.analysis.pdf.layout_rescue."""

from __future__ import annotations

from mineru.backend.analysis.pdf.layout_rescue import (
    MAX_KEPT_OVERLAP_RATIO,
    MIN_BORDERLINE_TEXT_SCORE,
    TEXT_CLASS_ID,
    _collect_uncovered_native_chars,
    _corroborate_ocr,
    _corroborate_txt,
    _extract_borderline_text_candidates,
    insert_block_in_reading_order,
    rescue_borderline_text_blocks,
)

__all__ = [
    "MAX_KEPT_OVERLAP_RATIO",
    "MIN_BORDERLINE_TEXT_SCORE",
    "TEXT_CLASS_ID",
    "_collect_uncovered_native_chars",
    "_corroborate_ocr",
    "_corroborate_txt",
    "_extract_borderline_text_candidates",
    "insert_block_in_reading_order",
    "rescue_borderline_text_blocks",
]
