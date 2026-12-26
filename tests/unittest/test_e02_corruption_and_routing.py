# Copyright (c) Opendatalab. All rights reserved.
"""Unit tests for E02 control-character routing, OCR splicing, vertical span cleanup, and table rejection."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from docvortex.document.pdf import PDFPageTextGeometry, PDFPageVectorGeometry
from PIL import Image

from mineru.backend.analysis.pdf import tables as pdf_tables
from mineru.backend.analysis.pdf.text.content import _replace_residual_private_use_text, _splice_ocr_control_char_repairs
from mineru.backend.analysis.pdf.text.models import _AnalyzeLine, _AnalyzeSpan
from mineru.backend.analysis.pdf.text.native import (
    POST_OCR_FALLBACK_CONTENT_KEY,
    POST_OCR_REASON_CONTROL_CHAR,
    POST_OCR_REASON_KEY,
    fill_char_in_spans,
    txt_spans_extract,
)
from mineru.types import BlockType, ContentType


def test_splice_ocr_control_char_repairs_preserves_clean_native_text() -> None:
    # 6 real patterns observed in E02 dev baseline + empirical PP-OCRv6 outputs
    assert (
        _splice_ocr_control_char_repairs(
            "Tom Je\x15erson1, Liz Dooley2",
            "Tom Jefferson1, Liz Dooley2",
        )
        == "Tom Jefferson1, Liz Dooley2"
    )
    assert (
        _splice_ocr_control_char_repairs(
            "\x01 Summarizing the data during charting",
            "• Summarizing the data during charting",
        )
        == "• Summarizing the data during charting"
    )
    assert (
        _splice_ocr_control_char_repairs(
            "Finally, the Category\x01 Size interaction",
            "Finally, the Category × Size interaction",
        )
        == "Finally, the Category × Size interaction"
    )
    assert (
        _splice_ocr_control_char_repairs(
            "\x01 2011 Elsevier Ltd. All rights reserved.",
            "© 2011 Elsevier Ltd. All rights reserved.",
        )
        == "© 2011 Elsevier Ltd. All rights reserved."
    )
    # Preserves clean native "has" despite OCR typo "ha"
    assert (
        _splice_ocr_control_char_repairs(
            "selected video has a resolution of 3840 \x03 2160 pixels",
            "selected video ha a resolution of 3840 × 2160 pixels",
        )
        == "selected video has a resolution of 3840 × 2160 pixels"
    )
    # Preserves clean native "I" despite OCR typo "T"
    assert (
        _splice_ocr_control_char_repairs(
            "O = Fpipeline(I; \x03, T ) (1)",
            "O = Fpipeline(T; , T)(1)",
        )
        == "O = Fpipeline(I; , T ) (1)"
    )
    # Widespread corruption (>=15% control chars) replaces full span from OCR
    assert _splice_ocr_control_char_repairs("\x01\x02\x03abc", "xyzabc") == "xyzabc"
    # Empty OCR text strips control chars safely
    assert _splice_ocr_control_char_repairs("Pre\x03fix", "") == "Prefix"


def test_fill_char_in_spans_routes_single_control_char_to_post_ocr() -> None:
    span = _AnalyzeSpan(
        bbox=(0.0, 0.0, 100.0, 12.0),
        type=ContentType.TEXT,
        content="",
        score=1.0,
        metadata={"chars": [], "height": 12.0, "width": 100.0},
    )
    word = "Tom Je\x15erson"
    chars = [
        {"char": ch, "char_idx": i, "bbox": (float(i * 6), 0.0, float(i * 6 + 5), 12.0)}
        for i, ch in enumerate(word)
    ]
    need_ocr = fill_char_in_spans([span], chars, 12.0, detect_scripts=True)
    assert need_ocr == [span]
    assert span.metadata[POST_OCR_REASON_KEY] == POST_OCR_REASON_CONTROL_CHAR
    assert span.metadata[POST_OCR_FALLBACK_CONTENT_KEY] == "Tom Je\x15erson"


def test_vertical_span_replaces_u0002_hyphen_and_strips_residual_ctrl(monkeypatch: pytest.MonkeyPatch) -> None:
    import mineru.backend.analysis.pdf.text.native as native_mod

    span = _AnalyzeSpan(
        bbox=(10.0, 10.0, 22.0, 120.0),
        type=ContentType.TEXT,
        content="",
        score=1.0,
        metadata={},
    )
    normal_span = _AnalyzeSpan(
        bbox=(50.0, 50.0, 120.0, 62.0),
        type=ContentType.TEXT,
        content="",
        score=1.0,
        metadata={},
    )
    normal_span2 = _AnalyzeSpan(
        bbox=(50.0, 70.0, 120.0, 82.0),
        type=ContentType.TEXT,
        content="",
        score=1.0,
        metadata={},
    )
    fake_page = MagicMock()
    fake_page.get_char_count.return_value = 10
    fake_line = {
        "bbox": SimpleNamespace(bbox=(10.0, 10.0, 22.0, 120.0)),
        "rotation": 90.0 * 3.141592653589793 / 180.0,
        "spans": [{"text": "Pre\x02test", "chars": []}],
    }
    monkeypatch.setattr(native_mod, "get_lines_from_chars", lambda _chars: [fake_line])
    monkeypatch.setattr(native_mod, "calculate_contrast", lambda _img, img_mode="bgr": 1.0)
    image = Image.new("RGB", (200, 200), "white")
    try:
        out = txt_spans_extract(
            fake_page,
            [span, normal_span, normal_span2],
            image,
            1.0,
            [(0.0, 0.0, 200.0, 200.0, None, None, None, BlockType.TABLE_CAPTION)],
            [],
            page_chars=[],
            tight_bboxes={},
            origins={},
        )
    finally:
        image.close()
    assert span in out
    assert span.content == "Pre-test"

    # Residual cleanup strips any surviving control char
    line = _AnalyzeLine(bbox=(0.0, 0.0, 50.0, 10.0), spans=[_AnalyzeSpan(bbox=(0.0, 0.0, 50.0, 10.0), type=ContentType.TEXT, content="a\x03b\ue000c")])
    _replace_residual_private_use_text({0: [line]})
    assert line.spans[0].content == "ab c"


def test_native_table_priority_rejects_disallowed_control_chars(monkeypatch: pytest.MonkeyPatch) -> None:
    dirty_html = "<table><tbody><tr><td>42.7\x03-34.7\x03</td></tr></tbody></table>"
    recover = MagicMock(return_value=SimpleNamespace(html=dirty_html, source="vector_grid", confidence=1.0))
    monkeypatch.setattr(pdf_tables, "recover_table_region", recover)
    table_block = {"type": BlockType.TABLE, "bbox": [0.1, 0.2, 0.9, 0.8], "angle": 0, "content": "vlm_fallback"}
    page = MagicMock()
    page.size = (100.0, 200.0)
    page.get_chars.return_value = []
    page.get_chars_with_geometry.return_value = PDFPageTextGeometry(chars=[], tight_bboxes={}, origins={})
    page.get_drawing_lines.return_value = []
    page.get_path_infos.return_value = []
    page.get_vector_geometry.return_value = PDFPageVectorGeometry()
    image = Image.new("RGB", (100, 200), "white")
    try:
        summary = pdf_tables._apply_native_txt_table_priority(
            [[table_block]],
            [[{"label": "table", "bbox": [10, 40, 90, 160]}]],
            [page],
            [{"img_pil": image, "scale": 2.0}],
            effort="high",
        )
    finally:
        image.close()
    assert summary.rejected == 1
    assert summary.accepted == 0
    assert table_block["content"] == "vlm_fallback"
