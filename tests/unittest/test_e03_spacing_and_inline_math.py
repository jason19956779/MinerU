# Copyright (c) Opendatalab. All rights reserved.
"""Unit tests for E03 tracked-spacing repair, inline hyphen dedup, and Hybrid VLM text recognition."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from docvortex.document.pdf import Bbox
from PIL import Image

from mineru.backend.analysis.pdf import hybrid_candidate
from mineru.backend.analysis.pdf.text import native
from mineru.backend.analysis.pdf.text.content import _render_line_content
from mineru.backend.analysis.pdf.text.models import _AnalyzeLine, _AnalyzeSpan
from mineru.types import ContentType


def _make_char(
    text: str,
    idx: int,
    x0: float,
    x1: float,
    *,
    y0: float = 10.0,
    y1: float = 20.0,
    is_generated: bool = False,
    font_name: str = "Helvetica",
    font_flags: int = 0,
    writing_angle: float = 0.0,
) -> dict[str, Any]:
    """Build a synthetic PDFium character record for tracked-spacing tests."""
    return {
        "char": text,
        "char_idx": idx,
        "bbox": Bbox([x0, y0, x1, y1]),
        "tight_bbox": (x0, y0, x1, y1),
        "origin": (x0, y1),
        "writing_angle": writing_angle,
        "rotation": writing_angle,
        "is_generated": is_generated,
        "font": {"name": font_name, "size": y1 - y0, "flags": font_flags, "weight": 400},
    }


def _build_tracked_chars(
    words: list[str],
    *,
    char_w: float = 5.0,
    intra_gap: float = 3.0,
    word_gap: float = 9.0,
    space_kind: str = "gen",
    font_name: str = "Helvetica",
    font_flags: int = 0,
) -> list[dict[str, Any]]:
    """Build a single horizontal line of chars with configurable tracking and word gaps."""
    chars: list[dict[str, Any]] = []
    cursor = 0.0
    idx = 0
    for wi, word in enumerate(words):
        for ci, ch in enumerate(word):
            chars.append(
                _make_char(
                    ch,
                    idx,
                    cursor,
                    cursor + char_w,
                    font_name=font_name,
                    font_flags=font_flags,
                )
            )
            cursor += char_w
            idx += 1
            if ci < len(word) - 1:
                if space_kind == "explicit":
                    chars.append(_make_char(" ", idx, cursor, cursor + intra_gap, font_name=font_name, font_flags=font_flags))
                    idx += 1
                elif space_kind == "gen":
                    chars.append(
                        _make_char(
                            " ",
                            idx,
                            cursor,
                            cursor,
                            y0=20.0,
                            y1=20.0,
                            is_generated=True,
                            font_name=font_name,
                            font_flags=font_flags,
                        )
                    )
                    idx += 1
                cursor += intra_gap
        if wi < len(words) - 1:
            if space_kind == "nbsp":
                chars.append(_make_char(" ", idx, cursor, cursor + 2.0, font_name=font_name, font_flags=font_flags))
                idx += 1
                chars.append(_make_char("\xa0", idx, cursor + 2.0, cursor + 4.0, font_name=font_name, font_flags=font_flags))
                idx += 1
                chars.append(_make_char(" ", idx, cursor + 4.0, cursor + 6.0, font_name=font_name, font_flags=font_flags))
                idx += 1
            elif space_kind == "explicit":
                chars.append(_make_char(" ", idx, cursor, cursor + 2.0, font_name=font_name, font_flags=font_flags))
                idx += 1
                chars.append(_make_char(" ", idx, cursor + 2.0, cursor + 4.0, font_name=font_name, font_flags=font_flags))
                idx += 1
            elif space_kind == "gen":
                chars.append(
                    _make_char(
                        " ",
                        idx,
                        cursor,
                        cursor,
                        y0=20.0,
                        y1=20.0,
                        is_generated=True,
                        font_name=font_name,
                        font_flags=font_flags,
                    )
                )
                idx += 1
            cursor += word_gap
    return chars


def test_tracked_uniform_font_reconstructs_words() -> None:
    """Uniformly tracked generated-space heading collapses intra-word gaps and keeps word breaks."""
    chars = _build_tracked_chars(["ARTICLE", "INFO"], char_w=5.0, intra_gap=3.2, word_gap=9.5, space_kind="gen")
    assert native._looks_like_shattered_tracked_text("A R T I C L E I N F O")
    assert native._reconstruct_tracked_span_text(chars, "A R T I C L E I N F O") == "ARTICLE INFO"


def test_tracked_mixed_explicit_and_generated_display_font() -> None:
    """Mixed explicit and generated spaces (doc-24 style) reconstruct cleanly."""
    chars = _build_tracked_chars(["Table", "of", "contents"], char_w=9.5, intra_gap=2.5, word_gap=6.8, space_kind="none")
    # Insert explicit space after "of" and generated spaces inside words.
    fixed: list[dict[str, Any]] = []
    idx = 0
    for pos, ch in enumerate(chars):
        item = dict(ch)
        item["char_idx"] = idx
        fixed.append(item)
        idx += 1
        if pos == 6:  # after 'f' in 'of'
            fixed.append(_make_char(" ", idx, item["bbox"][2], item["bbox"][2] + 3.0))
            idx += 1
        elif pos in (4, 7, 10):
            fixed.append(_make_char(" ", idx, item["bbox"][2], item["bbox"][2], y0=20.0, y1=20.0, is_generated=True))
            idx += 1
    current = "Ta b le o f c o n te n ts"
    assert native._looks_like_shattered_tracked_text(current)
    assert native._reconstruct_tracked_span_text(fixed, current) == "Table of contents"


def test_explicit_single_space_and_nbsp_heading() -> None:
    """Explicit single-space letter-spaced headings separated by NBSP reconstruct cleanly."""
    chars: list[dict[str, Any]] = []
    cursor = 0.0
    idx = 0
    words = ["TABLE", "OF", "CONTENTS"]
    for wi, word in enumerate(words):
        for ci, ch in enumerate(word):
            chars.append(_make_char(ch, idx, cursor, cursor + 5.0))
            cursor += 5.0
            idx += 1
            if ci < len(word) - 1:
                chars.append(_make_char(" ", idx, cursor, cursor + 2.0))
                cursor += 2.0
                idx += 1
        if wi < len(words) - 1:
            for sp in (" ", "\xa0", " "):
                chars.append(_make_char(sp, idx, cursor, cursor + 2.0))
                cursor += 2.0
                idx += 1
    raw = "T A B L E \xa0 O F \xa0 C O N T E N T S"
    assert native._looks_like_shattered_tracked_text(raw)
    assert native._reconstruct_tracked_span_text(chars, raw) == "TABLE OF CONTENTS"


def test_proportional_widths_override_bogus_fixed_pitch_flag() -> None:
    """Proportional font with bogus FixedPitch descriptor bit (doc-19 SourceSansPro-Bold) still repairs."""
    widths = [5.84, 6.05, 5.56, 5.06, 5.18, 5.84, 5.14, 5.06]
    chars: list[dict[str, Any]] = []
    cursor = 0.0
    idx = 0
    for ci, (ch, w) in enumerate(zip("ABSTRACT", widths)):
        chars.append(_make_char(ch, idx, cursor, cursor + w, font_name="SourceSansPro-Bold", font_flags=524321))
        cursor += w
        idx += 1
        if ci < len(widths) - 1:
            chars.append(_make_char(" ", idx, cursor, cursor + 2.0, font_name="SourceSansPro-Bold", font_flags=524321))
            cursor += 2.0
            idx += 1
    assert native._reconstruct_tracked_span_text(chars, "A B S T R A C T") == "ABSTRACT"


@pytest.mark.parametrize(
    ("kind", "expected_none"),
    [("normal_prose", True), ("monospace_name", True), ("monospace_flag", True), ("numeric_row", True)],
)
def test_tracked_counterexamples_left_unchanged(kind: str, expected_none: bool) -> None:
    """Normal prose, monospace fonts, and numeric rows must never be collapsed."""
    if kind == "normal_prose":
        chars = _build_tracked_chars(["Normal", "body", "text"], char_w=5.0, intra_gap=0.0, word_gap=3.0, space_kind="none")
        raw = "N o r m a l b o d y"
    elif kind == "monospace_name":
        chars = _build_tracked_chars(
            ["CODE", "LINE"], char_w=5.0, intra_gap=3.0, word_gap=9.0, space_kind="gen", font_name="CourierNew"
        )
        raw = "C O D E L I N E"
    elif kind == "monospace_flag":
        chars = _build_tracked_chars(["CODE", "LINE"], char_w=5.0, intra_gap=3.0, word_gap=9.0, space_kind="gen", font_flags=1)
        raw = "C O D E L I N E"
    else:
        chars = _build_tracked_chars(["1234", "5678"], char_w=5.0, intra_gap=3.0, word_gap=9.0, space_kind="gen")
        raw = "1 2 3 4 5 6 7 8"
    result = native._reconstruct_tracked_span_text(chars, raw)
    assert (result is None) is expected_none


def test_code_span_skips_tracked_repair_in_fill_char_in_spans() -> None:
    """Spans marked _native_tight_spacing=False (code/algorithm) bypass tracked repair."""
    chars = _build_tracked_chars(["CODE", "VAR"], char_w=5.0, intra_gap=3.2, word_gap=9.5, space_kind="gen")
    span = _AnalyzeSpan(
        ContentType.TEXT,
        (0.0, 0.0, 200.0, 30.0),
        metadata={"chars": [], "height": 20.0, "width": 200.0, "_native_tight_spacing": False},
    )
    native.fill_char_in_spans([span], chars, 20.0, detect_scripts=False)
    assert "CODE" not in span.content


def test_render_line_content_dedups_touching_text_inline_math_hyphen() -> None:
    """Touching word-hyphen + inline-math leading minus collapses the duplicate hyphen."""
    line = _AnalyzeLine(
        bbox=(0.0, 0.0, 120.0, 12.0),
        spans=[
            _AnalyzeSpan(ContentType.TEXT, (0.0, 0.0, 60.0, 12.0), content="select the top-"),
            _AnalyzeSpan(ContentType.INLINE_EQUATION, (61.0, 0.0, 82.0, 12.0), content="\\(-k_{E}\\)", content_format="text_with_inline_math"),
            _AnalyzeSpan(ContentType.TEXT, (84.0, 0.0, 120.0, 12.0), content="items"),
        ],
    )
    assert _render_line_content(line) == "select the top-\\(k_{E}\\) items"


@pytest.mark.parametrize(
    ("prev_text", "math_bbox", "math_text", "expected"),
    [
        # Non-overlapping gap exceeds 0.5 * height -> preserve space and minus.
        ("select the top-", (80.0, 0.0, 100.0, 12.0), "\\(-k_{E}\\)", "select the top- \\(-k_{E}\\)"),
        # Single-letter prefix is not a word hyphen -> preserve space and minus.
        ("x-", (61.0, 0.0, 82.0, 12.0), "\\(-k_{E}\\)", "x- \\(-k_{E}\\)"),
    ],
)
def test_render_line_content_hyphen_dedup_counterexamples(
    prev_text: str, math_bbox: tuple[float, float, float, float], math_text: str, expected: str
) -> None:
    """Distant math spans and non-word hyphens are never collapsed."""
    line = _AnalyzeLine(
        bbox=(0.0, 0.0, 120.0, 12.0),
        spans=[
            _AnalyzeSpan(ContentType.TEXT, (0.0, 0.0, 60.0, 12.0), content=prev_text),
            _AnalyzeSpan(ContentType.INLINE_EQUATION, math_bbox, content=math_text, content_format="text_with_inline_math"),
        ],
    )
    assert _render_line_content(line) == expected


def test_hybrid_candidate_uses_batch_recognize_text(monkeypatch: pytest.MonkeyPatch) -> None:
    """_process_single_hybrid_page routes inline crops to batch_recognize_text, not equation layout extraction."""
    img = Image.new("RGB", (64, 64), "white")
    crop = Image.new("RGB", (16, 12), "white")
    fake_batch = SimpleNamespace(crops=[object()], images=[crop])
    fake_inputs = SimpleNamespace(
        images_pil_list=[img],
        np_images=[np.zeros((64, 64, 3), dtype=np.uint8)],
        vl_style_layout_blocks=[[]],
        high_vlm_blocks=[[]],
        accepted_native_tables=[[]],
        inline_recognition=fake_batch,
        inline_outputs=None,
        close=MagicMock(),
    )
    monkeypatch.setattr(hybrid_candidate, "local_model_stage", lambda _dev: nullcontext())
    monkeypatch.setattr(hybrid_candidate, "_prepare_pdf_window", lambda *a, **k: fake_inputs)
    monkeypatch.setattr(
        hybrid_candidate,
        "rescue_borderline_text_blocks",
        lambda **k: (k["high_vlm_blocks"], k["accepted_native_tables"], []),
    )
    monkeypatch.setattr(hybrid_candidate, "_inference_options", lambda *a, **k: {"images": [img], "blocks_list": [[]]})
    monkeypatch.setattr(hybrid_candidate, "_prepare_window_result", lambda _inputs, res, **k: res)
    monkeypatch.setattr(hybrid_candidate, "_finish_pdf_window", lambda _inputs, res, **k: res)
    monkeypatch.setattr(hybrid_candidate, "_segment", lambda *a, **k: [])

    predictor = MagicMock()
    predictor.batch_extract_with_layout.return_value = [[]]
    predictor.batch_recognize_text.return_value = [r"\(d = 1.67\)"]
    model = SimpleNamespace(device="cpu", layout_model=None, ocr_model=None)

    hybrid_candidate._process_single_hybrid_page(
        b"",
        MagicMock(),
        0,
        1,
        parse_mode="txt",
        image_analysis=False,
        hybrid_model=model,
        vlm_predictor=predictor,
    )
    predictor.batch_extract_with_layout.assert_called_once()
    predictor.batch_recognize_text.assert_called_once_with([crop])
    assert fake_inputs.inline_outputs == [r"\(d = 1.67\)"]
    assert not hasattr(hybrid_candidate, "_inline")
    crop.close()
    img.close()
