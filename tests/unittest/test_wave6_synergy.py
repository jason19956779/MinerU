# Copyright (c) Opendatalab. All rights reserved.
"""Unit tests for Wave 6 opt-in cross-modal synergy arms (W6-1..W6-4, all default OFF)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image, ImageDraw

from mineru.backend.analysis.pdf.corrupt_txt_escalation import (
    aio_escalate_corrupt_txt_blocks,
    corrupt_txt_vlm_escalation_enabled,
    escalate_corrupt_txt_blocks,
    find_corrupt_txt_blocks,
)
from mineru.backend.analysis.pdf.equation_retry import (
    equation_oracle_v2_enabled,
    equation_structural_defect,
    extract_clean_native_equation_invariants,
    should_accept_equation_oracle_retry,
)
from mineru.backend.analysis.pdf.hybrid_candidate import _inline_oracle_vetos_replacement
from mineru.backend.analysis.pdf.native_index import _extract_native_index_block_text
from mineru.backend.analysis.pdf.tables import (
    _native_table_rejection_reason,
    _native_table_strict_gate_enabled,
    _postprocess_vlm_table_html_for_window,
)
from mineru.backend.analysis.pdf.text.native_math_detector import (
    collect_uncovered_native_math_formula_items,
    native_math_detector_enabled,
)


def _mk_char(
    ch: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    font: str = "Times-Roman",
    render_mode: int = 0,
    visible: bool = True,
    char_idx: int = 0,
) -> dict[str, Any]:
    return {
        "char": ch,
        "bbox": [x0, y0, x1, y1],
        "origin": (x0, y1),
        "rotation": 0.0,
        "writing_angle": 0.0,
        "font": {"name": font, "size": 10.0, "flags": 0, "weight": 400},
        "char_idx": char_idx,
        "source_indices": (char_idx,),
        "raw_code": ord(ch[0]) if ch else 0,
        "text_object_id": 0,
        "text_render_mode": render_mode,
        "text_is_visible": visible,
        "is_generated": False,
    }


def _mk_line_chars(
    text: str,
    x0: float = 10.0,
    y0: float = 10.0,
    step: float = 6.0,
    h: float = 10.0,
    *,
    font: str = "Times-Roman",
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    cx = x0
    for idx, ch in enumerate(text):
        out.append(_mk_char(ch, cx, y0, cx + step, y0 + h, font=font, char_idx=idx))
        cx += step
    return out


def test_w6_all_flags_default_off(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "MINERU_EQUATION_ORACLE_V2",
        "MINERU_NATIVE_TABLE_STRICT_GATE",
        "MINERU_HYBRID_VLM_ESCALATE_CORRUPT_TXT",
        "MINERU_NATIVE_MATH_DETECTOR",
    ):
        monkeypatch.delenv(var, raising=False)
    assert equation_oracle_v2_enabled() is False
    assert _native_table_strict_gate_enabled() is False
    assert corrupt_txt_vlm_escalation_enabled() is False
    assert native_math_detector_enabled() is False


def test_w6_1_equation_oracle_structural_numeric_veto_and_abstention() -> None:
    # Structural defect detection and repair acceptance
    assert equation_structural_defect(r"\left( x + 1 )") == "unmatched_left_right"
    assert equation_structural_defect(r"{a + b") == "unbalanced_braces"
    assert equation_structural_defect(r"\mathcal{} x") == "empty_macro"
    assert equation_structural_defect(r"x + $ y") == "unescaped_dollar"
    assert equation_structural_defect(r"\begin{pmatrix} 1 \end{bmatrix}") == "mismatched_env"
    assert equation_structural_defect(r"\left( x + 1 \right)") is None

    clean_chars = _mk_line_chars("y = −0.45 x + 1.20")
    inv = extract_clean_native_equation_invariants(clean_chars)
    assert inv is not None and inv["neg_nums"] == 1
    assert should_accept_equation_oracle_retry(r"\left( y = -0.45 x + 1.20 )", r"\left( y = -0.45 x + 1.20 \right)", inv)
    # Sign flip vetoed even when fixing structural defect
    assert not should_accept_equation_oracle_retry(
        r"\left( y = -0.45 x + 1.20 )", r"\left( y = 0.45 x + 1.20 \right)", inv
    )
    # Numeric recall improvement accepted; unchanged/lossy rejected
    assert should_accept_equation_oracle_retry(r"y = -0.45 x", r"y = -0.45 x + 1.20", inv)
    assert not should_accept_equation_oracle_retry(r"y = -0.45 x + 1.20", r"y = -0.45 x", inv)

    # Abstention on CMMI / PUA fonts
    assert extract_clean_native_equation_invariants(_mk_line_chars("x = 1", font="ABCDEE+CMMI10")) is None
    assert extract_clean_native_equation_invariants(_mk_line_chars("x = \ue001")) is None

    # Inline oracle veto protects verified signed numbers in pass-1 valid inline output
    assert _inline_oracle_vetos_replacement(r"\(y = -0.45\)", r"\(y = 0.45\)", clean_chars) is True
    assert _inline_oracle_vetos_replacement(r"\(y = -0.45\)", r"\(y = -0.45 + 1.20\)", clean_chars) is False


def test_w6_2_table_provenance_pop_strict_gate_and_native_index_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. _table_source provenance tag is popped cleanly before serialization
    page_blocks = [
        {
            "type": "table",
            "bbox": [0.0, 0.0, 1.0, 1.0],
            "content": "<table><tr><td>A</td></tr></table>",
            "_table_source": "native",
        }
    ]
    fake_page = SimpleNamespace(
        size=(100.0, 100.0),
        get_chars=lambda: [],
        get_chars_with_geometry=lambda: SimpleNamespace(chars=[]),
    )
    _postprocess_vlm_table_html_for_window(
        [page_blocks], [fake_page], [{"scale": 1.0}], parse_mode="txt", page_text_geometries=[None]
    )
    assert "_table_source" not in page_blocks[0]

    # 2. Stage-1 strict gate checks rectangularity and signed numeric recall (OFF by default)
    non_rect = "<table><tr><td>A</td><td>B</td></tr><tr><td>1</td></tr></table>"
    assert _native_table_rejection_reason(non_rect, fake_page, (0.0, 0.0, 100.0, 100.0)) is None

    monkeypatch.setenv("MINERU_NATIVE_TABLE_STRICT_GATE", "1")
    assert _native_table_rejection_reason(non_rect, fake_page, (0.0, 0.0, 100.0, 100.0)) == "non_rectangular"

    num_chars = _mk_line_chars("1.0 2.0 3.0 4.0 5.0 -6.0", x0=5.0, y0=10.0, step=3.5)
    num_page = SimpleNamespace(size=(200.0, 100.0), get_chars=lambda: num_chars)
    flipped_html = "<table><tr><td>1.0</td><td>2.0</td><td>3.0</td></tr><tr><td>4.0</td><td>5.0</td><td>6.0</td></tr></table>"
    assert _native_table_rejection_reason(flipped_html, num_page, (0.0, 0.0, 200.0, 100.0)) == "low_numeric_recall"

    # 3. native_index alnum recall guard & 2-col TOC gutter guard vs clean single-col TOC
    import mineru.backend.analysis.pdf.native_index as ni

    def _run_index(chars: list[dict[str, Any]], filled_spans: list[Any], raw_content: str) -> str | None:
        orig_fill = ni._fill_native_pdf_text_spans
        orig_group = ni._group_page_spans_by_block
        orig_lines = ni._lines_to_block_content
        orig_get_lines = ni.get_lines_from_chars
        try:
            ni.get_lines_from_chars = lambda _c: [
                {"bbox": (10.0, 10.0, 180.0, 20.0)},
                {"bbox": (10.0, 30.0, 180.0, 40.0)},
            ]
            ni._fill_native_pdf_text_spans = lambda *a, **k: filled_spans
            ni._group_page_spans_by_block = lambda *a, **k: {0: []}
            ni._lines_to_block_content = lambda *a, **k: raw_content
            geom = SimpleNamespace(chars=chars)
            blk = {"type": "index", "bbox": [0.0, 0.0, 1.0, 1.0]}
            return _extract_native_index_block_text(fake_page, None, 1.0, (200.0, 200.0), blk, geom)
        finally:
            ni.get_lines_from_chars = orig_get_lines
            ni._fill_native_pdf_text_spans = orig_fill
            ni._group_page_spans_by_block = orig_group
            ni._lines_to_block_content = orig_lines

    toc_chars = _mk_line_chars("Chapter One Intro .... 1", x0=10.0, y0=10.0, step=4.0)
    toc_chars += _mk_line_chars("Chapter Two Methods .. 12", x0=10.0, y0=30.0, step=4.0)
    # Single-col TOC with dot leader passes
    single_spans = [
        SimpleNamespace(bbox=(10.0, 10.0, 180.0, 20.0), content="Chapter One Intro 1"),
        SimpleNamespace(bbox=(10.0, 30.0, 180.0, 40.0), content="Chapter Two Methods 12"),
    ]
    assert _run_index(toc_chars, single_spans, "Chapter One Intro 1\nChapter Two Methods 12") is not None
    # Low alnum recall rejected
    assert _run_index(toc_chars, single_spans, "One\nTwo") is None
    # 2-column TOC with wide internal gutter rejected
    two_col_spans = []
    for r in range(4):
        y = 10.0 + r * 20.0
        two_col_spans.append(SimpleNamespace(bbox=(10.0, y, 70.0, y + 10.0), content="Alpha Beta"))
        two_col_spans.append(SimpleNamespace(bbox=(120.0, y, 180.0, y + 10.0), content="Gamma Delta"))
    assert _run_index(toc_chars, two_col_spans, "Chapter One Intro 1\nChapter Two Methods 12") is None


def test_w6_3_corrupt_txt_escalation_sync_async_and_counterexamples(monkeypatch: pytest.MonkeyPatch) -> None:
    # Build image with ink block (top) and blank flat shaded callout (bottom)
    im = Image.new("RGB", (200, 200), color=(255, 255, 255))
    draw = ImageDraw.Draw(im)
    for x in range(15, 160, 10):
        draw.rectangle([x, 15, x + 4, 35], fill=(0, 0, 0))
    draw.rectangle([10, 110, 190, 180], fill=(230, 235, 240))

    pua_chars = _mk_line_chars("\ue010\ue011\ue012\ue013ab", x0=10.0, y0=60.0)
    bullet_chars = _mk_line_chars("\uf0b7 Normal bullet text here", x0=10.0, y0=85.0)
    all_chars = pua_chars + bullet_chars

    class _FakeDoc:
        def __getitem__(self, _idx: int) -> Any:
            return SimpleNamespace(size=(200.0, 200.0), get_char_count=lambda: len(all_chars), get_chars=lambda: all_chars)

    blocks = [
        {"type": "text", "bbox": [0.05, 0.05, 0.9, 0.22], "content": None},  # 0-char with ink -> escalate
        {"type": "text", "bbox": [0.05, 0.28, 0.9, 0.38], "content": None},  # high PUA -> escalate
        {"type": "text", "bbox": [0.05, 0.40, 0.9, 0.50], "content": None},  # stray \uf0b7 bullet -> skip
        {"type": "text", "bbox": [0.05, 0.55, 0.9, 0.90], "content": None},  # flat shaded blank box -> skip
    ]

    flagged = find_corrupt_txt_blocks(_FakeDoc(), 0, [blocks], [im])
    assert [(f["block_idx"], f["reason"]) for f in flagged] == [
        (0, "outlined_zero_char"),
        (1, "high_pua_or_ctrl"),
    ]

    class _FakePredictor:
        def batch_extract_with_layout(
            self, *, images: Any, blocks_list: Any, image_analysis: bool
        ) -> list[list[dict[str, Any]]]:
            return [[{"type": blks[0]["type"], "content": f"rescued_{i}"}] for i, blks in enumerate(blocks_list)]

        async def aio_batch_extract_with_layout(
            self, *, images: Any, blocks_list: Any, image_analysis: bool
        ) -> list[list[dict[str, Any]]]:
            return self.batch_extract_with_layout(images=images, blocks_list=blocks_list, image_analysis=image_analysis)

    # Default OFF does nothing
    monkeypatch.delenv("MINERU_HYBRID_VLM_ESCALATE_CORRUPT_TXT", raising=False)
    assert escalate_corrupt_txt_blocks(_FakeDoc(), 0, [blocks], [im], _FakePredictor()) == 0
    assert blocks[0]["content"] is None

    monkeypatch.setenv("MINERU_HYBRID_VLM_ESCALATE_CORRUPT_TXT", "1")
    sync_blocks = [dict(b) for b in blocks]
    async_blocks = [dict(b) for b in blocks]
    assert escalate_corrupt_txt_blocks(_FakeDoc(), 0, [sync_blocks], [im], _FakePredictor()) == 2
    assert asyncio.run(aio_escalate_corrupt_txt_blocks(_FakeDoc(), 0, [async_blocks], [im], _FakePredictor())) == 2
    assert sync_blocks == async_blocks
    assert sync_blocks[0]["content"] == "rescued_0"
    assert sync_blocks[1]["content"] == "rescued_1"
    assert sync_blocks[2]["content"] is None
    assert sync_blocks[3]["content"] is None


def test_w6_4_native_math_detector_positives_and_non_cjk_counterexamples(monkeypatch: pytest.MonkeyPatch) -> None:
    page_blocks = [{"type": "text", "bbox": [0.0, 0.0, 1.0, 1.0]}]
    # Default OFF returns empty
    monkeypatch.delenv("MINERU_NATIVE_MATH_DETECTOR", raising=False)
    pos_math_uni = _mk_line_chars("𝒫raw", y0=20.0)
    assert collect_uncovered_native_math_formula_items(pos_math_uni, (400.0, 400.0), (400, 400), page_blocks, []) == []

    monkeypatch.setenv("MINERU_NATIVE_MATH_DETECTOR", "1")

    def _detect(chars: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return collect_uncovered_native_math_formula_items(chars, (400.0, 400.0), (400, 400), page_blocks, [])

    # Positives:
    assert len(_detect(_mk_line_chars("𝒫raw", y0=20.0))) == 1
    assert len(_detect(_mk_line_chars("x ∈ S", y0=20.0))) == 1
    # Norm/bar + subscript |s_i|tok where 'i' is dropped subscript
    norm_chars = [
        _mk_char("|", 10.0, 20.0, 13.0, 30.0),
        _mk_char("s", 13.0, 20.0, 18.0, 30.0),
        _mk_char("i", 18.0, 24.0, 21.0, 31.0),
        _mk_char("|", 21.0, 20.0, 24.0, 30.0),
        _mk_char("t", 24.0, 24.0, 27.0, 31.0),
        _mk_char("o", 27.0, 24.0, 30.0, 31.0),
        _mk_char("k", 30.0, 24.0, 33.0, 31.0),
    ]
    assert len(_detect(norm_chars)) == 1
    # TeX math font run (CMMI10)
    assert len(_detect(_mk_line_chars("xy", y0=20.0, font="ABCDEF+CMMI10"))) == 1

    # Non-CJK counterexamples MUST NOT trigger:
    for prose in ("λόγος", "τέλος", "CO2", "H2O", "Ca2+", "10 μm", "37 °C", "p < 0.05", "α-helix", "A → B", "• item"):
        assert _detect(_mk_line_chars(prose, y0=20.0)) == [], f"Unexpected false positive for {prose!r}"
    # Isolated single Greek word in CMMI font stays ignored
    assert _detect(_mk_line_chars("λόγος", y0=20.0, font="CMMI10")) == []
