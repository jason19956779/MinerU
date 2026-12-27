# Copyright (c) Opendatalab. All rights reserved.
"""Unit tests for Option 1 next-gen Hybrid TXT optimizations and counterexamples."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from PIL import Image

from mineru.backend.analysis.pdf.dual_tier_ocr import (
    _check_uncovered_ink_guard,
    apply_fast_ocr_priority,
    restore_fast_ocr_blocks,
)
from mineru.backend.analysis.pdf.native_index import (
    _clean_index_text,
    _is_shattered_kerning_toc,
    apply_native_txt_index_priority,
)
from mineru.backend.analysis.pdf.ocr import _partition_native_txt_ocr_det_blocks
from mineru.backend.analysis.pdf.tables import (
    _check_slanet_native_table_gate,
    _clip_table_bbox_for_sibling_captions,
    _extract_slanet_native_table_lines,
    _split_native_high_table_blocks,
    _try_recover_slanet_native_table,
    _try_recover_vector_banded_native_table,
)
from mineru.backend.analysis.pdf.text.icon_fonts import (
    collect_uncovered_proprietary_symbol_formula_items,
    is_proprietary_symbol_font_name,
)
from mineru.types import BlockType


def _char(
    ch: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    char_idx: int = 0,
    font_name: str = "Times-Roman",
    writing_angle: float = 0.0,
    rotation: float = 0.0,
    render_mode: int = 0,
) -> dict[str, Any]:
    from docvortex.document.pdf.text._contracts import Bbox

    fx0, fy0, fx1, fy1 = float(x0), float(y0), float(x1), float(y1)
    return {
        "char": ch,
        "char_idx": char_idx,
        "bbox": Bbox([fx0, fy0, fx1, fy1]),
        "origin": (fx0, fy1),
        "font": {"name": font_name, "flags": 0, "size": max(1.0, fy1 - fy0), "weight": 400},
        "source_indices": (char_idx,),
        "raw_code": ord(ch[0]) if ch else 0,
        "text_object_id": 0,
        "writing_angle": float(writing_angle),
        "rotation": float(rotation),
        "text_render_mode": render_mode,
        "text_is_visible": render_mode not in (3, 7),
        "is_generated": False,
    }


@dataclass
class _FakeGeom:
    chars: list[dict[str, Any]]
    tight_bboxes: dict[int, tuple[float, float, float, float]]
    origins: dict[int, tuple[float, float]]


@dataclass
class _FakePage:
    size: tuple[float, float]
    geom: _FakeGeom

    def get_chars_with_geometry(self) -> _FakeGeom:
        return self.geom


def test_clean_index_text_strips_dot_leaders() -> None:
    raw = "1 Introduction . . . . . . . . . . . . . 4\n2 Methods … 10\n"
    cleaned = _clean_index_text(raw)
    assert cleaned == "1 Introduction 4\n2 Methods 10"


def test_shattered_kerning_toc_rejects_doc24_pattern() -> None:
    assert _is_shattered_kerning_toc(
        "TABLE OF CON TEN TS 2\nEXECUTIVE SUMMARY 3\nSINGLE-CASE DESIGNS USIN G R 4"
    )
    assert not _is_shattered_kerning_toc(
        "1 Introduction 4\n2 Preliminaries 5\nTABLE OF CONTENTS 2\nANALYSIS OF AI AND VR 6"
    )


def test_native_index_rejects_proprietary_symbol_font_and_env_disable(monkeypatch: pytest.MonkeyPatch) -> None:
    chars = [
        _char("A", 10, 10, 18, 20, char_idx=0, font_name="AdvMPi-One"),
        _char("B", 20, 10, 28, 20, char_idx=1),
        _char("C", 30, 10, 38, 20, char_idx=2),
        _char("D", 40, 10, 48, 20, char_idx=3),
    ]
    geom = _FakeGeom(chars=chars, tight_bboxes={}, origins={})
    page = _FakePage(size=(100.0, 100.0), geom=geom)
    img = Image.new("RGB", (100, 100), (255, 255, 255))
    try:
        blocks = [[{"type": BlockType.INDEX, "bbox": [0.0, 0.0, 1.0, 1.0], "angle": 0}]]
        accepted = apply_native_txt_index_priority(
            blocks, [page], [{"img_pil": img, "scale": 1.0}], page_text_geometries=[geom]
        )
        assert accepted == 0
        assert "content" not in blocks[0][0]

        monkeypatch.setenv("MINERU_NATIVE_INDEX_PRIORITY", "0")
        assert (
            apply_native_txt_index_priority(blocks, [page], [{"img_pil": img, "scale": 1.0}], page_text_geometries=[geom]) == 0
        )
    finally:
        img.close()


def test_split_native_high_table_blocks_also_withholds_preextracted_index() -> None:
    blocks = [
        [
            {"type": BlockType.PARAGRAPH_TITLE, "bbox": [0.1, 0.1, 0.5, 0.15]},
            {"type": BlockType.INDEX, "bbox": [0.1, 0.2, 0.9, 0.8], "content": "1 Intro 1\n2 Methods 2"},
            {
                "type": BlockType.TABLE,
                "bbox": [0.1, 0.81, 0.9, 0.95],
                "content": "<table><tbody><tr><td>a</td></tr></tbody></table>",
            },
            {"type": BlockType.TABLE, "bbox": [0.1, 0.96, 0.9, 0.99]},
        ]
    ]
    vlm_blocks, accepted = _split_native_high_table_blocks(blocks)
    assert len(vlm_blocks[0]) == 2
    assert {b["type"] for b in vlm_blocks[0]} == {BlockType.PARAGRAPH_TITLE, BlockType.TABLE}
    assert {b["type"] for b in accepted[0]} == {BlockType.INDEX, BlockType.TABLE}


@dataclass
class _FakeTablePage:
    geometry: _FakeGeom


def test_slanet_native_table_gate_accepts_clean_and_rejects_defects() -> None:
    page = _FakeTablePage(geometry=_FakeGeom(chars=[], tight_bboxes={}, origins={}))
    good_html = "<table><tbody><tr><td>Group</td><td>Mean</td></tr><tr><td>A</td><td>12.5</td></tr></tbody></table>"
    assert _check_slanet_native_table_gate(good_html, "Group Mean A 12.5", page, (0, 0, 100, 100)) is None

    non_rect = "<table><tbody><tr><td>Group</td><td>Mean</td></tr><tr><td>A</td></tr></tbody></table>"
    assert _check_slanet_native_table_gate(non_rect, "Group Mean A", page, (0, 0, 100, 100)) == "non_rectangular"

    collapsed = "<table><tbody><tr><td>Group Mean</td></tr><tr><td>A 12.5</td></tr></tbody></table>"
    assert _check_slanet_native_table_gate(collapsed, "Group Mean A 12.5", page, (0, 0, 100, 100)) == "collapsed_single_col"

    dropped_num = "<table><tbody><tr><td>Group</td><td>Mean</td></tr><tr><td>A</td><td>12.5</td></tr></tbody></table>"
    res = _check_slanet_native_table_gate(dropped_num, "Group Mean A 12.5 99.1", page, (0, 0, 100, 100))
    assert res is not None and res.startswith("low_char_coverage:")

    dropped_num_only = "<table><tbody><tr><td>Group</td><td>99</td></tr><tr><td>A</td><td>12</td></tr></tbody></table>"
    res_num = _check_slanet_native_table_gate(dropped_num_only, "Group 99 A 12 45", page, (0, 0, 100, 100))
    assert res_num is not None


def test_try_recover_slanet_rejects_rotated_formula_and_symbol_font(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MINERU_SLANET_NATIVE_TABLES", "1")

    class _StubModel:
        def predict(self, crop: np.ndarray, ocr_result: list[Any]) -> tuple[str, None, None, float]:
            del crop, ocr_result
            return "<table><tbody><tr><td>A</td><td>1</td></tr><tr><td>B</td><td>2</td></tr></tbody></table>", None, None, 0.0

    np_img = np.full((100, 100, 3), 255, dtype=np.uint8)
    chars = [
        _char("A", 10, 10, 18, 20, char_idx=0),
        _char("1", 50, 10, 58, 20, char_idx=1),
        _char("B", 10, 30, 18, 40, char_idx=2),
        _char("2", 50, 30, 58, 40, char_idx=3),
        _char("C", 10, 50, 18, 60, char_idx=4),
        _char("D", 10, 70, 18, 80, char_idx=5),
    ]
    tpage = _FakeTablePage(geometry=_FakeGeom(chars=chars, tight_bboxes={}, origins={}))
    common_kw: dict[str, Any] = {
        "wireless_table_model": _StubModel(),
        "page_np_image": np_img,
        "table_pixel_bbox": (0.0, 0.0, 100.0, 100.0),
        "table_pdf_bbox": (0.0, 0.0, 100.0, 100.0),
        "table_page": tpage,
        "native_page_size": (100.0, 100.0),
        "sentinel_map": {},
        "decoded_char_indices": frozenset(),
    }

    html_rot, reason_rot = _try_recover_slanet_native_table(angle=90, layout_res=[], **common_kw)
    assert html_rot is None and reason_rot == "rotated"

    html_eq, reason_eq = _try_recover_slanet_native_table(
        angle=0, layout_res=[{"label": "inline_formula", "bbox": [10, 10, 20, 20]}], **common_kw
    )
    assert html_eq is None and reason_eq == "formula_overlap"

    sym_chars = list(chars)
    sym_chars[0] = _char("5", 10, 10, 18, 20, char_idx=0, font_name="ABCDEF+AdvMPi-One")
    sym_page = _FakeTablePage(geometry=_FakeGeom(chars=sym_chars, tight_bboxes={}, origins={}))
    kw_sym = dict(common_kw, table_page=sym_page)
    html_sym, reason_sym = _try_recover_slanet_native_table(angle=0, layout_res=[], **kw_sym)
    assert html_sym is None and reason_sym == "unsafe_font_or_vertical"


def test_partition_native_txt_ocr_det_blocks_guards() -> None:
    upright_chars = [
        _char("H", 10, 10, 16, 20, char_idx=0),
        _char("i", 17, 10, 21, 20, char_idx=1),
        _char("X", 10, 40, 16, 50, char_idx=2),
        _char("Y", 17, 40, 23, 50, char_idx=3),
        _char("R", 10, 70, 16, 80, char_idx=4, rotation=90.0),
    ]
    geom = _FakeGeom(chars=upright_chars, tight_bboxes={}, origins={})
    page = _FakePage(size=(100.0, 100.0), geom=geom)
    img = Image.new("RGB", (200, 200), (255, 255, 255))
    try:
        model_list = [
            [
                {"type": BlockType.TEXT, "bbox": [0.05, 0.05, 0.30, 0.25], "angle": 0},  # clean -> bypass
                {"type": BlockType.TEXT, "bbox": [0.05, 0.35, 0.30, 0.55], "angle": 0},  # formula overlap -> keep on det
                {"type": BlockType.TEXT, "bbox": [0.05, 0.65, 0.30, 0.85], "angle": 0},  # rotated glyph -> keep on det
                {"type": BlockType.CODE, "bbox": [0.05, 0.05, 0.30, 0.25], "angle": 0},  # CODE -> keep on det
            ]
        ]
        mfd_res = [[{"label": "inline_formula", "bbox": [20.0, 80.0, 40.0, 100.0]}]]
        filtered, native_res = _partition_native_txt_ocr_det_blocks(
            model_list,
            mfd_res,
            {BlockType.TEXT, BlockType.CODE},
            images_list=[{"img_pil": img, "scale": 2.0}],
            pdf_pages=[page],
            page_text_geometries=[geom],
        )
        assert len(filtered[0]) == 3
        assert len(native_res[0]) >= 1
    finally:
        img.close()


def test_proprietary_symbol_font_rescue_creates_contextual_inline_crop() -> None:
    assert is_proprietary_symbol_font_name("ABCDEF+AdvMPi-One")
    assert is_proprietary_symbol_font_name("AdvEls-ent4")
    assert not is_proprietary_symbol_font_name("AdvP49811")
    assert not is_proprietary_symbol_font_name("Times-Roman")

    # Simulate "(M 5 21.48)" where '5' is AdvMPi-One '='
    text_spec = [
        ("(", "Times-Roman", 10, 14),
        ("M", "Times-Roman", 15, 23),
        (" ", "Times-Roman", 24, 26),
        ("5", "ABCDEF+AdvMPi-One", 27, 34),
        (" ", "Times-Roman", 35, 37),
        ("2", "Times-Roman", 38, 43),
        ("1", "Times-Roman", 44, 49),
        (".", "Times-Roman", 50, 52),
        ("4", "Times-Roman", 53, 58),
        ("8", "Times-Roman", 59, 64),
        (")", "Times-Roman", 65, 69),
    ]
    chars = [
        _char(ch, x0, 20.0, x1, 30.0, char_idx=i, font_name=fn) for i, (ch, fn, x0, x1) in enumerate(text_spec)
    ]
    # Add another AdvMPi-One char already covered by an existing inline_formula -> must be ignored.
    chars.append(_char("5", 100.0, 20.0, 107.0, 30.0, char_idx=20, font_name="AdvMPi-One"))
    # Add another AdvMPi-One char inside a table -> must be ignored.
    chars.append(_char("5", 50.0, 70.0, 57.0, 80.0, char_idx=21, font_name="AdvMPi-One"))

    page_blocks = [
        {"type": BlockType.TEXT, "bbox": [0.0, 0.1, 1.0, 0.5]},
        {"type": BlockType.TABLE, "bbox": [0.0, 0.6, 1.0, 0.9]},
    ]
    existing_layout = [{"label": "inline_formula", "bbox": [196.0, 36.0, 220.0, 64.0]}]
    items = collect_uncovered_proprietary_symbol_formula_items(
        chars, (200.0, 100.0), (400, 200), page_blocks, existing_layout
    )
    assert len(items) == 1
    assert items[0]["label"] == "inline_formula"
    assert items[0]["_synthetic_symbol_font"] is True
    # Box covers full local token context "(M" through "21.48)" in 2x pixel coords.
    x0, y0, x1, y1 = items[0]["bbox"]
    assert x0 <= 30.0 and x1 >= 128.0
    assert y0 < 40.0 and y1 > 60.0


def test_collect_uncovered_proprietary_symbol_skips_valid_prose_punctuation() -> None:
    """AdvPSSym horizontal ellipsis/smart quotes/em-dash must not trigger synthetic inline_formula crops."""
    chars = [
        _char("f", 10.0, 20.0, 15.0, 30.0, char_idx=0, font_name="AdvPTimes"),
        _char("…", 18.0, 20.0, 28.0, 30.0, char_idx=1, font_name="AdvPSSym"),
        _char("—", 32.0, 20.0, 42.0, 30.0, char_idx=2, font_name="AdvPSSym"),
        _char("“", 46.0, 20.0, 52.0, 30.0, char_idx=3, font_name="AdvPSSym"),
        _char("”", 54.0, 20.0, 60.0, 30.0, char_idx=4, font_name="AdvPSSym"),
        _char("d", 62.0, 20.0, 68.0, 30.0, char_idx=5, font_name="AdvPTimes"),
    ]
    page_blocks = [{"type": BlockType.TEXT, "bbox": [0.0, 0.0, 1.0, 1.0]}]
    assert collect_uncovered_proprietary_symbol_formula_items(chars, (200.0, 100.0), (400, 200), page_blocks, []) == []


def test_extract_slanet_lines_normalizes_soft_hyphen_and_rejects_other_control_chars() -> None:
    soft_chars = [
        _char("a", 10, 10, 16, 20, char_idx=0),
        _char("\u0002", 16, 10, 19, 20, char_idx=1),
        _char("b", 19, 10, 25, 20, char_idx=2),
    ]
    entries, full_text, has_unsafe = _extract_slanet_native_table_lines(soft_chars, (0.0, 0.0, 100.0, 100.0), 1.0, 1.0)
    assert not has_unsafe
    assert "a-b" in full_text
    assert entries and entries[0][1] == "a-b"

    bad_chars = [
        _char("a", 10, 10, 16, 20, char_idx=0),
        _char("\x07", 16, 10, 19, 20, char_idx=1),
        _char("b", 19, 10, 25, 20, char_idx=2),
    ]
    _entries_bad, _full_bad, has_unsafe_bad = _extract_slanet_native_table_lines(bad_chars, (0.0, 0.0, 100.0, 100.0), 1.0, 1.0)
    assert has_unsafe_bad


def test_clip_table_bbox_for_sibling_captions() -> None:
    page_size = (600.0, 800.0)
    table_pdf_bbox = (42.0, 68.8, 557.4, 715.2)  # y=0.086..0.894
    blocks = [
        {"type": "caption", "bbox": [0.072, 0.079, 0.484, 0.092]},  # overlaps top edge (73.6 > 68.8)
        {"type": "caption", "bbox": [0.072, 0.020, 0.484, 0.040]},  # non-overlapping caption
    ]
    clipped = _clip_table_bbox_for_sibling_captions(table_pdf_bbox, blocks, page_size)
    assert clipped[0] == pytest.approx(42.0)
    assert clipped[1] == pytest.approx(0.092 * 800.0)
    assert clipped[2] == pytest.approx(557.4)
    assert clipped[3] == pytest.approx(715.2)

    # Bottom-edge overlapping caption trims ty1 without touching ty0.
    blocks_bot = [{"type": BlockType.TABLE_CAPTION, "bbox": [0.1, 0.880, 0.6, 0.900]}]
    clipped_bot = _clip_table_bbox_for_sibling_captions(table_pdf_bbox, blocks_bot, page_size)
    assert clipped_bot[1] == pytest.approx(68.8)
    assert clipped_bot[3] == pytest.approx(0.880 * 800.0)

    # Non-overlapping or interior captions are untouched.
    blocks_none = [
        {"type": "caption", "bbox": [0.1, 0.01, 0.5, 0.05]},
        {"type": "caption", "bbox": [0.1, 0.40, 0.5, 0.42]},
    ]
    assert _clip_table_bbox_for_sibling_captions(table_pdf_bbox, blocks_none, page_size) == table_pdf_bbox


def _word_chars(
    text: str,
    x0: float,
    y0: float,
    y1: float,
    *,
    char_w: float = 5.0,
    start_idx: int = 0,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    cur_x = x0
    for i, ch in enumerate(text):
        out.append(_char(ch, cur_x, y0, cur_x + char_w, y1, char_idx=start_idx + i))
        cur_x += char_w
    return out


@dataclass
class _FakeLine:
    orientation: str
    bbox: tuple[float, float, float, float]


@dataclass
class _FakeVec:
    drawing_lines: list[_FakeLine]
    path_infos: list[Any]


def test_vector_banded_table_builds_banners_subrows_and_rejects_nested_subheaders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chars: list[dict[str, Any]] = []
    idx = 0
    # Header (y=20..30) across 3 columns: x=20, x=140, x=300
    for text, x0, y0 in (
        ("Activity", 20, 20),
        ("Purpose", 140, 20),
        ("Refs", 300, 20),
        ("PHASE 1: ITEM DEVELOPMENT SECTION", 20, 42),  # center-stroked banner at y=47 crossing col 0->1
        ("Step 1: Domain Specification Details", 140, 62),  # sub-banner crossing col 1->2
        ("Item", 20, 80),
        ("Define scope", 140, 80),
        ("(1)", 300, 80),
        ("details", 20, 92),  # lowercase wrapped continuation stays in same row
        ("Scale", 20, 108),  # fresh uppercase row splits into new <tr>
        ("Draft items", 140, 108),
        ("(2)", 300, 108),
    ):
        chars.extend(_word_chars(text, x0, y0, y0 + 10, start_idx=idx))
        idx += len(text) + 1

    vec = _FakeVec(
        drawing_lines=[
            _FakeLine("horizontal", (15, 16, 390, 16)),
            _FakeLine("horizontal", (15, 36, 390, 36)),
            _FakeLine("horizontal", (15, 47, 390, 47)),  # bisects PHASE 1 banner text
            _FakeLine("horizontal", (15, 126, 390, 126)),
        ],
        path_infos=[],
    )
    tpage = _FakeTablePage(geometry=_FakeGeom(chars=chars, tight_bboxes={}, origins={}))
    # Explicit opt-in enables Stage-2b recovery.
    monkeypatch.setenv("MINERU_VECTOR_BANDED_TABLES", "1")
    html_out, reason = _try_recover_vector_banded_native_table(
        table_page=tpage,
        vector_geometry=vec,
        table_pixel_bbox=(15.0, 15.0, 390.0, 130.0),
        table_pdf_bbox=(15.0, 15.0, 390.0, 130.0),
        native_page_size=(400.0, 200.0),
        angle=0,
        layout_res=[],
    )
    assert reason == "accepted" and html_out is not None
    assert "<th>Activity</th><th>Purpose</th><th>Refs</th>" in html_out
    assert '<td colspan="3">PHASE 1: ITEM DEVELOPMENT SECTION</td>' in html_out
    assert '<td></td><td colspan="2">Step 1: Domain Specification Details</td>' in html_out
    assert "<td>Item<br>details</td>" in html_out
    assert "<td>Scale</td>" in html_out

    # Disabled via default (env unset) and explicit "0".
    monkeypatch.delenv("MINERU_VECTOR_BANDED_TABLES")
    html_def, reason_def = _try_recover_vector_banded_native_table(
        table_page=tpage,
        vector_geometry=vec,
        table_pixel_bbox=(15.0, 15.0, 390.0, 130.0),
        table_pdf_bbox=(15.0, 15.0, 390.0, 130.0),
        native_page_size=(400.0, 200.0),
        angle=0,
        layout_res=[],
    )
    assert html_def is None and reason_def == "disabled"
    monkeypatch.setenv("MINERU_VECTOR_BANDED_TABLES", "0")
    html_off, reason_off = _try_recover_vector_banded_native_table(
        table_page=tpage,
        vector_geometry=vec,
        table_pixel_bbox=(15.0, 15.0, 390.0, 130.0),
        table_pdf_bbox=(15.0, 15.0, 390.0, 130.0),
        native_page_size=(400.0, 200.0),
        angle=0,
        layout_res=[],
    )
    assert html_off is None and reason_off == "disabled"
    monkeypatch.setenv("MINERU_VECTOR_BANDED_TABLES", "1")

    # Reject nested multi-line sub-headers (more tokens on line 2 than top-level col gaps).
    sub_chars: list[dict[str, Any]] = []
    sidx = 0
    for text, x0, y0 in (
        ("Method", 20, 20),
        ("Novelty", 150, 20),
        ("Clarity", 300, 20),
        ("Win", 140, 32),
        ("Tie", 170, 32),
        ("Lose", 200, 32),
        ("Win", 280, 32),
        ("Lose", 315, 32),
        ("Model A", 20, 52),
        ("10", 140, 52),
        ("20", 170, 52),
        ("30", 200, 52),
        ("40", 280, 52),
        ("50", 315, 52),
    ):
        sub_chars.extend(_word_chars(text, x0, y0, y0 + 9, start_idx=sidx))
        sidx += len(text) + 1
    sub_vec = _FakeVec(
        drawing_lines=[
            _FakeLine("horizontal", (15, 16, 390, 16)),
            _FakeLine("horizontal", (15, 46, 390, 46)),
            _FakeLine("horizontal", (15, 68, 390, 68)),
            _FakeLine("horizontal", (15, 86, 390, 86)),
        ],
        path_infos=[],
    )
    sub_page = _FakeTablePage(geometry=_FakeGeom(chars=sub_chars, tight_bboxes={}, origins={}))
    html_sub, reason_sub = _try_recover_vector_banded_native_table(
        table_page=sub_page,
        vector_geometry=sub_vec,
        table_pixel_bbox=(15.0, 15.0, 390.0, 90.0),
        table_pdf_bbox=(15.0, 15.0, 390.0, 90.0),
        native_page_size=(400.0, 200.0),
        angle=0,
        layout_res=[],
    )
    assert html_sub is None and reason_sub == "nested_subheaders"


def test_dual_tier_ocr_ink_guard_and_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    # Unpadded crop (200x40) with dark ink spanning x=10..180, y=12..28.
    crop = np.full((40, 200, 3), 255, dtype=np.uint8)
    crop[12:28, 10:180] = 0
    # Left-clipped detection covering only x=120..180 (shifted by paste=50 -> 170..230).
    clipped_box = np.array([[170, 62], [230, 62], [230, 78], [170, 78]], dtype=np.float32)
    ok_clip, reason_clip = _check_uncovered_ink_guard(crop, [clipped_box], 50, 50)
    assert not ok_clip and ("low_ink_cov" in reason_clip or "horizontal_overhang" in reason_clip)

    # Full-width detection covering x=10..180 (shifted by paste=50 -> 60..230).
    full_box = np.array([[60, 62], [230, 62], [230, 78], [60, 78]], dtype=np.float32)
    ok_full, reason_full = _check_uncovered_ink_guard(crop, [full_box], 50, 50)
    assert ok_full and reason_full == "ok"

    # End-to-end routing test with stub OCR detector/recognizer.
    class _StubDet:
        def batch_predict(
            self, imgs: list[np.ndarray], max_batch_size: int = 8, tqdm_enable: bool = False
        ) -> list[tuple[np.ndarray, float]]:
            del max_batch_size, tqdm_enable
            assert len(imgs) == 2  # formula-overlapping and rotated blocks excluded
            return [
                (np.array([[[60, 62], [230, 62], [230, 78], [60, 78]]], dtype=np.float32), 0.0),  # clean
                (np.array([[[170, 62], [230, 62], [230, 78], [170, 78]]], dtype=np.float32), 0.0),  # left-clipped
            ]

    class _StubOcr:
        text_detector = _StubDet()

        def ocr(self, crops: list[np.ndarray], det: bool = False, tqdm_enable: bool = False) -> list[list[tuple[str, float]]]:
            del det, tqdm_enable
            assert len(crops) == 2
            return [[("SUMMARY AND CONCLUSIONS", 0.999), ("ONS", 0.999)]]

    class _StubCtx:
        ocr_model = _StubOcr()

    page_img = np.full((200, 300, 3), 255, dtype=np.uint8)
    # Block 0 (clean): x=0.0..0.666 (0..200), y=0.0..0.2 (0..40)
    page_img[12:28, 10:180] = 0
    # Block 1 (clipped): x=0.0..0.666 (0..200), y=0.25..0.45 (50..90)
    page_img[62:78, 10:180] = 0
    # Block 2 (formula overlap): x=0.0..0.666, y=0.5..0.7 (100..140)
    page_img[112:128, 10:180] = 0
    # Block 3 (rotated): x=0.0..0.666, y=0.75..0.95 (150..190)
    page_img[162:178, 10:180] = 0

    high_blocks = [
        [
            {"type": BlockType.TEXT, "bbox": [0.0, 0.0, 200.0 / 300.0, 40.0 / 200.0], "angle": 0},
            {"type": BlockType.PARAGRAPH_TITLE, "bbox": [0.0, 50.0 / 200.0, 200.0 / 300.0, 90.0 / 200.0], "angle": 0},
            {"type": BlockType.TEXT, "bbox": [0.0, 100.0 / 200.0, 200.0 / 300.0, 140.0 / 200.0], "angle": 0},
            {"type": BlockType.TEXT, "bbox": [0.0, 150.0 / 200.0, 200.0 / 300.0, 190.0 / 200.0], "angle": 90},
        ]
    ]
    layout_res = [[{"label": "inline_formula", "bbox": [20.0, 110.0, 40.0, 130.0]}]]
    monkeypatch.setenv("MINERU_DUAL_TIER_OCR", "1")
    rem, acc, cached_det, cached_keys = apply_fast_ocr_priority(high_blocks, layout_res, [page_img], _StubCtx())
    assert len(acc[0]) == 1 and acc[0][0]["content"] == "SUMMARY AND CONCLUSIONS"
    assert len(rem[0]) == 3
    assert len(cached_det[0]) == 1 and len(cached_keys[0]) == 1

    # Restore preserves exact source order [0, 1, 2, 3].
    vlm_out = [[{**b, "content": f"vlm-{i}"} for i, b in enumerate(rem[0])]]
    restored = restore_fast_ocr_blocks(vlm_out, acc)
    assert [b["content"] for b in restored[0]] == ["SUMMARY AND CONCLUSIONS", "vlm-0", "vlm-1", "vlm-2"]

    # Env disable returns inputs unchanged.
    monkeypatch.setenv("MINERU_DUAL_TIER_OCR", "0")
    rem_off, acc_off, _cd_off, _ck_off = apply_fast_ocr_priority(high_blocks, layout_res, [page_img], _StubCtx())
    assert rem_off is high_blocks and acc_off == [[]]


def test_partition_native_txt_ocr_det_routes_tracked_smallcaps_to_det() -> None:
    from mineru.backend.analysis.pdf.ocr import _has_tracked_smallcaps_risk

    assert _has_tracked_smallcaps_risk([(10.0, 10.0, 60.0, 20.0, "d l f d")])
    assert _has_tracked_smallcaps_risk([(10.0, 10.0, 80.0, 20.0, "T A B L E \xa0 O F \xa0 C O N T E N T S")])
    # Same-baseline single-letter split fragments (<5 chars each).
    assert _has_tracked_smallcaps_risk(
        [
            (10.0, 10.0, 16.0, 20.0, "d"),
            (22.0, 10.5, 28.0, 20.5, "l"),
            (34.0, 10.0, 40.0, 20.0, "f"),
            (46.0, 10.0, 52.0, 20.0, "d"),
        ]
    )
    # Same-baseline 2-letter split fragments (e.g., "d l" + "f d").
    assert _has_tracked_smallcaps_risk(
        [
            (10.0, 10.0, 28.0, 20.0, "d l"),
            (36.0, 10.2, 54.0, 20.2, "f d"),
        ]
    )
    # Normal prose and widely separated single-letter labels stay bypassed.
    assert not _has_tracked_smallcaps_risk([(10.0, 10.0, 120.0, 20.0, "Normal sentence with a b example.")])
    assert not _has_tracked_smallcaps_risk(
        [
            (10.0, 10.0, 16.0, 20.0, "A"),
            (120.0, 10.0, 126.0, 20.0, "B"),
            (240.0, 10.0, 246.0, 20.0, "C"),
        ]
    )

    # End-to-end partition check: tracked small-caps block stays on ocr_det while normal block bypasses.
    chars = [
        _char("H", 10, 10, 16, 20, char_idx=0),
        _char("i", 16, 10, 20, 20, char_idx=1),
        _char("\n", 20, 10, 21, 20, char_idx=2),
        _char("d", 10, 40, 16, 50, char_idx=3),
        _char(" ", 16, 40, 22, 50, char_idx=4),
        _char("l", 22, 40, 26, 50, char_idx=5),
        _char(" ", 26, 40, 32, 50, char_idx=6),
        _char("f", 32, 40, 37, 50, char_idx=7),
        _char(" ", 37, 40, 43, 50, char_idx=8),
        _char("d", 43, 40, 49, 50, char_idx=9),
    ]
    geom = _FakeGeom(chars=chars, tight_bboxes={}, origins={})
    page = _FakePage(size=(100.0, 100.0), geom=geom)
    img = Image.new("RGB", (200, 200), (255, 255, 255))
    try:
        model_list = [
            [
                {"type": BlockType.TEXT, "bbox": [0.05, 0.05, 0.30, 0.25], "angle": 0},  # clean -> bypass
                {"type": BlockType.TEXT, "bbox": [0.05, 0.35, 0.60, 0.55], "angle": 0},  # tracked -> keep on det
            ]
        ]
        filtered, native_res = _partition_native_txt_ocr_det_blocks(
            model_list,
            [[]],
            {BlockType.TEXT},
            images_list=[{"img_pil": img, "scale": 2.0}],
            pdf_pages=[page],
            page_text_geometries=[geom],
        )
        assert len(filtered[0]) == 1
        assert filtered[0][0]["bbox"][1] == pytest.approx(0.35)
        assert len(native_res[0]) == 1
    finally:
        img.close()


def test_recover_clipped_native_edge_chars() -> None:
    from mineru.backend.analysis.pdf.text.content import _recover_clipped_native_edge_chars
    from mineru.backend.analysis.pdf.text.models import _AnalyzeLine, _AnalyzeSpan
    from mineru.types import ContentType

    def _mk(
        ch: str,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        idx: int,
        *,
        origin_y: float | None = None,
    ) -> tuple[dict[str, Any], tuple[float, float, float, float]]:
        item = _char(ch, x0, y0, x1, y1, char_idx=idx)
        item["origin"] = (x0, y1 if origin_y is None else origin_y)
        return item, (x0, y0, x1, y1)

    def _run(
        items: list[tuple[dict[str, Any], tuple[float, float, float, float]]],
        block_type: str,
        block_bbox_norm: list[float],
        span_bbox: tuple[float, float, float, float],
        span_text: str,
        *,
        extra_blocks: list[dict[str, Any]] | None = None,
        extra_spans: list[_AnalyzeSpan] | None = None,
        excluded_regions: list[tuple[float, float, float, float]] | None = None,
        page_size: tuple[float, float] = (100.0, 100.0),
    ) -> tuple[str, tuple[float, float, float, float]]:
        chars = [c for c, _ in items]
        tight = {c["char_idx"]: tb for c, tb in items}
        origins = {c["char_idx"]: c["origin"] for c, _ in items}
        geom = _FakeGeom(chars=chars, tight_bboxes=tight, origins=origins)
        blocks: list[dict[str, Any]] = [{"type": block_type, "bbox": block_bbox_norm}]
        if extra_blocks:
            blocks.extend(extra_blocks)
        target_span = _AnalyzeSpan(type=ContentType.TEXT, bbox=span_bbox, content=span_text, score=1.0)
        line = _AnalyzeLine(bbox=span_bbox, spans=[target_span])
        block_lines: dict[int, list[_AnalyzeLine]] = {0: [line]}
        if extra_spans:
            extra_idx = len(blocks)
            blocks.append({"type": BlockType.TEXT, "bbox": [0.0, 0.0, 0.01, 0.01]})
            block_lines[extra_idx] = [_AnalyzeLine(bbox=extra_spans[0].bbox, spans=extra_spans)]
        _recover_clipped_native_edge_chars(blocks, block_lines, page_size, geom, excluded_regions or [])
        return target_span.content, target_span.bbox

    # 1. Single-char leading digit recovery (e.g. a195597bf053:p13 "26 In addition...").
    c2, tb2 = _mk("2", 10.9, 20.0, 11.6, 26.0, 1039)
    c6, tb6 = _mk("6", 11.7, 20.0, 12.3, 26.0, 1040)
    text, bbox = _run(
        [(c2, tb2), (c6, tb6)],
        BlockType.TEXT,
        [0.116, 0.20, 0.90, 0.30],
        (11.6, 20.0, 50.0, 26.0),
        "6 In addition",
    )
    assert text == "26 In addition"
    assert bbox[0] == pytest.approx(10.9)

    # 2. Multi-char prefix recovery ("12" before "3").
    m1, mt1 = _mk("1", 10.0, 20.0, 11.5, 26.0, 10)
    m2, mt2 = _mk("2", 11.8, 20.0, 13.3, 26.0, 11)
    m3, mt3 = _mk("3", 13.6, 20.0, 15.1, 26.0, 12)
    text, _ = _run(
        [(m1, mt1), (m2, mt2), (m3, mt3)],
        BlockType.TEXT,
        [0.135, 0.20, 0.80, 0.30],
        (13.5, 20.0, 50.0, 26.0),
        "3 item",
    )
    assert text == "123 item"

    # 3. Reject wide margin gap (gap > 0.35 * h).
    g1, gt1 = _mk("2", 7.0, 20.0, 8.5, 26.0, 10)
    g2, gt2 = _mk("6", 12.0, 20.0, 13.5, 26.0, 11)
    text, _ = _run([(g1, gt1), (g2, gt2)], BlockType.TEXT, [0.118, 0.20, 0.80, 0.30], (11.8, 20.0, 50.0, 26.0), "6 item")
    assert text == "6 item"

    # 4. Reject if char belongs to another block, another span, or excluded region.
    text, _ = _run(
        [(c2, tb2), (c6, tb6)],
        BlockType.TEXT,
        [0.116, 0.20, 0.90, 0.30],
        (11.6, 20.0, 50.0, 26.0),
        "6 In addition",
        extra_blocks=[{"type": BlockType.TEXT, "bbox": [0.05, 0.19, 0.116, 0.27]}],
    )
    assert text == "6 In addition"
    other_span = _AnalyzeSpan(type=ContentType.TEXT, bbox=(9.0, 19.0, 11.6, 27.0), content="2", score=1.0)
    text, _ = _run(
        [(c2, tb2), (c6, tb6)],
        BlockType.TEXT,
        [0.116, 0.20, 0.90, 0.30],
        (11.6, 20.0, 50.0, 26.0),
        "6 In addition",
        extra_spans=[other_span],
    )
    assert text == "6 In addition"
    text, _ = _run(
        [(c2, tb2), (c6, tb6)],
        BlockType.TEXT,
        [0.116, 0.20, 0.90, 0.30],
        (11.6, 20.0, 50.0, 26.0),
        "6 In addition",
        excluded_regions=[(9.0, 19.0, 11.6, 27.0)],
    )
    assert text == "6 In addition"

    # 5. Reject drop-cap (>= 1.8x height) and baseline shift (> 0.15 * h).
    d1, dt1 = _mk("T", 7.0, 12.0, 11.5, 26.0, 20)
    d2, dt2 = _mk("h", 11.7, 20.0, 13.5, 26.0, 21)
    text, _ = _run([(d1, dt1), (d2, dt2)], BlockType.TEXT, [0.116, 0.20, 0.80, 0.30], (11.6, 20.0, 50.0, 26.0), "he start")
    assert text == "he start"
    b1, bt1 = _mk("2", 10.9, 20.0, 11.6, 26.0, 30, origin_y=24.0)
    b2, bt2 = _mk("6", 11.7, 20.0, 12.3, 26.0, 31, origin_y=26.0)
    text, _ = _run([(b1, bt1), (b2, bt2)], BlockType.TEXT, [0.116, 0.20, 0.80, 0.30], (11.6, 20.0, 50.0, 26.0), "6 item")
    assert text == "6 item"

    # 6. Reject BlockType.CODE.
    text, _ = _run([(c2, tb2), (c6, tb6)], BlockType.CODE, [0.116, 0.20, 0.90, 0.30], (11.6, 20.0, 50.0, 26.0), "6 + 1")
    assert text == "6 + 1"


def test_w5_4_visibility_diacritic_rotation_and_formula_number_geom() -> None:
    import math

    from mineru.backend.analysis.pdf.formulas import optimize_hybrid_formula_number_blocks
    from mineru.backend.analysis.pdf.ocr import _char_rotation_deg
    from mineru.backend.analysis.pdf.text.content import _is_char_visible
    from mineru.backend.analysis.pdf.text.native import _compose_overlapping_spacing_diacritic

    # 1. Visibility flag checks text_is_visible and render modes 3 & 7.
    assert _is_char_visible({"char": "a", "text_is_visible": False, "text_render_mode": 0}) is False
    assert _is_char_visible({"char": "a", "text_is_visible": True, "text_render_mode": 7}) is False
    assert _is_char_visible({"char": "a", "text_is_visible": True, "text_render_mode": 0}) is True

    # 2. Accent-first diacritic preserves base_index rather than min(base_index, modifier_index).
    base = {"char": "u", "char_idx": 12, "bbox": (10.0, 10.0, 16.0, 20.0)}
    mod = {"char": "¨", "char_idx": 11, "bbox": (10.0, 10.0, 16.0, 20.0)}
    composed = _compose_overlapping_spacing_diacritic(base, mod)
    assert composed is not None and composed["char"] == "ü" and composed["char_idx"] == 12

    # 3. _char_rotation_deg converts radians to degrees modulo 360.
    assert _char_rotation_deg({"writing_angle": math.pi / 2}) == pytest.approx(90.0)
    assert _char_rotation_deg({"writing_angle": 2 * math.pi}) == pytest.approx(0.0, abs=1e-6)

    # 4. Stacked [eq1, eq2, num1, num2] pairs by y-band, not blind adjacency.
    eq1 = {"type": "equation", "bbox": [0.1, 0.20, 0.8, 0.25], "content": "a = 1"}
    eq2 = {"type": "equation", "bbox": [0.1, 0.40, 0.8, 0.45], "content": "b = 2"}
    num1 = {"type": "formula_number", "bbox": [0.85, 0.20, 0.92, 0.25], "content": "(1)"}
    num2 = {"type": "formula_number", "bbox": [0.85, 0.40, 0.92, 0.45], "content": "(2)"}
    out = optimize_hybrid_formula_number_blocks([eq1, eq2, num1, num2])
    assert len(out) == 2
    assert r"\tag{1}" in out[0]["content"] and "a = 1" in out[0]["content"]
    assert r"\tag{2}" in out[1]["content"] and "b = 2" in out[1]["content"]
