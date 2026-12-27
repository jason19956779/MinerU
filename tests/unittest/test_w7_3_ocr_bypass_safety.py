# Copyright (c) Opendatalab. All rights reserved.
"""Regression tests for W7-3 native txt ocr_det bypass safety guards."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from mineru.backend.analysis.pdf import ocr as pdf_ocr


def _mk_char(
    ch: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    render_mode: int = 0,
    is_visible: bool = True,
    unicode_map_error: bool = False,
) -> dict[str, Any]:
    """构造最小原生字符字典。"""
    return {
        "char": ch,
        "bbox": (x0, y0, x1, y1),
        "text_render_mode": render_mode,
        "text_is_visible": is_visible,
        "unicode_map_error": unicode_map_error,
        "rotation": 0.0,
    }


def _run_partition(
    monkeypatch: pytest.MonkeyPatch,
    chars: list[dict[str, Any]],
    lines: list[dict[str, Any]],
    *,
    block_bbox: list[float] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[list[dict[str, Any]]]]:
    """执行 bypass 划分并记录传入 get_lines_from_chars 的字符列表。"""
    seen_chars: list[list[dict[str, Any]]] = []

    def _fake_get_lines(raw_chars: list[dict[str, Any]]) -> list[dict[str, Any]]:
        seen_chars.append(list(raw_chars))
        return lines

    monkeypatch.setattr(pdf_ocr, "get_lines_from_chars", _fake_get_lines)
    monkeypatch.setenv("MINERU_NATIVE_OCR_DET_BYPASS", "1")
    block = {"type": "text", "bbox": block_bbox or [0.1, 0.1, 0.9, 0.3]}
    img = Image.new("RGB", (200, 200), (255, 255, 255))
    page = SimpleNamespace(size=(100.0, 100.0))
    geom = SimpleNamespace(chars=chars)
    filtered, native_res = pdf_ocr._partition_native_txt_ocr_det_blocks(
        [[block]],
        [[]],
        {"text"},
        images_list=[{"img_pil": img, "scale": 2.0}],
        pdf_pages=[page],
        page_text_geometries=[geom],
    )
    return filtered[0], native_res[0], seen_chars


def test_invisible_chars_filtered_before_get_lines_and_clean_block_bypasses(monkeypatch: pytest.MonkeyPatch) -> None:
    """不可见 Tr=3 字符必须在 get_lines_from_chars 前剔除，纯净文本块正常走 bypass。"""
    chars = [
        _mk_char("A", 12.0, 12.0, 18.0, 22.0),
        _mk_char("B", 19.0, 12.0, 25.0, 22.0),
        _mk_char("X", 26.0, 12.0, 32.0, 22.0, render_mode=3),
        _mk_char("Y", 33.0, 12.0, 39.0, 22.0, is_visible=False),
    ]
    lines = [{"bbox": (11.0, 11.0, 26.0, 23.0), "spans": [{"text": "AB"}]}]
    remaining, native_res, seen = _run_partition(monkeypatch, chars, lines)
    assert len(seen) == 1 and [c["char"] for c in seen[0]] == ["A", "B"]
    assert remaining == []
    assert len(native_res) == 1


@pytest.mark.parametrize(
    "bad_char",
    [
        _mk_char("\ue001", 19.0, 12.0, 25.0, 22.0),
        _mk_char("\x07", 19.0, 12.0, 25.0, 22.0),
        _mk_char("B", 19.0, 12.0, 25.0, 22.0, unicode_map_error=True),
    ],
)
def test_corrupt_chars_disable_bypass(monkeypatch: pytest.MonkeyPatch, bad_char: dict[str, Any]) -> None:
    """含 PUA、控制字符或 unicode_map_error 的块必须回退 PP-OCR det。"""
    chars = [_mk_char("A", 12.0, 12.0, 18.0, 22.0), bad_char]
    lines = [{"bbox": (11.0, 11.0, 26.0, 23.0), "spans": [{"text": "AB"}]}]
    remaining, native_res, _ = _run_partition(monkeypatch, chars, lines)
    assert len(remaining) == 1
    assert native_res == []


def test_abnormally_tall_synthetic_line_disables_bypass(monkeypatch: pytest.MonkeyPatch) -> None:
    """高度超过 2.5 倍字符中位高度的合并行必须回退 PP-OCR det。"""
    chars = [
        _mk_char("A", 12.0, 12.0, 18.0, 22.0),
        _mk_char("B", 19.0, 12.0, 25.0, 22.0),
    ]
    lines = [{"bbox": (11.0, 10.0, 26.0, 40.0), "spans": [{"text": "AB"}]}]
    remaining, native_res, _ = _run_partition(monkeypatch, chars, lines, block_bbox=[0.1, 0.05, 0.9, 0.5])
    assert len(remaining) == 1
    assert native_res == []


def test_side_column_chars_are_isolated_per_block_no_phantom_spans(monkeypatch: pytest.MonkeyPatch) -> None:
    """分栏字符必须按块隔离送入 get_lines_from_chars，且不含可见字符的幻影行必须被丢弃。"""
    chars = [
        _mk_char("F", 10.0, 12.0, 16.0, 22.0),
        _mk_char("A", 42.0, 12.0, 48.0, 22.0),
        _mk_char("B", 50.0, 12.0, 56.0, 22.0),
    ]
    lines = [
        {"bbox": (41.0, 11.0, 57.0, 23.0), "spans": [{"text": "AB"}]},
        {"bbox": (41.0, 20.0, 57.0, 28.0), "spans": [{"text": "phantom"}]},
    ]
    # Note: phantom box bottom/top [20..28] covers A/B's center y=17? Use [24..30] for 0 chars!
    lines[1] = {"bbox": (41.0, 24.0, 57.0, 30.0), "spans": [{"text": "phantom"}]}
    remaining, native_res, seen = _run_partition(monkeypatch, chars, lines, block_bbox=[0.35, 0.05, 0.9, 0.35])
    assert len(seen) == 1 and [c["char"] for c in seen[0]] == ["A", "B"]
    assert remaining == []
    assert len(native_res) == 1
