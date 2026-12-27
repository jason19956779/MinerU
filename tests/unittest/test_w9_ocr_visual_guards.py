# Copyright (c) Opendatalab. All rights reserved.
"""Unit tests for Wave 9B W7-2 visual-only OCR guards (MINERU_OCR_VISUAL_GUARDS)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image, ImageDraw

from mineru.backend.analysis.pdf import equation_retry, ocr_guards, table_retry


def _make_table_image(rows: int = 6) -> Image.Image:
    """生成带细水平线和清晰行带的合成表格图像。"""
    img = Image.new("RGB", (400, 300), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    for r in range(rows):
        y = 20 + r * 42
        draw.line([(20, y - 4), (380, y - 4)], fill=(40, 40, 40), width=1)
        for col_x in (30, 140, 260):
            draw.rectangle([col_x, y, col_x + 70, y + 12], fill=(20, 20, 20))
    return img


def test_equation_repetition_loop_detection() -> None:
    """连续重复片段应命中，正常矩阵与求和表达式不应误报。"""
    loop = r"\alpha_{i} + \beta_{i} " + (r"x_{1}+y_{1}+z_{1}" * 4)
    assert ocr_guards.has_equation_repetition_loop(loop) is True
    assert equation_retry.equation_structural_defect(loop) == "repetition_loop"
    normal = r"\begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix} + \sum_{i=1}^{n} x_i"
    assert ocr_guards.has_equation_repetition_loop(normal) is False


def test_estimate_visual_table_rows_ignores_thin_rules() -> None:
    """水平投影应忽略 1px 细网格线并准确统计可见行带。"""
    img = _make_table_image(rows=6)
    rows = ocr_guards.estimate_visual_table_rows(img)
    assert rows >= 5


def test_detect_crop_edge_ink_and_expand_box() -> None:
    """右侧截断墨迹应触发右边缘扩展，整条边框线应被忽略。"""
    img = Image.new("RGB", (200, 120), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([198, 40, 199, 70], fill=(0, 0, 0))
    edges = ocr_guards.detect_crop_edge_ink(img)
    assert edges == (False, False, True, False)
    expanded = ocr_guards.expand_box_for_edge_ink((0.1, 0.2, 0.5, 0.6), edges, extra=0.035)
    assert expanded == pytest.approx((0.1, 0.2, 0.535, 0.6))

    bordered = Image.new("RGB", (200, 120), (255, 255, 255))
    bdraw = ImageDraw.Draw(bordered)
    bdraw.line([(0, 0), (199, 0)], fill=(0, 0, 0), width=1)
    assert ocr_guards.detect_crop_edge_ink(bordered) == (False, False, False, False)


def _fake_pdf_doc(page_w: float = 200.0, page_h: float = 200.0) -> Any:
    """构造用于 OCR 重试测试的最小 PDFDocument 桩对象。"""
    page = SimpleNamespace(size=(page_w, page_h), rotation=0, get_chars=lambda: [])

    class _FakeDoc:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def __getitem__(self, _idx: int) -> Any:
            return page

        def render_page(self, _idx: int, scale: float = 1.0) -> Any:
            img = Image.new("RGB", (round(page_w * scale), round(page_h * scale)), (255, 255, 255))
            return SimpleNamespace(pil_image=img)

        def close(self) -> None:
            pass

    return _FakeDoc


def test_ocr_equation_guard_retries_when_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """MINERU_OCR_VISUAL_GUARDS=1 时 OCR 结构缺陷公式应触发重试并接受合法结果。"""
    monkeypatch.setattr(equation_retry, "PDFDocument", _fake_pdf_doc())
    calls: list[int] = []

    class _Pred:
        def batch_extract_with_layout(self, **_kw: Any) -> list[list[dict[str, Any]]]:
            calls.append(1)
            return [[{"type": "equation", "content": r"\frac{a}{b}"}]]

    base_img = Image.new("RGB", (200, 200), (255, 255, 255))
    batch_off = [[{"type": "equation", "bbox": [0.1, 0.1, 0.8, 0.3], "content": r"\frac{a}{b"}]]
    monkeypatch.delenv("MINERU_OCR_VISUAL_GUARDS", raising=False)
    assert equation_retry.retry_suspicious_equation_limits(
        b"", 0, [0], batch_off, [base_img], _Pred(), parse_mode="ocr"
    ) == 0
    assert calls == []

    batch_on = [[{"type": "equation", "bbox": [0.1, 0.1, 0.8, 0.3], "content": r"\frac{a}{b"}]]
    monkeypatch.setenv("MINERU_OCR_VISUAL_GUARDS", "1")
    accepted = equation_retry.retry_suspicious_equation_limits(
        b"", 0, [0], batch_on, [base_img], _Pred(), parse_mode="ocr"
    )
    assert accepted == 1 and len(calls) == 1
    assert batch_on[0][0]["content"] == r"\frac{a}{b}"


def test_ocr_table_visual_row_deficit_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    """OCR 表格视觉行数远大于 HTML tr 数时应触发重试，且拒绝畸形结果。"""
    tbl_img = _make_table_image(rows=6)
    monkeypatch.setattr(table_retry, "PDFDocument", _fake_pdf_doc(400.0, 300.0))
    monkeypatch.setenv("MINERU_OCR_VISUAL_GUARDS", "1")
    good_html = "<table>" + ("<tr><td>cell</td><td>123</td></tr>" * 6) + "</table>"
    old_html = "<table><tr><td>cell</td><td>123</td></tr><tr><td>cell</td><td>123</td></tr></table>"

    class _GoodPred:
        def batch_extract_with_layout(self, **_kw: Any) -> list[list[dict[str, Any]]]:
            return [[{"type": "table", "content": good_html}]]

    class _BadPred:
        def batch_extract_with_layout(self, **_kw: Any) -> list[list[dict[str, Any]]]:
            return [[{"type": "table", "content": "<table><tr><td>broken"}]]

    b_good = [[{"type": "table", "bbox": [0.0, 0.0, 1.0, 1.0], "content": old_html}]]
    assert table_retry.retry_suspicious_tables(b"", 0, [0], b_good, [tbl_img], _GoodPred(), parse_mode="ocr") == 1
    assert b_good[0][0]["content"] == good_html

    b_bad = [[{"type": "table", "bbox": [0.0, 0.0, 1.0, 1.0], "content": old_html}]]
    assert table_retry.retry_suspicious_tables(b"", 0, [0], b_bad, [tbl_img], _BadPred(), parse_mode="ocr") == 0
    assert b_bad[0][0]["content"] == old_html
