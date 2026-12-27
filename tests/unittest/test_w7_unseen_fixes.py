# Copyright (c) Opendatalab. All rights reserved.
"""Unit tests for Wave 7 MinerU unseen-12 fixes (W7-3, W7-4, W7-5)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from mineru.backend.analysis.pdf.formulas import optimize_hybrid_formula_number_blocks
from mineru.backend.analysis.pdf.inline_recognition import despace_display_latex
from mineru.backend.analysis.pdf.tables import _native_table_rejection_reason
from mineru.backend.analysis.pdf.text.content import _lines_to_block_content
from mineru.backend.analysis.pdf.text.models import _AnalyzeLine, _AnalyzeSpan
from mineru.types import BlockType, ContentType


def test_w7_3_despace_display_latex_preserves_matrices(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MINERU_DESPACE_DISPLAY_EQUATIONS", raising=False)
    raw = (
        r"S = \frac {3 . 8 4 1 (1 8 0 0 0 0 0 \times 0 . 5 0) (1 - 0 . 5 0)}"
        r"{0 . 5 0 (1 8 0 0 0 0 0 - 1) + 3 . 8 4 1 \times 0 . 5 0 (1 - 0 . 5 0)}"
    )
    cleaned = despace_display_latex(raw)
    assert r"\frac{3.841 (1800000 \times 0.50) (1 - 0.50)}" in cleaned
    assert "0.50 (1800000 - 1)" in cleaned

    eq_list = [
        {"type": "equation", "bbox": [0.1, 0.1, 0.5, 0.2], "content": r"n _ {0} = \frac {z ^ {2} \times p (1 - p)}{e ^ {2}}"},
        {"type": "equation", "bbox": [0.1, 0.3, 0.5, 0.4], "content": r"A = \begin{pmatrix} 1 0 \\ 0 1 \end{pmatrix}"},
    ]
    out = optimize_hybrid_formula_number_blocks(eq_list)
    assert out[0]["content"] == r"n_{0} = \frac{z^{2} \times p (1 - p)}{e^{2}}"
    assert r"\begin{pmatrix} 1 0 \\ 0 1 \end{pmatrix}" in out[1]["content"]

    monkeypatch.setenv("MINERU_DESPACE_DISPLAY_EQUATIONS", "0")
    raw_block = [{"type": "equation", "bbox": [0.1, 0.1, 0.5, 0.2], "content": r"n _ {0} = 1 2"}]
    assert optimize_hybrid_formula_number_blocks(raw_block)[0]["content"] == r"n _ {0} = 1 2"


def test_w7_4_native_table_split_header_into_row1() -> None:
    fake_page = SimpleNamespace(size=(100.0, 100.0), get_chars=lambda: [])
    bad_html = (
        "<table><tbody>"
        "<tr><td>Research</td><td>Functional AI literacy</td></tr>"
        "<tr><td>lifecycle stage<br><b>Research question formulation</b></td><td>Explores topic areas</td></tr>"
        "</tbody></table>"
    )
    assert _native_table_rejection_reason(bad_html, fake_page, (0.0, 0.0, 100.0, 100.0)) == "split_header_into_row1"

    good_html = (
        "<table><tbody>"
        "<tr><td>Stage</td><td>Description</td></tr>"
        "<tr><td>Phase One<br><b>Start</b></td><td>Details here</td></tr>"
        "</tbody></table>"
    )
    assert _native_table_rejection_reason(good_html, fake_page, (0.0, 0.0, 100.0, 100.0)) is None


def test_w7_5_nbsp_normalized_in_prose_preserved_in_code() -> None:
    sp = _AnalyzeSpan(type=ContentType.TEXT, bbox=(0.0, 0.0, 10.0, 10.0), content="The\u00a0Use\u00a0of AI")
    ln = _AnalyzeLine(bbox=(0.0, 0.0, 10.0, 10.0), spans=[sp])
    assert _lines_to_block_content([ln], BlockType.TEXT) == "The Use of AI"
    assert _lines_to_block_content([ln], BlockType.DOC_TITLE) == "The Use of AI"
    assert _lines_to_block_content([ln], BlockType.PAGE_FOOTNOTE) == "The Use of AI"
    assert _lines_to_block_content([ln], BlockType.CODE) == "The\u00a0Use\u00a0of AI"
