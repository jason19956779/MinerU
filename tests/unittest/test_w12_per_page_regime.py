"""Unit tests for Wave 12 per-page regime windowing, kill-switch, and NBSP normalization."""

from __future__ import annotations

import pytest

from mineru.backend.analysis.pdf.hybrid_candidate import _build_regime_windows
from mineru.backend.analysis.pdf.pipeline import _per_page_regime_enabled
from mineru.backend.analysis.pdf.text.content import _normalize_nbsp


def test_build_regime_windows_uniform_and_mixed() -> None:
    uniform = _build_regime_windows(5, 3, "txt", ["txt"] * 5)
    assert [(m, w.start, w.end, w.index, w.total) for m, w in uniform] == [
        ("txt", 0, 2, 0, 2),
        ("txt", 3, 4, 1, 2),
    ]

    alternating = _build_regime_windows(5, 8, "txt", ["ocr", "ocr", "txt", "ocr", "txt"])
    assert [(m, w.start, w.end, w.index, w.total) for m, w in alternating] == [
        ("ocr", 0, 1, 0, 4),
        ("txt", 2, 2, 1, 4),
        ("ocr", 3, 3, 2, 4),
        ("txt", 4, 4, 3, 4),
    ]

    chunked = _build_regime_windows(6, 2, "txt", ["ocr", "ocr", "ocr", "ocr", "ocr", "txt"])
    assert [(m, w.start, w.end, w.index, w.total) for m, w in chunked] == [
        ("ocr", 0, 1, 0, 4),
        ("ocr", 2, 3, 1, 4),
        ("ocr", 4, 4, 2, 4),
        ("txt", 5, 5, 3, 4),
    ]


def test_per_page_regime_kill_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MINERU_PER_PAGE_REGIME", raising=False)
    assert _per_page_regime_enabled() is True
    for off in ("0", "false", "NO", "off"):
        monkeypatch.setenv("MINERU_PER_PAGE_REGIME", off)
        assert _per_page_regime_enabled() is False


def test_normalize_nbsp_collapses_adjacent_spaces() -> None:
    assert _normalize_nbsp("Uche\u00a0 M.\u00a0 Mbanaso, PhD") == "Uche M. Mbanaso, PhD"
    assert _normalize_nbsp("A \u00a0B\u00a0C") == "A B C"
