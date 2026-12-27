# Copyright (c) Opendatalab. All rights reserved.
"""Unit and counterexample tests for E06 native table quality gates and table oracles."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import numpy as np

from mineru.backend.analysis.pdf.tables import (
    _native_table_rejection_reason,
    _repair_vlm_footnote_symbols_from_native,
    _restore_table_cell_line_breaks_from_native,
    _restore_vlm_table_spaces_from_native,
    _transcribe_table_html_emojis,
    _unmerge_underlined_mean_sd_fractions,
)
from mineru.backend.analysis.pdf.text.icon_fonts import (
    apply_icon_replacements_to_chars,
    build_page_icon_font_replacements,
    classify_rgb_color_name,
    is_corrupted_icon_font_char,
    transcribe_emojis_to_plain_text,
)
from mineru.backend.analysis.pdf.text.content import _recover_rotated_native_text_blocks
from mineru.backend.analysis.pdf.text.lines import group_spans_to_lines
from mineru.backend.analysis.pdf.text.models import _AnalyzeLine, _AnalyzeSpan
from mineru.backend.analysis.pdf.text.native import _extract_rotated_vertical_span_text
from mineru.types import ContentType
from tools.hybrid_series.oracles import _extract_bbox_text, _HtmlTableGridParser


def _char(
    ch: str,
    cidx: int,
    bbox: tuple[float, float, float, float],
    *,
    font_name: str = "NimbusRomNo9L-Regu",
    render_mode: int = 0,
    writing_angle: float | None = 0.0,
) -> dict[str, Any]:
    return {
        "char": ch,
        "char_idx": cidx,
        "bbox": bbox,
        "font": {"name": font_name, "flags": 0, "size": 10.0, "weight": 400},
        "text_render_mode": render_mode,
        "writing_angle": writing_angle,
    }


def _chars_for_word(
    word: str,
    start_idx: int,
    start_x: float,
    y: float,
    *,
    step_x: float = 5.0,
    font_name: str = "NimbusRomNo9L-Regu",
) -> list[dict[str, Any]]:
    return [
        _char(ch, start_idx + i, (start_x + i * step_x, y, start_x + (i + 1) * step_x - 0.5, y + 10.0), font_name=font_name)
        for i, ch in enumerate(word)
    ]


def _table_page(chars: list[dict[str, Any]]) -> Any:
    return SimpleNamespace(geometry=SimpleNamespace(chars=chars))


def test_collapsed_single_col_rejected_and_small_single_col_accepted() -> None:
    """Degenerate 1-column multi-row numeric/prose dumps are rejected; small 1-col lists pass."""
    dense_prose = "Age Mean 66.9 SD 15.4 " * 40
    collapsed_html = f"<table><tbody><tr><td>Table 1</td></tr><tr><td>{dense_prose}</td></tr></tbody></table>"
    assert _native_table_rejection_reason(collapsed_html, _table_page([]), (0.0, 0.0, 500.0, 500.0)) == "collapsed_single_col"

    numeric_dump = "<table><tbody><tr><td>" + " ".join(str(i) for i in range(1, 25)) + "</td></tr></tbody></table>"
    assert _native_table_rejection_reason(numeric_dump, _table_page([]), (0.0, 0.0, 500.0, 500.0)) == "collapsed_single_col"

    small_list = "<table><tbody><tr><td>Header</td></tr><tr><td>Item 1</td></tr><tr><td>Item 2</td></tr></tbody></table>"
    assert _native_table_rejection_reason(small_list, _table_page([]), (0.0, 0.0, 500.0, 500.0)) is None


def test_corrupted_icon_font_rejected_while_unicode_dingbats_accepted() -> None:
    """FontAwesome Latin-1/NBSP glyphs reject native table; Unicode Dingbats check/cross/space pass."""
    html_ok = "<table><tbody><tr><td>Conf</td><td>Status</td></tr><tr><td>ICML</td><td>✓</td></tr></tbody></table>"
    fa_chars = [
        _char("Æ", 0, (10.0, 10.0, 20.0, 20.0), font_name="FontAwesome5Free-Solid"),
        _char("\xa0", 1, (22.0, 10.0, 30.0, 20.0), font_name="FontAwesome5Free-Solid"),
    ]
    assert _native_table_rejection_reason(html_ok, _table_page(fa_chars), (0.0, 0.0, 100.0, 100.0)) == "corrupted_icon_font"

    dingbat_chars = [
        _char("✓", 0, (10.0, 10.0, 20.0, 20.0), font_name="Dingbats"),
        _char("✗", 1, (22.0, 10.0, 32.0, 20.0), font_name="Dingbats"),
        _char(" ", 2, (34.0, 10.0, 38.0, 20.0), font_name="Dingbats"),
    ]
    assert _native_table_rejection_reason(html_ok, _table_page(dingbat_chars), (0.0, 0.0, 100.0, 100.0)) is None


def test_cross_cell_sliced_words_rejected_and_intact_cells_accepted() -> None:
    """Two or more native words sliced across adjacent HTML cells trigger fallback."""
    chars = _chars_for_word("Manuscript", 0, 10.0, 10.0) + _chars_for_word("Input", 20, 10.0, 30.0)
    sliced_html = (
        "<table><tbody><tr>"
        "<td>Method M</td><td>E2E LaTEX anuscript Gen.</td>"
        "<td>Robust to Unstructured Inp</td><td>Targeted Lit ut Review Gen.</td>"
        "</tr></tbody></table>"
    )
    assert (
        _native_table_rejection_reason(sliced_html, _table_page(chars), (0.0, 0.0, 200.0, 100.0))
        == "sliced_word_across_cells"
    )

    intact_html = (
        "<table><tbody><tr><td>Method</td><td>E2E LaTeX Manuscript Gen.</td>"
        "<td>Robust to Unstructured Input</td><td>Targeted Lit Review Gen.</td></tr></tbody></table>"
    )
    assert _native_table_rejection_reason(intact_html, _table_page(chars), (0.0, 0.0, 200.0, 100.0)) is None


def test_glued_words_dropped_space_rejected_and_camelcase_identifiers_accepted() -> None:
    """Dropped inter-word spaces reject native table; genuine CamelCase tokens present in PDF pass."""
    dropped_chars = (
        _chars_for_word("Integration", 0, 10.0, 10.0)
        + _chars_for_word("Level", 20, 80.0, 10.0)
        + _chars_for_word("and", 40, 10.0, 30.0)
        + _chars_for_word("Reporting", 50, 40.0, 30.0)
    )
    glued_html = "<table><tbody><tr><td>IntegrationLevel</td><td>Interpretation andReporting</td></tr></tbody></table>"
    assert (
        _native_table_rejection_reason(glued_html, _table_page(dropped_chars), (0.0, 0.0, 200.0, 100.0))
        == "glued_words_dropped_space"
    )

    camel_chars = _chars_for_word("PaperOrchestra", 0, 10.0, 10.0) + _chars_for_word("PatchWrite", 30, 10.0, 30.0)
    camel_html = "<table><tbody><tr><td>PaperOrchestra</td><td>PatchWrite</td></tr></tbody></table>"
    assert _native_table_rejection_reason(camel_html, _table_page(camel_chars), (0.0, 0.0, 200.0, 100.0)) is None


def test_interleaved_or_dropped_words_rejected_while_clean_table_accepted() -> None:
    """Native table losing >35% of >=5-char words via intra-cell interleaving falls back to VLM."""
    words = [
        "Research",
        "Paradigm",
        "Positions",
        "Positivist",
        "Verification",
        "Observation",
        "Measurement",
        "Constructivism",
        "Understanding",
        "Participant",
    ]
    chars: list[dict[str, Any]] = []
    idx = 0
    for w_i, word in enumerate(words):
        row_y = 10.0 + (w_i // 2) * 14.0
        col_x = 10.0 + (w_i % 2) * 100.0
        chars.extend(_chars_for_word(word, idx, col_x, row_y))
        idx += len(word) + 2

    interleaved_html = (
        "<table><tbody><tr>"
        "<td><b>Posi</b> • •<b>tivis D R E</b></td>"
        "<td>Cons • •truc Research Paradigm</td>"
        "</tr></tbody></table>"
    )
    assert (
        _native_table_rejection_reason(interleaved_html, _table_page(chars), (0.0, 0.0, 250.0, 120.0))
        == "interleaved_or_dropped_words"
    )

    clean_html = (
        "<table><tbody>"
        "<tr><td>Research Paradigm Positions</td><td>Positivist Verification</td></tr>"
        "<tr><td>Observation Measurement</td><td>Constructivism Understanding Participant</td></tr>"
        "</tbody></table>"
    )
    assert _native_table_rejection_reason(clean_html, _table_page(chars), (0.0, 0.0, 250.0, 120.0)) is None


def test_oracle_html_grid_parser_handles_rowspan_rectangularity() -> None:
    """rowspan cells reserve width on every spanned row so rectangular tables report equal widths."""
    html_code = (
        "<table><tr><td rowspan='2'>Method</td><td colspan='2'>Metric</td></tr>"
        "<tr><td>Win</td><td>Lose</td></tr>"
        "<tr><td>A</td><td>1</td><td>2</td></tr></table>"
    )
    parser = _HtmlTableGridParser()
    parser.feed(html_code)
    parser.close()
    assert parser.row_widths == [3, 3, 3]
    assert not parser.malformed


def test_oracle_extract_bbox_text_converts_radians_writing_angle() -> None:
    """DocVortex writing_angle in radians (-pi/2) extracts vertical table digits cleanly."""
    chars = [
        _char("1", 0, (20.0, 80.0, 28.0, 86.0), writing_angle=-math.pi / 2),
        _char("2", 1, (20.0, 74.0, 28.0, 80.0), writing_angle=-math.pi / 2),
        _char("3", 2, (20.0, 68.0, 28.0, 74.0), writing_angle=-math.pi / 2),
        _char("4", 3, (20.0, 50.0, 28.0, 56.0), writing_angle=-math.pi / 2),
        _char("5", 4, (20.0, 44.0, 28.0, 50.0), writing_angle=-math.pi / 2),
    ]
    fake_page = SimpleNamespace(get_chars=lambda: chars)

    class _FakeDoc:
        page_count = 1

        def page_size(self, _idx: int) -> tuple[float, float]:
            return (100.0, 100.0)

        def __getitem__(self, _idx: int) -> Any:
            return fake_page

    text = _extract_bbox_text(_FakeDoc(), 0, [0.0, 0.0, 1.0, 1.0])
    assert text == "123 45"


def test_icon_font_rgb_classification_and_disambiguation() -> None:
    """RGB color classifier matches observed FontAwesome colors and disambiguates multi-color glyphs."""
    assert classify_rgb_color_name((255, 77, 11)) == "orange"
    assert classify_rgb_color_name((128, 2, 128)) == "purple"
    assert classify_rgb_color_name((0, 128, 0)) == "green"
    assert classify_rgb_color_name((131, 131, 131)) == "gray"

    fa_orange = {**_char("Æ", 0, (10.0, 10.0, 20.0, 20.0), font_name="FontAwesome5Free-Solid"), "raw_code": 198}
    fa_purple = {**_char("Æ", 1, (30.0, 10.0, 40.0, 20.0), font_name="FontAwesome5Free-Solid"), "raw_code": 198}
    fa_user = {**_char("\xa0", 2, (50.0, 10.0, 60.0, 20.0), font_name="FontAwesome5Free-Solid"), "raw_code": 160}
    dingbat_ok = {**_char("✓", 3, (70.0, 10.0, 80.0, 20.0), font_name="Dingbats"), "raw_code": 0x2713}

    assert is_corrupted_icon_font_char(fa_orange)
    assert is_corrupted_icon_font_char(fa_user)
    assert not is_corrupted_icon_font_char(dingbat_ok)

    # Paint a synthetic RGB canvas matching those exact icon coordinates at scale=1.0.
    canvas = np.full((100, 100, 3), 255, dtype=np.uint8)
    canvas[10:20, 10:20] = (255, 77, 11)
    canvas[10:20, 30:40] = (128, 2, 128)
    canvas[10:20, 50:60] = (0, 128, 0)

    from unittest.mock import patch

    fake_diffs = {
        ("fontawesome5free-solid", 198): "robot",
        ("fontawesome5free-solid", 160): "user",
    }
    with patch(
        "mineru.backend.analysis.pdf.text.icon_fonts.extract_page_icon_font_differences",
        return_value=fake_diffs,
    ):
        reps = build_page_icon_font_replacements([fa_orange, fa_purple, fa_user, dingbat_ok], b"%PDF", 0, canvas, 1.0)
    assert reps == {0: "[robot:orange]", 1: "[robot:purple]", 2: "[user]"}

    patched, sentinel_map = apply_icon_replacements_to_chars([fa_orange, fa_purple, fa_user], reps, single_char_sentinels=True)
    assert all(len(c["char"]) == 1 for c in patched)
    assert set(sentinel_map.values()) == {"[robot:orange]", "[robot:purple]", "[user]"}

    html_ok = "<table><tbody><tr><td>Conf</td><td>Policy</td></tr><tr><td>ICML</td><td>OK</td></tr></tbody></table>"
    assert (
        _native_table_rejection_reason(
            html_ok,
            _table_page([fa_orange, fa_purple, fa_user]),
            (0.0, 0.0, 100.0, 100.0),
            decoded_char_indices=frozenset(reps.keys()),
        )
        is None
    )
    assert (
        _native_table_rejection_reason(
            html_ok,
            _table_page([fa_orange, fa_purple, fa_user]),
            (0.0, 0.0, 100.0, 100.0),
        )
        == "corrupted_icon_font"
    )


def test_unmerge_underlined_mean_sd_fractions_and_counterexamples() -> None:
    """rowspan=2 numeric \\frac cells in paired Mean/SD rows split cleanly while real fractions stay intact."""
    table_html = (
        "<table><tr><td>Metric</td><td>Stat</td><td>Free</td><td>Search</td><td>Saliency</td><td>Track</td></tr>"
        '<tr><td rowspan="2">Duration</td><td>Mean</td><td>263.4 ms</td><td>339.5 ms</td>'
        '<td rowspan="2"><eq>\\frac{241.2}{24.3}</eq> ms</td><td>431.7 ms</td></tr>'
        "<tr><td>SD</td><td>25.6 ms</td><td>49.0 ms</td><td>106.7 ms</td></tr>"
        '<tr><td rowspan="2">Dispersion</td><td>Mean</td><td>2.21E-6</td><td>2.25E-6</td>'
        '<td rowspan="2"><eq>\\frac{7.08E-6}{3.50E-6}</eq></td><td>2.50E-6</td></tr>'
        "<tr><td>SD</td><td>1.01E-6</td><td>1.18E-6</td><td>1.57E-6</td></tr></table>"
    )
    fixed = _unmerge_underlined_mean_sd_fractions(table_html)
    assert "\\frac" not in fixed
    assert "<td>241.2 ms</td>" in fixed and "<td>24.3 ms</td>" in fixed
    assert "<td>7.08E-6</td>" in fixed and "<td>3.50E-6</td>" in fixed
    parser = _HtmlTableGridParser()
    parser.feed(fixed)
    parser.close()
    assert parser.row_widths == [6, 6, 6, 6, 6]

    # Counterexamples: rowspan=1 fraction, symbolic fraction, and rowspan=2 without paired numeric siblings.
    real_frac = "<table><tr><td>Formula</td><td>Value</td></tr><tr><td>x</td><td><eq>\\frac{1}{2}</eq></td></tr></table>"
    assert _unmerge_underlined_mean_sd_fractions(real_frac) == real_frac
    sym_frac = (
        '<table><tr><td rowspan="2">M</td><td>1</td><td>2</td><td rowspan="2"><eq>\\frac{a}{b}</eq></td></tr>'
        "<tr><td>3</td><td>4</td></tr></table>"
    )
    assert _unmerge_underlined_mean_sd_fractions(sym_frac) == sym_frac
    unpaired = (
        '<table><tr><td rowspan="2">M</td><td>Text</td><td rowspan="2"><eq>\\frac{2.1}{0.4}</eq></td></tr>'
        "<tr><td>More text</td></tr></table>"
    )
    assert _unmerge_underlined_mean_sd_fractions(unpaired) == unpaired


def _native_line_chars(
    text: str,
    start_idx: int,
    y: float,
    *,
    is_generated_space: bool = False,
) -> tuple[list[dict[str, Any]], int]:
    out: list[dict[str, Any]] = []
    x = 10.0
    cidx = start_idx
    for ch in text:
        out.append(
            {
                **_char(ch, cidx, (x, y, x + 5.0, y + 10.0)),
                "is_generated": is_generated_space if ch == " " else False,
            }
        )
        x += 5.5
        cidx += 1
    return out, cidx + 2


def test_restore_vlm_table_spaces_from_native_and_counterexamples() -> None:
    """Restores dropped line-break spaces while preserving gen-spaced words, decimals, hyphens, CamelCase, and <eq>."""
    chars: list[dict[str, Any]] = []
    idx = 0
    for line, y, gen_sp in (
        ("Dexamethasone\n", 10.0, False),
        ("(N=2104)\n", 24.0, False),
        ("Received\n", 38.0, False),
        ("at\n", 52.0, False),
        ("Connecting\n", 66.0, False),
        ("Building\n", 80.0, False),
        ("Convergent\n", 94.0, False),
        ("4\n", 108.0, False),
        ("Absenteeism\n", 122.0, False),
        ("2.\n", 136.0, False),
        ("Po licy\n", 150.0, True),
        ("i ncluded\n", 164.0, True),
        ("5.15\n", 178.0, False),
        ("learn-\n", 192.0, False),
        ("ing\n", 206.0, False),
        ("PaperOrchestra\n", 220.0, False),
    ):
        chunk, idx = _native_line_chars(line, idx, y, is_generated_space=gen_sp)
        chars.extend(chunk)

    html_in = (
        "<table><tr>"
        "<td>Dexamethasone(N=2104)</td>"
        "<td>Receivedat</td>"
        "<td>ConnectingBuilding</td>"
        "<td>Convergent4</td>"
        "<td>Absenteeism2.</td>"
        "<td>Policy</td>"
        "<td>included</td>"
        "<td>5.15</td>"
        "<td>learning</td>"
        "<td>PaperOrchestra</td>"
        "<td><eq>Receivedat</eq></td>"
        "</tr></table>"
    )
    html_out = _restore_vlm_table_spaces_from_native(html_in, chars, (500.0, 500.0), (0.0, 0.0, 500.0, 500.0))
    assert "<td>Dexamethasone (N=2104)</td>" in html_out
    assert "<td>Received at</td>" in html_out
    assert "<td>Connecting Building</td>" in html_out
    assert "<td>Convergent 4</td>" in html_out
    assert "<td>Absenteeism 2.</td>" in html_out
    assert "<td>Policy</td>" in html_out
    assert "<td>included</td>" in html_out
    assert "<td>5.15</td>" in html_out
    assert "<td>learning</td>" in html_out
    assert "<td>PaperOrchestra</td>" in html_out
    assert "<td><eq>Receivedat</eq></td>" in html_out


def test_restore_vlm_table_spaces_ignores_zero_gap_ligature_space() -> None:
    """Zero-gap explicit PDF spaces after fi/ffi ligatures must not split confidence or difficulty."""
    # Exact overlapping glyph coords observed in work-2012-jingle-jangle p.4.
    conf_chars = [
        _char("c", 0, (214.1, 10.0, 217.9, 20.0)),
        _char("o", 1, (217.9, 10.0, 222.1, 20.0)),
        _char("n", 2, (222.1, 10.0, 226.4, 20.0)),
        _char("f", 3, (226.4, 10.0, 231.1, 20.0)),
        _char("i", 4, (226.4, 10.0, 231.1, 20.0)),
        {**_char(" ", 5, (228.8, 10.0, 230.9, 20.0)), "is_generated": False},
        _char("d", 6, (231.1, 10.0, 235.4, 20.0)),
        _char("e", 7, (235.4, 10.0, 239.1, 20.0)),
        _char("n", 8, (239.1, 10.0, 243.4, 20.0)),
        _char("c", 9, (243.4, 10.0, 247.2, 20.0)),
        _char("e", 10, (247.2, 10.0, 251.0, 20.0)),
    ]
    diff_chars = [
        _char("d", 20, (199.7, 30.0, 204.0, 40.0)),
        _char("i", 21, (204.0, 30.0, 206.3, 40.0)),
        _char("f", 22, (206.3, 30.0, 209.6, 40.0)),
        _char("f", 23, (209.2, 30.0, 213.9, 40.0)),
        _char("i", 24, (209.2, 30.0, 213.9, 40.0)),
        {**_char(" ", 25, (211.5, 30.0, 213.7, 40.0)), "is_generated": False},
        _char("c", 26, (213.9, 30.0, 217.7, 40.0)),
        _char("u", 27, (217.7, 30.0, 221.9, 40.0)),
        _char("l", 28, (221.9, 30.0, 224.3, 40.0)),
        _char("t", 29, (224.3, 30.0, 226.6, 40.0)),
        _char("y", 30, (226.6, 30.0, 230.0, 40.0)),
    ]
    # Also include a real line-break pair to ensure bigrams remain active and real splits still fire.
    lb_chars, _ = _native_line_chars("SES\n", 40, 50.0)
    lb_chars2, _ = _native_line_chars("Minority\n", 50, 64.0)
    html_in = "<table><tr><td>confidence, difficulty, SESMinority</td></tr></table>"
    html_out = _restore_vlm_table_spaces_from_native(
        html_in,
        conf_chars + diff_chars + lb_chars + lb_chars2,
        (500.0, 500.0),
        (0.0, 0.0, 500.0, 500.0),
    )
    assert "confidence" in html_out and "confi dence" not in html_out
    assert "difficulty" in html_out and "diffi culty" not in html_out
    assert "SES Minority" in html_out


def test_transcribe_emojis_to_plain_text_and_table_html() -> None:
    """Curated and fallback emojis become deterministic bracket tokens; typographic symbols stay intact."""
    assert transcribe_emojis_to_plain_text("\U0001f916 (orange) vs \U0001f464") == "[robot] (orange) vs [user]"
    assert transcribe_emojis_to_plain_text("\u2705\ufe0f \u274c \u26a0\ufe0f") == "[check] [cross] [warning]"
    assert transcribe_emojis_to_plain_text("\U0001f680") == "[rocket]"
    assert transcribe_emojis_to_plain_text("✓ ✗ ± ≤ ≥ § † ‡ ‖ ★ ● ■ ↑ ↓ →") == "✓ ✗ ± ≤ ≥ § † ‡ ‖ ★ ● ■ ↑ ↓ →"
    html_in = "<table><tr><td>\U0001f916 ok</td><td><eq>\U0001f916</eq></td><td>✓ ± §</td></tr></table>"
    html_out = _transcribe_table_html_emojis(html_in)
    assert "<td>[robot] ok</td>" in html_out
    assert "<td><eq>\U0001f916</eq></td>" in html_out
    assert "<td>✓ ± §</td>" in html_out


def test_extract_rotated_vertical_span_and_line_sort() -> None:
    """270-degree rotated captions preserve word spaces and reading order; CJK 0-degree stays RTL TTB."""
    chars: list[dict[str, Any]] = []
    cidx = 0
    # Two lines rotated 270 deg: line 1 at x=43..50, line 2 at x=53..60, reading bottom-to-top in y.
    for line_x, words in ((43.0, ["Table", "1:", "Quality"]), (53.0, ["Preintervention,", "during"])):
        y = 560.0
        for w_i, word in enumerate(words):
            if w_i > 0:
                # Zero-area rot=0 space char matching PDFium's 270-degree output.
                chars.append({
                    **_char(" ", cidx, (line_x + 7.0, y, line_x + 7.0, y), writing_angle=0.0),
                    "rotation": 0.0,
                    "is_generated": False,
                })
                cidx += 1
                y -= 4.0
            for ch in word:
                chars.append({
                    **_char(ch, cidx, (line_x, y - 5.0, line_x + 7.5, y), writing_angle=-math.pi / 2),
                    "rotation": -math.pi / 2,
                })
                cidx += 1
                y -= 5.2
    text, dom_angle = _extract_rotated_vertical_span_text((40.0, 400.0, 65.0, 570.0), chars)
    assert dom_angle == 270
    assert text == "Table 1: Quality Preintervention, during"

    # Line sorting: 270-degree columns sort LTR and bottom-to-top.
    s_l1_a = _AnalyzeSpan(ContentType.TEXT, (43.0, 500.0, 51.0, 560.0), "First", 1.0, metadata={"_vertical_writing_angle": 270})
    s_l1_b = _AnalyzeSpan(
        ContentType.TEXT, (43.0, 400.0, 51.0, 480.0), "Second", 1.0, metadata={"_vertical_writing_angle": 270}
    )
    s_l2_a = _AnalyzeSpan(ContentType.TEXT, (55.0, 450.0, 63.0, 560.0), "Third", 1.0, metadata={"_vertical_writing_angle": 270})
    lines_270 = group_spans_to_lines([s_l2_a, s_l1_b, s_l1_a])
    assert [[s.content for s in ln.spans] for ln in lines_270] == [["First", "Second"], ["Third"]]

    # CJK 0-degree vertical text keeps right-to-left columns and top-to-bottom order.
    c_r1 = _AnalyzeSpan(ContentType.TEXT, (100.0, 10.0, 110.0, 80.0), "TopRight", 1.0)
    c_r2 = _AnalyzeSpan(ContentType.TEXT, (100.0, 90.0, 110.0, 160.0), "BotRight", 1.0)
    c_l1 = _AnalyzeSpan(ContentType.TEXT, (80.0, 10.0, 90.0, 160.0), "Left", 1.0)
    lines_cjk = group_spans_to_lines([c_l1, c_r2, c_r1])
    assert [[s.content for s in ln.spans] for ln in lines_cjk] == [["TopRight", "BotRight"], ["Left"]]


def _seg_chars(
    text: str,
    start_idx: int,
    x: float,
    y: float,
    *,
    h: float = 8.0,
    step_x: float = 4.2,
) -> tuple[list[dict[str, Any]], int]:
    out: list[dict[str, Any]] = []
    cur_x = x
    cidx = start_idx
    for ch in text:
        out.append(_char(ch, cidx, (cur_x, y, cur_x + step_x - 0.3, y + h)))
        cur_x += step_x
        cidx += 1
    return out, cidx + 1


def test_repair_vlm_footnote_symbols_from_native_and_counterexamples() -> None:
    """Native-attested § and ‖ replace VLM \\$ and ||; genuine currency and operators stay untouched."""
    chars: list[dict[str, Any]] = []
    idx = 0
    for txt, y in (
        ("Race or ethnic group — no. (%)§", 10.0),
        ("Severe liver disease‖", 24.0),
        ("Budget $100 and flag a || b", 38.0),
    ):
        chunk, idx = _seg_chars(txt, idx, 10.0, y)
        chars.extend(chunk)
    html_in = (
        "<table><tr><td>Race or ethnic group — no. (%)$</td></tr>"
        "<tr><td>Race or ethnic group — no. (%)\\$</td></tr>"
        "<tr><td>Severe liver disease||</td></tr>"
        "<tr><td>Budget $100 and flag a || b</td></tr></table>"
    )
    out = _repair_vlm_footnote_symbols_from_native(html_in, chars, (500.0, 200.0), (0.0, 0.0, 500.0, 200.0))
    assert "<td>Race or ethnic group — no. (%)§</td>" in out
    assert "<td>Severe liver disease‖</td>" in out
    assert "<td>Budget $100 and flag a || b</td>" in out


def test_restore_table_cell_line_breaks_stacked_items_and_hanging_indents() -> None:
    """Restores <br> for stacked items, pitch jumps, and USA<br>Ryan without splitting wrapped prose."""
    chars: list[dict[str, Any]] = []
    idx = 0
    # Left column x=10: stacked short items + wrapped prose; right column x=220 sets column width boundary.
    rows = [
        (10.0, 10.0, "Complete homework", 4.2),
        (10.0, 20.0, "Come to class prepared", 4.2),
        (10.0, 30.0, "Good self-concept", 4.2),
        (10.0, 44.0, "Academic support for learning", 4.2),
        (10.0, 54.0, "children about school goals now", 4.2),
        (10.0, 68.0, "1.1 Specify the purpose of the", 4.2),
        (22.0, 78.0, "domain clearly in text", 4.2),
        (10.0, 88.0, "1.2 Confirm no existing tools", 4.2),
        (10.0, 110.0, "Amy Dent, Nebraska, USA", 4.2),
        (10.0, 120.0, "Ryan Williams, AIR, USA", 4.2),
        (10.0, 140.0, "P.O. Box 7004 Oslo", 4.2),
        (220.0, 10.0, "Metric", 4.2),
    ]
    for x, y, txt, step in rows:
        chunk, idx = _seg_chars(txt, idx, x, y, h=8.0, step_x=step)
        chars.extend(chunk)
    html_in = (
        "<table><tbody>"
        "<tr><td>Complete homework Come to class prepared Good self-concept</td><td>Metric</td></tr>"
        "<tr><td>Academic support for learning children about school goals now</td><td></td></tr>"
        "<tr><td>1.1 Specify the purpose of the domain clearly in text 1.2 Confirm no existing tools</td><td></td></tr>"
        "<tr><td>Amy Dent, Nebraska, USARyan Williams, AIR, USA P.O. Box 7004 Oslo</td><td></td></tr>"
        "</tbody></table>"
    )
    out = _restore_table_cell_line_breaks_from_native(html_in, chars, (400.0, 200.0), (0.0, 0.0, 400.0, 200.0))
    assert "Complete homework<br>Come to class prepared<br>Good self-concept" in out
    assert "Academic support for learning children about school goals now" in out
    assert "1.1 Specify the purpose of the domain clearly in text<br>1.2 Confirm no existing tools" in out
    assert "Amy Dent, Nebraska, USA<br>Ryan Williams, AIR, USA<br>P.O. Box 7004 Oslo" in out


def test_html_table_grid_parser_treats_br_as_whitespace() -> None:
    """<br> and <br/> separate cell tokens so numeric conservation does not fuse words with digits."""
    parser = _HtmlTableGridParser()
    parser.feed("<table><tr><td>Apathy<br>3. Delinquency<br/>4. Focus</td><td>10</td></tr></table>")
    parser.close()
    assert parser.cell_texts == ["Apathy 3. Delinquency 4. Focus", "10"]


def test_rotated_space_polish_and_block_level_recovery() -> None:
    """Generated rotated spaces are kept, tight ':' avoids stray space, and clipped OCR crops are bypassed."""
    chars: list[dict[str, Any]] = []
    cidx = 0
    y = 560.0
    # "Table 1: of arousal" with no space before ':' and is_generated=True space between 'f' and 'a'.
    for token, is_gen_before, gap_before in (
        ("Table", False, 0.0),
        ("1", False, 3.0),
        (":", False, 2.2),
        ("of", False, 3.0),
        ("arousal", True, 1.3),
    ):
        if gap_before > 0.0:
            if token != ":":
                chars.append(
                    {
                        **_char(" ", cidx, (50.0, y, 50.0, y), writing_angle=0.0),
                        "rotation": 0.0,
                        "is_generated": is_gen_before,
                    }
                )
                cidx += 1
            y -= gap_before
        for ch in token:
            chars.append(
                {
                    **_char(ch, cidx, (43.0, y - 5.0, 50.5, y), writing_angle=-math.pi / 2),
                    "rotation": -math.pi / 2,
                }
            )
            cidx += 1
            y -= 5.2

    text, dom_angle = _extract_rotated_vertical_span_text((40.0, 400.0, 55.0, 570.0), chars)
    assert dom_angle == 270
    assert text == "Table 1: of arousal"

    # Block-level recovery replaces clipped OCR caption, leaves upright 0-deg and inline-math blocks intact.
    upright_chars = _chars_for_word("NormalText", 0, 10.0, 10.0)
    page_model_list = [
        {"type": "caption", "bbox": [0.40, 0.40, 0.55, 0.57]},
        {"type": "text", "bbox": [0.05, 0.05, 0.30, 0.20]},
        {"type": "caption", "bbox": [0.40, 0.40, 0.55, 0.57]},
    ]
    clipped_span = _AnalyzeSpan(ContentType.TEXT, (40.0, 400.0, 55.0, 570.0), "clipped", 1.0)
    upright_span = _AnalyzeSpan(ContentType.TEXT, (5.0, 5.0, 30.0, 20.0), "NormalText", 1.0)
    eq_span = _AnalyzeSpan(ContentType.INLINE_EQUATION, (40.0, 400.0, 55.0, 570.0), "x^2", 1.0)
    block_lines = {
        0: [_AnalyzeLine(bbox=(40.0, 400.0, 55.0, 570.0), spans=[clipped_span])],
        1: [_AnalyzeLine(bbox=(5.0, 5.0, 30.0, 20.0), spans=[upright_span])],
        2: [_AnalyzeLine(bbox=(40.0, 400.0, 55.0, 570.0), spans=[eq_span])],
    }
    geom = SimpleNamespace(chars=chars + upright_chars)
    _recover_rotated_native_text_blocks(page_model_list, block_lines, (100.0, 1000.0), geom)
    assert block_lines[0][0].spans[0].content == "Table 1: of arousal"
    assert block_lines[1][0].spans[0].content == "NormalText"
    assert block_lines[2][0].spans[0].type == ContentType.INLINE_EQUATION
