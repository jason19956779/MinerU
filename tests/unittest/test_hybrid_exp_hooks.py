# Copyright (c) Opendatalab. All rights reserved.
"""Unit tests for opt-in Experiment E1 (table_retry) and Experiment M1-v3 (inline_recognition modes)."""

from __future__ import annotations

import pytest

from mineru.backend.analysis.pdf.inline_recognition import (
    crop_has_high_risk_native_chars,
    despace_unimernet_latex,
    exp_inline_mode,
    is_high_risk_inline_output,
    is_high_risk_inline_output_v2,
    normalize_inline_text_strict,
    repair_spaced_inline_macros,
    wrap_despaced_inline_v2,
)
from mineru.backend.analysis.pdf.table_retry import (
    should_accept_table_retry,
    table_retry_enabled,
    table_retry_reason,
)


def test_table_retry_env_flag_defaults_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MINERU_EXP_TABLE_400DPI_RETRY", raising=False)
    assert table_retry_enabled() is True
    monkeypatch.setenv("MINERU_EXP_TABLE_400DPI_RETRY", "1")
    assert table_retry_enabled() is True
    for off_val in ("0", "off", "false"):
        monkeypatch.setenv("MINERU_EXP_TABLE_400DPI_RETRY", off_val)
        assert table_retry_enabled() is False


def test_table_retry_trigger_and_acceptance_guard() -> None:
    html_200 = (
        "<table>"
        '<tr><td colspan="2">Screen Size</td><td>M</td><td>F Interaction</td></tr>'
        '<tr><td colspan="2"></td><td>1.2</td><td>3.4</td></tr>'
        "<tr><td>L</td><td>S</td><td>0.98</td><td>2.1</td></tr>"
        "</table>"
    )
    html_400 = (
        "<table>"
        '<tr><td colspan="2">Screen Size</td><td>M</td><td>F Interaction</td></tr>'
        "<tr><td>L</td><td>S</td><td>1.2</td><td>3.4</td></tr>"
        "<tr><td>L</td><td>S</td><td>0.98</td><td>2.1</td></tr>"
        "</table>"
    )
    assert table_retry_reason(html_200) == "empty_header_under_colspan"
    assert table_retry_reason(html_400) is None
    assert should_accept_table_retry(html_200, html_400) is True
    assert should_accept_table_retry(html_200, "") is False
    assert should_accept_table_retry(html_400, html_200) is False

    # Reject malformed or numeric-lossy retry
    bad_rect = "<table><tr><td>A</td><td>B</td></tr><tr><td>1</td></tr></table>"
    assert table_retry_reason(bad_rect) == "non_rectangular"
    assert should_accept_table_retry(html_200, bad_rect, "1.2 3.4 0.98 2.1") is False

    # Low numeric recall trigger (>= 10 native numbers)
    native = " ".join(str(i) for i in range(1, 13))
    partial = "<table><tr><td>1</td><td>2</td><td>3</td></tr></table>"
    full = "<table><tr>" + "".join(f"<td>{i}</td>" for i in range(1, 13)) + "</tr></table>"
    assert table_retry_reason(partial, native) == "low_numeric_recall"
    assert table_retry_reason(full, native) is None
    assert should_accept_table_retry(partial, full, native) is True

    # W3-2 counterexample 1: 35f145eef301 p.28 shifted 5-col table -> 6-col phantom empty column must be rejected.
    t28_old = (
        '<table><tr><td colspan="3">Contrast</td><td colspan="2">95% CI</td></tr>'
        "<tr><td></td><td></td><td>d</td><td>LCI</td><td>UCI</td></tr>"
        "<tr><td>Self</td><td>-0.27</td><td>-0.72</td><td>0.18</td><td></td></tr></table>"
    )
    t28_new = (
        '<table><tr><td rowspan="2" colspan="3">Contrast</td><td colspan="3">95% CI</td></tr>'
        "<tr><td>d</td><td>LCI</td><td>UCI</td></tr>"
        "<tr><td>Self</td><td>-0.27</td><td>-0.72</td><td>0.18</td><td></td><td></td></tr></table>"
    )
    assert should_accept_table_retry(t28_old, t28_new) is False

    # W3-2 counterexample 2: 35f145eef301 p.35 empty top-left stub corner must not trigger or accept rowspan merge.
    t35_old = (
        '<table><tr><td rowspan="2" colspan="2"></td><td>Scene A</td><td>Scene B</td><td>Total</td></tr>'
        "<tr><td>n = 37</td><td>n = 40</td><td>N = 77</td></tr>"
        '<tr><td colspan="2"></td><td>M (SD)</td><td>M (SD)</td><td>M (SD)</td></tr></table>'
    )
    t35_new = (
        '<table><tr><td rowspan="3" colspan="2"></td><td>Scene A</td><td>Scene B</td><td>Total</td></tr>'
        "<tr><td>n = 37</td><td>n = 40</td><td>N = 77</td></tr>"
        "<tr><td>M (SD)</td><td>M (SD)</td><td>M (SD)</td></tr></table>"
    )
    assert table_retry_reason(t35_old) is None
    assert should_accept_table_retry(t35_old, t35_new) is False


def test_inline_mode_env_flag_defaults_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MINERU_EXP_INLINE_MODE", raising=False)
    assert exp_inline_mode() == "arm_c_v2"
    for off_val in ("0", "off", "none"):
        monkeypatch.setenv("MINERU_EXP_INLINE_MODE", off_val)
        assert exp_inline_mode() == ""
    for valid in ("arm_a", "arm_b", "arm_c", "arm_c_v2"):
        monkeypatch.setenv("MINERU_EXP_INLINE_MODE", valid)
        assert exp_inline_mode() == valid
    monkeypatch.setenv("MINERU_EXP_INLINE_MODE", "invalid")
    assert exp_inline_mode() == ""


def test_despace_unimernet_latex_and_strict_inline_validator() -> None:
    assert despace_unimernet_latex(r"\[ D _ {s i m} = 2 . 5 \mathrm {m} \]") == r"D_{sim} = 2.5 \mathrm{m}"
    assert despace_unimernet_latex(r"\( F (4, 8 8) = 1 4. 2 2 3, p < 0. 0 0 0 1 \)") == r"F(4, 88) = 14.223, p < 0.0001"
    assert despace_unimernet_latex(r"P _ {r a w} \in \mathcal {I}") == r"P_{raw} \in \mathcal{I}"

    assert normalize_inline_text_strict(r"\(x = \left(a + b\right)\)") == r"\(x = \left(a + b\right)\)"
    for bad in (
        r"\(x = {a + b\)",
        r"\(\left(x + 1)\)",
        r"\(x + $ y\)",
        r"\(\mathcal{} x\)",
        r"\(\mathcal{I}_i \subseteq \mathcal{I}_i\)",
    ):
        with pytest.raises(ValueError):
            normalize_inline_text_strict(bad)
        assert is_high_risk_inline_output(bad) is True

    assert is_high_risk_inline_output(r"\(p < 0.001\)") is False
    assert is_high_risk_inline_output(None) is False
    assert crop_has_high_risk_native_chars("I ∈ S ⊆ U") is True
    assert crop_has_high_risk_native_chars("𝒫raw") is True
    assert crop_has_high_risk_native_chars("p < 0.05") is False


def test_arm_c_v2_spaced_macros_selective_trigger_and_trailing_punct() -> None:
    assert repair_spaced_inline_macros(r"\(\mathcal{T}_{\mathrm{j o u r n a l}}\)") == r"\(\mathcal{T}_{\mathrm{journal}}\)"
    # Plain text outside \(...\) must not be rewritten.
    assert repair_spaced_inline_macros(r"\mathrm{j o u r n a l}") == r"\mathrm{j o u r n a l}"

    assert wrap_despaced_inline_v2(r"\(\mathrm {F} (1, 2 2),\)") == r"\(\mathrm{F}(1, 22)\),"
    assert wrap_despaced_inline_v2(r"\[ \mathcal {I} ; \]") == r"\(\mathcal{I}\);"
    assert wrap_despaced_inline_v2(r"\(\mathcal {H}.\)") == r"\(\mathcal{H}\)."
    assert wrap_despaced_inline_v2(r"\(t_{1}, \dots .\)") == r"\(t_{1}, \dots.\)"
    assert wrap_despaced_inline_v2(r"\(x = 1.\)") == r"\(x = 1.\)"

    # High-precision selective trigger hits plain-text norm/math garble without false positives on prose.
    assert is_high_risk_inline_output_v2("| · |char") is True
    assert is_high_risk_inline_output_v2("|s_i|") is True
    assert is_high_risk_inline_output_v2("x ∈ S") is True
    assert is_high_risk_inline_output_v2("I raw", native_text="I ∈ S") is True
    assert is_high_risk_inline_output_v2("©The Author(s) 2010") is False
    assert is_high_risk_inline_output_v2('VR"') is False
    assert is_high_risk_inline_output_v2("lines 5-8") is False
    assert is_high_risk_inline_output_v2(r"\(D_{screen}\)") is False
    assert is_high_risk_inline_output_v2(r"\(x \in S\)", native_text="x ∈ S") is False
    assert is_high_risk_inline_output_v2(None, native_text="I ∈ S") is False


def test_w5_1_table_retry_unicode_minus_gap_tokens_and_ocr_guard() -> None:
    from types import SimpleNamespace

    from mineru.backend.analysis.pdf.equation_retry import retry_suspicious_equation_limits
    from mineru.backend.analysis.pdf.table_retry import (
        _extract_native_table_text,
        should_accept_table_retry,
        table_retry_reason,
    )

    # 1. Unicode minus U+2212 normalized; dropping minus sign MUST be vetoed.
    native_neg = "A −0.45 B −1.20 C 3.40"
    good_html = "<table><tr><td>A</td><td>-0.45</td><td>B</td><td>-1.20</td><td>C</td><td>3.40</td></tr></table>"
    bad_html = "<table><tr><td>A</td><td>0.45</td><td>B</td><td>-1.20</td><td>C</td><td>3.40</td></tr></table>"
    assert table_retry_reason(good_html, native_neg) is None
    assert should_accept_table_retry(good_html, bad_html, native_neg) is False

    # 2. Geometric gap tokenization prevents gluing adjacent cells ("12.3" + "45.6").
    chars = [
        {"char": "1", "bbox": (10.0, 10.0, 15.0, 20.0)},
        {"char": "2", "bbox": (15.0, 10.0, 20.0, 20.0)},
        {"char": ".", "bbox": (20.0, 10.0, 22.0, 20.0)},
        {"char": "3", "bbox": (22.0, 10.0, 27.0, 20.0)},
        {"char": "4", "bbox": (45.0, 10.0, 50.0, 20.0)},
        {"char": "5", "bbox": (50.0, 10.0, 55.0, 20.0)},
        {"char": ".", "bbox": (55.0, 10.0, 57.0, 20.0)},
        {"char": "6", "bbox": (57.0, 10.0, 62.0, 20.0)},
    ]
    fake_page = SimpleNamespace(size=(100.0, 100.0), get_chars=lambda: chars)
    assert _extract_native_table_text(fake_page, (0.0, 0.0, 1.0, 1.0)) == "12.3 45.6"

    # 3. ocr mode skips equation_retry without reading native text.
    eq_batch = [[{"type": "equation", "bbox": [0.1, 0.1, 0.5, 0.2], "content": r"\{H\}_{s=1}^{=1}"}]]
    assert retry_suspicious_equation_limits(b"", 0, [0], eq_batch, [], None, parse_mode="ocr") == 0


def test_w5b_table_retry_rejects_widening_under_low_recall() -> None:
    """35f145eef301:p28 regression: >=10 native numbers and <0.90 recall must still reject 5->6 col widening."""
    from mineru.backend.analysis.pdf.table_retry import should_accept_table_retry, table_retry_reason

    native = " ".join(
        ["-0.27", "-0.72", "0.18", "0.41", "0.95", "1.12", "2.34", "3.56", "4.78", "5.90", "6.01", "7.02"]
    )
    old_5col = (
        '<table><tr><td colspan="3">Contrast</td><td colspan="2">95% CI</td></tr>'
        "<tr><td></td><td></td><td>d</td><td>LCI</td><td>UCI</td></tr>"
        "<tr><td>Self</td><td>-0.27</td><td>-0.72</td><td>0.18</td><td>0.41</td></tr></table>"
    )
    new_6col = (
        '<table><tr><td rowspan="2" colspan="3">Contrast</td><td colspan="3">95% CI</td></tr>'
        "<tr><td>d</td><td>LCI</td><td>UCI</td></tr>"
        "<tr><td>Self</td><td>-0.27</td><td>-0.72</td><td>0.18</td><td>0.41</td><td></td></tr></table>"
    )
    assert table_retry_reason(old_5col, native) is not None
    assert should_accept_table_retry(old_5col, new_6col, native) is False


def test_w6_fix_baseline_punct_clustering_and_endash_range() -> None:
    """Short baseline '.' / ',' must stay on line ('0.92', '1,400') and '0–77' must not turn into '-77'."""
    from types import SimpleNamespace

    from mineru.backend.analysis.pdf.table_retry import _extract_native_table_text, _extract_normalized_numbers

    chars = [
        {"char": "0", "bbox": (10.0, 10.0, 15.0, 20.0)},
        {"char": ".", "bbox": (15.0, 18.5, 17.0, 20.0)},
        {"char": "9", "bbox": (17.0, 10.0, 22.0, 20.0)},
        {"char": "2", "bbox": (22.0, 10.0, 27.0, 20.0)},
        {"char": "1", "bbox": (40.0, 10.0, 45.0, 20.0)},
        {"char": ",", "bbox": (45.0, 18.5, 47.0, 20.0)},
        {"char": "4", "bbox": (47.0, 10.0, 52.0, 20.0)},
        {"char": "0", "bbox": (52.0, 10.0, 57.0, 20.0)},
        {"char": "0", "bbox": (57.0, 10.0, 62.0, 20.0)},
    ]
    fake_page = SimpleNamespace(size=(100.0, 100.0), get_chars=lambda: chars)
    assert _extract_native_table_text(fake_page, (0.0, 0.0, 1.0, 1.0)) == "0.92 1,400"

    nums = _extract_normalized_numbers("range 0\u201377 and \u22120.45")
    assert nums["0"] == 1 and nums["77"] == 1 and nums["-0.45"] == 1 and nums["-77"] == 0
