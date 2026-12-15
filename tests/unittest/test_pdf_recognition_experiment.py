import pytest

from tools.score_pdf_recognition import MATH, score_regions, score_table, visible_text


def test_prose_preserves_symbols_and_delimiter_errors() -> None:
    assert visible_text(r"rate \( 1.9\times \) lower") == "rate 1.9× lower"
    assert visible_text(r"\(A\)\)") != "A"
    assert visible_text("1.1×10−65") != "1.1×1065"


def test_inline_review_is_independent_of_fallback() -> None:
    example = {"name": "rate", "kind": "inline", **dict.fromkeys(MATH, "x"), "vlm_text": r"\(x\)\)"}
    review = {"order": MATH, "math": {"rate": [True, True, False, True, True]}, "unresolved": {}}
    result = score_regions({"regions": [example]}, review)
    assert result["inline_fallback"] == ["rate"]
    assert result["correct"]["inline"]["vlm_text"] == 0
    assert result["correct"]["inline"]["mfr"] == 1
    with pytest.raises(ValueError, match="Missing result"):
        score_regions({"regions": [{**example, "mfr": None}]}, review)
    with pytest.raises(ValueError, match="conflicting"):
        score_regions({"regions": [example]}, {**review, "unresolved": {"rate": "uncertain"}})


def test_uncertain_reference_does_not_inflate_scores() -> None:
    example = {"name": "symbol", "kind": "display", **dict.fromkeys(MATH, "x")}
    review = {"order": MATH, "math": {}, "unresolved": {"symbol": "ambiguous glyph"}}
    assert not score_regions({"regions": [example]}, review)["correct"]


def test_table_order_units_and_shape() -> None:
    table = "<table><tr><td>A</td><td>2%</td><td>1</td></tr></table>"
    result = score_table(table, [["A", "1", "2%"]])
    assert result["correct"] == 1 and result["numeric_total"] == 2 and result["numeric_correct"] == 0
    assert score_table(table, [["A", "2", "1"]])["numeric_correct"] == 1
    assert score_table(table, [["A"]])["status"] == "shape_mismatch"
    with pytest.raises(ValueError, match="without spans"):
        score_table('<table><tr><td colspan="2">A</td></tr></table>', [["A", "B"]])
