"""No model downloads or user documents needed."""

from copy import deepcopy
from unittest.mock import Mock

import pytest

from tools.compare_math_recovery import Record, _candidates, _support, _suspect, locate

BLOCK = (0.0, 0.0, 300.0, 50.0)


def _chars(text: str) -> list[Record]:
    return [{"char": c, "char_idx": i, "tight_bbox": (i * 8, 10, i * 8 + 6, 20)} for i, c in enumerate(text)]


@pytest.mark.parametrize("char", ["\t", "\r", "\n", "\x02", "Θ", "Λ", "≠", "\ue000", "π", "汉"])
def test_preserve_legitimate_text_and_placeholders(char: str) -> None:
    assert not _suspect(char)


@pytest.mark.parametrize("char", ["\x03", "\x06", "\x07", "\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x1f", "\ufffd"])
def test_require_mapping_evidence(char: str) -> None:
    text = f"where {char} denotes"
    chars = _chars(text)
    assert _suspect(char)
    assert locate(chars, frozenset(), BLOCK, text, 6)["reason"] == "unverified"
    result = locate(chars, frozenset([6]), BLOCK, text, 6)
    assert result["reason"] == "located"
    assert result["indices"] == [6]
    assert result["range"] == [6, 7]
    assert result["original"] == char


def test_operator_consumes_only_coincident_ink() -> None:
    text = "when \x07= max_tokens"
    chars = _chars(text)
    assert locate(chars, frozenset([5]), BLOCK, text, 5)["range"] == [5, 6]
    chars[6]["tight_bbox"] = (41, 13, 47, 17)
    before = deepcopy(chars)
    result = locate(chars, frozenset([5]), BLOCK, text, 5)
    assert result["indices"] == [5, 6]
    assert result["range"] == [5, 7]
    assert result["original"] == "\x07="
    assert chars == before


def test_repeated_code_requires_unique_context() -> None:
    text = "where \x06 denotes"
    chars = _chars(text + " " + text)
    errors = frozenset([6, 22])
    assert locate(chars, errors, BLOCK, text, 6)["reason"] == "ambiguous"
    chars[22]["text_render_mode"] = 3
    assert locate(chars, errors, BLOCK, text, 6)["indices"] == [6]
    chars[6]["tight_bbox"] = (0, 0, float("nan"), 1)
    assert locate(chars, errors, BLOCK, text, 6)["reason"] == "unverified"


def test_clean_page_avoids_geometry_and_recognition() -> None:
    doc = Mock()
    blocks = [
        {"type": role, "bbox": [0, 0, 1, 1], "content": [{"type": "text", "content": "where \x03 denotes"}]}
        for role in ("image", "chart", "table", "code", "page_footnote", "header")
    ]
    blocks.append(
        {
            "type": "text",
            "bbox": [0, 0, 1, 1],
            "content": [{"type": "text", "content": "valid Θ"}, {"type": "equation_inline", "content": "\x03"}],
        }
    )
    assert not _candidates(doc, {"page_idx": 0, "blocks": blocks})
    assert not doc.mock_calls


def test_context_confirmation_abstains_on_conflict_or_repetition() -> None:
    assert _support(r"\Theta", "where Θ denotes", "where ", " denotes")
    assert _support(r"\Lambda", "Match(Λ, v)", "Match(", ", v)")
    assert _support(r"\neq", "x ≠ max_tokens", "", " max_tokens")
    assert not _support(r"\Theta", "where X denotes", "where ", " denotes")
    assert not _support(r"\Theta", "where Θ denotes where Θ denotes", "where ", " denotes")
    assert not _support(r"\Theta", "Θ", "", "")
    assert not _support(r"\neq=", "x ≠= max_tokens", "", " max_tokens")
