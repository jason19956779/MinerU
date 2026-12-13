from types import SimpleNamespace

import pytest

from mineru.backend.analysis.pdf.text.content import _split_adjacent_figure_captions
from mineru.backend.analysis.pdf.text.models import _AnalyzeSpan


@pytest.mark.parametrize("right,split", [("Figure 4:", True), ("Figure 3:", False), ("Other text", False)])
def test_caption_detector_span_split_requires_two_labels(right: str, split: bool) -> None:
    blocks = [
        {"type": "image", "bbox": [0.1, 0.1, 0.54, 0.3]},
        {"type": "chart", "bbox": [0.56, 0.1, 0.9, 0.3]},
        {"type": "caption", "bbox": [0.1, 0.31, 0.9, 0.4]},
    ]
    spans = [_AnalyzeSpan("text", (100, 310, 900, 330))]
    chars = []
    boxes = {}
    for origin, label in ((100, "Figure 3:"), (560, right)):
        for i, letter in enumerate(label):
            x = origin + i * 8
            boxes[len(chars)] = (x, 311, x + 7, 326)
            chars.append({"char_idx": len(chars), "char": letter})
    _split_adjacent_figure_captions(blocks, spans, (1000, 1000), SimpleNamespace(chars=chars, tight_bboxes=boxes))
    assert len(spans) == 1 + split
    if split:
        assert [b["type"] for b in blocks] == ["image", "caption", "chart", "caption"]
        assert blocks[1]["bbox"][2] == blocks[3]["bbox"][0] == 0.55
        assert spans[0].bbox[2] == spans[1].bbox[0] == 550
    else:
        assert len(blocks) == 3 and spans[0].bbox == (100, 310, 900, 330)


@pytest.mark.parametrize(
    ("left_label", "right_label", "expected_split"),
    [
        ("Extended Data Fig. 1 |", "Extended Data Fig. 2 |", True),
        ("Fig. 3a:", "Fig. 3b:", True),
        ("Figure 3 Overview", "Figure 4 Results", True),
        ("Fig. 3a:", "Fig. 3a:", False),
        ("Figure 3 overview", "Figure 4 results", False),
    ],
)
def test_adjacent_caption_variants(left_label: str, right_label: str, expected_split: bool) -> None:
    blocks = [
        {"type": "image", "bbox": [0.1, 0.1, 0.54, 0.3]},
        {"type": "chart", "bbox": [0.56, 0.1, 0.9, 0.3]},
        {"type": "caption", "bbox": [0.1, 0.31, 0.9, 0.4]},
    ]
    spans = [_AnalyzeSpan("text", (100, 310, 900, 330))]
    chars = []
    boxes = {}
    for origin, label in ((100, left_label), (560, right_label)):
        for i, letter in enumerate(label):
            x = origin + i * 8
            boxes[len(chars)] = (x, 311, x + 7, 326)
            chars.append({"char_idx": len(chars), "char": letter})
    _split_adjacent_figure_captions(blocks, spans, (1000, 1000), SimpleNamespace(chars=chars, tight_bboxes=boxes))
    assert len(spans) == 1 + expected_split


def test_adjacent_caption_split_works_when_line1_already_split_and_line2_crosses() -> None:
    blocks = [
        {"type": "image", "bbox": [0.1, 0.1, 0.54, 0.3]},
        {"type": "chart", "bbox": [0.56, 0.1, 0.9, 0.3]},
        {"type": "caption", "bbox": [0.1, 0.31, 0.9, 0.4]},
    ]
    spans = [
        _AnalyzeSpan("text", (100, 310, 480, 328)),
        _AnalyzeSpan("text", (560, 310, 880, 328)),
        _AnalyzeSpan("text", (100, 335, 900, 355)),
    ]
    chars = []
    boxes = {}
    for origin, label in ((100, "Figure 3:"), (560, "Figure 4:")):
        for i, letter in enumerate(label):
            x = origin + i * 8
            boxes[len(chars)] = (x, 311, x + 7, 326)
            chars.append({"char_idx": len(chars), "char": letter})
    _split_adjacent_figure_captions(blocks, spans, (1000, 1000), SimpleNamespace(chars=chars, tight_bboxes=boxes))
    assert len(spans) == 4
    assert [b["type"] for b in blocks] == ["image", "caption", "chart", "caption"]


def test_adjacent_caption_skips_split_when_char_straddles_cut() -> None:
    blocks = [
        {"type": "image", "bbox": [0.1, 0.1, 0.54, 0.3]},
        {"type": "chart", "bbox": [0.56, 0.1, 0.9, 0.3]},
        {"type": "caption", "bbox": [0.1, 0.31, 0.9, 0.4]},
    ]
    spans = [_AnalyzeSpan("text", (100, 310, 900, 330))]
    chars = []
    boxes = {}
    for origin, label in ((100, "Figure 3:"), (560, "Figure 4:")):
        for i, letter in enumerate(label):
            x = origin + i * 8
            boxes[len(chars)] = (x, 311, x + 7, 326)
            chars.append({"char_idx": len(chars), "char": letter})
    boxes[len(chars)] = (546, 311, 554, 326)
    chars.append({"char_idx": len(chars), "char": "x"})
    _split_adjacent_figure_captions(blocks, spans, (1000, 1000), SimpleNamespace(chars=chars, tight_bboxes=boxes))
    assert len(spans) == 1 and len(blocks) == 3
