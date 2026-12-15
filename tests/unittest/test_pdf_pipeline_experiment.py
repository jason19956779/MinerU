"""Experiment F. Keep these tests independent of model downloads and private documents."""

from copy import deepcopy
from typing import Any

import pytest
from PIL import Image

from tools.compare_pdf_pipeline import _compact_panel_chart, _dense_thumbnail, _inline, _ocr_segment

Block = dict[str, Any]
LEFT = "Figure 3: Example legend on the left."
RIGHT = "Figure 4: Another legend on the right."


@pytest.mark.parametrize(
    ("width", "height", "axes", "expected"),
    [
        (600, 160, [30, 150, 270, 390, 510], True),
        (600, 160, [30, 150, 270], False),
        (600, 160, [30, 168, 220, 500], False),
        (1200, 320, [30, 270, 510, 750], False),
    ],
)
def test_compact_chart_guard(width: int, height: int, axes: list[int], expected: bool) -> None:
    with Image.new("L", (width, height), 255) as image:
        for x in axes:
            image.paste(0, (x, 10, x + 1, height - 20))
        assert _compact_panel_chart(image, {"bbox": [0, 0, 1, 1]}) is expected


def test_dense_thumbnail_preserves_only_small_detailed_images() -> None:
    block = {"bbox": [0, 0, 1, 1]}
    with Image.new("L", (280, 210), 255) as image:
        assert not _dense_thumbnail(image, block)
        for y in range(0, 200, 10):
            for x in range(0, 270, 6):
                image.paste(0, (x, y, x + 2, y + 3))
        assert _dense_thumbnail(image, block)
        assert not _dense_thumbnail(image.resize((560, 420)), block)


class Crops:
    def __init__(self, texts: tuple[str, str]) -> None:
        self.texts = texts
        self.calls = 0

    def batch_extract_with_layout(
        self, images: list[Image.Image], blocks_list: list[list[Block]], *, image_analysis: bool
    ) -> list[list[Block]]:
        self.calls += 1
        assert len(images) == len(blocks_list) == 1 and not image_analysis
        return [[{**b, "content": s} for b, s in zip(blocks_list[0], self.texts, strict=True)]]


def _blocks(label: str) -> list[Block]:
    return [
        {"type": "image", "bbox": [0.1, 0.1, 0.49, 0.5]},
        {"type": "chart", "bbox": [0.51, 0.1, 0.9, 0.5]},
        {"type": "caption", "bbox": [0.1, 0.51, 0.9, 0.6], "content": label},
    ]


def test_ocr_confirms_ownership_and_preserves_original_text() -> None:
    blocks = _blocks(LEFT + " " + RIGHT)
    predictor = Crops((LEFT, RIGHT.rstrip(".")))
    with Image.new("L", (1000, 1000), 0) as image:
        image.paste(255, (490, 510, 510, 600))
        (decision,) = _ocr_segment(predictor, image, blocks)
    assert decision["applied"] and predictor.calls == 1
    assert [b["type"] for b in blocks] == ["image", "caption", "chart", "caption"]
    assert [blocks[i]["content"] for i in (1, 3)] == [LEFT, RIGHT]
    assert blocks[1]["bbox"][2] == blocks[3]["bbox"][0]


@pytest.mark.parametrize(
    ("label", "gaps", "calls"),
    [
        (LEFT, 1, 0),
        (LEFT + " " + LEFT, 1, 0),
        ("See " + LEFT + " " + RIGHT, 1, 0),
        (LEFT + " " + RIGHT, 0, 0),
        (LEFT + " " + RIGHT, 2, 0),
        (LEFT + " " + RIGHT, 1, 1),
    ],
)
def test_ocr_abstains_on_ambiguous_or_unverified_captions(label: str, gaps: int, calls: int) -> None:
    blocks = _blocks(label)
    before = deepcopy(blocks)
    predictor = Crops((RIGHT, LEFT))
    with Image.new("L", (1000, 1000), 0) as image:
        for x in (490, 515)[:gaps]:
            image.paste(255, (x, 510, x + 10, 600))
        _ocr_segment(predictor, image, blocks)
    assert predictor.calls == calls and blocks == before


def test_inline_falls_back_on_unusable_equation_response() -> None:
    assert _inline([{"type": "equation", "content": r"\[\rho=0.05\]"}]) == r"\(\rho=0.05\)"
    for value in ("", r"\[ \]", r"\[x", "x", r"\[[Non-Text]\]"):
        assert _inline([{"type": "equation", "content": value}]) is None
    assert _inline([]) is None
    assert _inline([{"type": "text", "content": r"\[x\]"}]) is None
