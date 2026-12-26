# Copyright (c) Opendatalab. All rights reserved.
"""Unit tests for E07 per-block visual guard withholding and restoration."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

from PIL import Image

from mineru.backend.analysis.pdf import hybrid_candidate
from mineru.backend.analysis.pdf.tables import _NATIVE_HIGH_SOURCE_ORDER_KEY


class _DummyInputs:
    def __init__(self, image: Image.Image, blocks: list[dict[str, Any]]) -> None:
        self.images_pil_list = [image]
        self.np_images = [None]
        self.vl_style_layout_blocks = [list(blocks)]
        self.high_vlm_blocks = [list(blocks)]
        self.accepted_native_tables = [[]]
        self.inline_recognition = None
        self.inline_outputs = None

    def close(self) -> None:
        return None


def _run_with_mocked_pipeline(
    monkeypatch: Any,
    blocks: list[dict[str, Any]],
    *,
    guard_map: dict[str, bool],
    image_analysis: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    img = Image.new("RGB", (400, 400), (255, 255, 255))
    inputs = _DummyInputs(img, blocks)
    captured: dict[str, Any] = {}

    monkeypatch.setattr(hybrid_candidate, "local_model_stage", lambda _dev: nullcontext())
    monkeypatch.setattr(hybrid_candidate, "_prepare_pdf_window", lambda *_a, **_kw: inputs)
    monkeypatch.setattr(
        hybrid_candidate,
        "rescue_borderline_text_blocks",
        lambda **kw: (kw["high_vlm_blocks"], kw["accepted_native_tables"], []),
    )
    monkeypatch.setattr(
        hybrid_candidate,
        "_dense_thumbnail",
        lambda _img, blk: guard_map.get(blk.get("id", ""), False) if blk.get("type") == "image" else False,
    )
    monkeypatch.setattr(
        hybrid_candidate,
        "_compact_panel_chart",
        lambda _img, blk: guard_map.get(blk.get("id", ""), False) if blk.get("type") == "chart" else False,
    )
    monkeypatch.setattr(hybrid_candidate, "_prepare_window_result", lambda _inp, res, **_kw: res)
    monkeypatch.setattr(hybrid_candidate, "_finish_pdf_window", lambda _inp, res, **_kw: res)
    monkeypatch.setattr(hybrid_candidate, "_segment", lambda *_a, **_kw: [])

    def _fake_extract(**opts: Any) -> list[list[dict[str, Any]]]:
        captured["options"] = opts
        sent = opts["blocks_list"][0]
        return [[{**blk, "content": f"vlm:{blk['id']}"} for blk in sent]]

    predictor = SimpleNamespace(batch_extract_with_layout=_fake_extract, batch_recognize_text=lambda imgs: imgs)
    model = SimpleNamespace(device="cpu", layout_model=None, ocr_model=None)
    result = hybrid_candidate._process_single_hybrid_page(
        b"",
        SimpleNamespace(),
        0,
        1,
        parse_mode="txt",
        image_analysis=image_analysis,
        hybrid_model=model,
        vlm_predictor=predictor,
    )
    return captured["options"], result


def test_multi_sibling_visual_guard_withholds_only_flagged_blocks(monkeypatch: Any) -> None:
    """Case [True, False, False, False]: only flagged sibling is withheld and restored with content=None."""
    blocks = [
        {"id": "img0", "type": "image", "bbox": [0.1, 0.1, 0.3, 0.3], "angle": 0, _NATIVE_HIGH_SOURCE_ORDER_KEY: 0},
        {"id": "img1", "type": "image", "bbox": [0.4, 0.1, 0.6, 0.3], "angle": 0, _NATIVE_HIGH_SOURCE_ORDER_KEY: 1},
        {"id": "img2", "type": "image", "bbox": [0.1, 0.4, 0.3, 0.6], "angle": 0, _NATIVE_HIGH_SOURCE_ORDER_KEY: 2},
        {"id": "img3", "type": "image", "bbox": [0.4, 0.4, 0.6, 0.6], "angle": 0, _NATIVE_HIGH_SOURCE_ORDER_KEY: 3},
    ]
    opts, out = _run_with_mocked_pipeline(
        monkeypatch,
        blocks,
        guard_map={"img0": True, "img1": False, "img2": False, "img3": False},
        image_analysis=True,
    )
    assert [b["id"] for b in opts["blocks_list"][0]] == ["img1", "img2", "img3"]
    assert "image" not in opts.get("not_extract_list", [])
    assert [b["id"] for b in out] == ["img0", "img1", "img2", "img3"]
    assert [b["content"] for b in out] == [None, "vlm:img1", "vlm:img2", "vlm:img3"]
    assert out[0][_NATIVE_HIGH_SOURCE_ORDER_KEY] == 0


def test_multi_sibling_visual_guard_multiple_flagged_preserves_order(monkeypatch: Any) -> None:
    """Case [False, True, True, True]: normal sibling is extracted while 3 flagged siblings restore at exact indices."""
    blocks = [
        {"id": "img0", "type": "image", "bbox": [0.1, 0.1, 0.3, 0.3], _NATIVE_HIGH_SOURCE_ORDER_KEY: 10},
        {"id": "img1", "type": "image", "bbox": [0.4, 0.1, 0.6, 0.3], _NATIVE_HIGH_SOURCE_ORDER_KEY: 11},
        {"id": "img2", "type": "image", "bbox": [0.1, 0.4, 0.3, 0.6], _NATIVE_HIGH_SOURCE_ORDER_KEY: 12},
        {"id": "img3", "type": "image", "bbox": [0.4, 0.4, 0.6, 0.6], _NATIVE_HIGH_SOURCE_ORDER_KEY: 13},
    ]
    opts, out = _run_with_mocked_pipeline(
        monkeypatch,
        blocks,
        guard_map={"img0": False, "img1": True, "img2": True, "img3": True},
        image_analysis=True,
    )
    assert [b["id"] for b in opts["blocks_list"][0]] == ["img0"]
    assert [b["id"] for b in out] == ["img0", "img1", "img2", "img3"]
    assert [b["content"] for b in out] == ["vlm:img0", None, None, None]
    assert [b[_NATIVE_HIGH_SOURCE_ORDER_KEY] for b in out] == [10, 11, 12, 13]


def test_all_blocks_guarded_falls_back_to_not_extract_list(monkeypatch: Any) -> None:
    """When every block on the page is guarded, keep blocks_list non-empty and use not_extract_list."""
    blocks = [
        {"id": "img0", "type": "image", "bbox": [0.1, 0.1, 0.3, 0.3]},
        {"id": "cht0", "type": "chart", "bbox": [0.4, 0.1, 0.8, 0.3]},
    ]
    opts, out = _run_with_mocked_pipeline(
        monkeypatch,
        blocks,
        guard_map={"img0": True, "cht0": True},
        image_analysis=True,
    )
    assert len(opts["blocks_list"][0]) == 2
    assert "image" in opts["not_extract_list"]
    assert "chart" in opts["not_extract_list"]
    assert [b["id"] for b in out] == ["img0", "cht0"]


def test_image_analysis_false_leaves_blocks_untouched(monkeypatch: Any) -> None:
    """When image_analysis=False, guards are skipped and all blocks pass straight through."""
    blocks = [
        {"id": "img0", "type": "image", "bbox": [0.1, 0.1, 0.3, 0.3]},
        {"id": "img1", "type": "image", "bbox": [0.4, 0.1, 0.6, 0.3]},
    ]
    opts, out = _run_with_mocked_pipeline(
        monkeypatch,
        blocks,
        guard_map={"img0": True, "img1": False},
        image_analysis=False,
    )
    assert [b["id"] for b in opts["blocks_list"][0]] == ["img0", "img1"]
    assert [b["content"] for b in out] == ["vlm:img0", "vlm:img1"]
    assert "image" not in opts.get("not_extract_list", [])
