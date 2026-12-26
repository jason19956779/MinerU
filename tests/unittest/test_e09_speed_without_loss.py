# Copyright (c) Opendatalab. All rights reserved.
"""Unit tests for E09 parity-preserving Hybrid speed optimizations."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image

from mineru.backend.analysis.pdf import hybrid_candidate as hc
from mineru.backend.analysis.pdf.layout_rescue import rescue_borderline_text_blocks
from mineru.model.layout.pp_doclayout_v2_onnx import PPDocLayoutV2LayoutModelONNX


def test_batch_predict_with_raw_matches_batch_predict() -> None:
    """batch_predict_with_raw returns pre-threshold raw arrays without altering filtered outputs."""
    sample_raw = np.array(
        [
            [22, 0.31, 10.0, 20.0, 200.0, 80.0, 1.0, 1.0],
            [22, 0.85, 10.0, 100.0, 200.0, 180.0, 2.0, 2.0],
        ],
        dtype=np.float32,
    )
    model = PPDocLayoutV2LayoutModelONNX.__new__(PPDocLayoutV2LayoutModelONNX)
    model.imgsz = (800, 800)
    model.rescale_factor = 1.0 / 255.0
    model.use_paddlex_filter_boxes = False
    model._input_names = ["image"]
    model._preprocess_single_image = lambda _img: (np.zeros((3, 800, 800), dtype=np.float32), (800, 800))
    model.session = SimpleNamespace(run=lambda _out, _feed: [sample_raw, np.array([2], dtype=np.int64)])

    img = Image.new("RGB", (800, 800), (255, 255, 255))
    try:
        res_plain = model.batch_predict([img], batch_size=1)
        res_with_raw, raw_list = model.batch_predict_with_raw([img], batch_size=1)
    finally:
        img.close()
    assert res_with_raw == res_plain
    assert len(raw_list) == 1
    assert np.array_equal(raw_list[0], sample_raw)


def test_rescue_reuses_cached_raw_preds_and_page_chars() -> None:
    """When raw_preds and page_chars are supplied, session.run and get_page_chars are never called."""
    raw_preds = np.array([[22, 0.33, 114.0, 570.0, 491.0, 618.0, 1.0, 1.0]], dtype=np.float32)
    chars = [
        {
            "char": ch,
            "bbox": (130.0 + i * 10.0, 580.0, 138.0 + i * 10.0, 592.0),
            "text_render_mode": 0,
            "text_is_visible": True,
        }
        for i, ch in enumerate("Representativerubricquestions")
    ]
    calls = {"session": 0, "chars": 0}

    def _fail_session(*_a: Any, **_kw: Any) -> Any:
        calls["session"] += 1
        raise AssertionError("session.run must not be called when raw_preds is cached")

    def _fail_chars(*_a: Any, **_kw: Any) -> Any:
        calls["chars"] += 1
        raise AssertionError("get_page_chars must not be called when page_chars is cached")

    fake_doc = SimpleNamespace(get_page_chars=_fail_chars, page_size=lambda _i: (1000.0, 1000.0))
    fake_layout = SimpleNamespace(
        session=SimpleNamespace(run=_fail_session),
        _preprocess_single_image=lambda _img: (np.zeros((3, 8, 8), dtype=np.float32), (8, 8)),
        _input_names=["image"],
        imgsz=(8, 8),
    )
    img = Image.new("RGB", (1000, 1000), (255, 255, 255))
    try:
        vl_blocks = [{"type": "text", "bbox": [0.10, 0.10, 0.48, 0.30], "angle": 0, "content": ""}]
        vlm_out, _tables, rescued = rescue_borderline_text_blocks(
            document=fake_doc,
            page_idx=0,
            mode="txt",
            pil_image=img,
            np_image_rgb=np.asarray(img),
            layout_model=fake_layout,
            ocr_model=None,
            vl_blocks=vl_blocks,
            high_vlm_blocks=vl_blocks,
            accepted_native_tables=[],
            raw_preds=raw_preds,
            page_chars=chars,
            page_size=(1000.0, 1000.0),
        )
    finally:
        img.close()
    assert calls == {"session": 0, "chars": 0}
    assert len(rescued) == 1
    assert len(vlm_out) == 2


def test_multipage_hybrid_window_batches_vlm_and_matches_sync_async_parity(monkeypatch: Any) -> None:
    """window_size=4 batches VLM calls across pages and matches window_size=1 and async identically."""
    page_count = 4
    imgs = [Image.new("RGB", (100, 100), (255, 255, 255)) for _ in range(page_count)]

    class _FakeDoc:
        def __init__(self) -> None:
            self.page_count = page_count

        def get_render_session(self, **_kw: Any) -> None:
            return None

    def _fake_prepare(_fb: bytes, _doc: Any, window: Any, **_kw: Any) -> Any:
        n = window.end - window.start + 1
        p_imgs = [Image.new("RGB", (100, 100), (255, 255, 255)) for _ in range(n)]
        blocks = [[{"type": "text", "bbox": [0.1, 0.1, 0.9, 0.2]}] for _ in range(n)]
        raw = [np.empty((0, 8), dtype=np.float32) for _ in range(n)]
        return SimpleNamespace(
            window=window,
            images_pil_list=p_imgs,
            np_images=[np.zeros((100, 100, 3), dtype=np.uint8) for _ in range(n)],
            vl_style_layout_blocks=[list(b) for b in blocks],
            high_vlm_blocks=[list(b) for b in blocks],
            accepted_native_tables=[],
            raw_layout_preds=raw,
            page_text_geometries=None,
            window_pages=[],
            inline_recognition=None,
            inline_outputs=None,
            close=lambda: [im.close() for im in p_imgs],
        )

    def _fake_prepare_res(inputs: Any, result: list[Any], **_kw: Any) -> list[Any]:
        crops = [Image.new("RGB", (10, 10), (0, 0, 0)) for _ in result]
        inputs.inline_recognition = SimpleNamespace(crops=crops, images=crops, close=lambda: [c.close() for c in crops])
        return result

    def _fake_finish(inputs: Any, result: list[Any], **_kw: Any) -> list[list[dict[str, Any]]]:
        return [
            [{"type": "text", "bbox": b["bbox"], "inline": out} for b in page_blocks]
            for page_blocks, out in zip(result, inputs.inline_outputs, strict=True)
        ]

    class _RecorderVlm:
        def __init__(self) -> None:
            self.extract_calls: list[int] = []
            self.inline_calls: list[int] = []

        def batch_extract_with_layout(self, images: list[Any], blocks_list: list[Any], **_kw: Any) -> list[Any]:
            self.extract_calls.append(len(images))
            return [list(blocks) for blocks in blocks_list]

        def batch_recognize_text(self, images: list[Any]) -> list[str]:
            self.inline_calls.append(len(images))
            return [f"eq-{i}" for i in range(len(images))]

        async def aio_batch_extract_with_layout(self, images: list[Any], blocks_list: list[Any], **_kw: Any) -> list[Any]:
            return self.batch_extract_with_layout(images, blocks_list, **_kw)

        async def aio_batch_recognize_text(self, images: list[Any]) -> list[str]:
            return self.batch_recognize_text(images)

    fake_hybrid = SimpleNamespace(device="cpu", layout_model=None, ocr_model=None)
    monkeypatch.setattr(hc, "_prepare_pdf_window", _fake_prepare)
    monkeypatch.setattr(hc, "_prepare_window_result", _fake_prepare_res)
    monkeypatch.setattr(hc, "_finish_pdf_window", _fake_finish)
    monkeypatch.setattr(hc, "_finish_locked_window", lambda inp, res, **_kw: _fake_finish(inp, res, **_kw))
    monkeypatch.setattr(hc, "_apply_window_layout_rescue", lambda *_a, **_kw: None)
    monkeypatch.setattr(hc, "_segment", lambda *_a, **_kw: [])
    monkeypatch.setattr(hc, "trim_process_heap", lambda: None)

    vlm_w1 = _RecorderVlm()
    out_w1 = hc.process_hybrid_pdf_pages(
        b"%PDF",
        _FakeDoc(),
        parse_mode="txt",
        image_analysis=False,
        hybrid_model=fake_hybrid,
        vlm_predictor=vlm_w1,
        window_size=1,
    )
    vlm_w4 = _RecorderVlm()
    out_w4 = hc.process_hybrid_pdf_pages(
        b"%PDF",
        _FakeDoc(),
        parse_mode="txt",
        image_analysis=False,
        hybrid_model=fake_hybrid,
        vlm_predictor=vlm_w4,
        window_size=4,
    )
    vlm_aio = _RecorderVlm()
    out_aio = asyncio.run(
        hc.aio_process_hybrid_pdf_pages(
            b"%PDF",
            _FakeDoc(),
            parse_mode="txt",
            image_analysis=False,
            hybrid_model=fake_hybrid,
            vlm_predictor=vlm_aio,
            window_size=4,
        )
    )
    for im in imgs:
        im.close()

    assert vlm_w1.extract_calls == [1, 1, 1, 1]
    assert vlm_w4.extract_calls == [4]
    assert vlm_w4.inline_calls == [4]
    assert vlm_aio.extract_calls == [4]
    assert vlm_aio.inline_calls == [4]
    assert out_w4 == out_aio
    assert len(out_w1) == len(out_w4) == 4


def test_aside_text_in_txt_not_extract_types_only() -> None:
    """ASIDE_TEXT is excluded from VLM in TXT mode while remaining untouched in OCR mode."""
    from mineru.backend.analysis.pdf.constants import NOT_EXTRACT_TYPES, VLM_OCR_DET_TYPE, VLM_TXT_DET_TYPE
    from mineru.types import BlockType

    assert BlockType.ASIDE_TEXT in NOT_EXTRACT_TYPES
    assert BlockType.ASIDE_TEXT in VLM_TXT_DET_TYPE
    assert BlockType.ASIDE_TEXT not in VLM_OCR_DET_TYPE
