# Copyright (c) Opendatalab. All rights reserved.
"""Offline/local integration tests for Hybrid v2 dual-tier OCR, async windows, and visual guards."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from mineru.backend.analysis.pdf import dual_tier_ocr
from mineru.backend.analysis.pdf import hybrid_candidate as hc
from mineru.backend.analysis.pdf import ocr as ocr_mod
from mineru.backend.analysis.pdf import window as win_mod
from mineru.backend.analysis.pdf.dual_tier_ocr import apply_fast_ocr_priority
from mineru.model.registry import MINERU_4_MODELS_ONNX
from mineru.types import RAW_CAPTION, BlockType


def _make_dense_thumbnail_patch(width: int = 160, height: int = 140) -> np.ndarray:
    """Create a white-dominant patch with dense thin horizontal transitions triggering _dense_thumbnail."""
    patch = np.full((height, width, 3), 255, dtype=np.uint8)
    for y in range(20, 90):
        for x in range(8, width - 8, 8):
            patch[y, x : x + 1] = 0
    return patch


def _make_fake_doc(page_count: int) -> SimpleNamespace:
    return SimpleNamespace(page_count=page_count, get_render_session=lambda **_kw: None)


def _make_window_state(window: Any, page_imgs: list[Image.Image], page_blocks: list[list[dict[str, Any]]]) -> SimpleNamespace:
    return SimpleNamespace(
        window=window,
        images_pil_list=page_imgs,
        np_images=[np.asarray(im) for im in page_imgs],
        images_layout_res=[[] for _ in page_imgs],
        vl_style_layout_blocks=[[dict(b) for b in blocks] for blocks in page_blocks],
        high_vlm_blocks=[[dict(b) for b in blocks] for blocks in page_blocks],
        accepted_native_tables=[[] for _ in page_imgs],
        raw_layout_preds=[np.empty((0, 8), dtype=np.float32) for _ in page_imgs],
        page_text_geometries=None,
        window_pages=[],
        inline_recognition=None,
        inline_outputs=None,
        close=lambda: [im.close() for im in page_imgs],
    )


@pytest.mark.parametrize(
    ("kind", "lines", "use_vlm"),
    [
        (BlockType.HEADER, ["JOURNALOFSCIENCE"], True),
        (BlockType.HEADER, ["Science Review"], False),
        (BlockType.TEXT, ["(Submitted 21 June 2002)"], True),
        (BlockType.TEXT, ["Views 1337"], True),
        (BlockType.TEXT, ["Read more:https://example.org/x_1"], True),
        (BlockType.TEXT, ["Count: 14 View results"], False),
        (RAW_CAPTION, ["Angle (α) and distance"], True),
        (BlockType.TEXT, ["The parameter qτ varies."], True),
        (BlockType.TEXT, ["An α value."], True),
        (BlockType.TEXT, ["Ελληνική γλώσσα and English"], False),
        (BlockType.TEXT, ["α και β"], False),
        (BlockType.FOOTER, ["Greek α"], False),
        (BlockType.TEXT, ["M. CHEN,*† J. LI*"], False),
        (BlockType.TEXT, ["WORD BOUND-", "ARIES"], True),
        (BlockType.TEXT, ["A WELL-KNOWN AUTHOR"], False),
        (BlockType.TEXT, ["A longer paragraph in 2023", "continues here."], False),
        (BlockType.TEXT, ["文獻整理 2023"], False),
        (BlockType.PAGE_NUMBER, ["123"], False),
    ],
)
def test_fast_ocr_transcription_risk(kind: str, lines: list[str], use_vlm: bool) -> None:
    assert dual_tier_ocr._needs_vlm_transcription(kind, lines) is use_vlm


@pytest.mark.parametrize("misread", ["'", ""])
def test_fast_ocr_footnote_requires_two_matching_superscripts(monkeypatch: pytest.MonkeyPatch, misread: str) -> None:
    monkeypatch.setenv("MINERU_DUAL_TIER_OCR", "1")
    monkeypatch.setenv("MINERU_DUAL_TIER_OCR_MIN_CONF", "0.95")
    note = {"type": BlockType.PAGE_FOOTNOTE, "bbox": [0.0, 0.0, 1.0, 1.0]}
    original = "Consider the following example."
    image = np.full((40, 400, 3), 255, dtype=np.uint8)
    image[12:19, 8:11] = 0
    image[15:28, 17:395] = 0

    class Reader:
        def batch_predict(self, crops: list[np.ndarray], **_kwargs: Any) -> list[tuple[np.ndarray, float]]:
            assert len(crops) == 1
            box = np.array([[[55, 60], [445, 60], [445, 80], [55, 80]]], dtype=np.float32)
            return [(box, 0.0)]

        def ocr(self, crops: list[np.ndarray], **_kwargs: Any) -> list[list[tuple[str, float]]]:
            assert len(crops) == 1
            return [[(misread + original, 0.999)]]

    reader = Reader()
    model = SimpleNamespace(ocr_model=SimpleNamespace(text_detector=reader, ocr=reader.ocr))
    probes: list[dual_tier_ocr.FootnoteProbe] = []
    remaining, accepted, lines, keys = apply_fast_ocr_priority([[note]], [[]], [image], model, footnote_probes=probes)
    assert remaining == [[note]] and accepted == lines == [[]] and keys == [set()]
    assert len(probes) == 1
    with dual_tier_ocr.footnote_images(probes) as crops:
        assert crops[0].width > crops[1].width
        assert crops[0].height == crops[1].height == 40
    target = {**note, "content": original}
    pages = [[target]]
    repair = dual_tier_ocr.restore_footnote_markers
    full = r"\( ^{7} \) " + original
    short = r"\( ^{7} \) Consider the follow"
    for other in (None, original, ValueError("crop failed"), short.replace("7", "1"), short.replace("the", "my")):
        repair(pages, probes, [full, other])
        assert target["content"] == original
    with pytest.raises(ValueError, match="count mismatch"):
        repair(pages, probes, [full])
    with pytest.raises(MemoryError):
        repair(pages, probes, [None, MemoryError()])
    with pytest.raises(RuntimeError, match="engine failed"):
        repair(pages, probes, [full, RuntimeError("engine failed")])
    repair([[target, dict(target)]], probes, [full, short])
    assert target["content"] == original
    repair(pages, probes, [full, short])
    assert target["content"] == full
    repair(pages, probes, [full, short])
    assert target["content"] == full


def test_footnote_probe_excludes_normal_capitals_noise_and_explicit_markers() -> None:
    prefix = dual_tier_ocr._footnote_probe_prefix
    line = np.full((36, 540, 3), 255, dtype=np.uint8)
    line[9:28, 24:530] = 0
    assert prefix(["In the survey"], line) is None
    line[6:8, 6:9] = 0
    assert prefix(["In the survey"], line) is None
    line[6:18, 6:9] = 0
    assert prefix(["In the survey"], line) == "In the surve"
    for text in ("1 In the survey", "² In the survey", "†Author", "'Quoted text'", "was an extension"):
        assert prefix([text], line) is None
    line[18:28, 6:9] = 0
    assert prefix(["In the survey"], line) is None


@pytest.mark.parametrize(
    ("start", "rest", "following", "left_edge", "swap"),
    [
        (r"\( ^{7} \) A sample", "was collected.", "8 Another note.", 0.10, True),
        ("10 A sample", "was collected.", "11 Another note.", 0.10, True),
        ("7 A sample.", "was collected.", "8 Another note.", 0.10, False),
        ("7 A sample", "Next sentence.", "8 Another note.", 0.10, False),
        ("7 A sample", "was collected.", "9 Another note.", 0.10, False),
        ("7 A sample", "was collected.", "8 Another note.", 0.51, False),
        ("A sample", "was collected.", "8 Another note.", 0.10, False),
    ],
)
def test_ocr_note_column_order(start: str, rest: str, following: str, left_edge: float, swap: bool) -> None:
    note = BlockType.PAGE_FOOTNOTE
    tail = {"type": note, "content": rest, "bbox": [0.51, 0.65, 0.9, 0.8]}
    lead = {"type": note, "content": start, "bbox": [left_edge, 0.79, left_edge + 0.39, 0.9]}
    next_note = {"type": note, "content": following, "bbox": [0.51, 0.8, 0.9, 0.9]}
    blocks = [tail, lead, next_note]
    hc._correct_ocr_note_order(blocks)
    expected = [lead, tail, next_note] if swap else [tail, lead, next_note]
    assert blocks == expected
    hc._correct_ocr_note_order(blocks)
    assert blocks == expected


@pytest.mark.parametrize("failure", ["blank", "missing_crop", "short_batch", "short_detection", "non_finite"])
def test_fast_ocr_leaves_incomplete_blocks_for_vlm(monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    monkeypatch.setenv("MINERU_DUAL_TIER_OCR", "1")
    monkeypatch.setenv("MINERU_DUAL_TIER_OCR_MIN_CONF", "0.95")
    image = np.full((100, 120, 3), 255, dtype=np.uint8)
    image[10:20, 10:85] = 0
    image[30:40, 10:85] = 0
    image[80:90, 10:85] = 0
    blocks = [
        {"type": BlockType.TEXT, "bbox": [0.0, 0.0, 1.0, 0.5]},
        {"type": BlockType.TEXT, "bbox": [0.0, 0.5, 1.0, 1.0]},
    ]
    first_line = [[60, 60], [135, 60], [135, 70], [60, 70]]
    second_line = [[60, 80], [135, 80], [135, 90], [60, 90]]

    def detect(_crops: list[np.ndarray], **_kwargs: Any) -> list[tuple[np.ndarray, float]]:
        first_block = (np.array([first_line, second_line], dtype=np.float32), 0.0)
        second_block = (np.array([second_line], dtype=np.float32), 0.0)
        return [first_block] if failure == "short_detection" else [first_block, second_block]

    if failure == "missing_crop":
        real_crop = dual_tier_ocr.get_rotate_crop_image_for_text_rec
        crops_seen = 0

        def crop_line(img: np.ndarray, box: np.ndarray) -> np.ndarray | None:
            nonlocal crops_seen
            crops_seen += 1
            return None if crops_seen == 2 else real_crop(img, box)

        monkeypatch.setattr(dual_tier_ocr, "get_rotate_crop_image_for_text_rec", crop_line)

    def recognize(crops: list[np.ndarray], **_kwargs: Any) -> list[list[tuple[str, float]]]:
        if failure == "missing_crop":
            assert len(crops) == 2
            return [[("First line", 0.99), ("Complete second block", 0.99)]]
        assert len(crops) == 3
        if failure == "short_batch":
            return [[("First line", 0.99), ("Complete second block", 0.99)]]
        invalid_line = ("  ", 0.99) if failure == "blank" else ("Unreadable", float("nan"))
        return [[("First line", 0.99), invalid_line, ("Complete second block", 0.99)]]

    model = SimpleNamespace(ocr_model=SimpleNamespace(text_detector=SimpleNamespace(batch_predict=detect), ocr=recognize))
    remaining, accepted, cached_lines, cached_keys = apply_fast_ocr_priority([blocks], [[]], [image], model)

    if failure in {"short_batch", "short_detection"}:
        assert remaining == [blocks]
        assert accepted == cached_lines == [[]]
        assert cached_keys == [set()]
    else:
        assert remaining == [[blocks[0]]]
        assert [block["content"] for block in accepted[0]] == ["Complete second block"]
        assert len(cached_lines[0]) == len(cached_keys[0]) == 1


def test_aio_process_hybrid_ocr_fast_path_skips_empty_pages_and_dedups_ocr_det(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fast OCR skips fully accepted pages in async VLM dispatch and dedups _ocr_det while keeping block lines."""
    monkeypatch.setenv("MINERU_DUAL_TIER_OCR", "1")
    monkeypatch.setenv("MINERU_DUAL_TIER_OCR_MIN_CONF", "0.95")

    def _build_page_img(bars: list[tuple[int, int, int, int]]) -> Image.Image:
        arr = np.full((200, 300, 3), 255, dtype=np.uint8)
        for x0, y0, x1, y1 in bars:
            arr[y0:y1, x0:x1] = 0
        return Image.fromarray(arr)

    # Page 0: two clean blocks -> both accepted, so page 0 must skip VLM completely.
    p0_blocks = [
        {"type": BlockType.TEXT, "bbox": [0.0, 0.0, 200.0 / 300.0, 40.0 / 200.0], "angle": 0, "tag": "p0_b0"},
        {"type": BlockType.PARAGRAPH_TITLE, "bbox": [0.0, 0.25, 200.0 / 300.0, 0.45], "angle": 0, "tag": "p0_b1"},
    ]
    # Page 1 mixes fast text, a clipped title and an ambiguous footnote marker.
    note = "Consider the following example."
    p1_blocks = [
        {"type": BlockType.TEXT, "bbox": [0.0, 0.0, 200.0 / 300.0, 0.20], "angle": 0, "tag": "p1_b0"},
        {"type": BlockType.PARAGRAPH_TITLE, "bbox": [0.0, 0.25, 200.0 / 300.0, 0.45], "angle": 0, "tag": "p1_b1"},
        {"type": BlockType.TEXT, "bbox": [0.0, 0.50, 200.0 / 300.0, 0.70], "angle": 0, "tag": "p1_b2"},
        {"type": BlockType.PAGE_FOOTNOTE, "bbox": [0.0, 0.75, 1.0, 0.95], "angle": 0, "tag": "p1_b3"},
    ]
    bars_p0 = [(10, 12, 180, 28), (10, 62, 180, 78)]
    bars_p1 = [(10, 12, 180, 28), (10, 62, 180, 78), (10, 112, 180, 128), (10, 162, 280, 178)]

    class _StubDet:
        def batch_predict(
            self, imgs: list[np.ndarray], max_batch_size: int = 8, tqdm_enable: bool = False
        ) -> list[tuple[np.ndarray, float]]:
            del max_batch_size, tqdm_enable
            assert len(imgs) == 6
            full_box = np.array([[[60, 62], [230, 62], [230, 78], [60, 78]]], dtype=np.float32)
            clipped_box = np.array([[[170, 62], [230, 62], [230, 78], [170, 78]]], dtype=np.float32)
            return [
                (full_box, 0.0),
                (full_box, 0.0),
                (full_box, 0.0),
                (clipped_box, 0.0),
                (full_box, 0.0),
                (np.array([[[60, 62], [330, 62], [330, 78], [60, 78]]], dtype=np.float32), 0.0),
            ]

    class _StubOcr:
        text_detector = _StubDet()

        def ocr(self, crops: list[np.ndarray], det: bool = False, tqdm_enable: bool = False) -> list[list[tuple[str, float]]]:
            del det, tqdm_enable
            assert len(crops) == 6
            return [[(s, 0.99) for s in ("P0 B0", "P0 B1", "P1 B0", "CLIPPED", "P1 B2", "'" + note)]]

    class _RecorderVlm:
        def __init__(self) -> None:
            self.extract_calls: list[tuple[int, list[str]]] = []

        async def aio_batch_extract_with_layout(
            self, images: list[Any], blocks_list: list[list[dict[str, Any]]], **_kw: Any
        ) -> list[list[dict[str, Any]]]:
            tags = [str(b["tag"]) for page_b in blocks_list for b in page_b]
            self.extract_calls.append((len(images), tags))
            return [
                [{**b, "content": note if b["type"] == BlockType.PAGE_FOOTNOTE else f"vlm:{b['tag']}"} for b in page_b]
                for page_b in blocks_list
            ]

        async def aio_batch_recognize_text(self, images: list[Any]) -> list[str]:
            assert len(images) == 2
            return [r"\( ^{2} \) " + note, r"\( ^{2} \) Consider the following"]

    captured_finish: dict[str, Any] = {}

    def _fake_prepare(_fb: bytes, _doc: Any, window: Any, **_kw: Any) -> SimpleNamespace:
        imgs = [_build_page_img(bars_p0), _build_page_img(bars_p1)]
        return _make_window_state(window, imgs, [p0_blocks, p1_blocks])

    def _fake_finish(
        _inputs: Any,
        result: list[Any],
        *,
        cached_ocr_det_by_page: Any = None,
        cached_ocr_block_keys_by_page: Any = None,
        **_kw: Any,
    ) -> list[list[dict[str, Any]]]:
        captured_finish["det"] = cached_ocr_det_by_page
        captured_finish["keys"] = cached_ocr_block_keys_by_page
        return result

    monkeypatch.setattr(hc, "_prepare_pdf_window", _fake_prepare)
    monkeypatch.setattr(hc, "_apply_window_layout_rescue", lambda *_a, **_kw: None)
    monkeypatch.setattr(hc, "_prepare_window_result", lambda _inp, res, **_kw: res)
    monkeypatch.setattr(hc, "_finish_locked_window", _fake_finish)
    monkeypatch.setattr(hc, "_finalize_hybrid_window_post_vlm", lambda _d, _w, _i, pages, _s, **_kw: pages)
    monkeypatch.setattr(hc, "trim_process_heap", lambda: None)

    vlm = _RecorderVlm()
    fake_hybrid = SimpleNamespace(device="cpu", layout_model=None, ocr_model=_StubOcr())
    out = asyncio.run(
        hc.aio_process_hybrid_pdf_pages(
            b"%PDF",
            _make_fake_doc(2),
            parse_mode="ocr",
            image_analysis=False,
            hybrid_model=fake_hybrid,
            vlm_predictor=vlm,
            window_size=2,
        )
    )

    assert vlm.extract_calls == [(1, ["p1_b1", "p1_b3"])]
    assert [b["tag"] for b in out[0]] == ["p0_b0", "p0_b1"]
    assert [b["tag"] for b in out[1]] == ["p1_b0", "p1_b1", "p1_b2", "p1_b3"]
    assert [b["content"] for b in out[1]] == ["P1 B0", "vlm:p1_b1", "P1 B2", r"\( ^{2} \) " + note]
    assert len(captured_finish["keys"][0]) == 2
    assert len(captured_finish["keys"][1]) == 2
    assert len(captured_finish["det"][0]) == 2
    assert len(captured_finish["det"][1]) == 2

    # Directly verify _process_text_and_formulas dedups cached fast-OCR blocks from _ocr_det and populates block["lines"].
    seen_det_types: list[list[str]] = []

    def _stub_ocr_det(
        _ctx: Any,
        _np_imgs: list[np.ndarray],
        det_model_list: list[list[dict[str, Any]]],
        _mfd: list[Any],
        _need_rec: bool,
        _types: set[str],
    ) -> list[list[dict[str, Any]]]:
        for pb in det_model_list:
            seen_det_types.append([str(b["type"]) for b in pb])
        return [
            [
                {
                    "bbox": [10.0, 62.0, 180.0, 78.0],
                    "poly": [10.0, 62.0, 180.0, 62.0, 180.0, 78.0, 10.0, 78.0],
                    "text": "VLM title",
                    "score": 0.99,
                }
            ]
        ]

    monkeypatch.setattr(ocr_mod, "_ocr_det", _stub_ocr_det)
    test_img = _build_page_img(bars_p1[:2])
    try:
        fast_bbox = [0.0, 0.0, 200.0 / 300.0, 0.20]
        vlm_bbox = [0.0, 0.25, 200.0 / 300.0, 0.45]
        cached_key = (str(BlockType.TEXT), tuple(round(float(v), 5) for v in fast_bbox))
        cached_det = [
            {
                "bbox": [10.0, 12.0, 180.0, 28.0],
                "poly": [10.0, 12.0, 180.0, 12.0, 180.0, 28.0, 10.0, 28.0],
                "text": "",
                "score": 1.0,
            }
        ]
        page_blocks_dedup = [
            {"type": BlockType.TEXT, "bbox": fast_bbox, "angle": 0, "content": "Fast OCR line"},
            {"type": BlockType.PARAGRAPH_TITLE, "bbox": vlm_bbox, "angle": 0, "content": "VLM title"},
        ]
        fake_page = SimpleNamespace(size=(300.0, 200.0))
        filled = win_mod._process_text_and_formulas(
            [{"img_pil": test_img, "scale": 1.0}],
            [fake_page],
            [page_blocks_dedup],
            "ocr",
            "high",
            SimpleNamespace(device="cpu", ocr_model=None),
            [[]],
            cached_ocr_det_by_page=[cached_det],
            cached_ocr_block_keys_by_page=[{cached_key}],
        )
    finally:
        test_img.close()

    assert seen_det_types == [[str(BlockType.PARAGRAPH_TITLE)]]
    assert filled[0][0].get("lines"), "fast-OCR block must still receive populated lines from cached_ocr_det_by_page"
    assert filled[0][1].get("lines"), "VLM fallback block must receive populated lines from _ocr_det"


def test_aio_process_hybrid_txt_with_all_five_flags_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """Async TXT window executes cleanly with all 5 native TXT optimization flags enabled."""
    for flag in (
        "MINERU_NATIVE_INDEX_PRIORITY",
        "MINERU_SLANET_NATIVE_TABLES",
        "MINERU_VECTOR_BANDED_TABLES",
        "MINERU_NATIVE_OCR_DET_BYPASS",
        "MINERU_SYMBOL_FONT_INLINE_RESCUE",
    ):
        monkeypatch.setenv(flag, "1")

    def _fake_prepare(_fb: bytes, _doc: Any, window: Any, **_kw: Any) -> SimpleNamespace:
        imgs = [Image.new("RGB", (120, 120), (255, 255, 255)) for _ in range(2)]
        blocks = [
            [{"type": BlockType.TEXT, "bbox": [0.1, 0.1, 0.9, 0.3], "content": "txt-0"}],
            [{"type": BlockType.TEXT, "bbox": [0.1, 0.1, 0.9, 0.3], "content": "txt-1"}],
        ]
        return _make_window_state(window, imgs, blocks)

    class _RecorderVlm:
        def __init__(self) -> None:
            self.extract_calls: list[int] = []

        async def aio_batch_extract_with_layout(
            self, images: list[Any], blocks_list: list[list[dict[str, Any]]], **_kw: Any
        ) -> list[list[dict[str, Any]]]:
            self.extract_calls.append(len(images))
            return [list(pb) for pb in blocks_list]

        async def aio_batch_recognize_text(self, images: list[Any]) -> list[str]:
            return [""] * len(images)

    monkeypatch.setattr(hc, "_prepare_pdf_window", _fake_prepare)
    monkeypatch.setattr(hc, "_apply_window_layout_rescue", lambda *_a, **_kw: None)
    monkeypatch.setattr(hc, "_prepare_window_result", lambda _inp, res, **_kw: res)
    monkeypatch.setattr(hc, "_finish_locked_window", lambda _inp, res, **_kw: res)
    monkeypatch.setattr(hc, "_finalize_hybrid_window_post_vlm", lambda _d, _w, _i, pages, _s, **_kw: pages)
    monkeypatch.setattr(hc, "trim_process_heap", lambda: None)

    vlm = _RecorderVlm()
    out = asyncio.run(
        hc.aio_process_hybrid_pdf_pages(
            b"%PDF",
            _make_fake_doc(2),
            parse_mode="txt",
            image_analysis=False,
            hybrid_model=SimpleNamespace(device="cpu", layout_model=None, ocr_model=None),
            vlm_predictor=vlm,
            window_size=2,
        )
    )
    assert vlm.extract_calls == [2]
    assert [pb[0]["content"] for pb in out] == ["txt-0", "txt-1"]


def test_ocr_with_image_analysis_mixed_guarded_visual_and_fast_ocr_ordering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With image_analysis=True, VLM sees only [IMAGE_1, PARAGRAPH_TITLE_3] and order [0, 1, 2, 3] is preserved."""
    monkeypatch.setenv("MINERU_DUAL_TIER_OCR", "1")
    monkeypatch.setenv("MINERU_DUAL_TIER_OCR_MIN_CONF", "0.95")

    page_w, page_h = 600, 800

    def _build_mixed_image() -> Image.Image:
        arr = np.full((page_h, page_w, 3), 255, dtype=np.uint8)
        # TEXT_0 ink (y=0..40, x=0..200)
        arr[12:28, 10:180] = 0
        # IMAGE_1 unguarded smooth gray figure (y=60..200, x=0..200)
        arr[60:200, 0:200] = 128
        # IMAGE_2 dense thumbnail (y=220..360, x=0..160)
        arr[220:360, 0:160] = _make_dense_thumbnail_patch(160, 140)
        # PARAGRAPH_TITLE_3 ink (y=400..440, x=0..200)
        arr[412:428, 10:180] = 0
        return Image.fromarray(arr)

    def _make_blocks() -> list[dict[str, Any]]:
        return [
            {"type": BlockType.TEXT, "bbox": [0.0, 0.0, 200 / page_w, 40 / page_h], "angle": 0, "tag": "TEXT_0"},
            {"type": BlockType.IMAGE, "bbox": [0.0, 60 / page_h, 200 / page_w, 200 / page_h], "angle": 0, "tag": "IMAGE_1"},
            {"type": BlockType.IMAGE, "bbox": [0.0, 220 / page_h, 160 / page_w, 360 / page_h], "angle": 0, "tag": "IMAGE_2"},
            {
                "type": BlockType.PARAGRAPH_TITLE,
                "bbox": [0.0, 400 / page_h, 200 / page_w, 440 / page_h],
                "angle": 0,
                "tag": "PARAGRAPH_TITLE_3",
            },
        ]

    probe_img = _build_mixed_image()
    try:
        probe_blocks = _make_blocks()
        assert not hc._dense_thumbnail(probe_img, probe_blocks[1])
        assert hc._dense_thumbnail(probe_img, probe_blocks[2])
    finally:
        probe_img.close()

    class _StubDet:
        def batch_predict(
            self, imgs: list[np.ndarray], max_batch_size: int = 8, tqdm_enable: bool = False
        ) -> list[tuple[np.ndarray, float]]:
            del max_batch_size, tqdm_enable
            assert len(imgs) == 2
            full_box = np.array([[[60, 62], [230, 62], [230, 78], [60, 78]]], dtype=np.float32)
            clipped_box = np.array([[[170, 62], [230, 62], [230, 78], [170, 78]]], dtype=np.float32)
            return [(full_box, 0.0), (clipped_box, 0.0)]

    class _StubOcr:
        text_detector = _StubDet()

        def ocr(self, crops: list[np.ndarray], det: bool = False, tqdm_enable: bool = False) -> list[list[tuple[str, float]]]:
            del det, tqdm_enable
            assert len(crops) == 2
            return [[("FAST TEXT ZERO", 0.99), ("FALLBACK", 0.99)]]

    class _RecorderVlm:
        def __init__(self) -> None:
            self.seen_tags: list[list[str]] = []

        def batch_extract_with_layout(
            self, images: list[Any], blocks_list: list[list[dict[str, Any]]], **_kw: Any
        ) -> list[list[dict[str, Any]]]:
            del images
            self.seen_tags.append([str(b["tag"]) for b in blocks_list[0]])
            return [[{**b, "content": f"vlm:{b['tag']}"} for b in blocks_list[0]]]

        async def aio_batch_extract_with_layout(
            self, images: list[Any], blocks_list: list[list[dict[str, Any]]], **_kw: Any
        ) -> list[list[dict[str, Any]]]:
            return self.batch_extract_with_layout(images, blocks_list, **_kw)

        def batch_recognize_text(self, images: list[Any]) -> list[str]:
            return [""] * len(images)

        async def aio_batch_recognize_text(self, images: list[Any]) -> list[str]:
            return [""] * len(images)

    def _fake_prepare(_fb: bytes, _doc: Any, window: Any, **_kw: Any) -> SimpleNamespace:
        return _make_window_state(window, [_build_mixed_image()], [_make_blocks()])

    monkeypatch.setattr(hc, "_prepare_pdf_window", _fake_prepare)
    monkeypatch.setattr(hc, "_apply_window_layout_rescue", lambda *_a, **_kw: None)
    monkeypatch.setattr(hc, "_prepare_window_result", lambda _inp, res, **_kw: res)
    monkeypatch.setattr(hc, "_finish_pdf_window", lambda _inp, res, **_kw: res)
    monkeypatch.setattr(hc, "_finish_locked_window", lambda _inp, res, **_kw: res)
    monkeypatch.setattr(hc, "_finalize_hybrid_window_post_vlm", lambda _d, _w, _i, pages, _s, **_kw: pages)
    monkeypatch.setattr(hc, "trim_process_heap", lambda: None)

    fake_hybrid = SimpleNamespace(device="cpu", layout_model=None, ocr_model=_StubOcr())
    for is_async in (False, True):
        vlm = _RecorderVlm()
        if is_async:
            out = asyncio.run(
                hc.aio_process_hybrid_pdf_pages(
                    b"%PDF",
                    _make_fake_doc(1),
                    parse_mode="ocr",
                    image_analysis=True,
                    hybrid_model=fake_hybrid,
                    vlm_predictor=vlm,
                    window_size=1,
                )
            )
        else:
            out = hc.process_hybrid_pdf_pages(
                b"%PDF",
                _make_fake_doc(1),
                parse_mode="ocr",
                image_analysis=True,
                hybrid_model=fake_hybrid,
                vlm_predictor=vlm,
                window_size=1,
            )
        assert vlm.seen_tags == [["IMAGE_1", "PARAGRAPH_TITLE_3"]]
        assert [b["tag"] for b in out[0]] == ["TEXT_0", "IMAGE_1", "IMAGE_2", "PARAGRAPH_TITLE_3"]
        assert out[0][0]["content"] == "FAST TEXT ZERO"
        assert out[0][1]["content"] == "vlm:IMAGE_1"
        assert out[0][2]["content"] is None
        assert out[0][3]["content"] == "vlm:PARAGRAPH_TITLE_3"


def _find_windows_cjk_font() -> Path | None:
    for candidate in (Path(r"C:\Windows\Fonts\msyh.ttc"), Path(r"C:\Windows\Fonts\simsun.ttc")):
        if candidate.is_file():
            return candidate
    return None


def test_real_ppocrv6_onnx_dual_tier_cjk_mixed_and_rejection(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise real cached PPOCRv6ONNX on synthetic 200 DPI CJK, mixed CJK+EN, and low-contrast pages."""
    det_path = MINERU_4_MODELS_ONNX.ocr_det.local_path()
    rec_path = MINERU_4_MODELS_ONNX.ocr_rec.local_path()
    if not (det_path.is_file() and rec_path.is_file()):
        pytest.skip("Cached PPOCRv6ONNX weights not found locally; refusing to download.")
    font_path = _find_windows_cjk_font()
    if font_path is None:
        pytest.skip("No Windows CJK font (msyh.ttc / simsun.ttc) available.")

    from mineru.model.ocr.pp_ocr_v6_onnx import PPOCRv6ONNX

    monkeypatch.setenv("MINERU_DUAL_TIER_OCR", "1")
    monkeypatch.setenv("MINERU_DUAL_TIER_OCR_MIN_CONF", "0.95")

    ocr_model = PPOCRv6ONNX(det_model_path=str(det_path), rec_model_path=str(rec_path), device="cpu")
    ctx = SimpleNamespace(ocr_model=ocr_model)
    font = ImageFont.truetype(str(font_path), 36)

    def _render_lines(
        lines: list[str],
        *,
        bg: tuple[int, int, int] = (255, 255, 255),
        fg: tuple[int, int, int] = (10, 10, 10),
        canvas_size: tuple[int, int] = (1200, 260),
    ) -> np.ndarray:
        img = Image.new("RGB", canvas_size, bg)
        draw = ImageDraw.Draw(img)
        y = 48
        for text in lines:
            draw.text((48, y), text, fill=fg, font=font)
            y += 68
        arr = np.asarray(img).copy()
        img.close()
        return arr

    # (a) Multi-line Chinese prose -> accepted & joined without spurious CJK space.
    cjk_img = _render_lines(["人工智能正在加速科学研究的发展，", "提高文献整理与知识检索的效率。"])
    cjk_blocks = [[{"type": BlockType.TEXT, "bbox": [0.0, 0.0, 1.0, 1.0], "angle": 0}]]
    _rem_cjk, acc_cjk, _det_cjk, _keys_cjk = apply_fast_ocr_priority(cjk_blocks, [[]], [cjk_img], ctx)
    assert len(acc_cjk[0]) == 1, "clean 2-line CJK prose should be accepted by dual-tier fast OCR"
    cjk_text = str(acc_cjk[0][0]["content"])
    assert "人工智能" in cjk_text and "知识检索" in cjk_text
    assert re.search(r"[\u4e00-\u9fff] +[\u4e00-\u9fff]", cjk_text) is None, f"spurious CJK space in: {cjk_text!r}"

    # (b) Mixed CJK + English prose -> accepted, preserves English spaces, no Han-Han space.
    mix_img = _render_lines(["本文提出了 MinerU Hybrid 模式，", "用于评测 PDF to Markdown 准确率。"])
    mix_blocks = [[{"type": BlockType.TEXT, "bbox": [0.0, 0.0, 1.0, 1.0], "angle": 0}]]
    _rem_mix, acc_mix, _det_mix, _keys_mix = apply_fast_ocr_priority(mix_blocks, [[]], [mix_img], ctx)
    assert len(acc_mix[0]) == 1, "clean mixed CJK+English prose should be accepted by dual-tier fast OCR"
    mix_text = str(acc_mix[0][0]["content"])
    assert "MinerU" in mix_text and "Hybrid" in mix_text and "Markdown" in mix_text
    assert "MinerU Hybrid" in mix_text or "PDF to Markdown" in mix_text
    assert re.search(r"[\u4e00-\u9fff] +[\u4e00-\u9fff]", mix_text) is None, f"spurious CJK space in: {mix_text!r}"

    # (c) Faint low-contrast scan block -> rejected to VLM fallback.
    faint_img = _render_lines(
        ["人工智能正在加速科学研究的发展，", "提高文献整理与知识检索的效率。"],
        bg=(245, 245, 245),
        fg=(225, 225, 225),
    )
    faint_blocks = [[{"type": BlockType.TEXT, "bbox": [0.0, 0.0, 1.0, 1.0], "angle": 0}]]
    rem_faint, acc_faint, _det_faint, _keys_faint = apply_fast_ocr_priority(faint_blocks, [[]], [faint_img], ctx)
    assert acc_faint == [[]] and len(rem_faint[0]) == 1, "low-contrast block must be rejected for VLM fallback"

    # (c2) Heavy uncovered dark noise around valid text -> rejected by ink guard.
    noisy_img = cjk_img.copy()
    noisy_img[195:230, 60:900] = 0
    noisy_blocks = [[{"type": BlockType.TEXT, "bbox": [0.0, 0.0, 1.0, 1.0], "angle": 0}]]
    rem_noisy, acc_noisy, _det_noisy, _keys_noisy = apply_fast_ocr_priority(noisy_blocks, [[]], [noisy_img], ctx)
    assert acc_noisy == [[]] and len(rem_noisy[0]) == 1, "uncovered dark ink block must be rejected by ink guard"


def test_aio_ocr_segment_splits_two_figure_caption_without_sync_vlm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Async OCR path splits two-figure captions via aio_batch_extract_with_layout without calling sync VLM."""
    monkeypatch.setenv("MINERU_DUAL_TIER_OCR", "0")
    w, h = 1000, 500
    arr = np.full((h, w, 3), 255, dtype=np.uint8)
    # Dark ink under each side of the caption band (y=130..150) leaving a single white gutter at x=450..550.
    arr[130:150, 100:450] = 0
    arr[130:150, 550:900] = 0
    fig_left = {"type": BlockType.IMAGE, "bbox": [0.10, 0.05, 0.48, 0.25], "angle": 0, "tag": "fig1"}
    fig_right = {"type": BlockType.IMAGE, "bbox": [0.52, 0.05, 0.90, 0.25], "angle": 0, "tag": "fig2"}
    caption = {
        "type": "caption",
        "bbox": [0.10, 0.26, 0.90, 0.30],
        "angle": 0,
        "content": "Figure 1: Alpha plot. Figure 2: Beta plot.",
    }

    class _AsyncOnlyVlm:
        def __init__(self) -> None:
            self.async_calls: list[list[dict[str, Any]]] = []

        def batch_extract_with_layout(self, *_a: Any, **_kw: Any) -> Any:
            raise AssertionError("sync batch_extract_with_layout must not be called on async OCR path")

        async def aio_batch_extract_with_layout(
            self, images: list[Any], blocks_list: list[list[dict[str, Any]]], **_kw: Any
        ) -> list[list[dict[str, Any]]]:
            del images
            self.async_calls.append([dict(b) for b in blocks_list[0]])
            if len(self.async_calls) == 1:
                return [[dict(b) for b in blocks_list[0]]]
            left_box, right_box = [b["bbox"] for b in blocks_list[0]]
            return [
                [
                    {"type": "caption", "bbox": left_box, "content": "Figure 1: Alpha plot."},
                    {"type": "caption", "bbox": right_box, "content": "Figure 2: Beta plot."},
                ]
            ]

    monkeypatch.setattr(
        hc,
        "_prepare_pdf_window",
        lambda _fb, _doc, window, **_kw: _make_window_state(window, [Image.fromarray(arr)], [[fig_left, fig_right, caption]]),
    )
    monkeypatch.setattr(hc, "_apply_window_layout_rescue", lambda *_a, **_kw: None)
    monkeypatch.setattr(hc, "_prepare_window_result", lambda _inp, res, **_kw: res)
    monkeypatch.setattr(hc, "_finish_locked_window", lambda _inp, res, **_kw: res)
    monkeypatch.setattr(hc, "_finalize_hybrid_window_post_vlm", lambda _d, _w, _i, pages, _s, **_kw: pages)
    monkeypatch.setattr(hc, "trim_process_heap", lambda: None)

    vlm = _AsyncOnlyVlm()
    out = asyncio.run(
        hc.aio_process_hybrid_pdf_pages(
            b"%PDF",
            _make_fake_doc(1),
            parse_mode="ocr",
            image_analysis=False,
            hybrid_model=SimpleNamespace(device="cpu", layout_model=None, ocr_model=None),
            vlm_predictor=vlm,
            window_size=1,
        )
    )
    assert len(vlm.async_calls) == 2
    assert [b["type"] for b in out[0]] == [BlockType.IMAGE, "caption", BlockType.IMAGE, "caption"]
    assert out[0][1]["content"] == "Figure 1: Alpha plot."
    assert out[0][3]["content"] == "Figure 2: Beta plot."
    assert out[0][1]["bbox"][2] == pytest.approx(0.4995, abs=1e-4)
    assert out[0][3]["bbox"][0] == pytest.approx(0.4995, abs=1e-4)


@pytest.mark.parametrize("is_async", [False, True])
def test_hybrid_inline_vlm_uses_text_recognition_sync_and_async(
    monkeypatch: pytest.MonkeyPatch, is_async: bool
) -> None:
    """Both sync and async Hybrid inline VLM dispatch use batch_recognize_text, not equation layout prompts."""
    captured_inline_outputs: list[Any] = []
    rec_calls: list[tuple[str, int]] = []
    crop_imgs = [Image.new("RGB", (40, 20), (255, 255, 255)) for _ in range(3)]
    expected_outputs = [r"\(D_{sim} = 2.5\mathrm{m}\)", r"\(p < 0.001\)", None]

    class _InlineVlm:
        def batch_extract_with_layout(
            self, images: list[Any], blocks_list: list[list[dict[str, Any]]], **_kw: Any
        ) -> list[list[dict[str, Any]]]:
            del images
            assert not any(
                b.get("type") == "equation" for pb in blocks_list for b in pb
            ), "inline crops must not be dispatched with equation layout prompt"
            return [list(pb) for pb in blocks_list]

        async def aio_batch_extract_with_layout(
            self, images: list[Any], blocks_list: list[list[dict[str, Any]]], **_kw: Any
        ) -> list[list[dict[str, Any]]]:
            return self.batch_extract_with_layout(images, blocks_list, **_kw)

        def batch_recognize_text(self, images: list[Any]) -> list[Any]:
            assert images is crop_imgs
            rec_calls.append(("sync", len(images)))
            return list(expected_outputs)

        async def aio_batch_recognize_text(self, images: list[Any]) -> list[Any]:
            assert images is crop_imgs
            rec_calls.append(("async", len(images)))
            return list(expected_outputs)

    def _fake_prepare(_fb: bytes, _doc: Any, window: Any, **_kw: Any) -> SimpleNamespace:
        page_img = Image.new("RGB", (120, 120), (255, 255, 255))
        return _make_window_state(
            window,
            [page_img],
            [[{"type": BlockType.TEXT, "bbox": [0.1, 0.1, 0.9, 0.3], "content": "hello"}]],
        )

    def _fake_prepare_result(inputs: Any, res: Any, **_kw: Any) -> Any:
        inputs.inline_recognition = SimpleNamespace(
            crops=[SimpleNamespace(page_index=0, formula_index=i) for i in range(3)],
            images=crop_imgs,
            formulas=[[{"bbox": [10.0, 10.0, 50.0, 30.0]} for _ in range(3)]],
        )
        return res

    class _FakeInlineDoc:
        def __init__(self, base: Any) -> None:
            self._base = base
            self.page_count = base.page_count

        def get_render_session(self, *args: Any, **kwargs: Any) -> Any:
            return self._base.get_render_session(*args, **kwargs)

        def __getitem__(self, _idx: int) -> Any:
            return SimpleNamespace(size=(120.0, 120.0), get_chars=lambda: [])

    def _fake_finish(inputs: Any, res: Any, **_kw: Any) -> Any:
        captured_inline_outputs.append(inputs.inline_outputs)
        return res

    monkeypatch.setattr(hc, "_prepare_pdf_window", _fake_prepare)
    monkeypatch.setattr(hc, "_apply_window_layout_rescue", lambda *_a, **_kw: None)
    monkeypatch.setattr(hc, "_prepare_window_result", _fake_prepare_result)
    monkeypatch.setattr(hc, "_finish_pdf_window", _fake_finish)
    monkeypatch.setattr(hc, "_finish_locked_window", _fake_finish)
    monkeypatch.setattr(hc, "_finalize_hybrid_window_post_vlm", lambda _d, _w, _i, pages, _s, **_kw: pages)
    monkeypatch.setattr(hc, "trim_process_heap", lambda: None)

    vlm = _InlineVlm()
    fake_hybrid = SimpleNamespace(device="cpu", layout_model=None, ocr_model=None)
    fake_doc = _FakeInlineDoc(_make_fake_doc(1))
    try:
        if is_async:
            asyncio.run(
                hc.aio_process_hybrid_pdf_pages(
                    b"%PDF",
                    fake_doc,
                    parse_mode="txt",
                    image_analysis=False,
                    hybrid_model=fake_hybrid,
                    vlm_predictor=vlm,
                    window_size=1,
                )
            )
        else:
            hc.process_hybrid_pdf_pages(
                b"%PDF",
                fake_doc,
                parse_mode="txt",
                image_analysis=False,
                hybrid_model=fake_hybrid,
                vlm_predictor=vlm,
                window_size=1,
            )
    finally:
        for im in crop_imgs:
            im.close()

    assert rec_calls == [("async" if is_async else "sync", 3)]
    assert captured_inline_outputs == [expected_outputs]


def test_reportlab_hybrid_sync_and_async_pipeline_parity() -> None:
    """Real ReportLab PDF runs unmocked process/aio_process_hybrid_pdf_pages -> project_hybrid_middle_json."""
    import io

    from docvortex.document.pdf import PDFDocument
    from docvortex.postprocess.hybrid import project_hybrid_middle_json
    from docvortex.render import RenderMode, render_markdown
    from docvortex.schema import ModelJson
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    c.setFont("Helvetica", 12)
    c.drawString(72, 700, "Hybrid integration test paragraph with native text extraction.")
    c.drawString(72, 660, "Inline notation x + y = 3 appears on this line.")
    c.save()
    pdf_bytes = buf.getvalue()

    class _StubLayout:
        def batch_predict(self, images: list[Image.Image], batch_size: int = 8) -> list[list[dict[str, Any]]]:
            assert batch_size >= 1
            out: list[list[dict[str, Any]]] = []
            for img in images:
                w, h = img.size
                out.append(
                    [
                        {
                            "label": "text",
                            "bbox": [int(0.08 * w), int(0.08 * h), int(0.92 * w), int(0.22 * h)],
                            "score": 0.99,
                            "angle": 0,
                        },
                        {
                            "label": "inline_formula",
                            "bbox": [int(0.20 * w), int(0.145 * h), int(0.36 * w), int(0.180 * h)],
                            "score": 0.95,
                            "angle": 0,
                        },
                    ]
                )
            return out

    class _StubOcrDet:
        def batch_predict(self, crops: list[np.ndarray], _batch_size: int = 8, **_kw: Any) -> list[tuple[np.ndarray, float]]:
            return [(np.empty((0, 4, 2), dtype=np.float32), 0.0) for _ in crops]

        def ocr(self, crops: list[np.ndarray], **_kw: Any) -> list[list[tuple[str, float]]]:
            return [[] for _ in crops]

    class _StubVlm:
        def batch_extract_with_layout(
            self,
            images: list[Image.Image],
            blocks_list: list[list[dict[str, Any]]],
            **_kw: Any,
        ) -> list[list[dict[str, Any]]]:
            return [
                [
                    {
                        "type": blk["type"],
                        "bbox": list(blk["bbox"]),
                        "angle": blk.get("angle", 0),
                        "content": "Hybrid integration test paragraph with native text extraction.",
                    }
                    for blk in page_blks
                ]
                for _im, page_blks in zip(images, blocks_list)
            ]

        async def aio_batch_extract_with_layout(
            self,
            images: list[Image.Image],
            blocks_list: list[list[dict[str, Any]]],
            **_kw: Any,
        ) -> list[list[dict[str, Any]]]:
            return self.batch_extract_with_layout(images, blocks_list)

        inline_calls: list[tuple[str, int]] = []

        def batch_recognize_text(self, images: list[Image.Image]) -> list[str]:
            self.inline_calls.append(("sync", len(images)))
            return [r"\(x + y = 3\)" for _ in images]

        async def aio_batch_recognize_text(self, images: list[Image.Image]) -> list[str]:
            self.inline_calls.append(("async", len(images)))
            return [r"\(x + y = 3\)" for _ in images]

    ocr_stub = _StubOcrDet()
    hybrid_model = SimpleNamespace(
        device="cpu",
        layout_model=_StubLayout(),
        ocr_model=SimpleNamespace(text_detector=ocr_stub, ocr=ocr_stub.ocr),
        mfr_model=SimpleNamespace(batch_predict=lambda mfd, *_a, **_kw: [[] for _ in mfd]),
    )
    vlm = _StubVlm()

    with PDFDocument(pdf_bytes) as doc:
        sync_pages = hc.process_hybrid_pdf_pages(
            pdf_bytes,
            doc,
            parse_mode="txt",
            image_analysis=False,
            hybrid_model=hybrid_model,
            vlm_predictor=vlm,
            window_size=1,
        )
    with PDFDocument(pdf_bytes) as doc:
        async_pages = asyncio.run(
            hc.aio_process_hybrid_pdf_pages(
                pdf_bytes,
                doc,
                parse_mode="txt",
                image_analysis=False,
                hybrid_model=hybrid_model,
                vlm_predictor=vlm,
                window_size=1,
            )
        )

    assert sync_pages == async_pages
    model = ModelJson.model_validate(
        {
            "schema": "docvortex.model",
            "metadata": {"file_suffix": "pdf", "producer": {"name": "mineru", "version": "test"}},
            "page_index_map": [0],
            "pages": sync_pages,
        }
    )
    middle, _report = project_hybrid_middle_json(model, continuation_resolver=None, resolver_mode="hybrid")
    md = render_markdown(middle, mode=RenderMode.DEFAULT)
    assert "Hybrid integration test paragraph with native text extraction." in md
    assert vlm.inline_calls == [("sync", 1), ("async", 1)]

