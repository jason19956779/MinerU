"""Unit tests for tools/hybrid_layout_rescue.py (Option A borderline text rescue)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np


def _load_rescue_module() -> Any:
    path = Path(__file__).resolve().parents[2] / "tools" / "hybrid_layout_rescue.py"
    spec = importlib.util.spec_from_file_location("_mineru_hybrid_layout_rescue", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_extract_borderline_text_candidates_filters_and_dedups() -> None:
    mod = _load_rescue_module()
    kept_boxes = [
        [0.114, 0.085, 0.489, 0.102],
        [0.113, 0.313, 0.492, 0.557],
        [0.120, 0.619, 0.479, 0.902],
    ]
    raw_preds = np.array(
        [
            [22, 0.3311, 114, 570, 491, 618, 290, 290],  # valid borderline non-overlapping
            [22, 0.2900, 115, 571, 490, 617, 210, 210],  # duplicate lower-score overlapping borderline
            [1, 0.3836, 116, 570, 488, 906, 215, 215],   # cls != 22 (algorithm)
            [22, 0.2400, 114, 570, 491, 618, 200, 200],  # below min_score
            [22, 0.4500, 114, 570, 491, 618, 291, 291],  # already >= threshold
            [22, 0.3500, 100, 10, 400, 35, 1, 1],        # top margin
            [22, 0.3500, 100, 965, 400, 990, 2, 2],      # bottom margin
            [22, 0.3600, 120, 400, 480, 500, 3, 3],      # overlaps kept [2] > 10%
        ],
        dtype=np.float32,
    )
    cands = mod._extract_borderline_text_candidates(raw_preds, (1000, 1000), kept_boxes, text_threshold=0.40)
    assert len(cands) == 1
    assert cands[0]["score"] == np.float32(0.3311) or abs(cands[0]["score"] - 0.3311) < 1e-4
    assert [round(v, 3) for v in cands[0]["bbox"]] == [0.114, 0.570, 0.491, 0.618]


def test_corroborate_txt_checks_uncovered_chars_and_span() -> None:
    mod = _load_rescue_module()
    kept_boxes = [[0.113, 0.313, 0.492, 0.557], [0.120, 0.619, 0.479, 0.902]]
    page_size = (1000.0, 1000.0)
    chars: list[dict[str, Any]] = [
        {
            "char": "X",
            "bbox": (200.0, 400.0, 210.0, 412.0),
            "text_render_mode": 0,
            "text_is_visible": True,
        }
        for _ in range(30)
    ]
    text = "Representativerubricquestions"
    for idx, ch in enumerate(text):
        x0 = 130.0 + idx * 10.0
        chars.append(
            {
                "char": ch,
                "bbox": (x0, 580.0, x0 + 8.0, 592.0),
                "text_render_mode": 0,
                "text_is_visible": True,
            }
        )
    uncovered = mod._collect_uncovered_native_chars(chars, page_size, kept_boxes)
    ok, info = mod._corroborate_txt([0.114, 0.570, 0.491, 0.618], uncovered)
    assert ok is True
    assert info["uncovered_chars"] == len(text)
    assert info["x_span"] > 0.20

    # Covered box fails txt corroboration
    ok_cov, _ = mod._corroborate_txt([0.113, 0.313, 0.492, 0.557], uncovered)
    assert ok_cov is False


def test_corroborate_ocr_accepts_text_lines_and_rejects_empty() -> None:
    mod = _load_rescue_module()
    rgb = np.full((1000, 1000, 3), 255, dtype=np.uint8)

    class _FakeOcrHit:
        def ocr(self, crop: np.ndarray, *, det: bool, rec: bool) -> list[Any]:
            assert det is True and rec is False and crop.ndim == 3
            return [[[[10.0, 5.0], [260.0, 5.0], [260.0, 18.0], [10.0, 18.0]]]]

    ok, info = mod._corroborate_ocr([0.114, 0.570, 0.491, 0.618], rgb, _FakeOcrHit())
    assert ok is True
    assert info["valid_lines"] == 1

    class _FakeOcrEmpty:
        def ocr(self, _crop: np.ndarray, *, det: bool, rec: bool) -> list[Any]:
            return [None]

    ok_empty, info_empty = mod._corroborate_ocr([0.114, 0.570, 0.491, 0.618], rgb, _FakeOcrEmpty())
    assert ok_empty is False
    assert info_empty["det_boxes"] == 0


def test_insert_block_in_reading_order_scifig_p19_and_stacked() -> None:
    mod = _load_rescue_module()
    scifig_p19_blocks = [
        {"type": "title", "bbox": [0.114, 0.085, 0.489, 0.102]},
        {"type": "text", "bbox": [0.112, 0.136, 0.493, 0.300]},
        {"type": "text", "bbox": [0.112, 0.313, 0.492, 0.558]},
        {"type": "code", "bbox": [0.120, 0.619, 0.479, 0.902]},
        {"type": "code", "bbox": [0.515, 0.083, 0.882, 0.811]},
        {"type": "title", "bbox": [0.509, 0.819, 0.839, 0.853]},
        {"type": "text", "bbox": [0.507, 0.857, 0.888, 0.924]},
    ]
    rescued = {"type": "text", "bbox": [0.114, 0.570, 0.491, 0.618], "angle": 0}
    idx = mod.insert_block_in_reading_order(scifig_p19_blocks, rescued)
    assert idx == 3
    assert scifig_p19_blocks[3] is rescued
    assert scifig_p19_blocks[4]["type"] == "code"

    # Stacked column rescues maintain top-to-bottom order
    p18_blocks = [
        {"type": "title", "bbox": [0.509, 0.085, 0.880, 0.115]},
        {"type": "text", "bbox": [0.509, 0.850, 0.880, 0.920]},
    ]
    for box in (
        [0.519, 0.601, 0.876, 0.629],
        [0.519, 0.641, 0.853, 0.681],
        [0.519, 0.688, 0.861, 0.752],
    ):
        mod.insert_block_in_reading_order(p18_blocks, {"type": "text", "bbox": box})
    assert [b["bbox"][1] for b in p18_blocks] == [0.085, 0.601, 0.641, 0.688, 0.850]


def test_rescue_borderline_text_blocks_preserves_native_table_order() -> None:
    from PIL import Image

    from mineru.backend.analysis.pdf.tables import _restore_native_high_table_blocks, _split_native_high_table_blocks

    mod = _load_rescue_module()
    vl_blocks: list[dict[str, Any]] = [
        {"type": "text", "bbox": [0.10, 0.10, 0.48, 0.30], "angle": 0, "content": ""},
        {"type": "table", "bbox": [0.52, 0.10, 0.90, 0.40], "angle": 0, "content": "<table><tr><td>A</td></tr></table>"},
        {"type": "code", "bbox": [0.10, 0.62, 0.48, 0.90], "angle": 0, "content": ""},
    ]
    high_vlm, tables = _split_native_high_table_blocks([vl_blocks])

    class _FakeDoc:
        def page_size(self, _idx: int) -> tuple[float, float]:
            return (1000.0, 1000.0)

        def get_page_chars(self, _idx: int) -> list[dict[str, Any]]:
            return [
                {
                    "char": ch,
                    "bbox": (130.0 + i * 10.0, 580.0, 138.0 + i * 10.0, 592.0),
                    "text_render_mode": 0,
                    "text_is_visible": True,
                }
                for i, ch in enumerate("Representativerubricquestions")
            ]

    class _FakeSession:
        def run(self, _outputs: Any, _feed: dict[str, Any]) -> list[np.ndarray]:
            return [np.array([[22, 0.33, 114, 570, 491, 618, 290, 290]], dtype=np.float32)]

    class _FakeLayout:
        session = _FakeSession()
        _input_names = ["image", "scale_factor", "im_shape"]
        imgsz = (800, 800)

        def _preprocess_single_image(self, _img: Any) -> tuple[np.ndarray, tuple[int, int]]:
            return np.zeros((3, 800, 800), dtype=np.float32), (1000, 1000)

    pil_img = Image.new("RGB", (1000, 1000), color="white")
    new_high, new_tables, records = mod.rescue_borderline_text_blocks(
        document=_FakeDoc(),
        page_idx=18,
        mode="txt",
        pil_image=pil_img,
        np_image_rgb=np.asarray(pil_img),
        layout_model=_FakeLayout(),
        ocr_model=None,
        vl_blocks=vl_blocks,
        high_vlm_blocks=high_vlm[0],
        accepted_native_tables=tables[0],
    )
    assert len(records) == 1
    assert records[0]["insert_index"] == 1
    restored = _restore_native_high_table_blocks([new_high], [new_tables])[0]
    assert [b["type"] for b in restored] == ["text", "text", "table", "code"]
