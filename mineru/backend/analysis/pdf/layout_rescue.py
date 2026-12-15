# Copyright (c) Opendatalab. All rights reserved.
"""Evidence-corroborated borderline `text` block rescue for Hybrid PDF layout."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from ....model.layout.pp_doclayout_v2_base import DEFAULT_CLASS_THRESHOLDS
from ....model.ocr.image import rgb_to_bgr
from .tables import _split_native_high_table_blocks

if TYPE_CHECKING:
    import numpy as np

TEXT_CLASS_ID = 22
MIN_BORDERLINE_TEXT_SCORE = 0.25
MAX_KEPT_OVERLAP_RATIO = 0.10
MAX_BORDERLINE_IOU = 0.30
MAX_BORDERLINE_SELF_OVERLAP = 0.50
MIN_CANDIDATE_WIDTH = 0.04
MIN_CANDIDATE_HEIGHT = 0.010
MIN_BODY_Y1 = 0.05
MAX_BODY_Y0 = 0.96
MIN_TXT_UNCOVERED_CHARS = 15
MIN_TXT_X_SPAN = 0.05
MIN_OCR_LINE_WIDTH_RATIO = 0.25
MIN_OCR_TOTAL_WIDTH_PAGE_RATIO = 0.05
OCR_CROP_PADDING_PX = 6


def _overlap_ratios(a: Sequence[float], b: Sequence[float]) -> tuple[float, float]:
    """Return (inter/area(a), inter/area(b)) for two [x0, y0, x1, y1] boxes."""
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0, 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max(1e-9, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-9, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / area_a, inter / area_b


def _box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Return intersection-over-union for two [x0, y0, x1, y1] boxes."""
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max(0.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(0.0, (b[2] - b[0]) * (b[3] - b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _char_bbox_tuple(char: dict[str, Any]) -> tuple[float, float, float, float] | None:
    """Extract a 4-float bbox from a PDFDocument char record."""
    raw = char.get("bbox")
    if hasattr(raw, "bbox"):
        raw = raw.bbox
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    try:
        return float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3])
    except (TypeError, ValueError):
        return None


def _collect_uncovered_native_chars(
    chars: Sequence[dict[str, Any]],
    page_size: tuple[float, float],
    kept_boxes: Sequence[Sequence[float]],
) -> list[tuple[float, float, str]]:
    """Collect visible non-whitespace native PDF chars whose centers fall outside all kept boxes."""
    page_w, page_h = float(page_size[0]), float(page_size[1])
    if page_w <= 0.0 or page_h <= 0.0:
        return []
    uncovered: list[tuple[float, float, str]] = []
    for char in chars:
        if char.get("text_render_mode") in (3, 7) or char.get("text_is_visible") is False:
            continue
        glyph = str(char.get("char") or "")
        if not glyph.strip():
            continue
        box = _char_bbox_tuple(char)
        if box is None:
            continue
        cx = ((box[0] + box[2]) / 2.0) / page_w
        cy = ((box[1] + box[3]) / 2.0) / page_h
        if any(kb[0] <= cx <= kb[2] and kb[1] <= cy <= kb[3] for kb in kept_boxes):
            continue
        uncovered.append((cx, cy, glyph))
    return uncovered


def _extract_borderline_text_candidates(
    raw_preds: np.ndarray,
    image_size: tuple[int, int],
    kept_boxes: Sequence[Sequence[float]],
    *,
    text_threshold: float,
    min_score: float = MIN_BORDERLINE_TEXT_SCORE,
) -> list[dict[str, Any]]:
    """Select non-overlapping borderline `text` boxes dropped just below the layout threshold."""
    img_w, img_h = float(image_size[0]), float(image_size[1])
    if img_w <= 0.0 or img_h <= 0.0 or len(raw_preds) == 0:
        return []

    raw_candidates: list[dict[str, Any]] = []
    for row in raw_preds:
        cls_id = int(row[0])
        score = float(row[1])
        if cls_id != TEXT_CLASS_ID or not (min_score <= score < text_threshold):
            continue
        x0 = max(0.0, min(1.0, float(row[2]) / img_w))
        y0 = max(0.0, min(1.0, float(row[3]) / img_h))
        x1 = max(0.0, min(1.0, float(row[4]) / img_w))
        y1 = max(0.0, min(1.0, float(row[5]) / img_h))
        if (x1 - x0) < MIN_CANDIDATE_WIDTH or (y1 - y0) < MIN_CANDIDATE_HEIGHT:
            continue
        if y1 <= MIN_BODY_Y1 or y0 >= MAX_BODY_Y0:
            continue
        cand_box = [x0, y0, x1, y1]
        if any(max(_overlap_ratios(cand_box, kb)) > MAX_KEPT_OVERLAP_RATIO for kb in kept_boxes):
            continue
        raw_candidates.append({"bbox": cand_box, "score": score})

    raw_candidates.sort(key=lambda item: float(item["score"]), reverse=True)
    deduped: list[dict[str, Any]] = []
    for cand in raw_candidates:
        box = cand["bbox"]
        if any(
            _box_iou(box, kept["bbox"]) > MAX_BORDERLINE_IOU
            or max(_overlap_ratios(box, kept["bbox"])) > MAX_BORDERLINE_SELF_OVERLAP
            for kept in deduped
        ):
            continue
        deduped.append(cand)
    return deduped


def _corroborate_txt(
    cand_bbox: Sequence[float],
    uncovered_chars: Sequence[tuple[float, float, str]],
) -> tuple[bool, dict[str, Any]]:
    """Check whether uncovered visible PDF chars independently confirm text inside a candidate box."""
    x0, y0, x1, y1 = cand_bbox
    xs: list[float] = []
    preview_chars: list[str] = []
    for cx, cy, glyph in uncovered_chars:
        if (x0 - 0.003) <= cx <= (x1 + 0.003) and (y0 - 0.003) <= cy <= (y1 + 0.003):
            xs.append(cx)
            if len(preview_chars) < 80:
                preview_chars.append(glyph)
    count = len(xs)
    x_span = (max(xs) - min(xs)) if xs else 0.0
    ok = count >= MIN_TXT_UNCOVERED_CHARS and x_span >= MIN_TXT_X_SPAN
    return ok, {
        "uncovered_chars": count,
        "x_span": round(x_span, 4),
        "preview": "".join(preview_chars),
    }


def _extract_det_polygons(raw_result: Any) -> list[Any]:
    """Normalize PPOCR det output across [[poly, ...]], [poly, ...], and [None]."""
    if not raw_result:
        return []
    first = raw_result[0]
    if first is None:
        return []
    if isinstance(first, list):
        if not first:
            return []
        if isinstance(first[0], (list, tuple)) and first[0] and isinstance(first[0][0], (int, float)):
            return list(raw_result)
        return list(first)
    return []


def _corroborate_ocr(
    cand_bbox: Sequence[float],
    np_image_rgb: np.ndarray,
    ocr_model: Any,
) -> tuple[bool, dict[str, Any]]:
    """Run PP-OCR det strictly on the borderline candidate crop to confirm text lines exist."""
    import numpy as np

    if ocr_model is None:
        return False, {"reason": "no_ocr_model"}
    img_h, img_w = np_image_rgb.shape[:2]
    px0 = max(0, int(round(cand_bbox[0] * img_w)) - OCR_CROP_PADDING_PX)
    py0 = max(0, int(round(cand_bbox[1] * img_h)) - OCR_CROP_PADDING_PX)
    px1 = min(img_w, int(round(cand_bbox[2] * img_w)) + OCR_CROP_PADDING_PX)
    py1 = min(img_h, int(round(cand_bbox[3] * img_h)) + OCR_CROP_PADDING_PX)
    crop_w, crop_h = px1 - px0, py1 - py0
    if crop_w < 8 or crop_h < 8:
        return False, {"det_boxes": 0, "reason": "tiny_crop"}

    crop_bgr = np.ascontiguousarray(rgb_to_bgr(np_image_rgb[py0:py1, px0:px1]))
    raw = ocr_model.ocr(crop_bgr, det=True, rec=False)
    polygons = _extract_det_polygons(raw)

    valid_lines = 0
    max_width_ratio = 0.0
    max_page_width_ratio = 0.0
    for poly in polygons:
        try:
            xs = [float(pt[0]) for pt in poly]
            ys = [float(pt[1]) for pt in poly]
        except (TypeError, ValueError, IndexError):
            continue
        if not xs or not ys:
            continue
        box_w = max(xs) - min(xs)
        box_h = max(ys) - min(ys)
        if box_h < 4.0:
            continue
        w_ratio = box_w / max(1.0, float(crop_w))
        p_ratio = box_w / max(1.0, float(img_w))
        max_width_ratio = max(max_width_ratio, w_ratio)
        max_page_width_ratio = max(max_page_width_ratio, p_ratio)
        if w_ratio >= MIN_OCR_LINE_WIDTH_RATIO or p_ratio >= MIN_OCR_TOTAL_WIDTH_PAGE_RATIO:
            valid_lines += 1

    ok = valid_lines >= 1
    return ok, {
        "det_boxes": len(polygons),
        "valid_lines": valid_lines,
        "max_width_ratio": round(max_width_ratio, 4),
        "max_page_width_ratio": round(max_page_width_ratio, 4),
    }


def insert_block_in_reading_order(blocks: list[dict[str, Any]], new_block: dict[str, Any]) -> int:
    """Insert a rescued block spatially using same-column vertical order rather than noisy low-conf ord."""
    cand_box = new_block["bbox"]
    cx0, cy0, cx1, cy1 = cand_box
    cand_w = max(1e-9, cx1 - cx0)
    cand_x_mid = (cx0 + cx1) / 2.0
    cand_y_mid = (cy0 + cy1) / 2.0

    above_indices: list[int] = []
    below_indices: list[int] = []
    for idx, blk in enumerate(blocks):
        box = blk.get("bbox")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        bx0, by0, bx1, by1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        overlap_x = min(cx1, bx1) - max(cx0, bx0)
        min_w = min(cand_w, max(1e-9, bx1 - bx0))
        if overlap_x / min_w < 0.30:
            continue
        blk_y_mid = (by0 + by1) / 2.0
        if blk_y_mid < cand_y_mid:
            above_indices.append(idx)
        else:
            below_indices.append(idx)

    if above_indices:
        insert_idx = max(above_indices) + 1
    elif below_indices:
        insert_idx = min(below_indices)
    else:
        insert_idx = len(blocks)
        for idx, blk in enumerate(blocks):
            box = blk.get("bbox")
            if not isinstance(box, (list, tuple)) or len(box) != 4:
                continue
            bx0, by0, bx1, by1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            blk_x_mid = (bx0 + bx1) / 2.0
            blk_y_mid = (by0 + by1) / 2.0
            if blk_x_mid > cand_x_mid + 0.15 or (abs(blk_x_mid - cand_x_mid) <= 0.15 and blk_y_mid > cand_y_mid):
                insert_idx = idx
                break

    blocks.insert(insert_idx, new_block)
    return insert_idx


def _raw_onnx_predictions(layout_model: Any, pil_image: Any) -> np.ndarray | None:
    """Inspect pre-threshold ONNX layout detections for borderline text boxes."""
    import numpy as np

    session = getattr(layout_model, "session", None)
    preprocess = getattr(layout_model, "_preprocess_single_image", None)
    input_names = getattr(layout_model, "_input_names", None)
    imgsz = getattr(layout_model, "imgsz", None)
    if session is None or not callable(preprocess) or not input_names or imgsz is None:
        return None

    pixel_values, target_size = preprocess(pil_image)
    batch_pixels = pixel_values[None, ...]
    feed: dict[str, np.ndarray] = {}
    if "image" in input_names:
        feed["image"] = batch_pixels
        if "scale_factor" in input_names:
            feed["scale_factor"] = np.array(
                [[imgsz[0] / target_size[0], imgsz[1] / target_size[1]]],
                dtype=np.float32,
            )
        if "im_shape" in input_names:
            feed["im_shape"] = np.array([[imgsz[0], imgsz[1]]], dtype=np.float32)
    else:
        feed[input_names[0]] = batch_pixels

    outputs = session.run(None, feed)
    if not outputs or len(outputs[0]) == 0:
        return np.empty((0, 8), dtype=np.float32)
    return np.asarray(outputs[0])


def rescue_borderline_text_blocks(
    *,
    document: Any,
    page_idx: int,
    mode: str,
    pil_image: Any,
    np_image_rgb: np.ndarray,
    layout_model: Any,
    ocr_model: Any,
    vl_blocks: list[dict[str, Any]],
    high_vlm_blocks: list[dict[str, Any]],
    accepted_native_tables: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Promote non-overlapping borderline `text` detections confirmed by independent page evidence."""
    kept_boxes = [
        [float(v) for v in block["bbox"]]
        for block in vl_blocks
        if isinstance(block, dict) and isinstance(block.get("bbox"), list) and len(block["bbox"]) == 4
    ]

    uncovered_chars: list[tuple[float, float, str]] = []
    if mode == "txt":
        uncovered_chars = _collect_uncovered_native_chars(
            document.get_page_chars(page_idx),
            document.page_size(page_idx),
            kept_boxes,
        )
        if len(uncovered_chars) < MIN_TXT_UNCOVERED_CHARS:
            return high_vlm_blocks, accepted_native_tables, []

    raw_preds = _raw_onnx_predictions(layout_model, pil_image)
    if raw_preds is None or len(raw_preds) == 0:
        return high_vlm_blocks, accepted_native_tables, []

    candidates = _extract_borderline_text_candidates(
        raw_preds,
        pil_image.size,
        kept_boxes,
        text_threshold=float(DEFAULT_CLASS_THRESHOLDS[TEXT_CLASS_ID]),
    )
    if not candidates:
        return high_vlm_blocks, accepted_native_tables, []

    corroborated: list[dict[str, Any]] = []
    for cand in candidates:
        if mode == "txt":
            ok, evidence = _corroborate_txt(cand["bbox"], uncovered_chars)
        else:
            ok, evidence = _corroborate_ocr(cand["bbox"], np_image_rgb, ocr_model)
        if ok:
            corroborated.append({**cand, "evidence": evidence})

    if not corroborated:
        return high_vlm_blocks, accepted_native_tables, []

    # Insert multi-block rescues in left-column-then-top-down spatial order.
    corroborated.sort(key=lambda item: (round(float(item["bbox"][0]), 1), float(item["bbox"][1])))

    rescued_records: list[dict[str, Any]] = []
    for item in corroborated:
        new_block = {"type": "text", "bbox": list(item["bbox"]), "angle": 0}
        insert_idx = insert_block_in_reading_order(vl_blocks, new_block)
        rescued_records.append(
            {
                "page_idx": page_idx,
                "mode": mode,
                "score": round(float(item["score"]), 4),
                "bbox": [round(float(v), 4) for v in item["bbox"]],
                "insert_index": insert_idx,
                "evidence": item["evidence"],
            }
        )

    if accepted_native_tables and mode == "txt":
        rebuilt_vlm, rebuilt_tables = _split_native_high_table_blocks([vl_blocks])
        return rebuilt_vlm[0], rebuilt_tables[0], rescued_records

    return vl_blocks, accepted_native_tables, rescued_records


__all__ = [
    "MAX_KEPT_OVERLAP_RATIO",
    "MIN_BORDERLINE_TEXT_SCORE",
    "TEXT_CLASS_ID",
    "insert_block_in_reading_order",
    "rescue_borderline_text_blocks",
]
