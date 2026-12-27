# Copyright (c) Opendatalab. All rights reserved.
"""面向 OCR 模式的纯视觉验证守卫（MINERU_OCR_VISUAL_GUARDS=1 启用）。"""

from __future__ import annotations

import os
import re
from typing import Any

import numpy as np

_REPEAT_LOOP_RE = re.compile(r"(.{12,60}?)\1{2,}")


def ocr_visual_guards_enabled() -> bool:
    """仅在显式设置 MINERU_OCR_VISUAL_GUARDS 时启用 OCR 纯视觉守卫。"""
    raw = os.getenv("MINERU_OCR_VISUAL_GUARDS")
    if raw is None or not raw.strip():
        return False
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def has_equation_repetition_loop(latex: str) -> bool:
    """检测公式文本中连续重复三次及以上的异常片段。"""
    compact = re.sub(r"\s+", "", latex or "")
    if len(compact) < 36:
        return False
    return _REPEAT_LOOP_RE.search(compact) is not None


def _to_gray_array(crop_pil: Any) -> np.ndarray | None:
    """将 PIL 裁图安全转换为二维灰度 uint8 数组。"""
    if crop_pil is None:
        return None
    gray = crop_pil.convert("L")
    arr = np.asarray(gray, dtype=np.uint8)
    if arr.ndim != 2 or arr.shape[0] < 8 or arr.shape[1] < 8:
        return None
    return arr


def estimate_visual_table_rows(crop_pil: Any, *, ink_thresh: int = 190) -> int:
    """按水平投影估算表格裁图中的可见文本行带数，忽略细水平分割线。"""
    arr = _to_gray_array(crop_pil)
    if arr is None:
        return 0
    inner = arr[3:-3, 3:-3] if arr.shape[0] > 10 and arr.shape[1] > 10 else arr
    if inner.shape[0] < 4 or inner.shape[1] < 4:
        return 0
    dark_ratio = (inner < ink_thresh).mean(axis=1)
    # Exclude nearly solid horizontal rules (>= 80% dark across row width) and near-blank rows (< 2%).
    text_rows = (dark_ratio >= 0.02) & (dark_ratio < 0.80)
    count = 0
    run_len = 0
    for active in text_rows:
        if active:
            run_len += 1
        else:
            if run_len >= 4:
                count += 1
            run_len = 0
    if run_len >= 4:
        count += 1
    return count


def detect_crop_edge_ink(
    crop_pil: Any,
    *,
    ink_thresh: int = 190,
    margin_px: int = 3,
) -> tuple[bool, bool, bool, bool]:
    """检测裁图四边是否存在非整条边框线的墨迹截断，返回 (left, top, right, bottom)。"""
    arr = _to_gray_array(crop_pil)
    if arr is None:
        return (False, False, False, False)
    h, w = arr.shape
    m = max(1, min(margin_px, h // 4, w // 4))
    dark = arr < ink_thresh
    # Exclude full-span horizontal and vertical border rules (>80% dark) before edge checks.
    full_rows = dark.mean(axis=1) > 0.80
    full_cols = dark.mean(axis=0) > 0.80
    if full_rows.any() or full_cols.any():
        dark = dark.copy()
        dark[full_rows, :] = False
        dark[:, full_cols] = False

    def _edge_hit(strip: np.ndarray) -> bool:
        """判断单条边缘像素带内的墨迹占比是否超过触发阈值。"""
        return int(strip.sum()) >= 3

    left = _edge_hit(dark[:, :m])
    top = _edge_hit(dark[:m, :])
    right = _edge_hit(dark[:, w - m :])
    bottom = _edge_hit(dark[h - m :, :])
    return (left, top, right, bottom)


def expand_box_for_edge_ink(
    norm_box: tuple[float, float, float, float],
    edges: tuple[bool, bool, bool, bool],
    *,
    extra: float = 0.035,
) -> tuple[float, float, float, float]:
    """仅向检测到截断墨迹的边扩展归一化框，并裁剪到 [0, 1]。"""
    x0, y0, x1, y1 = norm_box
    left, top, right, bottom = edges
    nx0 = max(0.0, x0 - extra) if left else x0
    ny0 = max(0.0, y0 - extra) if top else y0
    nx1 = min(1.0, x1 + extra) if right else x1
    ny1 = min(1.0, y1 + extra) if bottom else y1
    return (nx0, ny0, nx1, ny1)


__all__ = [
    "detect_crop_edge_ink",
    "estimate_visual_table_rows",
    "expand_box_for_edge_ink",
    "has_equation_repetition_loop",
    "ocr_visual_guards_enabled",
]
