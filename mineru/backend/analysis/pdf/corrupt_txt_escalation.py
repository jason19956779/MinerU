# Copyright (c) Opendatalab. All rights reserved.
"""Opt-in strong-recognizer VLM escalation for corrupt TXT blocks (Experiment W6-3; default OFF)."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

import numpy as np
from loguru import logger

from ....utils.async_utils import run_sync
from .text.native import DISALLOWED_CONTROL_CHAR_RE, MAX_NATIVE_TEXT_CHARS_PER_PAGE

_COMMON_PUA_BULLETS: frozenset[str] = frozenset({"\uf0b7", "\uf0a7", "\uf0d8", "\uf076", "\uf0fc", "\uf0a8", "\uf071"})
_ESCALATABLE_BLOCK_TYPES: frozenset[str] = frozenset(
    {"text", "title", "caption", "ref_text", "footnote", "list", "header", "footer"}
)
_ZERO_CHAR_BLOCK_TYPES: frozenset[str] = frozenset({"text", "title", "caption", "ref_text", "footnote"})
_CROP_PAD_NORM = 0.008


def corrupt_txt_vlm_escalation_enabled() -> bool:
    """判断是否显式启用损坏 TXT 块升级至 VLM 的实验开关（MINERU_HYBRID_VLM_ESCALATE_CORRUPT_TXT）。"""
    raw = os.getenv("MINERU_HYBRID_VLM_ESCALATE_CORRUPT_TXT")
    if raw is None or not raw.strip():
        return False
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _is_empty_content(value: Any) -> bool:
    """判断文本块内容是否为空或仅包含空白字符。"""
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    return False


def _has_verified_crop_ink(pil_image: Any, bbox: tuple[float, float, float, float]) -> bool:
    """确认裁剪区域内存在非空白笔迹且排除纯色或浅色填充底块。"""
    iw, ih = pil_image.size
    if iw <= 0 or ih <= 0:
        return False
    x0 = max(0, min(iw, round(bbox[0] * iw)))
    y0 = max(0, min(ih, round(bbox[1] * ih)))
    x1 = max(0, min(iw, round(bbox[2] * iw)))
    y1 = max(0, min(ih, round(bbox[3] * ih)))
    if x1 <= x0 + 2 or y1 <= y0 + 2:
        return False
    crop = pil_image.crop((x0, y0, x1, y1)).convert("L")
    try:
        arr = np.asarray(crop)
    finally:
        crop.close()
    if arr.size == 0:
        return False
    light_ratio = float((arr > 235).mean())
    dark_ratio = float((arr < 180).mean())
    return light_ratio >= 0.30 and 0.015 <= dark_ratio <= 0.65


def _visible_chars_in_norm_box(
    chars: Sequence[dict[str, Any]],
    pw: float,
    ph: float,
    box: tuple[float, float, float, float],
) -> list[str]:
    """提取归一化矩形框内的全部可见原生 PDF 字符记录。"""
    if pw <= 0 or ph <= 0:
        return []
    x0, y0, x1, y1 = box
    out: list[str] = []
    for ch_info in chars:
        if ch_info.get("text_render_mode") in (3, 7) or ch_info.get("text_is_visible") is False:
            continue
        ch = str(ch_info.get("char") or "")
        if not ch or ch.isspace():
            continue
        rb = ch_info.get("bbox")
        if hasattr(rb, "bbox"):
            rb = rb.bbox
        if not isinstance(rb, (list, tuple)) or len(rb) != 4:
            continue
        cx = ((float(rb[0]) + float(rb[2])) / 2.0) / pw
        cy = ((float(rb[1]) + float(rb[3])) / 2.0) / ph
        if x0 <= cx <= x1 and y0 <= cy <= y1:
            out.append(ch)
    return out


def _is_bad_char(ch: str) -> bool:
    """判断字符是否属于私用区、替换符、空字符或不允许的控制字符。"""
    code = ord(ch)
    if 0xE000 <= code <= 0xF8FF and ch not in _COMMON_PUA_BULLETS:
        return True
    if ch == "\ufffd":
        return True
    return DISALLOWED_CONTROL_CHAR_RE.search(ch) is not None


def find_corrupt_txt_blocks(
    document: Any,
    window_start: int,
    result_pages: Sequence[Sequence[dict[str, Any]]],
    images_pil_list: Sequence[Any],
    *,
    page_text_geometries: Sequence[Any] | None = None,
) -> list[dict[str, Any]]:
    """按确定的 (local_idx, block_idx) 顺序筛出需升级至 VLM 的损坏 TXT 块描述符。"""
    flagged: list[dict[str, Any]] = []
    for local_idx, (blocks, pil_image) in enumerate(zip(result_pages, images_pil_list, strict=True)):
        page_idx = window_start + local_idx
        page = document[page_idx]
        pw, ph = (float(page.size[0]), float(page.size[1])) if getattr(page, "size", None) else (0.0, 0.0)
        try:
            page_char_count = int(page.get_char_count())
        except Exception:
            page_char_count = 0
        geom = page_text_geometries[local_idx] if page_text_geometries and local_idx < len(page_text_geometries) else None
        cached_chars = getattr(geom, "chars", None) if geom is not None else None
        source_chars: Sequence[dict[str, Any]] | None = cached_chars
        for block_idx, blk in enumerate(blocks):
            if not isinstance(blk, dict):
                continue
            btype = str(blk.get("type") or "")
            if btype not in _ESCALATABLE_BLOCK_TYPES or not _is_empty_content(blk.get("content")):
                continue
            raw_box = blk.get("bbox")
            if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
                continue
            box = (float(raw_box[0]), float(raw_box[1]), float(raw_box[2]), float(raw_box[3]))
            if not all(0.0 <= v <= 1.0 for v in box) or box[2] <= box[0] or box[3] <= box[1]:
                continue
            if page_char_count > MAX_NATIVE_TEXT_CHARS_PER_PAGE:
                flagged.append(
                    {
                        "local_idx": local_idx,
                        "page_idx": page_idx,
                        "block_idx": block_idx,
                        "type": btype,
                        "bbox": box,
                        "reason": "dense_page_overflow",
                    }
                )
                continue
            if source_chars is None:
                source_chars = page.get_chars()
            vis = _visible_chars_in_norm_box(source_chars, pw, ph, box)
            total = len(vis)
            if total == 0:
                if btype in _ZERO_CHAR_BLOCK_TYPES and _has_verified_crop_ink(pil_image, box):
                    flagged.append(
                        {
                            "local_idx": local_idx,
                            "page_idx": page_idx,
                            "block_idx": block_idx,
                            "type": btype,
                            "bbox": box,
                            "reason": "outlined_zero_char",
                        }
                    )
                continue
            if total >= 4:
                bad = sum(1 for c in vis if _is_bad_char(c))
                if bad >= 2 and (bad / total) >= 0.15:
                    flagged.append(
                        {
                            "local_idx": local_idx,
                            "page_idx": page_idx,
                            "block_idx": block_idx,
                            "type": btype,
                            "bbox": box,
                            "reason": "high_pua_or_ctrl",
                        }
                    )
    return flagged


def _crop_flagged_blocks(
    flagged: Sequence[dict[str, Any]],
    images_pil_list: Sequence[Any],
) -> tuple[list[Any], list[list[dict[str, Any]]]]:
    """按描述符列表从页面图像裁剪出待升级块图像。"""
    crops: list[Any] = []
    blocks_list: list[list[dict[str, Any]]] = []
    for item in flagged:
        im = images_pil_list[item["local_idx"]]
        iw, ih = im.size
        x0, y0, x1, y1 = item["bbox"]
        px = (
            max(0, min(iw, round((x0 - _CROP_PAD_NORM) * iw))),
            max(0, min(ih, round((y0 - _CROP_PAD_NORM) * ih))),
            max(0, min(iw, round((x1 + _CROP_PAD_NORM) * iw))),
            max(0, min(ih, round((y1 + _CROP_PAD_NORM) * ih))),
        )
        crops.append(im.crop(px))
        blocks_list.append([{"type": item["type"], "bbox": [0.0, 0.0, 1.0, 1.0]}])
    return crops, blocks_list


def _apply_escalation_outputs(
    flagged: Sequence[dict[str, Any]],
    outputs: Sequence[Sequence[dict[str, Any]]],
    result_pages: Sequence[Sequence[dict[str, Any]]],
) -> int:
    """将 VLM 批量识别输出安全写回被标记的损坏 TXT 块。"""
    accepted = 0
    for item, page_res in zip(flagged, outputs, strict=True):
        parts = [
            str(b.get("content") or "").strip()
            for b in page_res
            if isinstance(b, dict) and isinstance(b.get("content"), str) and str(b.get("content") or "").strip()
        ]
        merged = "\n".join(parts).strip()
        ok = bool(merged)
        if ok:
            result_pages[item["local_idx"]][item["block_idx"]]["content"] = merged
            accepted += 1
        logger.info(
            "exp.corrupt_txt_vlm_escalate: page_idx={}, type={}, reason={}, accepted={}",
            item["page_idx"],
            item["type"],
            item["reason"],
            ok,
        )
    return accepted


def escalate_corrupt_txt_blocks(
    document: Any,
    window_start: int,
    result_pages: Sequence[Sequence[dict[str, Any]]],
    images_pil_list: Sequence[Any],
    vlm_predictor: Any,
    *,
    page_text_geometries: Sequence[Any] | None = None,
) -> int:
    """同步地将标记的损坏 TXT 块单批升级至当前活跃 VLM 进行识别。"""
    if not corrupt_txt_vlm_escalation_enabled():
        return 0
    flagged = find_corrupt_txt_blocks(
        document, window_start, result_pages, images_pil_list, page_text_geometries=page_text_geometries
    )
    if not flagged:
        return 0
    crops, blocks_list = _crop_flagged_blocks(flagged, images_pil_list)
    try:
        outputs = vlm_predictor.batch_extract_with_layout(images=crops, blocks_list=blocks_list, image_analysis=False)
    finally:
        for crop in crops:
            crop.close()
    return _apply_escalation_outputs(flagged, outputs, result_pages)


async def aio_escalate_corrupt_txt_blocks(
    document: Any,
    window_start: int,
    result_pages: Sequence[Sequence[dict[str, Any]]],
    images_pil_list: Sequence[Any],
    vlm_predictor: Any,
    *,
    page_text_geometries: Sequence[Any] | None = None,
) -> int:
    """异步地将标记的损坏 TXT 块单批升级至当前活跃 VLM 进行识别。"""
    if not corrupt_txt_vlm_escalation_enabled():
        return 0
    flagged = await run_sync(
        lambda: find_corrupt_txt_blocks(
            document, window_start, result_pages, images_pil_list, page_text_geometries=page_text_geometries
        )
    )
    if not flagged:
        return 0
    crops, blocks_list = await run_sync(_crop_flagged_blocks, flagged, images_pil_list)
    try:
        outputs = await vlm_predictor.aio_batch_extract_with_layout(
            images=crops, blocks_list=blocks_list, image_analysis=False
        )
    finally:
        for crop in crops:
            crop.close()
    return _apply_escalation_outputs(flagged, outputs, result_pages)


__all__ = [
    "aio_escalate_corrupt_txt_blocks",
    "corrupt_txt_vlm_escalation_enabled",
    "escalate_corrupt_txt_blocks",
    "find_corrupt_txt_blocks",
]
