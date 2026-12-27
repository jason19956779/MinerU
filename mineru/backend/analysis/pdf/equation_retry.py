# Copyright (c) Opendatalab. All rights reserved.
"""Adaptive high-resolution second reading for malformed numeric superscripts on display equations."""

from __future__ import annotations

import os
import re
from collections import Counter
from collections.abc import Sequence
from typing import Any, Literal

from docvortex.document.pdf import PDFDocument
from loguru import logger

from ....utils.async_utils import run_sync
from .ocr_guards import (
    detect_crop_edge_ink,
    expand_box_for_edge_ink,
    has_equation_repetition_loop,
    ocr_visual_guards_enabled,
)
from .table_retry import _extract_normalized_numbers, join_char_records_geometrically
from .text.icon_fonts import extract_char_font_name, is_proprietary_symbol_font_name
from .text.native import DISALLOWED_CONTROL_CHAR_RE

_INDEX_PATTERN = r"\\\}\s*_\s*\{\s*[A-Za-z]\s*=\s*([0-9]+)\s*\}\s*\^\s*\{\s*"
_BROKEN_LIMIT_RE = re.compile(_INDEX_PATTERN + r"(=\s*([0-9]+))\s*\}")
_VALID_LIMIT_RE = re.compile(_INDEX_PATTERN + r"([0-9])\s*\}")
_OPERATOR_CALL_RE = re.compile(r"\\(?:operatorname|mathrm)\{([A-Za-z]+)\}(?=\s*\()")
_LEFT_RE = re.compile(r"(?<!\\)(?:\\\\)*\\left\b")
_RIGHT_RE = re.compile(r"(?<!\\)(?:\\\\)*\\right\b")
_EMPTY_MACRO_RE = re.compile(r"\\(?:mathcal|mathrm|text|operatorname)\{\s*\}")
_UNESCAPED_DOLLAR_RE = re.compile(r"(?<!\\)(?:\\\\)*\$")
_BEGIN_ENV_RE = re.compile(r"\\begin\{([^}]+)\}")
_END_ENV_RE = re.compile(r"\\end\{([^}]+)\}")
_CUSTOM_MATH_FONT_RE = re.compile(
    r"(?:^|[\+\-])(?:cmmi|cmsy|cmex|msam|msbm|mtex|mtextra|symbol|euclid|math\d|mathematicalpi)",
    re.IGNORECASE,
)


def _equation_retry_enabled() -> bool:
    """判断行间公式 400-DPI 重试开关（MINERU_HYBRID_EQUATION_RETRY）是否启用。"""
    raw = os.getenv("MINERU_HYBRID_EQUATION_RETRY")
    if raw is None:
        return True
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def equation_oracle_v2_enabled() -> bool:
    """判断是否显式启用 W6-1 公式预言机 v2 开关（MINERU_EQUATION_ORACLE_V2）。"""
    raw = os.getenv("MINERU_EQUATION_ORACLE_V2")
    if raw is None or not raw.strip():
        return False
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _balanced_braces_tex(latex: str) -> bool:
    """检查 TeX 字符串中的非转义花括号是否严格成对平衡。"""
    depth = 0
    escaped = False
    for ch in latex:
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def equation_structural_defect(latex: str) -> str | None:
    """检查行间或行内公式的 LaTeX 完整性，存在缺陷时返回缺陷名称。"""
    if not latex or not latex.strip():
        return "empty"
    if not _balanced_braces_tex(latex):
        return "unbalanced_braces"
    if len(_LEFT_RE.findall(latex)) != len(_RIGHT_RE.findall(latex)):
        return "unmatched_left_right"
    if _EMPTY_MACRO_RE.search(latex) is not None:
        return "empty_macro"
    if _UNESCAPED_DOLLAR_RE.search(latex) is not None:
        return "unescaped_dollar"
    if Counter(_BEGIN_ENV_RE.findall(latex)) != Counter(_END_ENV_RE.findall(latex)):
        return "mismatched_env"
    if has_equation_repetition_loop(latex):
        return "repetition_loop"
    return None


def _join_chars_geometrically(chars: Sequence[dict[str, Any]]) -> str:
    """按几何行与间距规则拼接可见原生字符记录。"""
    return join_char_records_geometrically(chars)


def extract_clean_native_equation_invariants(chars: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """提取干净的原生符号数字不变量；字体或字形不可信时返回 None 以弃权。"""
    visible: list[dict[str, Any]] = []
    for ch_info in chars:
        if ch_info.get("text_render_mode") in (3, 7) or ch_info.get("text_is_visible") is False:
            continue
        ch = str(ch_info.get("char") or "")
        if not ch:
            continue
        if ch_info.get("is_generated"):
            return None
        for c in ch:
            if 0xE000 <= ord(c) <= 0xF8FF or c == "\ufffd" or DISALLOWED_CONTROL_CHAR_RE.search(c) is not None:
                return None
        font = extract_char_font_name(ch_info)
        if font and (is_proprietary_symbol_font_name(font) or _CUSTOM_MATH_FONT_RE.search(font) is not None):
            return None
        visible.append(ch_info)
    if not visible:
        return None
    joined = _join_chars_geometrically(visible)
    if not joined:
        return None
    nums = _extract_normalized_numbers(joined)
    neg_nums = sum(v for k, v in nums.items() if k.startswith("-"))
    return {"text": joined, "nums": nums, "neg_nums": neg_nums}


def should_accept_equation_oracle_retry(
    old_latex: str,
    new_latex: str,
    invariants: dict[str, Any] | None,
) -> bool:
    """仅当公式有效性或守恒性严格改善时接受 400-DPI 重试结果。"""
    if not new_latex.strip() or new_latex == old_latex:
        return False
    if equation_structural_defect(new_latex) is not None:
        return False
    old_matched = 0
    old_neg_matched = 0
    new_matched = 0
    new_neg_matched = 0
    if invariants is not None:
        nat_nums: Counter[str] = invariants["nums"]
        old_m = nat_nums & _extract_normalized_numbers(old_latex)
        new_m = nat_nums & _extract_normalized_numbers(new_latex)
        old_matched = sum(old_m.values())
        old_neg_matched = sum(v for k, v in old_m.items() if k.startswith("-"))
        new_matched = sum(new_m.values())
        new_neg_matched = sum(v for k, v in new_m.items() if k.startswith("-"))
    if equation_structural_defect(old_latex) is not None:
        if invariants is not None and (new_matched < old_matched or new_neg_matched < old_neg_matched):
            return False
        return True
    return invariants is not None and new_matched > old_matched and new_neg_matched >= old_neg_matched


def is_suspicious_equation_limit(text: str) -> bool:
    """检测行间公式上限中是否存在重复等号标记。"""
    hits = list(_BROKEN_LIMIT_RE.finditer(text))
    return len(hits) == 1 and hits[0][1] == hits[0][3] and text.count(r"\}") == 1


def apply_corrected_equation_limit(original: str, second: str, digit: str) -> str:
    """仅在原生证据独立确认时接受单个上标数字修复。"""
    bad = _BROKEN_LIMIT_RE.search(original)
    good = _VALID_LIMIT_RE.search(second)
    if not is_suspicious_equation_limit(original) or not bad or not good or good[2] != digit:
        return original
    candidate = original[: bad.start(2)] + digit + original[bad.end(2) :]
    if _OPERATOR_CALL_RE.sub(r"\\operatorname{\1}", candidate) != _OPERATOR_CALL_RE.sub(r"\\operatorname{\1}", second):
        return original
    return candidate


def _visible_chars_in_box(chars: list[dict[str, Any]], box: tuple[float, float, float, float]) -> list[dict[str, Any]]:
    """收集指定归一化边界框内的可见原生 PDF 字符。"""
    left, top, right, bottom = box
    visible: list[dict[str, Any]] = []
    for c in chars:
        x, y, r, b = (float(v) for v in c["bbox"])
        if not (left <= (x + r) / 2.0 <= right and top <= (y + b) / 2.0 <= bottom) or not str(c["char"]).strip():
            continue
        if c.get("text_render_mode") in (3, 7) or c.get("text_is_visible") is False:
            continue
        visible.append(c)
    return visible


def extract_native_upper_digit(chars: list[dict[str, Any]]) -> str | None:
    """提取紧邻闭合分隔符上方的唯一未旋转原生上标数字。"""
    if any(c.get("rotation") or c.get("writing_angle") or not c.get("origin") for c in chars):
        return None
    braces = [c for c in chars if c.get("char") == "}"]
    if len(braces) != 1:
        return None
    brace = braces[0]
    end = float(brace["bbox"][2])
    baseline = float(brace["origin"][1])
    height = float(brace["bbox"][3]) - float(brace["bbox"][1])
    if height <= 0:
        return None
    raised = [
        c
        for c in chars
        if end - 0.1 * height <= float(c["origin"][0]) <= end + 1.4 * height
        and 0.2 * height <= baseline - float(c["origin"][1]) <= height
    ]
    if len(raised) != 1 or not re.fullmatch("[0-9]", str(raised[0].get("char") or "")):
        return None
    digit = raised[0]
    if abs(float(digit["origin"][0]) - end) > 0.25 * height or digit.get("is_generated"):
        return None
    return str(digit["char"])


def _has_suspicious_equation(batch_out: Sequence[Sequence[dict[str, Any]]]) -> bool:
    """判断批处理页面结果中是否存在可疑公式块。"""
    v2 = equation_oracle_v2_enabled()
    return any(
        b.get("type") == "equation" and (v2 or is_suspicious_equation_limit(str(b.get("content") or "")))
        for group in batch_out
        for b in group
    )


def _prepare_retry_crop(
    document: Any,
    page_idx: int,
    block: dict[str, Any],
    base_size: tuple[int, int],
    *,
    cached_chars: list[dict[str, Any]] | None = None,
) -> tuple[Any, str, Any] | None:
    """按高分辨率渲染公式块重试裁剪图像。"""
    content = str(block.get("content") or "")
    box = block.get("bbox")
    if block.get("type") != "equation" or not content:
        return None
    v2 = equation_oracle_v2_enabled()
    if not v2 and not is_suspicious_equation_limit(content):
        return None
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    page = document[page_idx]
    if page.rotation or block.get("angle") or not all(0.0 <= float(v) <= 1.0 for v in box):
        return None
    width, height = page.size
    absolute = (float(box[0]) * width, float(box[1]) * height, float(box[2]) * width, float(box[3]) * height)
    source_chars = cached_chars if cached_chars is not None else page.get_chars()
    visible_chars = _visible_chars_in_box(source_chars, absolute)
    mode = "limit"
    payload: Any = None
    if is_suspicious_equation_limit(content):
        digit = extract_native_upper_digit(visible_chars)
        if digit:
            payload = digit
    if payload is None:
        if not v2:
            return None
        invariants = extract_clean_native_equation_invariants(visible_chars)
        defect = equation_structural_defect(content)
        numeric_mismatch = False
        if invariants is not None:
            nat_total = sum(invariants["nums"].values())
            if nat_total >= 2:
                matched = sum((invariants["nums"] & _extract_normalized_numbers(content)).values())
                numeric_mismatch = matched < nat_total
        if defect is not None:
            mode = "oracle"
            payload = (f"structural:{defect}", invariants)
        elif numeric_mismatch:
            mode = "oracle"
            payload = ("numeric_mismatch", invariants)
        else:
            return None
    if width <= 0 or height <= 0 or max(base_size) >= 2500:
        return None
    base_scale_x = base_size[0] / width
    base_scale_y = base_size[1] / height
    if base_scale_x <= 0 or base_scale_y <= 0 or abs(base_scale_x - base_scale_y) > 0.02 * max(base_scale_x, base_scale_y):
        return None
    target_scale = min(base_scale_x * 2.0, 5000.0 / max(width, height))
    if target_scale <= base_scale_x * 1.1:
        return None
    with document.render_page(page_idx, scale=target_scale).pil_image as high:
        hw, hh = high.size
        if hw <= base_size[0] or hh <= base_size[1]:
            return None
        pixels = (
            max(0, min(hw, round(float(box[0]) * hw))),
            max(0, min(hh, round(float(box[1]) * hh))),
            max(0, min(hw, round(float(box[2]) * hw))),
            max(0, min(hh, round(float(box[3]) * hh))),
        )
        if pixels[2] <= pixels[0] or pixels[3] <= pixels[1]:
            return None
        return high.crop(pixels), mode, payload


def _has_ocr_equation_defect(batch_out: Sequence[Sequence[dict[str, Any]]]) -> bool:
    """检测 OCR 模式下公式块的纯视觉或结构性缺陷。"""
    return any(
        b.get("type") == "equation" and equation_structural_defect(str(b.get("content") or "")) is not None
        for group in batch_out
        for b in group
    )


def _prepare_ocr_equation_guard_crop(
    document: Any,
    page_idx: int,
    block: dict[str, Any],
    base_image: Any,
) -> tuple[Any, str] | None:
    """为 OCR 模式存在结构缺陷的公式裁取高分辨率且补齐截断边缘的图像。"""
    content = str(block.get("content") or "")
    box = block.get("bbox")
    if block.get("type") != "equation":
        return None
    defect = equation_structural_defect(content)
    if defect is None or not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    norm = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
    if not all(0.0 <= v <= 1.0 for v in norm) or norm[2] <= norm[0] or norm[3] <= norm[1]:
        return None
    page = document[page_idx]
    width, height = page.size
    if width <= 0 or height <= 0:
        return None
    bw, bh = base_image.size
    bpix = (
        max(0, min(bw, round(norm[0] * bw))),
        max(0, min(bh, round(norm[1] * bh))),
        max(0, min(bw, round(norm[2] * bw))),
        max(0, min(bh, round(norm[3] * bh))),
    )
    edges = (False, False, False, False)
    if bpix[2] > bpix[0] and bpix[3] > bpix[1]:
        with base_image.crop(bpix) as bcrop:
            edges = detect_crop_edge_ink(bcrop)
    crop_box = expand_box_for_edge_ink(norm, edges, extra=0.035) if any(edges) else norm
    base_scale = bw / width
    target_scale = min(400.0 / 72.0, 5000.0 / max(width, height))
    if target_scale <= base_scale * 1.1:
        if not any(edges):
            return None
        pixels = (
            max(0, min(bw, round(crop_box[0] * bw))),
            max(0, min(bh, round(crop_box[1] * bh))),
            max(0, min(bw, round(crop_box[2] * bw))),
            max(0, min(bh, round(crop_box[3] * bh))),
        )
        if pixels[2] <= pixels[0] or pixels[3] <= pixels[1]:
            return None
        return base_image.crop(pixels), defect
    with document.render_page(page_idx, scale=target_scale).pil_image as high:
        hw, hh = high.size
        pixels = (
            max(0, min(hw, round(crop_box[0] * hw))),
            max(0, min(hh, round(crop_box[1] * hh))),
            max(0, min(hw, round(crop_box[2] * hw))),
            max(0, min(hh, round(crop_box[3] * hh))),
        )
        if pixels[2] <= pixels[0] or pixels[3] <= pixels[1]:
            return None
        return high.crop(pixels), defect


def retry_suspicious_equation_limits(
    file_bytes: bytes,
    window_start: int,
    page_indices: Sequence[int],
    batch_out: Sequence[Sequence[dict[str, Any]]],
    images_pil_list: Sequence[Any],
    vlm_predictor: Any,
    *,
    parse_mode: Literal["txt", "ocr"] = "txt",
    page_text_geometries: Sequence[Any] | None = None,
) -> int:
    """在原生 PDF 证据或结构缺陷触发时同步重试可疑公式块。"""
    if parse_mode == "ocr":
        if not ocr_visual_guards_enabled() or not _has_ocr_equation_defect(batch_out):
            return 0
        accepted = 0
        document = PDFDocument(file_bytes, render_max_edge=5000)
        try:
            for local_idx, group in zip(page_indices, batch_out, strict=True):
                page_idx = window_start + local_idx
                base_img = images_pil_list[local_idx]
                for block in group:
                    prepared = _prepare_ocr_equation_guard_crop(document, page_idx, block, base_img)
                    if prepared is None:
                        continue
                    crop, defect = prepared
                    try:
                        layout = [[{"type": "equation", "bbox": [0.0, 0.0, 1.0, 1.0]}]]
                        (again,) = vlm_predictor.batch_extract_with_layout(
                            images=[crop], blocks_list=layout, image_analysis=False
                        )
                    finally:
                        crop.close()
                    new_eq = (
                        str(again[0].get("content") or "")
                        if len(again) == 1 and again[0].get("type") == "equation"
                        else ""
                    )
                    ok = bool(new_eq.strip()) and equation_structural_defect(new_eq) is None
                    logger.info("exp.ocr_equation_guard: page_idx={}, reason={}, accepted={}", page_idx, defect, ok)
                    if ok:
                        block["content"] = new_eq
                        accepted += 1
        finally:
            document.close()
        return accepted
    if parse_mode != "txt" or not _equation_retry_enabled() or not _has_suspicious_equation(batch_out):
        return 0
    accepted = 0
    document = PDFDocument(file_bytes, render_max_edge=5000)
    try:
        for local_idx, group in zip(page_indices, batch_out, strict=True):
            page_idx = window_start + local_idx
            base_size = images_pil_list[local_idx].size
            geom = page_text_geometries[local_idx] if page_text_geometries and local_idx < len(page_text_geometries) else None
            cached_chars = getattr(geom, "chars", None) if geom is not None else None
            for block in group:
                prepared = _prepare_retry_crop(document, page_idx, block, base_size, cached_chars=cached_chars)
                if prepared is None:
                    continue
                crop, mode, payload = prepared
                try:
                    layout = [[{"type": "equation", "bbox": [0.0, 0.0, 1.0, 1.0]}]]
                    (again,) = vlm_predictor.batch_extract_with_layout(images=[crop], blocks_list=layout, image_analysis=False)
                finally:
                    crop.close()
                if len(again) == 1 and again[0].get("type") == "equation":
                    old = str(block.get("content") or "")
                    new_eq = str(again[0].get("content") or "")
                    if mode == "limit":
                        updated = apply_corrected_equation_limit(old, new_eq, str(payload))
                        if updated != old:
                            block["content"] = updated
                            accepted += 1
                            logger.debug("hybrid.equation_retry accepted: page_idx={}, digit={}", page_idx, payload)
                    else:
                        reason, invariants = payload
                        ok = should_accept_equation_oracle_retry(old, new_eq, invariants)
                        logger.info(
                            "exp.equation_oracle_v2: page_idx={}, reason={}, accepted={}",
                            page_idx,
                            reason,
                            ok,
                        )
                        if ok:
                            block["content"] = new_eq
                            accepted += 1
    finally:
        document.close()
    return accepted


async def aio_retry_suspicious_equation_limits(
    file_bytes: bytes,
    window_start: int,
    page_indices: Sequence[int],
    batch_out: Sequence[Sequence[dict[str, Any]]],
    images_pil_list: Sequence[Any],
    vlm_predictor: Any,
    *,
    parse_mode: Literal["txt", "ocr"] = "txt",
    page_text_geometries: Sequence[Any] | None = None,
) -> int:
    """在原生 PDF 证据或结构缺陷触发时异步重试可疑公式块。"""
    if parse_mode == "ocr":
        if not ocr_visual_guards_enabled() or not _has_ocr_equation_defect(batch_out):
            return 0
        accepted = 0
        document = await run_sync(PDFDocument, file_bytes, render_max_edge=5000)
        try:
            for local_idx, group in zip(page_indices, batch_out, strict=True):
                page_idx = window_start + local_idx
                base_img = images_pil_list[local_idx]
                for block in group:
                    prepared = await run_sync(
                        lambda doc=document, pi=page_idx, blk=block, bi=base_img: _prepare_ocr_equation_guard_crop(
                            doc, pi, blk, bi
                        )
                    )
                    if prepared is None:
                        continue
                    crop, defect = prepared
                    try:
                        layout = [[{"type": "equation", "bbox": [0.0, 0.0, 1.0, 1.0]}]]
                        (again,) = await vlm_predictor.aio_batch_extract_with_layout(
                            images=[crop], blocks_list=layout, image_analysis=False
                        )
                    finally:
                        crop.close()
                    new_eq = (
                        str(again[0].get("content") or "")
                        if len(again) == 1 and again[0].get("type") == "equation"
                        else ""
                    )
                    ok = bool(new_eq.strip()) and equation_structural_defect(new_eq) is None
                    logger.info("exp.ocr_equation_guard: page_idx={}, reason={}, accepted={}", page_idx, defect, ok)
                    if ok:
                        block["content"] = new_eq
                        accepted += 1
        finally:
            await run_sync(document.close)
        return accepted
    if parse_mode != "txt" or not _equation_retry_enabled() or not _has_suspicious_equation(batch_out):
        return 0
    accepted = 0
    document = await run_sync(PDFDocument, file_bytes, render_max_edge=5000)
    try:
        for local_idx, group in zip(page_indices, batch_out, strict=True):
            page_idx = window_start + local_idx
            base_size = images_pil_list[local_idx].size
            geom = page_text_geometries[local_idx] if page_text_geometries and local_idx < len(page_text_geometries) else None
            cached_chars = getattr(geom, "chars", None) if geom is not None else None
            for block in group:
                prepared = await run_sync(
                    lambda doc=document, pi=page_idx, blk=block, bs=base_size, cc=cached_chars: _prepare_retry_crop(
                        doc, pi, blk, bs, cached_chars=cc
                    )
                )
                if prepared is None:
                    continue
                crop, mode, payload = prepared
                try:
                    layout = [[{"type": "equation", "bbox": [0.0, 0.0, 1.0, 1.0]}]]
                    (again,) = await vlm_predictor.aio_batch_extract_with_layout(
                        images=[crop], blocks_list=layout, image_analysis=False
                    )
                finally:
                    crop.close()
                if len(again) == 1 and again[0].get("type") == "equation":
                    old = str(block.get("content") or "")
                    new_eq = str(again[0].get("content") or "")
                    if mode == "limit":
                        updated = apply_corrected_equation_limit(old, new_eq, str(payload))
                        if updated != old:
                            block["content"] = updated
                            accepted += 1
                            logger.debug("hybrid.equation_retry accepted: page_idx={}, digit={}", page_idx, payload)
                    else:
                        reason, invariants = payload
                        ok = should_accept_equation_oracle_retry(old, new_eq, invariants)
                        logger.info(
                            "exp.equation_oracle_v2: page_idx={}, reason={}, accepted={}",
                            page_idx,
                            reason,
                            ok,
                        )
                        if ok:
                            block["content"] = new_eq
                            accepted += 1
    finally:
        await run_sync(document.close)
    return accepted


__all__ = [
    "aio_retry_suspicious_equation_limits",
    "apply_corrected_equation_limit",
    "equation_oracle_v2_enabled",
    "equation_structural_defect",
    "extract_clean_native_equation_invariants",
    "extract_native_upper_digit",
    "is_suspicious_equation_limit",
    "retry_suspicious_equation_limits",
    "should_accept_equation_oracle_retry",
]
