# Copyright (c) Opendatalab. All rights reserved.
"""Opt-in general native-as-detector inline math discovery (Experiment W6-4; default OFF)."""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from typing import Any

from .icon_fonts import (
    _SYMBOL_RESCUE_ACTIVE_BLOCK_TYPES,
    _SYMBOL_RESCUE_EXCLUDED_BLOCK_TYPES,
    _SYMBOL_RESCUE_FORMULA_LABELS,
    _box_intersects,
    _char_attr,
    _expand_symbol_context_box,
    _point_in_box,
    _raw_box_tuple,
    extract_char_font_name,
)

_UNAMBIGUOUS_MATH_OPS: frozenset[str] = frozenset("∈∉⊆⊇⊂⊃∪∩∀∃∑∏∫∇∂⊕⊗⟨⟩∥")
_NORM_BAR_CHARS: frozenset[str] = frozenset("|‖")
_TEX_MATH_FONT_RE = re.compile(
    r"(?:^|[\+\-])(?:cmmi|cmsy|cmex|msam|msbm|mtex|mtextra|euclidmath)",
    re.IGNORECASE,
)


def native_math_detector_enabled() -> bool:
    """判断是否显式启用 W6-4 原生数学检测开关（MINERU_NATIVE_MATH_DETECTOR）。"""
    raw = os.getenv("MINERU_NATIVE_MATH_DETECTOR")
    if raw is None or not raw.strip():
        return False
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _is_math_unicode_or_op(ch: str) -> bool:
    """判断字符是否属于数学字母符号区或常见数学运算符。"""
    return ch in _UNAMBIGUOUS_MATH_OPS or (0x1D400 <= ord(ch) <= 0x1D7FF)


def _is_tex_math_font(font_name: str) -> bool:
    """判断字体名称是否属于典型的 TeX 数学字体。"""
    return bool(font_name and _TEX_MATH_FONT_RE.search(font_name))


def _is_greek_letter(ch: str) -> bool:
    """判断字符是否为希腊字母。"""
    return 0x0370 <= ord(ch) <= 0x03FF and ch.isalpha()


def _has_pure_greek_word_only(line: list[tuple[float, float, float, float, str, str]], idx: int) -> bool:
    """排除仅由普通希腊文单词构成的非公式片段。"""
    left = idx
    while left > 0 and _is_greek_letter(line[left - 1][4]):
        left -= 1
    right = idx
    while right + 1 < len(line) and _is_greek_letter(line[right + 1][4]):
        right += 1
    if right - left + 1 < 2:
        return False
    return not any(_is_math_unicode_or_op(line[k][4]) for k in range(left, right + 1))


def _has_script_offset(
    base_item: tuple[float, float, float, float, str, str],
    cand_item: tuple[float, float, float, float, str, str],
) -> bool:
    """检测行内字符相对于基线是否存在明显上下标偏移。"""
    base_h = max(4.0, base_item[3] - base_item[1])
    base_cy = (base_item[1] + base_item[3]) / 2.0
    cand_h = max(1.0, cand_item[3] - cand_item[1])
    cand_cy = (cand_item[1] + cand_item[3]) / 2.0
    return abs(cand_cy - base_cy) >= 0.15 * base_h or cand_h <= 0.82 * base_h


def _find_line_hit_indices(line: list[tuple[float, float, float, float, str, str]]) -> set[int]:
    """返回单行中命中数学特征的字符索引列表。"""
    hits: set[int] = set()
    n = len(line)
    # Cue 1: Unambiguous mathematical alphanumeric Unicode or unambiguous set/calculus/quantifier operators.
    for i, (_x0, _y0, _x1, _y1, ch, _font) in enumerate(line):
        if _is_math_unicode_or_op(ch):
            hits.add(i)

    # Cue 2: Norm/bar pairs |...| or ‖...‖ accompanied by a subscript/superscript char inside or right after.
    for i, item_i in enumerate(line):
        if item_i[4] not in _NORM_BAR_CHARS:
            continue
        for j in range(i + 2, min(n, i + 13)):
            if line[j][4] != item_i[4]:
                continue
            inner_or_after = list(range(i + 1, j))
            if j + 1 < n and not line[j + 1][4].isspace():
                inner_or_after.append(j + 1)
            if j + 2 < n and not line[j + 1][4].isspace() and not line[j + 2][4].isspace():
                inner_or_after.append(j + 2)
            if any(line[k][4].isalnum() and _has_script_offset(item_i, line[k]) for k in inner_or_after):
                hits.update(range(i, j + 1))
                break

    # Cue 3: TeX/Math font runs paired with an adjacent TeX math char, math operator, or script offset.
    for i, item_i in enumerate(line):
        if item_i[4].isspace() or not _is_tex_math_font(item_i[5]):
            continue
        if _has_pure_greek_word_only(line, i):
            continue
        neighbors = [k for k in (i - 1, i + 1) if 0 <= k < n and not line[k][4].isspace()]
        paired = any(
            _is_tex_math_font(line[k][5]) or _is_math_unicode_or_op(line[k][4]) or _has_script_offset(item_i, line[k])
            for k in neighbors
        )
        if paired:
            hits.add(i)
    return hits


def collect_uncovered_native_math_formula_items(
    page_chars: Sequence[Any],
    page_size: tuple[float, float],
    image_size: tuple[int, int],
    page_blocks: Sequence[dict[str, Any]],
    existing_layout_items: Sequence[dict[str, Any]],
    *,
    ignore_env_flag: bool = False,
) -> list[dict[str, Any]]:
    """从原生 PDF 字符与字体中发现未被 MFD 覆盖的高精度行内公式候选。"""
    if not ignore_env_flag and not native_math_detector_enabled():
        return []
    pw, ph = float(page_size[0]), float(page_size[1])
    iw, ih = int(image_size[0]), int(image_size[1])
    if pw <= 0 or ph <= 0 or iw <= 0 or ih <= 0 or not page_chars:
        return []
    sx, sy = iw / pw, ih / ph

    excluded_boxes: list[tuple[float, float, float, float]] = []
    for item in existing_layout_items:
        label = str(item.get("label") or item.get("type") or "")
        if label not in _SYMBOL_RESCUE_FORMULA_LABELS:
            continue
        box = _raw_box_tuple(item.get("bbox"))
        if box is not None:
            excluded_boxes.append((box[0] / sx, box[1] / sy, box[2] / sx, box[3] / sy))

    active_parents: list[tuple[int, tuple[float, float, float, float]]] = []
    for b_idx, blk in enumerate(page_blocks):
        btype = str(blk.get("type") or "")
        box = _raw_box_tuple(blk.get("bbox"))
        if box is None:
            continue
        pdf_box = (box[0] * pw, box[1] * ph, box[2] * pw, box[3] * ph)
        if btype in _SYMBOL_RESCUE_EXCLUDED_BLOCK_TYPES:
            excluded_boxes.append(pdf_box)
        elif btype in _SYMBOL_RESCUE_ACTIVE_BLOCK_TYPES:
            active_parents.append((b_idx, pdf_box))

    if not active_parents:
        return []

    by_parent: dict[int, list[tuple[float, float, float, float, str, str]]] = {}
    for ch_info in page_chars:
        rm = _char_attr(ch_info, "text_render_mode")
        if rm in (3, 7) or _char_attr(ch_info, "text_is_visible") is False:
            continue
        box = _raw_box_tuple(_char_attr(ch_info, "bbox"))
        if box is None:
            continue
        ch = str(_char_attr(ch_info, "char", "") or "")
        if not ch or ch in ("\r", "\n"):
            continue
        cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
        if any(_point_in_box(cx, cy, ebox) for ebox in excluded_boxes):
            continue
        parent_match = next(((bi, pbox) for bi, pbox in active_parents if _point_in_box(cx, cy, pbox)), None)
        if parent_match is None:
            continue
        p_idx, _pbox = parent_match
        font_name = extract_char_font_name(ch_info)
        by_parent.setdefault(p_idx, []).append((box[0], box[1], box[2], box[3], ch, font_name))

    out_items: list[dict[str, Any]] = []
    parent_map = dict(active_parents)
    for p_idx, chars in by_parent.items():
        pbox = parent_map[p_idx]
        chars.sort(key=lambda item: (item[3], item[0]))
        lines: list[list[tuple[float, float, float, float, str, str]]] = []
        line_stats: list[tuple[float, float]] = []
        for item in chars:
            cy = (item[1] + item[3]) / 2.0
            h = max(4.0, item[3] - item[1])
            if lines:
                line_cy, line_h = line_stats[-1]
                if abs(cy - line_cy) <= 0.48 * max(4.0, min(h, line_h)):
                    lines[-1].append(item)
                    n_l = len(lines[-1])
                    line_stats[-1] = (((line_cy * (n_l - 1)) + cy) / n_l, max(line_h, h))
                    continue
            lines.append([item])
            line_stats.append((cy, h))

        raw_boxes: list[tuple[float, float, float, float]] = []
        for line in lines:
            line.sort(key=lambda item: item[0])
            hit_indices = _find_line_hit_indices(line)
            if not hit_indices:
                continue
            simple_line = [(it[0], it[1], it[2], it[3], it[4]) for it in line]
            for hit_idx in sorted(hit_indices):
                hx0, hy0, hx1, hy1, _hch, _hf = line[hit_idx]
                hcx, hcy = (hx0 + hx1) / 2.0, (hy0 + hy1) / 2.0
                clipped = _expand_symbol_context_box(hit_idx, simple_line, pbox, max_half_span=36.0)
                valid = True
                for ebox in excluded_boxes:
                    if _box_intersects(clipped, ebox):
                        if _point_in_box(hcx, hcy, ebox):
                            valid = False
                            break
                        if ebox[2] <= hcx:
                            clipped = (max(clipped[0], ebox[2] + 0.5), clipped[1], clipped[2], clipped[3])
                        elif ebox[0] >= hcx:
                            clipped = (clipped[0], clipped[1], min(clipped[2], ebox[0] - 0.5), clipped[3])
                if valid and clipped[2] > clipped[0] + 1.0 and clipped[3] > clipped[1] + 1.0:
                    raw_boxes.append(clipped)

        raw_boxes.sort(key=lambda b: (round(b[1] / 6.0), b[0]))
        merged: list[tuple[float, float, float, float]] = []
        for box in raw_boxes:
            if merged:
                prev = merged[-1]
                prev_cy = (prev[1] + prev[3]) / 2.0
                cur_cy = (box[1] + box[3]) / 2.0
                ref_h = max(4.0, prev[3] - prev[1], box[3] - box[1])
                cand_w = max(prev[2], box[2]) - min(prev[0], box[0])
                if abs(prev_cy - cur_cy) <= 0.65 * ref_h and box[0] <= prev[2] + 10.0 and cand_w <= 240.0:
                    merged[-1] = (
                        min(prev[0], box[0]),
                        min(prev[1], box[1]),
                        max(prev[2], box[2]),
                        max(prev[3], box[3]),
                    )
                    continue
            merged.append(box)
        for mx0, my0, mx1, my1 in merged:
            px0 = max(0.0, min(float(iw), mx0 * sx))
            py0 = max(0.0, min(float(ih), my0 * sy))
            px1 = max(0.0, min(float(iw), mx1 * sx))
            py1 = max(0.0, min(float(ih), my1 * sy))
            if px1 > px0 + 1.0 and py1 > py0 + 1.0:
                out_items.append(
                    {
                        "label": "inline_formula",
                        "bbox": [px0, py0, px1, py1],
                        "score": 1.0,
                        "_synthetic_native_math": True,
                    }
                )
    return out_items


__all__ = [
    "collect_uncovered_native_math_formula_items",
    "native_math_detector_enabled",
]
