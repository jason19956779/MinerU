# Copyright (c) Opendatalab. All rights reserved.
"""Deterministic decoding of PDF icon/symbol fonts via /Encoding /Differences and RGB ink color."""

from __future__ import annotations

import colorsys
import io
import os
import re
import unicodedata
from collections.abc import Sequence
from typing import Any

import numpy as np
from loguru import logger

from .....types import RAW_CAPTION, BlockType

_ICON_FONT_TOKENS: tuple[str, ...] = (
    "fontawesome",
    "wingding",
    "webding",
    "marvosym",
    "pifont",
    "zapf",
    "dingbat",
)
_ALLOWED_ICON_ASCII: frozenset[str] = frozenset("-+/*?~|()[]")
_SUBSET_PREFIX_RE = re.compile(r"^[A-Z]{6}\+")
PROPRIETARY_SYMBOL_FONT_RE = re.compile(
    r"^(?:[A-Z]{6}\+)?(?:AdvMPi|AdvEls-ent|AdvPi\d|AdvPSMP|AdvPSSym)",
    re.IGNORECASE,
)
_SYMBOL_RESCUE_ACTIVE_BLOCK_TYPES: frozenset[str] = frozenset(
    {
        BlockType.TEXT,
        BlockType.PARAGRAPH_TITLE,
        BlockType.DOC_TITLE,
        RAW_CAPTION,
        BlockType.PAGE_FOOTNOTE,
        BlockType.REF_TEXT,
        BlockType.LIST,
    }
)
_SYMBOL_RESCUE_EXCLUDED_BLOCK_TYPES: frozenset[str] = frozenset(
    {
        BlockType.TABLE,
        BlockType.IMAGE,
        BlockType.CHART,
        BlockType.EQUATION,
        BlockType.HEADER,
        BlockType.FOOTER,
        BlockType.PAGE_NUMBER,
    }
)
_SYMBOL_RESCUE_FORMULA_LABELS: frozenset[str] = frozenset({"inline_formula", "display_formula", "formula_number"})
# Standard prose typographic punctuation already decoded cleanly to Unicode should not trigger formula rescue.
_SYMBOL_RESCUE_PROSE_PUNCT: frozenset[str] = frozenset("\u2026\u2014\u2018\u2019\u201c\u201d")

_GLYPH_NAME_TO_TEXT: dict[str, str] = {
    "robot": "[robot]",
    "user": "[user]",
    "users": "[users]",
    "check": "✓",
    "check-circle": "✓",
    "check-square": "✓",
    "times": "✗",
    "times-circle": "✗",
    "question": "?",
    "question-circle": "?",
    "star": "★",
    "circle": "●",
    "square": "■",
    "thumbs-up": "[thumbs-up]",
    "thumbs-down": "[thumbs-down]",
    "exclamation": "!",
    "exclamation-triangle": "[warning]",
    "ban": "⊘",
    "minus": "−",
    "plus": "+",
}
_UNICODE_EMOJI_TO_TOKEN: dict[str, str] = {
    "\U0001f916": "[robot]",
    "\U0001f464": "[user]",
    "\U0001f465": "[users]",
    "\U0001f44d": "[thumbs-up]",
    "\U0001f44e": "[thumbs-down]",
    "\u2705": "[check]",
    "\u274c": "[cross]",
    "\u26a0": "[warning]",
}


def _char_attr(char_info: Any, name: str, default: Any = None) -> Any:
    """从字典或对象格式的字符记录中读取字段值。"""
    if isinstance(char_info, dict):
        return char_info.get(name, default)
    return getattr(char_info, name, default)


def _normalize_base_font_name(raw_name: str) -> str:
    """去除前导斜杠与六位子集前缀并返回小写字体名。"""
    cleaned = raw_name.strip().lstrip("/")
    cleaned = _SUBSET_PREFIX_RE.sub("", cleaned)
    return cleaned.lower()


def extract_char_font_name(char_info: Any) -> str:
    """返回字符记录中的小写字体名称。"""
    font = _char_attr(char_info, "font")
    if isinstance(font, dict):
        name = str(font.get("name") or "")
        if name:
            return name.lower()
    elif font is not None:
        name = str(getattr(font, "name", "") or "")
        if name:
            return name.lower()
    return str(_char_attr(char_info, "font_name", "") or "").lower()


def is_corrupted_icon_font_char(char_info: Any) -> bool:
    """判断可见字符是否为映射受损的图标字体字符。"""
    render_mode = _char_attr(char_info, "text_render_mode")
    if render_mode in (3, 7) or _char_attr(char_info, "text_is_visible") is False:
        return False
    font_name = extract_char_font_name(char_info)
    if not font_name or not any(tok in font_name for tok in _ICON_FONT_TOKENS):
        return False
    ch = str(_char_attr(char_info, "char", "") or "")
    return (
        ch == "\xa0"
        or ch.isalpha()
        or (len(ch) == 1 and ord(ch) <= 0x00FF and not ch.isspace() and ch not in _ALLOWED_ICON_ASCII)
    )


def extract_page_icon_font_differences(pdf_bytes: bytes, page_idx: int) -> dict[tuple[str, int], str]:
    """解析单页 PDF 中图标字体的 /Encoding /Differences 映射。"""
    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(pdf_bytes))
        if page_idx < 0 or page_idx >= len(reader.pages):
            return {}
        resources = reader.pages[page_idx].get("/Resources")
        if resources is None:
            return {}
        fonts = resources.get_object().get("/Font")
        if fonts is None:
            return {}
        mapping: dict[tuple[str, int], str] = {}
        for fref in fonts.get_object().values():
            fobj = fref.get_object()
            base_font = _normalize_base_font_name(str(fobj.get("/BaseFont") or ""))
            if not base_font or not any(tok in base_font for tok in _ICON_FONT_TOKENS):
                continue
            enc = fobj.get("/Encoding")
            if enc is None:
                continue
            enc_obj = enc.get_object()
            if not hasattr(enc_obj, "get"):
                continue
            diffs = enc_obj.get("/Differences")
            if diffs is None:
                continue
            code = 0
            for entry in diffs.get_object():
                if isinstance(entry, int):
                    code = entry
                else:
                    glyph_name = str(entry).lstrip("/").strip()
                    if glyph_name:
                        mapping[(base_font, code)] = glyph_name
                    code += 1
        return mapping
    except Exception as exc:
        logger.debug(f"Failed to parse icon font /Encoding /Differences on page {page_idx}: {exc}")
        return {}


def classify_rgb_color_name(rgb: tuple[int, int, int]) -> str:
    """将 RGB 墨迹颜色映射为规范化颜色名称。"""
    r, g, b = (max(0, min(255, int(v))) for v in rgb)
    h, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
    if v < 0.20:
        return "black"
    if s < 0.20:
        return "gray"
    deg = h * 360.0
    if deg < 12.0 or deg >= 340.0:
        return "red"
    if deg < 42.0:
        return "orange"
    if deg < 70.0:
        return "yellow"
    if deg < 165.0:
        return "green"
    if deg < 260.0:
        return "blue"
    return "purple"


def _sample_char_ink_color(char_info: Any, np_image: np.ndarray | None, render_scale: float) -> str:
    """在渲染页图中采样字符框内非白像素的中位墨迹颜色。"""
    if np_image is None or render_scale <= 0 or np_image.ndim != 3 or np_image.shape[2] < 3:
        return "black"
    raw_box = _char_attr(char_info, "bbox")
    if hasattr(raw_box, "bbox"):
        raw_box = raw_box.bbox
    if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
        return "black"
    x0, y0, x1, y1 = (float(v) for v in raw_box)
    img_h, img_w = np_image.shape[:2]
    ix0 = max(0, int(x0 * render_scale))
    iy0 = max(0, int(y0 * render_scale))
    ix1 = min(img_w, int(x1 * render_scale) + 1)
    iy1 = min(img_h, int(y1 * render_scale) + 1)
    if ix1 <= ix0 or iy1 <= iy0:
        return "black"
    patch = np_image[iy0:iy1, ix0:ix1, :3]
    mask = (patch[:, :, 0] < 230) | (patch[:, :, 1] < 230) | (patch[:, :, 2] < 230)
    if not bool(mask.any()):
        return "black"
    med = np.median(patch[mask], axis=0)
    return classify_rgb_color_name((int(med[0]), int(med[1]), int(med[2])))


def transcribe_emojis_to_plain_text(text: str) -> str:
    """将象形 Unicode 表情符号确定性地转写为纯文本方括号标记。"""
    if not text or not any(ord(ch) >= 0x2600 for ch in text):
        return text
    out: list[str] = []
    idx = 0
    length = len(text)
    while idx < length:
        ch = text[idx]
        code = ord(ch)
        token = _UNICODE_EMOJI_TO_TOKEN.get(ch)
        if token is None and 0x1F300 <= code <= 0x1FAFF:
            name = unicodedata.name(ch, "")
            slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
            token = f"[{slug}]" if slug else f"[u+{code:x}]"
        if token is not None:
            out.append(token)
            if idx + 1 < length and text[idx + 1] == "\ufe0f":
                idx += 2
            else:
                idx += 1
        else:
            out.append(ch)
            idx += 1
    return "".join(out)


def _glyph_name_to_symbol(glyph_name: str) -> str:
    """将字形名称映射为可读符号或方括号占位文本。"""
    key = glyph_name.strip().lower()
    if key in _GLYPH_NAME_TO_TEXT:
        return _GLYPH_NAME_TO_TEXT[key]
    return f"[{glyph_name}]"


def build_page_icon_font_replacements(
    chars: Sequence[Any],
    pdf_bytes: bytes | None,
    page_idx: int,
    np_image: np.ndarray | None,
    render_scale: float,
) -> dict[int, str]:
    """构建单页可通过 /Encoding /Differences 解码的图标字符替换映射。"""
    if not pdf_bytes or not chars:
        return {}
    corrupted = [c for c in chars if is_corrupted_icon_font_char(c)]
    if not corrupted:
        return {}
    differences = extract_page_icon_font_differences(pdf_bytes, page_idx)
    if not differences:
        return {}

    resolved: list[tuple[int, str, str]] = []
    chromatic_by_glyph: dict[str, set[str]] = {}
    for fallback_idx, char_info in enumerate(corrupted):
        raw_code = _char_attr(char_info, "raw_code")
        if not isinstance(raw_code, int):
            continue
        base_font = _normalize_base_font_name(extract_char_font_name(char_info))
        glyph_name = differences.get((base_font, raw_code))
        if not glyph_name:
            continue
        raw_cidx = _char_attr(char_info, "char_idx")
        cidx = int(raw_cidx) if isinstance(raw_cidx, int) else fallback_idx
        color_name = _sample_char_ink_color(char_info, np_image, render_scale)
        resolved.append((cidx, glyph_name, color_name))
        if color_name not in {"black", "gray"}:
            chromatic_by_glyph.setdefault(glyph_name, set()).add(color_name)

    if not resolved:
        return {}

    replacements: dict[int, str] = {}
    for cidx, glyph_name, color_name in resolved:
        symbol = _glyph_name_to_symbol(glyph_name)
        if len(chromatic_by_glyph.get(glyph_name, ())) >= 2:
            if symbol.startswith("[") and symbol.endswith("]") and len(symbol) > 2:
                replacements[cidx] = f"[{symbol[1:-1]}:{color_name}]"
            else:
                replacements[cidx] = f"{symbol} ({color_name})"
        else:
            replacements[cidx] = symbol
    return replacements


def apply_icon_replacements_to_chars(
    chars: Sequence[Any],
    replacements: dict[int, str],
    *,
    single_char_sentinels: bool = False,
) -> tuple[list[Any], dict[str, str]]:
    """返回应用图标解码文本或单字符哨兵后的浅拷贝字符列表。"""
    if not replacements:
        return list(chars), {}

    sentinel_map: dict[str, str] = {}
    text_to_sentinel: dict[str, str] = {}
    if single_char_sentinels:
        existing_chars = {str(_char_attr(c, "char", "") or "") for c in chars}
        next_code = 0x2776
        for text in dict.fromkeys(replacements.values()):
            while chr(next_code) in existing_chars or chr(next_code) in sentinel_map:
                next_code += 1
            sentinel = chr(next_code)
            next_code += 1
            sentinel_map[sentinel] = text
            text_to_sentinel[text] = sentinel

    patched: list[Any] = []
    for fallback_idx, char_info in enumerate(chars):
        raw_cidx = _char_attr(char_info, "char_idx")
        cidx = int(raw_cidx) if isinstance(raw_cidx, int) else fallback_idx
        if cidx in replacements:
            rep = text_to_sentinel[replacements[cidx]] if single_char_sentinels else replacements[cidx]
            if isinstance(char_info, dict):
                copied = dict(char_info)
                copied["char"] = rep
                patched.append(copied)
            else:
                patched.append(char_info)
        else:
            patched.append(char_info)
    return patched, sentinel_map


def is_proprietary_symbol_font_name(font_name: str) -> bool:
    """判断字体名称是否属于 Advent/Elsevier 专有数学或符号字体。"""
    cleaned = str(font_name or "").strip().lstrip("/")
    return bool(cleaned and PROPRIETARY_SYMBOL_FONT_RE.search(cleaned))


def _env_flag_enabled(name: str, default: bool = True) -> bool:
    """读取布尔环境变量开关状态，未设置时返回默认值。"""
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _raw_box_tuple(raw_box: Any) -> tuple[float, float, float, float] | None:
    """规范化提取合法的正面积四元组边框。"""
    if hasattr(raw_box, "bbox"):
        raw_box = raw_box.bbox
    if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
        return None
    try:
        x0, y0, x1, y1 = (float(v) for v in raw_box)
    except (TypeError, ValueError):
        return None
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def _point_in_box(px: float, py: float, box: tuple[float, float, float, float]) -> bool:
    """判断点坐标是否落在给定矩形框内。"""
    return box[0] <= px <= box[2] and box[1] <= py <= box[3]


def _box_intersects(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    """判断两个矩形框是否存在正面积交集。"""
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


def _expand_symbol_context_box(
    hit_idx: int,
    line_chars: list[tuple[float, float, float, float, str]],
    parent_box: tuple[float, float, float, float],
    max_half_span: float = 60.0,
) -> tuple[float, float, float, float]:
    """沿视觉行水平扩展专有符号字符框以包含相邻上下文词元。"""
    hx0, hy0, hx1, hy1, _ = line_chars[hit_idx]
    ref_h = max(4.0, hy1 - hy0)
    # Always include at least the full immediately preceding and following non-space tokens.
    left = hit_idx
    seen_nonspace = False
    while left > 0:
        prev = line_chars[left - 1]
        if hx0 - prev[0] > max_half_span and seen_nonspace:
            break
        if prev[4].isspace():
            if seen_nonspace:
                break
            left -= 1
            continue
        if prev[4] in ".;:!?":
            break
        seen_nonspace = True
        left -= 1

    right = hit_idx
    seen_nonspace = False
    while right < len(line_chars) - 1:
        nxt = line_chars[right + 1]
        if nxt[2] - hx1 > max_half_span and seen_nonspace:
            break
        if nxt[4].isspace():
            if seen_nonspace:
                break
            right += 1
            continue
        if nxt[4] in ";!?":
            break
        if nxt[4] == "." and right > hit_idx and not (right + 2 < len(line_chars) and line_chars[right + 2][4].isdigit()):
            break
        seen_nonspace = True
        right += 1

    # Trim edge whitespace chars from the expanded range.
    while left < hit_idx and line_chars[left][4].isspace():
        left += 1
    while right > hit_idx and line_chars[right][4].isspace():
        right -= 1

    bx0 = min(item[0] for item in line_chars[left : right + 1]) - 1.5
    by0 = min(item[1] for item in line_chars[left : right + 1]) - max(1.5, 0.15 * ref_h)
    bx1 = max(item[2] for item in line_chars[left : right + 1]) + 1.5
    by1 = max(item[3] for item in line_chars[left : right + 1]) + max(1.5, 0.15 * ref_h)
    return (
        max(parent_box[0], bx0),
        max(parent_box[1], by0),
        min(parent_box[2], bx1),
        min(parent_box[3], by1),
    )


def collect_uncovered_proprietary_symbol_formula_items(
    page_chars: Sequence[Any],
    page_size: tuple[float, float],
    image_size: tuple[int, int],
    page_blocks: Sequence[dict[str, Any]],
    existing_layout_items: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """为版面检测漏检的专有符号字体片段生成合成 inline_formula 项。"""
    if not _env_flag_enabled("MINERU_SYMBOL_FONT_INLINE_RESCUE", default=True):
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

    visible_chars: list[tuple[float, float, float, float, str, bool]] = []
    has_any_symbol = False
    for ch_info in page_chars:
        rm = _char_attr(ch_info, "text_render_mode")
        if rm in (3, 7) or _char_attr(ch_info, "text_is_visible") is False:
            continue
        box = _raw_box_tuple(_char_attr(ch_info, "bbox"))
        if box is None:
            continue
        ch = str(_char_attr(ch_info, "char", "") or "")
        if not ch:
            continue
        is_sym = (
            (not ch.isspace())
            and (ch not in _SYMBOL_RESCUE_PROSE_PUNCT)
            and is_proprietary_symbol_font_name(extract_char_font_name(ch_info))
        )
        if is_sym:
            has_any_symbol = True
        visible_chars.append((box[0], box[1], box[2], box[3], ch, is_sym))

    if not has_any_symbol:
        return []

    synthetic_by_parent: dict[int, list[tuple[float, float, float, float]]] = {}
    for vx0, vy0, vx1, vy1, ch, is_sym in visible_chars:
        if not is_sym:
            continue
        cx, cy = (vx0 + vx1) / 2.0, (vy0 + vy1) / 2.0
        if any(_point_in_box(cx, cy, ebox) for ebox in excluded_boxes):
            continue
        parent_match = next(((bi, pbox) for bi, pbox in active_parents if _point_in_box(cx, cy, pbox)), None)
        if parent_match is None:
            continue
        p_idx, pbox = parent_match
        ref_h = max(4.0, vy1 - vy0)
        line_chars: list[tuple[float, float, float, float, str]] = []
        for lx0, ly0, lx1, ly1, lch, _ls in visible_chars:
            if lch in ("\r", "\n"):
                continue
            lcx, lcy = (lx0 + lx1) / 2.0, (ly0 + ly1) / 2.0
            if not _point_in_box(lcx, lcy, pbox):
                continue
            if abs(lcy - cy) <= 0.65 * max(ref_h, ly1 - ly0):
                line_chars.append((lx0, ly0, lx1, ly1, lch))
        line_chars.sort(key=lambda it: it[0])
        hit_idx = min(
            range(len(line_chars)),
            key=lambda i: abs(((line_chars[i][0] + line_chars[i][2]) / 2.0) - cx),
        )
        exp_box = _expand_symbol_context_box(hit_idx, line_chars, pbox)
        # Never clip over an already-detected inline_formula on the same line.
        clipped = exp_box
        valid = True
        for ebox in excluded_boxes:
            if _box_intersects(clipped, ebox):
                if _point_in_box(cx, cy, ebox):
                    valid = False
                    break
                if ebox[2] <= cx:
                    clipped = (max(clipped[0], ebox[2] + 0.5), clipped[1], clipped[2], clipped[3])
                elif ebox[0] >= cx:
                    clipped = (clipped[0], clipped[1], min(clipped[2], ebox[0] - 0.5), clipped[3])
        if valid and clipped[2] > clipped[0] + 1.0 and clipped[3] > clipped[1] + 1.0:
            synthetic_by_parent.setdefault(p_idx, []).append(clipped)

    out_items: list[dict[str, Any]] = []
    for boxes in synthetic_by_parent.values():
        boxes.sort(key=lambda b: (round(b[1] / 6.0), b[0]))
        merged: list[tuple[float, float, float, float]] = []
        for box in boxes:
            if merged:
                prev = merged[-1]
                prev_cy = (prev[1] + prev[3]) / 2.0
                cur_cy = (box[1] + box[3]) / 2.0
                ref_h = max(4.0, prev[3] - prev[1], box[3] - box[1])
                if abs(prev_cy - cur_cy) <= 0.65 * ref_h and box[0] <= prev[2] + 18.0:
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
                        "_synthetic_symbol_font": True,
                    }
                )
    return out_items


__all__ = [
    "PROPRIETARY_SYMBOL_FONT_RE",
    "apply_icon_replacements_to_chars",
    "build_page_icon_font_replacements",
    "classify_rgb_color_name",
    "collect_uncovered_proprietary_symbol_formula_items",
    "extract_char_font_name",
    "extract_page_icon_font_differences",
    "is_corrupted_icon_font_char",
    "is_proprietary_symbol_font_name",
    "transcribe_emojis_to_plain_text",
]
