# Copyright (c) Opendatalab. All rights reserved.
"""Native PDF priority extraction for TXT `index` (Table of Contents) blocks."""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from typing import Any

from docvortex.document.pdf import PDFPage, PDFPageTextGeometry, get_lines_from_chars
from loguru import logger

from ....types import BlockType, ContentType
from .snapshots import PageSnapshotCache, get_page_snapshot_entry
from .text.content import _fill_native_pdf_text_spans, _group_page_spans_by_block, _lines_to_block_content
from .text.icon_fonts import extract_char_font_name, is_proprietary_symbol_font_name
from .text.models import _AnalyzeSpan
from .text.native import DISALLOWED_CONTROL_CHAR_RE

_DOT_LEADER_RE = re.compile(r"(?:\s*[.\u00b7\u2024\u2026]){3,}\s*")
_ELLIPSIS_LEADER_RE = re.compile(r"\u2026+")
_PUA_OR_REPL_RE = re.compile(r"[\uE000-\uF8FF\uFFFD]")
_CID_PLACEHOLDER_RE = re.compile(r"\(cid:\d+\)")
_SHATTERED_ALPHA_RUN_RE = re.compile(r"\b(?:[A-Za-z]\s+){3,}[A-Za-z]\b")
_CAPS_TOKEN_RE = re.compile(r"[A-Za-z]+")
_ALLOWED_SHORT_CAPS: frozenset[str] = frozenset(
    {
        "A",
        "I",
        "R",
        "OF",
        "TO",
        "IN",
        "ON",
        "AT",
        "BY",
        "OR",
        "AS",
        "IS",
        "AN",
        "BE",
        "NO",
        "SO",
        "UP",
        "DO",
        "IF",
        "IT",
        "US",
        "WE",
        "AI",
        "ML",
        "VR",
        "AR",
        "SC",
        "II",
        "IV",
        "VI",
        "IX",
        "XI",
    }
)


def _env_flag_enabled(name: str, default: bool = True) -> bool:
    """读取布尔环境变量开关状态，未设置时返回默认值。"""
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _char_rotation_deg(char_info: Any) -> float:
    """提取字符书写方向或旋转角度相对水平线的最小绝对角度（度）。"""
    import math

    raw_w = char_info.get("writing_angle") if isinstance(char_info, dict) else getattr(char_info, "writing_angle", None)
    raw_r = char_info.get("rotation") if isinstance(char_info, dict) else getattr(char_info, "rotation", None)
    raw = float(raw_w) if raw_w is not None and float(raw_w or 0.0) != 0.0 else float(raw_r or 0.0)
    deg = abs(math.degrees(raw)) % 360.0
    return min(deg, 360.0 - deg)


def _is_shattered_kerning_toc(text: str) -> bool:
    """当过度字距拆分导致大写目录词断裂时拒绝原生目录抽取。"""
    hits = len(_SHATTERED_ALPHA_RUN_RE.findall(text))
    for line in text.splitlines():
        tokens = line.split()
        for idx, tok in enumerate(tokens):
            if not (tok.isalpha() and tok.isupper() and 1 <= len(tok) <= 2):
                continue
            if tok in _ALLOWED_SHORT_CAPS:
                continue
            prev_tok = tokens[idx - 1] if idx > 0 else ""
            next_tok = tokens[idx + 1] if idx + 1 < len(tokens) else ""
            prev_caps = bool(_CAPS_TOKEN_RE.fullmatch(prev_tok) and prev_tok.isupper() and len(prev_tok) >= 2)
            next_caps = bool(_CAPS_TOKEN_RE.fullmatch(next_tok) and next_tok.isupper() and len(next_tok) >= 2)
            if prev_caps or next_caps:
                hits += 1
                if hits >= 2:
                    return True
    return hits >= 2


def _clean_index_text(raw_text: str) -> str:
    """移除目录引导点线与多余空白，返回规范化的多行目录文本。"""
    cleaned_lines: list[str] = []
    for line in raw_text.splitlines():
        s = _DOT_LEADER_RE.sub(" ", line)
        s = _ELLIPSIS_LEADER_RE.sub(" ", s)
        s = " ".join(s.split())
        if s:
            cleaned_lines.append(s)
    return "\n".join(cleaned_lines)


def _extract_native_index_block_text(
    pdf_page: PDFPage,
    pil_image: Any,
    render_scale: float,
    page_size: tuple[float, float],
    block: dict[str, Any],
    geometry: PDFPageTextGeometry,
) -> str | None:
    """返回单个 TXT 目录块的清洗后原生文本，不符合安全门控时返回 None 以回退 VLM。"""
    raw_bbox = block.get("bbox")
    if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 4:
        return None
    pw, ph = page_size
    if pw <= 0 or ph <= 0:
        return None
    bx0, by0, bx1, by1 = (
        float(raw_bbox[0]) * pw,
        float(raw_bbox[1]) * ph,
        float(raw_bbox[2]) * pw,
        float(raw_bbox[3]) * ph,
    )
    if bx1 <= bx0 or by1 <= by0:
        return None

    visible_count = 0
    native_alnum_count = 0
    for ch_info in geometry.chars:
        rm = ch_info.get("text_render_mode") if isinstance(ch_info, dict) else getattr(ch_info, "text_render_mode", None)
        vis = ch_info.get("text_is_visible") if isinstance(ch_info, dict) else getattr(ch_info, "text_is_visible", None)
        if rm in (3, 7) or vis is False:
            continue
        rb = ch_info.get("bbox") if isinstance(ch_info, dict) else getattr(ch_info, "bbox", None)
        if hasattr(rb, "bbox"):
            rb = rb.bbox
        if not isinstance(rb, (list, tuple)) or len(rb) != 4:
            continue
        cx = (float(rb[0]) + float(rb[2])) / 2.0
        cy = (float(rb[1]) + float(rb[3])) / 2.0
        if not (bx0 <= cx <= bx1 and by0 <= cy <= by1):
            continue
        ch = str((ch_info.get("char") if isinstance(ch_info, dict) else getattr(ch_info, "char", "")) or "")
        if not ch or ch.isspace():
            continue
        if _char_rotation_deg(ch_info) > 0.1:
            return None
        if is_proprietary_symbol_font_name(extract_char_font_name(ch_info)):
            return None
        visible_count += 1
        native_alnum_count += sum(1 for c in ch if c.isalnum())

    if visible_count < 4:
        return None

    spans: list[_AnalyzeSpan] = []
    for pdf_line in get_lines_from_chars(geometry.chars):
        rb = pdf_line.get("bbox")
        rb = getattr(rb, "bbox", rb)
        if not isinstance(rb, (list, tuple)) or len(rb) != 4:
            continue
        lx0, ly0, lx1, ly1 = (float(v) for v in rb)
        if lx1 <= lx0 or ly1 <= ly0:
            continue
        cx, cy = (lx0 + lx1) / 2.0, (ly0 + ly1) / 2.0
        if bx0 <= cx <= bx1 and by0 <= cy <= by1:
            spans.append(_AnalyzeSpan(ContentType.TEXT, (lx0, ly0, lx1, ly1)))

    if not spans:
        return None

    filled = _fill_native_pdf_text_spans(
        pdf_page,
        spans,
        pil_image,
        render_scale,
        page_size,
        page_text_geometry=geometry,
        detect_scripts=False,
    )
    grouped = _group_page_spans_by_block([block], filled, page_size, {BlockType.INDEX})
    raw_content = _lines_to_block_content(grouped.get(0) or [], BlockType.INDEX)
    if not raw_content:
        return None

    cleaned = _clean_index_text(raw_content)
    lines = [ln for ln in cleaned.splitlines() if ln.strip()]
    if len(lines) < 2:
        return None
    if DISALLOWED_CONTROL_CHAR_RE.search(cleaned) or _PUA_OR_REPL_RE.search(cleaned) or _CID_PLACEHOLDER_RE.search(cleaned):
        return None
    if _is_shattered_kerning_toc(cleaned):
        return None
    if _env_flag_enabled("MINERU_NATIVE_TABLE_STRICT_GATE", default=False):
        cleaned_alnum_count = sum(1 for c in cleaned if c.isalnum())
        if native_alnum_count >= 20 and (cleaned_alnum_count / native_alnum_count) < 0.90:
            return None
        row_groups: list[list[Any]] = []
        sorted_spans = sorted(
            [sp for sp in filled if getattr(sp, "content", "") and getattr(sp, "bbox", None)],
            key=lambda sp: ((sp.bbox[1] + sp.bbox[3]) / 2.0, sp.bbox[0]),
        )
        for sp in sorted_spans:
            cy = (sp.bbox[1] + sp.bbox[3]) / 2.0
            rh = max(1.0, sp.bbox[3] - sp.bbox[1])
            if row_groups:
                prev = row_groups[-1][-1]
                pcy = (prev.bbox[1] + prev.bbox[3]) / 2.0
                prh = max(1.0, prev.bbox[3] - prev.bbox[1])
                if abs(cy - pcy) <= 0.5 * max(rh, prh):
                    row_groups[-1].append(sp)
                    continue
            row_groups.append([sp])
        gutter_rows = 0
        block_w = bx1 - bx0
        for row in row_groups:
            row.sort(key=lambda sp: sp.bbox[0])
            for left_sp, right_sp in zip(row, row[1:]):
                if (
                    right_sp.bbox[0] - left_sp.bbox[2] >= 0.12 * block_w
                    and len(re.findall(r"[A-Za-z]{2,}", str(left_sp.content))) >= 2
                    and len(re.findall(r"[A-Za-z]{2,}", str(right_sp.content))) >= 2
                ):
                    gutter_rows += 1
                    break
        if gutter_rows >= 4:
            return None
    return cleaned


def apply_native_txt_index_priority(
    model_list: list[list[dict[str, Any]]],
    pdf_pages: Sequence[PDFPage],
    images_list: Sequence[dict[str, Any]],
    *,
    page_text_geometries: list[PDFPageTextGeometry | None] | None = None,
    page_snapshots: PageSnapshotCache | None = None,
) -> int:
    """在 VLM 调度前为纯净 TXT 目录块回填原生文本，并返回命中数量。"""
    if not _env_flag_enabled("MINERU_NATIVE_INDEX_PRIORITY", default=True):
        return 0

    accepted = 0
    for page_idx, (page_blocks, pdf_page, image_dict) in enumerate(
        zip(model_list, pdf_pages, images_list, strict=True)
    ):
        candidates = [
            blk
            for blk in page_blocks
            if blk.get("type") == BlockType.INDEX
            and not (isinstance(blk.get("content"), str) and blk["content"].strip())
            and int(blk.get("angle") or 0) == 0
        ]
        if not candidates:
            continue

        pil_image = image_dict.get("img_pil")
        render_scale = float(image_dict.get("scale", 1.0) or 1.0)
        raw_size = getattr(pdf_page, "size", None)
        if pil_image is None or not isinstance(raw_size, (list, tuple)) or len(raw_size) != 2:
            continue
        page_size = (float(raw_size[0]), float(raw_size[1]))

        geometry: PDFPageTextGeometry | None = None
        if page_text_geometries is not None and page_idx < len(page_text_geometries):
            geometry = page_text_geometries[page_idx]
        if geometry is None:
            snapshot_entry = get_page_snapshot_entry(page_snapshots, page_idx, pdf_page)
            if snapshot_entry is not None:
                geometry = snapshot_entry.get_full_snapshot(pdf_page).text_geometry
            elif callable(getattr(pdf_page, "get_chars_with_geometry", None)):
                geometry = pdf_page.get_chars_with_geometry()
        if geometry is None or not geometry.chars:
            continue

        for blk in candidates:
            try:
                text = _extract_native_index_block_text(pdf_page, pil_image, render_scale, page_size, blk, geometry)
            except Exception as exc:
                logger.debug(f"Native index priority fallback to VLM: page_idx={page_idx}, error={exc}")
                continue
            if text is not None:
                blk["content"] = text
                accepted += 1
                logger.debug(f"Hybrid native index accepted: page_idx={page_idx}, lines={len(text.splitlines())}")
    return accepted


__all__ = [
    "_clean_index_text",
    "_is_shattered_kerning_toc",
    "apply_native_txt_index_priority",
]
