# Copyright (c) Opendatalab. All rights reserved.
"""表格方向检测、Medium 表格识别与 Flash OCR 文本投影。"""

from __future__ import annotations

import html
import math
import os
import re
import statistics
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from html.parser import HTMLParser
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from docvortex.analyzers.pdf import PDFTableRecoveryError, prepare_table_page, recover_table_region
from docvortex.analyzers.pdf import project_table_text as project_ocr_table_text
from docvortex.assets import encode_crop_as_jpeg_data_uri as _encode_page_crop_as_jpeg_data_uri
from docvortex.assets import image_size as _normalize_page_size
from docvortex.assets import rotate_image_to_upright as _rotate_visual_block_image_to_upright
from docvortex.document.pdf import PDFPage, PDFPageTextGeometry, PDFPageVectorGeometry, get_lines_from_chars
from docvortex.geometry import bbox_center as _table_bbox_center
from docvortex.geometry import bbox_to_quad as _medium_bbox_to_quad
from docvortex.geometry import calculate_overlap_area_in_bbox1_area_ratio, normalize_to_int_bbox
from docvortex.geometry import normalize_quarter_turn_angle as _normalize_visual_block_angle
from docvortex.geometry import rotate_bbox as _rotate_medium_table_bbox
from loguru import logger

from ....model.ocr.image import mask_formula_regions_for_ocr_det, rgb_to_bgr
from ....model.runtime.contracts import AtomicModelName
from ....types import RAW_ALGORITHM, RAW_CAPTION, RAW_FORMULA_NUMBER, RAW_PHONETIC, BBox, BlockType
from .snapshots import PageSnapshotCache, get_page_snapshot_entry
from .constants import (
    BATCH_RATIO,
    OCR_DET_BASE_BATCH_SIZE,
    TABLE_TEXT_LINE_OVERLAP_THRESHOLD,
    TABLE_TEXT_ORIENTATION_ANGLES,
    TABLE_TEXT_ORIENTATION_MIN_DOMINANCE_RATIO,
    TABLE_TEXT_ORIENTATION_MIN_VALID_LINES,
)
from .model_inputs import (
    _bbox_to_pixel_bbox,
    _get_medium_table_virtual_image_bbox,
    _normalize_medium_content,
    _sidecar_bbox_to_page_bbox,
)
from .text.icon_fonts import (
    apply_icon_replacements_to_chars,
    build_page_icon_font_replacements,
    extract_char_font_name,
    is_corrupted_icon_font_char,
    is_proprietary_symbol_font_name,
    transcribe_emojis_to_plain_text,
)
from .table_retry import _extract_native_table_text, _extract_normalized_numbers
from .text.native import DISALLOWED_CONTROL_CHAR_RE

if TYPE_CHECKING:
    from ....model.runtime.hybrid import HybridLocalModelContext


_NATIVE_TABLE_ALWAYS_COMPLEX_BLOCK_TYPES = {
    BlockType.IMAGE,
    BlockType.CHART,
    BlockType.CODE,
    RAW_ALGORITHM,
}
_NATIVE_TABLE_FORMULA_BLOCK_TYPES = {
    BlockType.EQUATION,
    RAW_FORMULA_NUMBER,
}
_NATIVE_TABLE_INTERNAL_TEXT_BLOCK_TYPES = {
    BlockType.TEXT,
    BlockType.DOC_TITLE,
    BlockType.PARAGRAPH_TITLE,
    BlockType.ASIDE_TEXT,
    BlockType.REF_TEXT,
    BlockType.LIST,
    BlockType.INDEX,
    RAW_PHONETIC,
}
_NATIVE_TABLE_FORMULA_LAYOUT_LABELS = {"inline_formula", "display_formula", "formula_number"}
_NATIVE_TABLE_INTERNAL_BLOCK_COVERAGE = 0.9
_NATIVE_TABLE_OVERLAP_FALLBACK_COVERAGE = 0.8
_NATIVE_HIGH_SOURCE_ORDER_KEY = "_native_table_source_order"
_NATIVE_TABLE_NUM_TOKEN_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")
_SPLIT_HEADER_ROW1_RE = re.compile(
    r"<tr[^>]*>\s*<t[dh][^>]*>(?P<h0>[^<]*)</t[dh]>.*?</tr>\s*<tr[^>]*>\s*<t[dh][^>]*>\s*(?P<r1>[a-z][^<]{1,40})<br\s*/?>",
    re.IGNORECASE | re.DOTALL,
)
_NATIVE_TABLE_GLUED_WORDS_RE = re.compile(r"[a-z]{3,}[A-Z][a-z]{2,}")
_VLM_CLOSING_PUNCT = frozenset(")]},.;:!?↑↓")
_VLM_OPENING_PUNCT = frozenset("([{")
_VLM_ALLOWED_SINGLE_ALPHA = frozenset({"a", "A", "I"})
_HTML_TABLE_WRAP_RE = re.compile(
    r"^(?P<prefix>\s*<table\b[^>]*>(?:\s*<tbody\b[^>]*>)?)(?P<body>.*)(?P<suffix>(?:</tbody>\s*)?</table>\s*)$",
    re.IGNORECASE | re.DOTALL,
)
_HTML_ROW_RE = re.compile(r"<tr\b(?P<attrs>[^>]*)>(?P<inner>.*?)</tr>", re.IGNORECASE | re.DOTALL)
_HTML_CELL_RE = re.compile(r"<(?P<tag>td|th)\b(?P<attrs>[^>]*)>(?P<inner>.*?)</(?P=tag)>", re.IGNORECASE | re.DOTALL)
_HTML_ATTR_RE = re.compile(r"""(\w+)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))""")
_FRAC_MEAN_SD_RE = re.compile(
    r"^\s*<eq>\s*\\frac\{\s*(?P<num>[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?%?)\s*\}"
    r"\{\s*(?P<den>[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?%?)\s*\}"
    r"(?P<unit_in>[^<]*?)\s*</eq>(?P<unit_out>[^<]*)$",
    re.IGNORECASE | re.DOTALL,
)
_PLAIN_NUM_CELL_RE = re.compile(r"^[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?%?(?:\s*[^\d\s<>]{1,6})?$")
_TAG_STRIP_SIMPLE_RE = re.compile(r"<[^>]+>")
_CELL_LIST_ITEM_RE = re.compile(r"^\s*(?:\d+(?:\.\d+)*[.)]?\s+[A-Za-z]|[-•●▪◦]\s+|\(\d+\)\s+|[a-zA-Z]\)\s+)")
_CELL_TOKEN_RE = re.compile(r"<[^>]+>|&[a-zA-Z0-9#]+;|.", re.DOTALL)
_CELL_CLOSING_INLINE_TAG_RE = re.compile(r"^(?:</(?:sup|sub|em|strong|u|span|a|i|b|code)\s*>)+", re.IGNORECASE)
_FOOTNOTE_CORRUPTED_RE = re.compile(r"\\\$|\|\|")
_SKIP_BR_CELL_HINT_RE = re.compile(r"<(?:br|eq|table|img)\b", re.IGNORECASE)


class _NativeTableHtmlInspector(HTMLParser):
    """轻量 HTML 表格解析器，收集各行宽度与可见单元格文本。"""

    def __init__(self) -> None:
        """初始化 HTML 表格解析状态。"""
        super().__init__(convert_charrefs=True)
        self.depth = 0
        self.in_row = False
        self.in_cell = False
        self.row_index = -1
        self.row_widths: list[int] = []
        self.occupied: set[tuple[int, int]] = set()
        self.cell_texts: list[str] = []
        self._current_cell_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """处理表格起始标签并记录行列跨度占位。"""
        t = tag.lower()
        if t == "br" and self.in_cell:
            self._current_cell_parts.append(" ")
            return
        if t == "table":
            self.depth += 1
        elif self.depth == 1 and t == "tr":
            self.in_row = True
            self.row_index += 1
            while len(self.row_widths) <= self.row_index:
                self.row_widths.append(0)
        elif self.depth == 1 and t in {"td", "th"} and self.in_row:
            self.in_cell = True
            self._current_cell_parts = []
            attr_map = {k.lower(): (v or "") for k, v in attrs}
            try:
                colspan = max(1, int(attr_map.get("colspan") or "1"))
                rowspan = max(1, int(attr_map.get("rowspan") or "1"))
            except ValueError:
                colspan, rowspan = 1, 1
            col = 0
            while (self.row_index, col) in self.occupied:
                col += 1
            end_col = col + colspan
            for dr in range(rowspan):
                row_idx = self.row_index + dr
                while len(self.row_widths) <= row_idx:
                    self.row_widths.append(0)
                for dc in range(colspan):
                    self.occupied.add((row_idx, col + dc))
                self.row_widths[row_idx] = max(self.row_widths[row_idx], end_col)

    def handle_endtag(self, tag: str) -> None:
        """处理表格结束标签并沉淀当前单元格文本。"""
        t = tag.lower()
        if t in {"td", "th"} and self.in_cell:
            self.in_cell = False
            self.cell_texts.append("".join(self._current_cell_parts).strip())
        elif t == "tr" and self.in_row:
            self.in_row = False
        elif t == "table" and self.depth > 0:
            self.depth -= 1

    def handle_data(self, data: str) -> None:
        """在单元格内部累积可见文本内容。"""
        if self.in_cell:
            self._current_cell_parts.append(data)


def _extract_native_table_char_evidence(
    table_page: Any,
    table_bbox: BBox,
    *,
    decoded_char_indices: frozenset[int] = frozenset(),
) -> tuple[bool, set[str], set[str]]:
    """扫描表格框内可见原生字符，检测损坏图标字体与连续字母词。"""
    geometry = getattr(table_page, "geometry", None)
    chars = getattr(geometry, "chars", None) if geometry is not None else None
    if not chars:
        return False, set(), set()

    x0, y0, x1, y1 = (float(v) for v in table_bbox)
    alpha_chars: list[tuple[int, float, float, float, float, str]] = []
    has_corrupted_icon_font = False

    for fallback_idx, char_info in enumerate(chars):
        render_mode = (
            char_info.get("text_render_mode")
            if isinstance(char_info, dict)
            else getattr(char_info, "text_render_mode", None)
        )
        if render_mode in (3, 7):
            continue
        raw_box = char_info.get("bbox") if isinstance(char_info, dict) else getattr(char_info, "bbox", None)
        if hasattr(raw_box, "bbox"):
            raw_box = raw_box.bbox
        if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
            continue
        bx0, by0, bx1, by1 = (float(v) for v in raw_box)
        cx = (bx0 + bx1) / 2.0
        cy = (by0 + by1) / 2.0
        if not (x0 <= cx <= x1 and y0 <= cy <= y1):
            continue

        ch = str((char_info.get("char") if isinstance(char_info, dict) else getattr(char_info, "char", "")) or "")
        raw_cidx = char_info.get("char_idx") if isinstance(char_info, dict) else getattr(char_info, "char_idx", None)
        cidx = int(raw_cidx) if isinstance(raw_cidx, int) else fallback_idx
        if cidx not in decoded_char_indices and is_corrupted_icon_font_char(char_info):
            has_corrupted_icon_font = True
        alpha_chars.append((cidx, bx0, by0, bx1, by1, ch))

    alpha_chars.sort(key=lambda item: item[0])
    words_all: set[str] = set()
    words_long: set[str] = set()
    current: list[str] = []
    prev: tuple[int, float, float, float, float, str] | None = None

    def _flush() -> None:
        """沉淀当前累积的连续字母词到原生词集合。"""
        if current:
            word = "".join(current)
            if len(word) >= 3:
                words_all.add(word)
            if len(word) >= 5:
                words_long.add(word)
            current.clear()

    for item in alpha_chars:
        cidx, bx0, by0, bx1, by1, ch = item
        if ch.isalpha():
            if prev is not None:
                pidx, _pbx0, pby0, pbx1, pby1, _ = prev
                ref_h = max(4.0, by1 - by0, pby1 - pby0)
                same_line = abs((by0 + by1) / 2.0 - (pby0 + pby1) / 2.0) < 0.5 * ref_h
                gap = bx0 - pbx1
                if cidx == pidx + 1 and same_line and -0.2 * ref_h <= gap <= 0.25 * ref_h:
                    current.append(ch)
                else:
                    _flush()
                    current.append(ch)
            else:
                current.append(ch)
            prev = item
        else:
            _flush()
            prev = None
    _flush()
    return has_corrupted_icon_font, words_all, words_long


def _native_table_strict_gate_enabled() -> bool:
    """判断是否显式启用 W6-2 原生表格严格门控开关（MINERU_NATIVE_TABLE_STRICT_GATE）。"""
    raw = os.getenv("MINERU_NATIVE_TABLE_STRICT_GATE")
    if raw is None or not raw.strip():
        return False
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _native_table_rejection_reason(
    html_code: str,
    table_page: Any,
    table_bbox: BBox,
    *,
    decoded_char_indices: frozenset[int] = frozenset(),
) -> str | None:
    """拒绝退化或损坏的原生 HTML 表格，交由 VLM 表格识别兜底。"""
    parser = _NativeTableHtmlInspector()
    try:
        parser.feed(html_code)
        parser.close()
    except Exception:
        return "malformed_html"

    widths = [w for w in parser.row_widths if w > 0]
    row_count = len(widths)
    max_width = max(widths, default=0)
    cell_texts = parser.cell_texts
    max_cell_chars = max((len(c) for c in cell_texts), default=0)
    total_cell_chars = sum(len(c) for c in cell_texts)
    numeric_token_count = len(_NATIVE_TABLE_NUM_TOKEN_RE.findall(" ".join(cell_texts)))

    if max_width == 1 and (numeric_token_count >= 20 or max_cell_chars >= 600 or (row_count <= 2 and total_cell_chars >= 600)):
        return "collapsed_single_col"

    if max_width >= 2 and row_count >= 2:
        split_m = _SPLIT_HEADER_ROW1_RE.search(html_code)
        if split_m is not None:
            h0 = html.unescape(split_m.group("h0")).strip()
            r1 = html.unescape(split_m.group("r1")).strip()
            if 1 <= len(h0.split()) <= 3 and not h0.endswith(".") and r1 and r1[0].islower():
                return "split_header_into_row1"

    has_corrupted_icon_font, native_words_all, native_words_long = _extract_native_table_char_evidence(
        table_page,
        table_bbox,
        decoded_char_indices=decoded_char_indices,
    )
    if has_corrupted_icon_font:
        return "corrupted_icon_font"

    if _native_table_strict_gate_enabled():
        if len(widths) >= 2 and len(set(widths)) > 1:
            return "non_rectangular"
        raw_size = getattr(table_page, "size", None)
        if isinstance(raw_size, (list, tuple)) and len(raw_size) == 2 and float(raw_size[0]) > 0 and float(raw_size[1]) > 0:
            pw, ph = float(raw_size[0]), float(raw_size[1])
            norm_box = (
                max(0.0, min(1.0, table_bbox[0] / pw)),
                max(0.0, min(1.0, table_bbox[1] / ph)),
                max(0.0, min(1.0, table_bbox[2] / pw)),
                max(0.0, min(1.0, table_bbox[3] / ph)),
            )
            native_text = _extract_native_table_text(table_page, norm_box)
            nat_cnt = _extract_normalized_numbers(native_text) if native_text else Counter()
            native_total = sum(nat_cnt.values())
            if native_total >= 6:
                htm_cnt = _extract_normalized_numbers(" ".join(cell_texts))
                matched_cnt = nat_cnt & htm_cnt
                matched_total = sum(matched_cnt.values())
                native_neg = sum(v for k, v in nat_cnt.items() if k.startswith("-"))
                neg_matched = sum(v for k, v in matched_cnt.items() if k.startswith("-"))
                if matched_total / native_total < 0.90 or neg_matched < native_neg:
                    return "low_numeric_recall"

    if native_words_long and len(cell_texts) >= 2:
        sliced_words: set[str] = set()
        for word in native_words_long:
            if any(word in cell for cell in cell_texts):
                continue
            for left_cell, right_cell in zip(cell_texts, cell_texts[1:]):
                if any(left_cell.endswith(word[:k]) and word[k:] in right_cell for k in range(1, len(word))):
                    sliced_words.add(word)
                    break
            if len(sliced_words) >= 2:
                return "sliced_word_across_cells"

    if native_words_all:
        glued_tokens: set[str] = set()
        for cell in cell_texts:
            for match in _NATIVE_TABLE_GLUED_WORDS_RE.finditer(cell):
                tok = match.group(0)
                if not any(tok in word for word in native_words_all):
                    glued_tokens.add(tok)
                    if len(glued_tokens) >= 2:
                        return "glued_words_dropped_space"

    if len(native_words_long) >= 6:
        joined_cells = " ".join(cell_texts)
        matched_long = sum(1 for word in native_words_long if word in joined_cells)
        if matched_long / len(native_words_long) < 0.65:
            return "interleaved_or_dropped_words"

    return None


def _parse_span_attr(attrs: str, name: str) -> int:
    """从标签属性字符串中解析 rowspan/colspan 正整数值。"""
    for match in _HTML_ATTR_RE.finditer(attrs):
        if match.group(1).lower() == name:
            raw = match.group(2) if match.group(2) is not None else (match.group(3) or match.group(4) or "1")
            try:
                return max(1, int(raw))
            except ValueError:
                return 1
    return 1


def _strip_rowspan_attr(attrs: str) -> str:
    """移除标签属性字符串中的 rowspan 属性。"""
    return _HTML_ATTR_RE.sub(lambda m: "" if m.group(1).lower() == "rowspan" else m.group(0), attrs).rstrip()


def _cell_is_plain_numeric(inner_html: str) -> bool:
    """判断单元格去标签后是否为纯数值（可选短单位）内容。"""
    plain = html.unescape(_TAG_STRIP_SIMPLE_RE.sub("", inner_html)).strip()
    return bool(plain and _PLAIN_NUM_CELL_RE.match(plain))


def _unmerge_underlined_mean_sd_fractions(html_code: str) -> str:
    """拆分因均值下划线被 VLM 误合成为 rowspan=2 \\frac{mean}{sd} 的双行单元格。"""
    lower = html_code.lower()
    if "rowspan" not in lower or "\\frac" not in html_code or lower.count("<table") != 1:
        return html_code
    wrap = _HTML_TABLE_WRAP_RE.match(html_code)
    if wrap is None:
        return html_code
    row_matches = list(_HTML_ROW_RE.finditer(wrap.group("body")))
    if len(row_matches) < 2:
        return html_code

    # Parse rows and compute grid column placement.
    rows_attrs: list[str] = []
    rows_cells: list[list[dict[str, Any]]] = []
    occupied: set[tuple[int, int]] = set()
    for r_idx, rmatch in enumerate(row_matches):
        rows_attrs.append(rmatch.group("attrs"))
        cells: list[dict[str, Any]] = []
        for cmatch in _HTML_CELL_RE.finditer(rmatch.group("inner")):
            attrs = cmatch.group("attrs")
            colspan = _parse_span_attr(attrs, "colspan")
            rowspan = _parse_span_attr(attrs, "rowspan")
            col = 0
            while (r_idx, col) in occupied:
                col += 1
            for dr in range(rowspan):
                for dc in range(colspan):
                    occupied.add((r_idx + dr, col + dc))
            cells.append(
                {
                    "tag": cmatch.group("tag"),
                    "attrs": attrs,
                    "inner": cmatch.group("inner"),
                    "col": col,
                    "colspan": colspan,
                    "rowspan": rowspan,
                }
            )
        rows_cells.append(cells)

    changed = False
    additions: dict[int, list[tuple[int, str]]] = {}
    for r_idx in range(len(rows_cells) - 1):
        curr_by_col = {c["col"]: c for c in rows_cells[r_idx]}
        next_by_col = {c["col"]: c for c in rows_cells[r_idx + 1]}
        for cell in rows_cells[r_idx]:
            if cell["rowspan"] != 2 or cell["colspan"] != 1:
                continue
            fmatch = _FRAC_MEAN_SD_RE.match(cell["inner"])
            if fmatch is None:
                continue
            col = cell["col"]
            paired_siblings = 0
            for sib_col, sib_cell in curr_by_col.items():
                if sib_col == col or sib_cell["rowspan"] != 1 or sib_cell["colspan"] != 1:
                    continue
                next_sib = next_by_col.get(sib_col)
                if next_sib is None or next_sib["rowspan"] != 1 or next_sib["colspan"] != 1:
                    continue
                if _cell_is_plain_numeric(sib_cell["inner"]) and _cell_is_plain_numeric(next_sib["inner"]):
                    paired_siblings += 1
            if paired_siblings < 2:
                continue

            num = fmatch.group("num")
            den = fmatch.group("den")
            unit_in = fmatch.group("unit_in").strip()
            unit_out = fmatch.group("unit_out")
            unit_suffix = (f"<eq>{unit_in}</eq>" if "\\" in unit_in else unit_in) + unit_out
            unit_check = (unit_in + unit_out).strip()
            if not unit_check:
                sd_unit_suffix = ""
            else:
                sib_has_unit = any(
                    html.unescape(_TAG_STRIP_SIMPLE_RE.sub("", next_by_col[sc]["inner"])).strip().endswith(unit_check)
                    for sc in next_by_col
                    if sc != col
                )
                sd_unit_suffix = unit_suffix if sib_has_unit else ""

            cell["attrs"] = _strip_rowspan_attr(cell["attrs"])
            cell["rowspan"] = 1
            cell["inner"] = f"{num}{unit_suffix}"
            additions.setdefault(r_idx + 1, []).append((col, f"<td>{den}{sd_unit_suffix}</td>"))
            changed = True

    if not changed:
        return html_code

    rebuilt_rows: list[str] = []
    for r_idx, (rattrs, cells) in enumerate(zip(rows_attrs, rows_cells, strict=True)):
        items: list[tuple[int, str]] = [
            (c["col"], f"<{c['tag']}{c['attrs']}>{c['inner']}</{c['tag']}>") for c in cells
        ]
        items.extend(additions.get(r_idx, []))
        items.sort(key=lambda item: item[0])
        rebuilt_rows.append(f"<tr{rattrs}>{''.join(frag for _, frag in items)}</tr>")
    return f"{wrap.group('prefix')}{''.join(rebuilt_rows)}{wrap.group('suffix')}"


def _extract_native_table_lexicon(
    page_chars: Sequence[Any],
    page_size: tuple[float, float],
    table_bbox: BBox,
) -> tuple[set[str], set[tuple[str, str]]]:
    """提取表格框内的原生词集合与相邻词二元关系，用于恢复黏连空格。"""
    pw, ph = page_size
    if pw <= 0 or ph <= 0:
        return set(), set()
    x0, y0, x1, y1 = (float(v) for v in table_bbox)
    kept: list[tuple[int, float, float, float, float, bool, bool, str]] = []
    for fallback_idx, ch_info in enumerate(page_chars):
        render_mode = (
            ch_info.get("text_render_mode") if isinstance(ch_info, dict) else getattr(ch_info, "text_render_mode", None)
        )
        is_vis = ch_info.get("text_is_visible") if isinstance(ch_info, dict) else getattr(ch_info, "text_is_visible", None)
        if render_mode in (3, 7) or is_vis is False:
            continue
        raw_box = ch_info.get("bbox") if isinstance(ch_info, dict) else getattr(ch_info, "bbox", None)
        if hasattr(raw_box, "bbox"):
            raw_box = raw_box.bbox
        if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
            continue
        bx0, by0, bx1, by1 = (float(v) for v in raw_box)
        cx = (bx0 + bx1) / 2.0
        cy = (by0 + by1) / 2.0
        if not (x0 <= cx <= x1 and y0 <= cy <= y1):
            continue
        raw_w = ch_info.get("writing_angle") if isinstance(ch_info, dict) else getattr(ch_info, "writing_angle", None)
        raw_rot = ch_info.get("rotation") if isinstance(ch_info, dict) else getattr(ch_info, "rotation", None)
        ang_w = float(raw_w or 0.0)
        if raw_w is not None and ang_w != 0.0 and abs(ang_w) <= 2.0 * math.pi + 0.05:
            ang_deg = abs(math.degrees(ang_w)) % 180.0
        else:
            ang_deg = abs(float(raw_rot or ang_w)) % 180.0
        vertical = 45.0 <= ang_deg <= 135.0
        is_gen = bool(ch_info.get("is_generated") if isinstance(ch_info, dict) else getattr(ch_info, "is_generated", False))
        raw_cidx = ch_info.get("char_idx") if isinstance(ch_info, dict) else getattr(ch_info, "char_idx", None)
        cidx = int(raw_cidx) if isinstance(raw_cidx, int) else fallback_idx
        ch = str((ch_info.get("char") if isinstance(ch_info, dict) else getattr(ch_info, "char", "")) or "")
        kept.append((cidx, bx0, by0, bx1, by1, vertical, is_gen, ch))

    kept.sort(key=lambda item: item[0])
    tokens: list[tuple[str, str | None]] = []
    cur: list[str] = []
    pending_sep: str | None = None
    prev_vis: tuple[int, float, float, float, float, bool, bool, str] | None = None
    for item in kept:
        _cidx, bx0, by0, bx1, by1, vertical, is_gen, ch = item
        if ch in ("\r", "\n", " ", "\t", "\xa0"):
            if cur:
                tokens.append(("".join(cur), pending_sep))
                cur.clear()
                pending_sep = None
            if ch in ("\r", "\n"):
                pending_sep = "line"
            elif pending_sep != "line":
                pending_sep = "ws_gen" if is_gen else "ws_explicit"
            continue
        if prev_vis is not None:
            _pidx, pbx0, pby0, pbx1, pby1, pvert, _pgen, _pch = prev_vis
            span_h = (bx1 - bx0) if vertical else (by1 - by0)
            prev_span_h = (pbx1 - pbx0) if pvert else (pby1 - pby0)
            ref_h = max(4.0, max(span_h, prev_span_h))
            line_axis = ((bx0 + bx1) / 2.0) if vertical else ((by0 + by1) / 2.0)
            prev_line_axis = ((pbx0 + pbx1) / 2.0) if pvert else ((pby0 + pby1) / 2.0)
            adv_start, adv_end = (by0, by1) if vertical else (bx0, bx1)
            prev_adv_start, prev_adv_end = (pby0, pby1) if pvert else (pbx0, pbx1)
            edge_gap = max(0.0, adv_start - prev_adv_end, prev_adv_start - adv_end)
            is_line_break = (
                vertical != pvert
                or abs(line_axis - prev_line_axis) > 0.55 * ref_h
                or ((not vertical) and bx0 < pbx0 - 0.5 * ref_h)
            )
            if is_line_break:
                if cur:
                    tokens.append(("".join(cur), pending_sep))
                    cur.clear()
                pending_sep = "line"
            elif cur and edge_gap > 0.45 * ref_h:
                tokens.append(("".join(cur), pending_sep))
                cur.clear()
                pending_sep = "gap"
            elif (
                not cur
                and pending_sep == "ws_explicit"
                and edge_gap <= 0.05 * ref_h
                and tokens
                and ch.islower()
                and tokens[-1][0].lower().endswith(("fi", "fl", "ff", "ffi", "ffl"))
            ):
                # Merge zero-gap explicit PDF spaces emitted by fi/fl/ff ligature expansion.
                prev_tok, prev_sep = tokens.pop()
                cur = list(prev_tok)
                pending_sep = prev_sep
        cur.append(ch)
        prev_vis = item
    if cur:
        tokens.append(("".join(cur), pending_sep))

    tok_set = {t for t, _ in tokens}
    bigrams: set[tuple[str, str]] = set()
    for (a, _), (b, sep) in zip(tokens, tokens[1:]):
        if a.endswith("-") or sep is None:
            continue
        if a[-1].isdigit() and b[0].isdigit():
            continue
        if (a.endswith(".") and b[0].isdigit()) or (a[-1].isdigit() and b.startswith(".")):
            continue
        if b[0] in _VLM_CLOSING_PUNCT or a[-1] in _VLM_OPENING_PUNCT:
            continue
        if (len(a) == 1 and a.isalpha() and a not in _VLM_ALLOWED_SINGLE_ALPHA) or (
            len(b) == 1 and b.isalpha() and b not in _VLM_ALLOWED_SINGLE_ALPHA
        ):
            continue
        if sep in ("ws_gen", "gap"):
            has_cue = (
                a[-1] in ".,;:)]"
                or b[0] == "("
                or (a[-1].islower() and b[0].isupper())
                or (a[-1].isalpha() and b[0].isdigit())
                or (a[-1].isdigit() and b[0].isalpha())
            )
            if not has_cue:
                continue
        bigrams.add((a, b))
    return tok_set, bigrams


def _partition_glued_token(
    word: str,
    tok_set: set[str],
    bigrams: set[tuple[str, str]],
) -> str:
    """按原生词表与相邻二元关系将黏连词切分为原始词序列。"""
    if word in tok_set or len(word) < 4:
        return word
    n = len(word)
    memo: dict[tuple[int, str | None], list[str] | None] = {}

    def _dp(pos: int, prev_tok: str | None) -> list[str] | None:
        """动态规划搜索最少切分段的合法原生词序列。"""
        key = (pos, prev_tok)
        if key in memo:
            return memo[key]
        if pos == n:
            return []
        best: list[str] | None = None
        for end in range(pos + 1, n + 1):
            piece = word[pos:end]
            if piece not in tok_set:
                continue
            if prev_tok is not None and (prev_tok, piece) not in bigrams:
                continue
            rest = _dp(end, piece)
            if rest is not None:
                cand = [piece, *rest]
                if best is None or len(cand) < len(best):
                    best = cand
        memo[key] = best
        return best

    parts = _dp(0, None)
    return " ".join(parts) if parts is not None and len(parts) >= 2 else word


def _restore_vlm_table_spaces_from_native(
    html_code: str,
    page_chars: Sequence[Any],
    page_size: tuple[float, float],
    table_bbox: BBox,
) -> str:
    """利用原生 PDF 二元词关系恢复 OTSL 转 HTML 时丢失的跨行空格。"""
    if not html_code or not page_chars:
        return html_code
    tok_set, bigrams = _extract_native_table_lexicon(page_chars, page_size, table_bbox)
    if not bigrams:
        return html_code

    parts = re.split(r"(<[^>]+>)", html_code)
    in_eq = False
    changed = False
    for idx, seg in enumerate(parts):
        if seg.startswith("<"):
            sl = seg.lower()
            if sl.startswith("<eq"):
                in_eq = True
            elif sl.startswith("</eq"):
                in_eq = False
            continue
        if in_eq or not seg.strip():
            continue
        unesc = html.unescape(seg)
        seg_changed = False

        def _replace_word(match: re.Match[str]) -> str:
            """替换单个疑似黏连的文本词。"""
            nonlocal seg_changed
            word = match.group(0)
            repaired = _partition_glued_token(word, tok_set, bigrams)
            if repaired != word:
                seg_changed = True
            return repaired

        updated = re.sub(r"\S+", _replace_word, unesc)
        if seg_changed:
            parts[idx] = html.escape(updated, quote=True)
            changed = True
    return "".join(parts) if changed else html_code


@dataclass(frozen=True)
class _NativeCellLineSeg:
    """原生 PDF 表格内按列切分的单条水平文本片段。"""

    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    norm: str
    first_word_w: float
    ref_h: float

    @property
    def y_center(self) -> float:
        """返回文本片段的垂直中心坐标。"""
        return (self.y0 + self.y1) / 2.0


def _transcribe_table_html_emojis(html_code: str) -> str:
    """将 HTML 表格非标签、非公式文本中的象形表情符号转为纯文本标记。"""
    if not html_code or not any(ord(ch) >= 0x2600 for ch in html_code):
        return html_code
    parts = re.split(r"(<[^>]+>)", html_code)
    in_eq = False
    changed = False
    for idx, seg in enumerate(parts):
        if seg.startswith("<"):
            sl = seg.lower()
            if sl.startswith("<eq"):
                in_eq = True
            elif sl.startswith("</eq"):
                in_eq = False
            continue
        if in_eq or not seg or not any(ord(ch) >= 0x2600 for ch in seg):
            continue
        unesc = html.unescape(seg)
        updated = transcribe_emojis_to_plain_text(unesc)
        if updated != unesc:
            parts[idx] = html.escape(updated, quote=False)
            changed = True
    return "".join(parts) if changed else html_code


def _extract_native_table_visible_chars(
    page_chars: Sequence[Any],
    table_bbox: BBox,
    *,
    pad: float = 1.0,
) -> list[tuple[int, float, float, float, float, str, bool, int]]:
    """收集表格框内可见字符及其坐标、生成标记与对齐角度。"""
    x0 = float(table_bbox[0]) - pad
    y0 = float(table_bbox[1]) - pad
    x1 = float(table_bbox[2]) + pad
    y1 = float(table_bbox[3]) + pad
    out: list[tuple[int, float, float, float, float, str, bool, int]] = []
    for fallback_idx, ch_info in enumerate(page_chars):
        render_mode = (
            ch_info.get("text_render_mode") if isinstance(ch_info, dict) else getattr(ch_info, "text_render_mode", None)
        )
        is_vis = ch_info.get("text_is_visible") if isinstance(ch_info, dict) else getattr(ch_info, "text_is_visible", None)
        if render_mode in (3, 7) or is_vis is False:
            continue
        raw_box = ch_info.get("bbox") if isinstance(ch_info, dict) else getattr(ch_info, "bbox", None)
        if hasattr(raw_box, "bbox"):
            raw_box = raw_box.bbox
        if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
            continue
        bx0, by0, bx1, by1 = (float(v) for v in raw_box)
        cx = (bx0 + bx1) / 2.0
        cy = (by0 + by1) / 2.0
        if not (x0 <= cx <= x1 and y0 <= cy <= y1):
            continue
        ch = str((ch_info.get("char") if isinstance(ch_info, dict) else getattr(ch_info, "char", "")) or "")
        if not ch:
            continue
        raw_w = ch_info.get("writing_angle") if isinstance(ch_info, dict) else getattr(ch_info, "writing_angle", None)
        if raw_w is None:
            raw_w = ch_info.get("rotation") if isinstance(ch_info, dict) else getattr(ch_info, "rotation", 0.0)
        ang_w = float(raw_w or 0.0)
        if abs(ang_w) <= 2.0 * math.pi + 0.05:
            ang_deg = math.degrees(ang_w) % 360.0
        else:
            ang_deg = ang_w % 360.0
        snapped = (round(ang_deg / 90.0) * 90) % 360
        is_gen = bool(ch_info.get("is_generated") if isinstance(ch_info, dict) else getattr(ch_info, "is_generated", False))
        raw_cidx = ch_info.get("char_idx") if isinstance(ch_info, dict) else getattr(ch_info, "char_idx", None)
        cidx = int(raw_cidx) if isinstance(raw_cidx, int) else fallback_idx
        out.append((cidx, bx0, by0, bx1, by1, ch, is_gen, snapped))
    out.sort(key=lambda item: item[0])
    return out


def _repair_vlm_footnote_symbols_from_native(
    html_code: str,
    page_chars: Sequence[Any],
    page_size: tuple[float, float],
    table_bbox: BBox,
) -> str:
    """在原生 PDF 字符印证时修复 VLM 误识别的脚注符号（\\$ -> §，|| -> ‖）。"""
    if not html_code or ("\\$" not in html_code and "||" not in html_code) or not page_chars:
        return html_code
    if page_size[0] <= 0 or page_size[1] <= 0:
        return html_code
    kept = _extract_native_table_visible_chars(page_chars, table_bbox)
    if not kept:
        return html_code
    native_compact = "".join(
        ch.lower() for _cidx, _x0, _y0, _x1, _y1, ch, _g, _a in kept if ch.isalnum() or ch in ("§", "‖", "%", ")")
    )
    has_section = "§" in native_compact
    has_dbar = "‖" in native_compact
    if not has_section and not has_dbar:
        return html_code

    def _ctx_norm(prefix: str) -> str:
        """规范化脚注符号前的短上下文以核对原生字符流。"""
        return "".join(ch.lower() for ch in prefix if ch.isalnum() or ch in ("%", ")"))[-24:]

    parts = re.split(r"(<[^>]+>)", html_code)
    in_eq = False
    changed = False
    for idx, seg in enumerate(parts):
        if seg.startswith("<"):
            sl = seg.lower()
            if sl.startswith("<eq"):
                in_eq = True
            elif sl.startswith("</eq"):
                in_eq = False
            continue
        if in_eq or ("\\$" not in seg and "||" not in seg):
            continue
        unesc = html.unescape(seg)
        rebuilt: list[str] = []
        last = 0
        seg_changed = False
        for match in _FOOTNOTE_CORRUPTED_RE.finditer(unesc):
            tok = match.group(0)
            target = "§" if tok == "\\$" else "‖"
            allowed = has_section if target == "§" else has_dbar
            ctx = _ctx_norm(unesc[: match.start()])
            if allowed and len(ctx) >= 8 and f"{ctx}{target}" in native_compact:
                rebuilt.append(unesc[last : match.start()])
                rebuilt.append(target)
                last = match.end()
                seg_changed = True
        if seg_changed:
            rebuilt.append(unesc[last:])
            parts[idx] = html.escape("".join(rebuilt), quote=False)
            changed = True
    return "".join(parts) if changed else html_code


def _build_native_cell_line_segments(
    page_chars: Sequence[Any],
    table_bbox: BBox,
) -> tuple[list[_NativeCellLineSeg], float, float]:
    """构建表格框内按列切分的水平文本片段，并吸收行内上下标字符。"""
    kept = _extract_native_table_visible_chars(page_chars, table_bbox)
    non_space = [item for item in kept if not item[5].isspace() and item[5] not in ("\r", "\n")]
    if not non_space:
        return [], 0.0, 0.0
    rot_cnt = sum(1 for item in non_space if item[7] in (90, 270))
    if rot_cnt / len(non_space) >= 0.5:
        return [], 0.0, 0.0

    explicit_space_after_cidx: set[int] = set()
    prev_non_space_cidx: int | None = None
    for cidx, _x0, _y0, _x1, _y1, ch, is_gen, _a in kept:
        if ch in (" ", "\xa0"):
            if not is_gen and prev_non_space_cidx is not None:
                explicit_space_after_cidx.add(prev_non_space_cidx)
        elif not ch.isspace():
            prev_non_space_cidx = cidx

    alnum_heights = [item[4] - item[2] for item in non_space if item[5].isalnum() and item[4] > item[2]]
    ref_h = max(4.0, statistics.median(alnum_heights) if alnum_heights else 8.0)

    normal_chars = [item for item in non_space if (item[4] - item[2]) >= 0.72 * ref_h]
    small_chars = [item for item in non_space if (item[4] - item[2]) < 0.72 * ref_h]
    if not normal_chars:
        normal_chars = list(non_space)
        small_chars = []

    normal_chars.sort(key=lambda item: (item[2] + item[4]) / 2.0)
    bands: list[list[tuple[int, float, float, float, float, str, bool, int]]] = []
    band_centers: list[float] = []
    for item in normal_chars:
        cy = (item[2] + item[4]) / 2.0
        if bands and abs(cy - band_centers[-1]) <= 0.45 * ref_h:
            bands[-1].append(item)
            band_centers[-1] = statistics.mean((p[2] + p[4]) / 2.0 for p in bands[-1])
        else:
            bands.append([item])
            band_centers.append(cy)

    band_bounds = [(min(p[2] for p in b), max(p[4] for p in b), min(p[1] for p in b), max(p[3] for p in b)) for b in bands]
    for item in small_chars:
        cx = (item[1] + item[3]) / 2.0
        cy = (item[2] + item[4]) / 2.0
        best_idx: int | None = None
        best_dist = float("inf")
        for b_idx, (by0, by1, bx0, bx1) in enumerate(band_bounds):
            if (by0 - 0.35 * ref_h) <= cy <= (by1 + 0.35 * ref_h):
                x_dist = 0.0 if bx0 <= cx <= bx1 else min(abs(cx - bx0), abs(cx - bx1))
                if x_dist <= 1.5 * ref_h and (x_dist, abs(cy - band_centers[b_idx])) < (best_dist, float("inf")):
                    best_dist = x_dist
                    best_idx = b_idx
        if best_idx is not None:
            bands[best_idx].append(item)
        else:
            bands.append([item])
            band_centers.append(cy)
            band_bounds.append((item[2], item[4], item[1], item[3]))

    segs: list[_NativeCellLineSeg] = []
    col_gap = max(1.2 * ref_h, 8.0)
    for band in bands:
        band.sort(key=lambda p: p[1])
        groups: list[list[tuple[int, float, float, float, float, str, bool, int]]] = [[band[0]]]
        for cur in band[1:]:
            prev = groups[-1][-1]
            if cur[1] - prev[3] > col_gap:
                groups.append([cur])
            else:
                groups[-1].append(cur)
        for grp in groups:
            text_parts: list[str] = []
            first_word_end_x = grp[-1][3]
            seen_space = False
            prev_p: tuple[int, float, float, float, float, str, bool, int] | None = None
            for cur_p in grp:
                if prev_p is not None:
                    gap = cur_p[1] - prev_p[3]
                    is_lig_tail = "".join(text_parts[-3:]).lower().endswith(("fi", "fl", "ff", "ffi", "ffl"))
                    need_space = gap > 0.18 * ref_h or (
                        prev_p[0] in explicit_space_after_cidx
                        and gap > 0.05 * ref_h
                        and not (gap <= 0.05 * ref_h and is_lig_tail and cur_p[5].islower())
                    )
                    if need_space:
                        if not seen_space:
                            first_word_end_x = prev_p[3]
                            seen_space = True
                        text_parts.append(" ")
                text_parts.append(cur_p[5])
                prev_p = cur_p
            seg_text = "".join(text_parts).strip()
            seg_norm = re.sub(r"[^a-z0-9]", "", seg_text.lower())
            if not seg_norm:
                continue
            sx0 = min(p[1] for p in grp)
            sy0 = min(p[2] for p in grp)
            sx1 = max(p[3] for p in grp)
            sy1 = max(p[4] for p in grp)
            segs.append(
                _NativeCellLineSeg(
                    x0=sx0,
                    y0=sy0,
                    x1=sx1,
                    y1=sy1,
                    text=seg_text,
                    norm=seg_norm,
                    first_word_w=max(0.0, first_word_end_x - sx0),
                    ref_h=ref_h,
                )
            )

    segs.sort(key=lambda s: (s.y_center, s.x0))
    pitches: list[float] = []
    for idx, seg_a in enumerate(segs):
        for seg_b in segs[idx + 1 :]:
            dy = seg_b.y_center - seg_a.y_center
            if dy > 3.0 * ref_h:
                break
            if dy >= 0.8 * ref_h and abs(seg_a.x0 - seg_b.x0) <= 2.5 * ref_h:
                pitches.append(dy)
                break
    table_median_pitch = statistics.median(pitches) if pitches else 0.0
    return segs, ref_h, table_median_pitch


def _index_cell_inner_norm(cell_inner: str) -> tuple[str, list[int]]:
    """跳过 HTML 标签并解码实体，返回归一化字母数字串与原始结束偏移。"""
    norm_chars: list[str] = []
    raw_ends: list[int] = []
    for match in _CELL_TOKEN_RE.finditer(cell_inner):
        tok = match.group(0)
        if tok.startswith("<"):
            continue
        decoded = html.unescape(tok) if tok.startswith("&") and tok.endswith(";") else tok
        for ch in decoded:
            if ch.isalnum():
                norm_chars.append(ch.lower())
                raw_ends.append(match.end())
    return "".join(norm_chars), raw_ends


def _match_stacked_cell_segments(
    cell_norm: str,
    segs: list[_NativeCellLineSeg],
    ref_h: float,
) -> list[_NativeCellLineSeg] | None:
    """将归一化单元格文本匹配到同列左对齐的垂直堆叠原生片段序列。"""
    total_len = len(cell_norm)
    n_segs = len(segs)
    for start_idx, seg0 in enumerate(segs):
        if not seg0.norm or not cell_norm.startswith(seg0.norm):
            continue
        matched = [seg0]
        pos = len(seg0.norm)
        cur_idx = start_idx
        while pos < total_len:
            cur = matched[-1]
            found_idx: int | None = None
            for nxt_idx in range(cur_idx + 1, n_segs):
                nxt = segs[nxt_idx]
                dy = nxt.y_center - cur.y_center
                if dy > 5.0 * ref_h:
                    break
                if dy < 0.5 * ref_h or abs(nxt.x0 - seg0.x0) > 2.5 * ref_h:
                    continue
                if cell_norm.startswith(nxt.norm, pos):
                    found_idx = nxt_idx
                    break
                # Stop if an intervening line in the same column breaks continuity.
                break
            if found_idx is None:
                break
            matched.append(segs[found_idx])
            pos += len(segs[found_idx].norm)
            cur_idx = found_idx
        if pos == total_len and len(matched) >= 2:
            return matched
    return None


def _insert_br_in_cell_inner(
    cell_inner: str,
    matched: list[_NativeCellLineSeg],
    break_indices: list[int],
    raw_ends: list[int],
) -> str:
    """按从右向左顺序在单元格原始 HTML 的片段接缝处插入 <br> 标签。"""
    norm_cursor = 0
    seam_info: dict[int, tuple[int, str]] = {}
    for seg_idx, seg in enumerate(matched[:-1]):
        norm_cursor += len(seg.norm)
        m_trail = re.search(r"[^A-Za-z0-9\s]+$", seg.text)
        trail = m_trail.group(0) if m_trail else ""
        seam_info[seg_idx] = (norm_cursor, trail)

    edits: list[tuple[int, int, str]] = []
    for seg_idx in break_indices:
        norm_pos, trail = seam_info[seg_idx]
        if norm_pos <= 0 or norm_pos > len(raw_ends):
            continue
        raw_pos = raw_ends[norm_pos - 1]
        # Advance past trailing punctuation belonging to s_i (e.g., '.', ')', ',').
        for pch in trail:
            while raw_pos < len(cell_inner) and cell_inner[raw_pos] in (" ", "\t"):
                break
            if raw_pos < len(cell_inner) and cell_inner[raw_pos] == pch:
                raw_pos += 1
            else:
                break
        # Step past closing inline tags (e.g., </sup>) attached to s_i.
        close_m = _CELL_CLOSING_INLINE_TAG_RE.match(cell_inner[raw_pos:])
        if close_m is not None:
            raw_pos += close_m.end()
        gap_end = raw_pos
        while gap_end < len(cell_inner) and cell_inner[gap_end] in (" ", "\t", "\r", "\n"):
            gap_end += 1
        edits.append((raw_pos, gap_end, "<br>"))

    if not edits:
        return cell_inner
    out = cell_inner
    for start, end, rep in sorted(edits, key=lambda item: item[0], reverse=True):
        out = out[:start] + rep + out[end:]
    return out


def _restore_table_cell_line_breaks_from_native(
    html_code: str,
    page_chars: Sequence[Any],
    page_size: tuple[float, float],
    table_bbox: BBox,
) -> str:
    """为多条目堆叠表格单元格保守恢复单元格内 <br> 换行。"""
    if not html_code or not page_chars or page_size[0] <= 0 or page_size[1] <= 0:
        return html_code
    segs, ref_h, table_median_pitch = _build_native_cell_line_segments(page_chars, table_bbox)
    if len(segs) < 2:
        return html_code

    def _replace_cell(match: re.Match[str]) -> str:
        """按原生堆叠片段证据决定是否为单个单元格插入换行。"""
        inner = match.group("inner")
        if _SKIP_BR_CELL_HINT_RE.search(inner):
            return match.group(0)
        cell_norm, raw_ends = _index_cell_inner_norm(inner)
        if len(cell_norm) < 12:
            return match.group(0)
        matched = _match_stacked_cell_segments(cell_norm, segs, ref_h)
        if matched is None:
            return match.group(0)

        col_min_x0 = min(s.x0 for s in matched)
        matched_max_x1 = max(s.x1 for s in matched)
        y_lo = matched[0].y0 - 2.0 * ref_h
        y_hi = matched[-1].y1 + 2.0 * ref_h
        next_col_xs = [s.x0 for s in segs if s.x0 > matched_max_x1 + 2.0 and s.y1 >= y_lo and s.y0 <= y_hi]
        next_col_x0 = min(next_col_xs) if next_col_xs else float(table_bbox[2])
        col_max_x1 = max(
            (s.x1 for s in segs if abs(s.x0 - col_min_x0) <= 2.5 * ref_h and s.x1 <= next_col_x0 - 2.0),
            default=matched_max_x1,
        )
        col_max_x1 = max(col_max_x1, matched_max_x1)
        col_width = col_max_x1 - col_min_x0
        cell_pitches = [
            matched[i + 1].y_center - matched[i].y_center
            for i in range(len(matched) - 1)
            if matched[i + 1].y_center - matched[i].y_center >= 0.8 * ref_h
        ]
        base_pitch = min(cell_pitches) if len(cell_pitches) >= 2 else table_median_pitch

        breaks: list[int] = []
        for i in range(len(matched) - 1):
            cur = matched[i]
            nxt = matched[i + 1]
            cur_text = cur.text.rstrip()
            nxt_text = nxt.text.lstrip()
            # Safety guards: never break hyphenations, lowercase comma continuations, or hanging indents.
            if cur_text.endswith("-"):
                continue
            if cur_text.endswith(",") and nxt_text[:1].islower():
                continue
            if nxt.x0 > cur.x0 + 0.4 * ref_h:
                continue

            is_list_item = bool(_CELL_LIST_ITEM_RE.match(nxt_text))
            dy = nxt.y_center - cur.y_center
            is_pitch_jump = base_pitch >= 0.9 * ref_h and dy > 1.35 * base_pitch
            starts_new = (
                nxt_text[:1].isupper()
                or nxt_text[:1].isdigit()
                or nxt_text.lower().startswith(("www.", "http"))
                or cur_text.endswith((".", "?", "!"))
            )
            is_ragged_short = (
                col_width >= 4.0 * ref_h
                and starts_new
                and cur.x1 < col_max_x1 - 0.10 * col_width
                and (cur.x1 + 0.35 * ref_h + nxt.first_word_w) < (col_max_x1 - 0.4 * ref_h)
            )
            if is_list_item or is_pitch_jump or is_ragged_short:
                breaks.append(i)

        if not breaks:
            return match.group(0)
        updated_inner = _insert_br_in_cell_inner(inner, matched, breaks, raw_ends)
        if updated_inner == inner:
            return match.group(0)
        return f"<{match.group('tag')}{match.group('attrs')}>{updated_inner}</{match.group('tag')}>"

    return _HTML_CELL_RE.sub(_replace_cell, html_code)


def _postprocess_vlm_table_html_for_window(
    model_list: list[list[dict[str, Any]]],
    pdf_pages: list[PDFPage],
    images_list: list[dict[str, Any]],
    *,
    parse_mode: Literal["txt", "ocr"],
    page_text_geometries: list[PDFPageTextGeometry | None] | None = None,
) -> None:
    """对窗口内表格应用 VLM 专属修复、原生 <br> 恢复及纯文本表情符号归一化。"""
    for page_idx, (page_blocks, pdf_page, image_dict) in enumerate(
        zip(model_list, pdf_pages, images_list, strict=True)
    ):
        if not any(
            block.get("type") == BlockType.TABLE and isinstance(block.get("content"), str) and block["content"].strip()
            for block in page_blocks
        ):
            continue
        raw_size = getattr(pdf_page, "size", None)
        page_size = (
            (float(raw_size[0]), float(raw_size[1]))
            if isinstance(raw_size, (list, tuple)) and len(raw_size) == 2
            else None
        )
        render_scale = float(image_dict.get("scale", 1.0) or 1.0)
        page_chars: Sequence[Any] | None = None
        for block in page_blocks:
            if block.get("type") != BlockType.TABLE:
                continue
            raw_html = block.get("content")
            if not isinstance(raw_html, str) or not raw_html.strip():
                continue
            is_native_tbody = block.pop("_table_source", None) == "native" or "<tbody>" in raw_html.lower()
            updated = raw_html if is_native_tbody else _unmerge_underlined_mean_sd_fractions(raw_html)
            if parse_mode == "txt" and page_size is not None:
                table_bbox = _sidecar_bbox_to_page_bbox(block.get("bbox"), page_size, render_scale)
                if table_bbox is not None:
                    if page_chars is None:
                        geom = page_text_geometries[page_idx] if page_text_geometries is not None else None
                        if geom is None:
                            geom = pdf_page.get_chars_with_geometry()
                            if page_text_geometries is not None:
                                page_text_geometries[page_idx] = geom
                        page_chars = geom.chars
                    if page_chars:
                        if not is_native_tbody:
                            updated = _restore_vlm_table_spaces_from_native(updated, page_chars, page_size, table_bbox)
                            updated = _repair_vlm_footnote_symbols_from_native(updated, page_chars, page_size, table_bbox)
                        updated = _restore_table_cell_line_breaks_from_native(updated, page_chars, page_size, table_bbox)
            updated = _transcribe_table_html_emojis(updated)
            if updated != raw_html:
                block["content"] = updated


@dataclass(frozen=True)
class _NativeTablePrioritySummary:
    """记录单个窗口内原生表格优先解析的稳定统计。"""

    total: int = 0
    accepted: int = 0
    complex_fallbacks: int = 0
    rejected: int = 0
    errors: int = 0
    removed_internal_text: int = 0
    removed_formula_blocks: int = 0
    removed_formula_layout_items: int = 0


def _has_non_empty_table_content(block: dict[str, Any]) -> bool:
    """判断表格块是否已经持有可直接输出的非空内容。"""

    content = block.get("content")
    return isinstance(content, str) and bool(content.strip())


def _mark_native_table_complex_entries(
    table_entries: list[dict[str, Any]],
    page_blocks: list[dict[str, Any]],
    page_size: tuple[int, int],
) -> None:
    """按现有归属几何标记含模型语义对象或重叠表格的候选。"""

    for block in page_blocks:
        block_type = block.get("type")
        if block_type not in _NATIVE_TABLE_ALWAYS_COMPLEX_BLOCK_TYPES:
            continue
        block_bbox = _bbox_to_pixel_bbox(block.get("bbox"), page_size)
        if block_bbox is None:
            continue
        owner = _select_table_owner(block_bbox, table_entries)
        if owner is not None:
            owner["complex_reasons"].add(str(block.get("type")))

    for entry_index, table_entry in enumerate(table_entries):
        table_bbox = table_entry["table_bbox"]
        for peer_entry in table_entries[entry_index + 1 :]:
            peer_bbox = peer_entry["table_bbox"]
            overlap_bbox = _table_bbox_intersection(table_bbox, peer_bbox)
            if overlap_bbox is None:
                continue
            overlap_area = float(overlap_bbox[2] - overlap_bbox[0]) * float(overlap_bbox[3] - overlap_bbox[1])
            table_area = float(table_bbox[2] - table_bbox[0]) * float(table_bbox[3] - table_bbox[1])
            peer_area = float(peer_bbox[2] - peer_bbox[0]) * float(peer_bbox[3] - peer_bbox[1])
            smaller_area = min(table_area, peer_area)
            if smaller_area <= 0 or overlap_area / smaller_area < _NATIVE_TABLE_OVERLAP_FALLBACK_COVERAGE:
                continue
            table_entry["complex_reasons"].add("overlapping_table")
            peer_entry["complex_reasons"].add("overlapping_table")


def _remove_native_table_internal_text_blocks(
    page_blocks: list[dict[str, Any]],
    accepted_entries: list[dict[str, Any]],
    page_size: tuple[int, int],
) -> int:
    """删除已被原生 HTML 完整吸收的重复正文块，并保留视觉注释。"""

    if not accepted_entries:
        return 0

    removed_count = 0
    retained_blocks: list[dict[str, Any]] = []
    for block in page_blocks:
        if block.get("type") not in _NATIVE_TABLE_INTERNAL_TEXT_BLOCK_TYPES:
            retained_blocks.append(block)
            continue
        block_bbox = _bbox_to_pixel_bbox(block.get("bbox"), page_size)
        if block_bbox is None:
            retained_blocks.append(block)
            continue
        owner = _select_table_owner(block_bbox, accepted_entries)
        if owner is None or calculate_overlap_area_in_bbox1_area_ratio(block_bbox, owner["table_bbox"]) < (
            _NATIVE_TABLE_INTERNAL_BLOCK_COVERAGE
        ):
            retained_blocks.append(block)
            continue
        removed_count += 1

    page_blocks[:] = retained_blocks
    return removed_count


def _remove_native_table_formula_items(
    page_blocks: list[dict[str, Any]],
    layout_res: list[dict[str, Any]],
    accepted_entries: list[dict[str, Any]],
    page_size: tuple[int, int],
) -> tuple[int, int]:
    """原子删除 Medium/High 原生命中表内的公式 block 与原始 layout 项。"""

    if not accepted_entries:
        return 0, 0

    removed_block_count = 0
    retained_blocks: list[dict[str, Any]] = []
    for block in page_blocks:
        if block.get("type") not in _NATIVE_TABLE_FORMULA_BLOCK_TYPES:
            retained_blocks.append(block)
            continue
        block_bbox = _bbox_to_pixel_bbox(block.get("bbox"), page_size)
        if block_bbox is None or _select_table_owner(block_bbox, accepted_entries) is None:
            retained_blocks.append(block)
            continue
        removed_block_count += 1
    page_blocks[:] = retained_blocks

    removed_layout_count = 0
    retained_layout_items: list[dict[str, Any]] = []
    for layout_item in layout_res:
        label = str(layout_item.get("label") or layout_item.get("type") or "")
        if label not in _NATIVE_TABLE_FORMULA_LAYOUT_LABELS:
            retained_layout_items.append(layout_item)
            continue
        formula_bbox = _bbox_to_pixel_bbox(layout_item.get("bbox"), page_size)
        if formula_bbox is None or _select_table_owner(formula_bbox, accepted_entries) is None:
            retained_layout_items.append(layout_item)
            continue
        removed_layout_count += 1
    layout_res[:] = retained_layout_items
    return removed_block_count, removed_layout_count


_SLANET_PUA_OR_REPL_RE = re.compile(r"[\uE000-\uF8FF\uFFFD]")
_SLANET_MIN_CHAR_COVERAGE = 0.98
_SLANET_MIN_NUMERIC_RECALL = 0.99
_SLANET_CROP_PAD_PX = 10


def _slanet_native_tables_enabled() -> bool:
    """判断 Stage-2 slanet-plus 原生填表开关是否启用（默认关闭，仅显式开启）。"""
    raw = os.getenv("MINERU_SLANET_NATIVE_TABLES")
    if raw is None:
        return False
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _table_contains_formula_layout_item(
    table_bbox: BBox,
    layout_res: Sequence[dict[str, Any]],
) -> bool:
    """判断表格像素框内是否包含公式版面检测项。"""
    tx0, ty0, tx1, ty1 = (float(v) for v in table_bbox)
    for item in layout_res:
        label = str(item.get("label") or item.get("type") or "")
        if label not in _NATIVE_TABLE_FORMULA_LAYOUT_LABELS:
            continue
        raw_box = item.get("bbox")
        if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
            continue
        cx = (float(raw_box[0]) + float(raw_box[2])) / 2.0
        cy = (float(raw_box[1]) + float(raw_box[3])) / 2.0
        if tx0 <= cx <= tx1 and ty0 <= cy <= ty1:
            return True
    return False


def _extract_slanet_native_table_lines(
    page_chars: Sequence[Any],
    crop_pdf_box: tuple[float, float, float, float],
    scale_x: float,
    scale_y: float,
) -> tuple[list[list[Any]], str, bool]:
    """从裁剪框内的原生水平文本行构造供 slanet 使用的局部检测条目。"""
    cx0, cy0, cx1, cy1 = crop_pdf_box
    crop_w_px = (cx1 - cx0) * scale_x
    crop_h_px = (cy1 - cy0) * scale_y
    kept: list[tuple[int, float, float, float, float, bool, str]] = []
    has_unsafe_font = False
    for fallback_idx, ch_info in enumerate(page_chars):
        rm = ch_info.get("text_render_mode") if isinstance(ch_info, dict) else getattr(ch_info, "text_render_mode", None)
        is_vis = ch_info.get("text_is_visible") if isinstance(ch_info, dict) else getattr(ch_info, "text_is_visible", None)
        if rm in (3, 7) or is_vis is False:
            continue
        raw_box = ch_info.get("bbox") if isinstance(ch_info, dict) else getattr(ch_info, "bbox", None)
        if hasattr(raw_box, "bbox"):
            raw_box = raw_box.bbox
        if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
            continue
        bx0, by0, bx1, by1 = (float(v) for v in raw_box)
        mx, my = (bx0 + bx1) / 2.0, (by0 + by1) / 2.0
        if not (cx0 <= mx <= cx1 and cy0 <= my <= cy1):
            continue
        ch = str((ch_info.get("char") if isinstance(ch_info, dict) else getattr(ch_info, "char", "")) or "")
        if not ch:
            continue
        if "\u0002" in ch:
            ch = ch.replace("\u0002", "-")
        if not ch.isspace():
            if is_proprietary_symbol_font_name(extract_char_font_name(ch_info)):
                has_unsafe_font = True
            if DISALLOWED_CONTROL_CHAR_RE.search(ch) or _SLANET_PUA_OR_REPL_RE.search(ch):
                has_unsafe_font = True
        raw_w = ch_info.get("writing_angle") if isinstance(ch_info, dict) else getattr(ch_info, "writing_angle", None)
        raw_rot = ch_info.get("rotation") if isinstance(ch_info, dict) else getattr(ch_info, "rotation", None)
        ang_w = float(raw_w or 0.0)
        if raw_w is not None and ang_w != 0.0 and abs(ang_w) <= 2.0 * math.pi + 0.05:
            ang_deg = abs(math.degrees(ang_w)) % 180.0
        else:
            ang_deg = abs(float(raw_rot or ang_w)) % 180.0
        vertical = 45.0 <= ang_deg <= 135.0
        if vertical:
            has_unsafe_font = True
        raw_cidx = ch_info.get("char_idx") if isinstance(ch_info, dict) else getattr(ch_info, "char_idx", None)
        cidx = int(raw_cidx) if isinstance(raw_cidx, int) else fallback_idx
        kept.append((cidx, bx0, by0, bx1, by1, vertical, ch))

    if not kept:
        return [], "", has_unsafe_font

    kept.sort(key=lambda item: item[0])
    native_full_text = " ".join("".join(item[6] for item in kept if item[6] != "\x00").split())

    segments: list[tuple[float, float, float, float, str]] = []
    cur_chars: list[str] = []
    cur_box: list[float] | None = None
    prev: tuple[int, float, float, float, float, bool, str] | None = None
    pending_space = False

    def _flush() -> None:
        """结束当前水平片段并写入裁剪框内线段列表。"""
        nonlocal cur_box
        if cur_box is not None and cur_chars:
            txt = "".join(cur_chars).strip()
            if txt:
                segments.append((cur_box[0], cur_box[1], cur_box[2], cur_box[3], txt))
        cur_chars.clear()
        cur_box = None

    for item in kept:
        _cidx, bx0, by0, bx1, by1, vertical, ch = item
        if ch in ("\r", "\n"):
            _flush()
            pending_space = False
            prev = None
            continue
        if ch in (" ", "\t", "\xa0"):
            pending_space = True
            continue
        if prev is not None and cur_box is not None:
            _pidx, pbx0, pby0, pbx1, pby1, pvert, _pch = prev
            span_h = (bx1 - bx0) if vertical else (by1 - by0)
            prev_h = (pbx1 - pbx0) if pvert else (pby1 - pby0)
            ref_h = max(4.0, max(span_h, prev_h))
            line_axis = ((bx0 + bx1) / 2.0) if vertical else ((by0 + by1) / 2.0)
            prev_axis = ((pbx0 + pbx1) / 2.0) if pvert else ((pby0 + pby1) / 2.0)
            adv_s, adv_e = (by0, by1) if vertical else (bx0, bx1)
            prev_s, prev_e = (pby0, pby1) if pvert else (pbx0, pbx1)
            gap = max(0.0, adv_s - prev_e, prev_s - adv_e)
            is_new_line = (
                vertical != pvert
                or abs(line_axis - prev_axis) > 0.55 * ref_h
                or ((not vertical) and bx0 < pbx0 - 0.5 * ref_h)
            )
            if is_new_line:
                _flush()
                pending_space = False
            elif pending_space or gap > 0.16 * ref_h:
                if cur_chars and cur_chars[-1] != " ":
                    cur_chars.append(" ")
                pending_space = False
        else:
            pending_space = False

        cur_chars.append(ch)
        if cur_box is None:
            cur_box = [bx0, by0, bx1, by1]
        else:
            cur_box[0] = min(cur_box[0], bx0)
            cur_box[1] = min(cur_box[1], by0)
            cur_box[2] = max(cur_box[2], bx1)
            cur_box[3] = max(cur_box[3], by1)
        prev = item
    _flush()

    ocr_entries: list[list[Any]] = []
    for sx0, sy0, sx1, sy1, txt in segments:
        px0 = max(0.0, (sx0 - cx0) * scale_x)
        py0 = max(0.0, (sy0 - cy0) * scale_y)
        px1 = min(crop_w_px, (sx1 - cx0) * scale_x)
        py1 = min(crop_h_px, (sy1 - cy0) * scale_y)
        if px1 <= px0 or py1 <= py0:
            continue
        quad = [[px0, py0], [px1, py0], [px1, py1], [px0, py1]]
        ocr_entries.append([quad, html.escape(txt), 1.0])

    return ocr_entries, native_full_text, has_unsafe_font


def _check_slanet_native_table_gate(
    html_code: str,
    native_full_text: str,
    table_page: Any,
    table_bbox: BBox,
    *,
    decoded_char_indices: frozenset[int] = frozenset(),
) -> str | None:
    """以严格的结构、字符覆盖率与数值召回闸门校验 slanet 原生填表 HTML。"""
    trimmed = _trim_medium_table_html(html_code)
    if not trimmed or "<table" not in trimmed.lower():
        return "empty_html"
    if DISALLOWED_CONTROL_CHAR_RE.search(trimmed):
        return "control_chars"
    parser = _NativeTableHtmlInspector()
    try:
        parser.feed(trimmed)
        parser.close()
    except Exception:
        return "malformed_html"

    widths = [w for w in parser.row_widths if w > 0]
    if len(widths) < 2:
        return "too_few_rows"
    if max(widths, default=0) < 2:
        return "collapsed_single_col"
    if len(set(widths)) != 1:
        return "non_rectangular"

    html_text = " ".join(c for c in parser.cell_texts if c)
    if not html_text:
        return "empty_cells"

    native_ns = "".join(native_full_text.split()).lower()
    if native_ns:
        html_ns = "".join(html_text.split()).lower()
        nc = Counter(native_ns)
        hc = Counter(html_ns)
        matched_chars = sum(min(cnt, hc.get(ch, 0)) for ch, cnt in nc.items())
        if matched_chars / len(native_ns) < _SLANET_MIN_CHAR_COVERAGE:
            return f"low_char_coverage:{matched_chars / len(native_ns):.4f}"

    native_nums = Counter(_NATIVE_TABLE_NUM_TOKEN_RE.findall(native_full_text))
    if native_nums:
        html_nums = Counter(_NATIVE_TABLE_NUM_TOKEN_RE.findall(html_text))
        matched_nums = sum(min(cnt, html_nums.get(tok, 0)) for tok, cnt in native_nums.items())
        total_nums = sum(native_nums.values())
        if matched_nums / total_nums < _SLANET_MIN_NUMERIC_RECALL:
            return f"low_numeric_recall:{matched_nums / total_nums:.4f}"

    return _native_table_rejection_reason(
        trimmed,
        table_page,
        table_bbox,
        decoded_char_indices=decoded_char_indices,
    )


_SIBLING_CAPTION_BLOCK_TYPES = frozenset({"caption", BlockType.TABLE_CAPTION, RAW_CAPTION})
_CAPTION_EDGE_MAX_HEIGHT_RATIO = 0.15


def _clip_table_bbox_for_sibling_captions(
    table_pdf_bbox: BBox,
    page_blocks: Sequence[dict[str, Any]] | None,
    native_page_size: tuple[float, float],
) -> BBox:
    """裁剪被相邻题注块重叠的表格上下边缘（最多裁剪高度的 15%）。"""
    if not page_blocks:
        return table_pdf_bbox
    pw, ph = native_page_size
    if pw <= 0 or ph <= 0:
        return table_pdf_bbox
    tx0, ty0, tx1, ty1 = (float(v) for v in table_pdf_bbox)
    orig_th = ty1 - ty0
    if orig_th <= 0 or tx1 <= tx0:
        return table_pdf_bbox
    max_trim = orig_th * _CAPTION_EDGE_MAX_HEIGHT_RATIO
    new_ty0, new_ty1 = ty0, ty1
    for block in page_blocks:
        if block.get("type") not in _SIBLING_CAPTION_BLOCK_TYPES:
            continue
        raw_box = block.get("bbox")
        if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
            continue
        bx0, by0, bx1, by1 = (float(v) for v in raw_box)
        if bx1 <= bx0 or by1 <= by0:
            continue
        if all(0.0 <= v <= 1.0 for v in (bx0, by0, bx1, by1)):
            cx0, cy0, cx1, cy1 = bx0 * pw, by0 * ph, bx1 * pw, by1 * ph
        else:
            cx0, cy0, cx1, cy1 = bx0, by0, bx1, by1
        if cx1 <= tx0 or cx0 >= tx1:
            continue
        # Top-edge overlap (caption starts at/above top edge and ends within top 15% of table).
        if cy0 <= ty0 + 0.02 * orig_th and ty0 < cy1 <= ty0 + max_trim and cy1 < new_ty1 - 4.0:
            new_ty0 = max(new_ty0, cy1)
        # Bottom-edge overlap (caption ends at/below bottom edge and starts within bottom 15% of table).
        elif cy1 >= ty1 - 0.02 * orig_th and ty1 - max_trim <= cy0 < ty1 and cy0 > new_ty0 + 4.0:
            new_ty1 = min(new_ty1, cy0)
    return (tx0, new_ty0, tx1, new_ty1)


def _try_recover_slanet_native_table(
    *,
    wireless_table_model: Any,
    page_np_image: np.ndarray,
    table_pixel_bbox: BBox,
    table_pdf_bbox: BBox,
    table_page: Any,
    native_page_size: tuple[float, float],
    angle: int,
    layout_res: Sequence[dict[str, Any]],
    sentinel_map: dict[str, str],
    decoded_char_indices: frozenset[int],
    page_blocks: Sequence[dict[str, Any]] | None = None,
) -> tuple[str | None, str]:
    """尝试执行 Stage-2 CPU slanet-plus 结构识别与原生填表，返回 HTML 或拒绝原因。"""
    if not _slanet_native_tables_enabled():
        return None, "disabled"
    if angle != 0:
        return None, "rotated"
    if wireless_table_model is None or not callable(getattr(wireless_table_model, "predict", None)):
        return None, "model_unavailable"
    if _table_contains_formula_layout_item(table_pixel_bbox, layout_res):
        return None, "formula_overlap"

    ih, iw = page_np_image.shape[:2]
    pw, ph = native_page_size
    if iw <= 0 or ih <= 0 or pw <= 0 or ph <= 0:
        return None, "invalid_size"

    sx, sy = iw / pw, ih / ph
    clipped_pdf_bbox = _clip_table_bbox_for_sibling_captions(table_pdf_bbox, page_blocks, native_page_size)
    pad_top = 0 if clipped_pdf_bbox[1] > table_pdf_bbox[1] else _SLANET_CROP_PAD_PX
    pad_bot = 0 if clipped_pdf_bbox[3] < table_pdf_bbox[3] else _SLANET_CROP_PAD_PX
    base_py0 = clipped_pdf_bbox[1] * sy if pad_top == 0 else table_pixel_bbox[1]
    base_py1 = clipped_pdf_bbox[3] * sy if pad_bot == 0 else table_pixel_bbox[3]

    px0 = max(0, int(math.floor(table_pixel_bbox[0])) - _SLANET_CROP_PAD_PX)
    py0 = max(0, int(math.floor(base_py0)) - pad_top)
    px1 = min(iw, int(math.ceil(table_pixel_bbox[2])) + _SLANET_CROP_PAD_PX)
    py1 = min(ih, int(math.ceil(base_py1)) + pad_bot)
    if px1 <= px0 or py1 <= py0:
        return None, "empty_crop"

    crop_pdf_box = (px0 / sx, py0 / sy, px1 / sx, py1 / sy)
    ocr_entries, native_full_text, has_unsafe_font = _extract_slanet_native_table_lines(
        table_page.geometry.chars, crop_pdf_box, sx, sy
    )
    if has_unsafe_font:
        return None, "unsafe_font_or_vertical"
    if len(ocr_entries) < 4:
        return None, "too_few_lines"

    crop_rgb = page_np_image[py0:py1, px0:px1].copy()
    if crop_rgb.size == 0:
        return None, "empty_crop"

    pred_html, _cell_bboxes, _logic_points, _elapse = wireless_table_model.predict(crop_rgb, ocr_entries)
    if not pred_html:
        return None, "slanet_empty"

    trimmed = _trim_medium_table_html(pred_html)
    if sentinel_map:
        for sentinel, decoded_text in sentinel_map.items():
            trimmed = trimmed.replace(sentinel, html.escape(decoded_text, quote=False))
    reason = _check_slanet_native_table_gate(
        trimmed,
        native_full_text,
        table_page,
        clipped_pdf_bbox,
        decoded_char_indices=decoded_char_indices,
    )
    if reason is not None:
        return None, reason
    return trimmed, "accepted"


_VECTOR_BANDED_CONTINUATION_TAIL_RE = re.compile(
    r"(?:-|–|—|,|/|&|\b(?:by|of|to|in|on|for|and|or|the|a|an|with|from|as|at))$",
    re.IGNORECASE,
)
_VBCharTuple = tuple[int, float, float, float, float, str]


def _vector_banded_tables_enabled() -> bool:
    """判断 Stage-2b 矢量横线/色带原生表格恢复开关是否启用（默认关闭，仅显式开启）。"""
    raw = os.getenv("MINERU_VECTOR_BANDED_TABLES")
    if raw is None:
        return False
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _vb_raw_box(val: Any, *, allow_flat_y: bool = False) -> tuple[float, float, float, float] | None:
    """将矩形对象或四元序列校验并转换为浮点边界框。"""
    if hasattr(val, "bbox"):
        val = val.bbox
    if not isinstance(val, (list, tuple)) or len(val) != 4:
        return None
    x0, y0, x1, y1 = (float(v) for v in val)
    if x1 <= x0:
        return None
    return (x0, y0, x1, y1) if (y1 >= y0 if allow_flat_y else y1 > y0) else None


def _vb_merge_1d(vals: list[float], tol: float = 4.5) -> list[float]:
    """按给定容差聚类合并一维坐标并返回各簇均值。"""
    if not vals:
        return []
    sv = sorted(vals)
    groups: list[list[float]] = [[sv[0]]]
    for v in sv[1:]:
        if v - groups[-1][-1] <= tol:
            groups[-1].append(v)
        else:
            groups.append([v])
    return [sum(g) / len(g) for g in groups]


def _vb_group_chars_into_lines(chars: list[_VBCharTuple]) -> list[tuple[float, float, float, list[_VBCharTuple]]]:
    """按垂直中心容差将表格内可见字符聚类为按行排序的字符行。"""
    nonsp = [c for c in chars if not c[5].isspace()]
    if not nonsp:
        return []
    nonsp.sort(key=lambda c: ((c[2] + c[4]) / 2.0, c[1]))
    groups: list[list[_VBCharTuple]] = []
    for it in nonsp:
        cy = (it[2] + it[4]) / 2.0
        ih = max(4.0, it[4] - it[2])
        if groups:
            g = groups[-1]
            g_cy = sum((c[2] + c[4]) / 2.0 for c in g) / len(g)
            g_h = max(4.0, max(c[4] - c[2] for c in g))
            if abs(cy - g_cy) <= 0.55 * max(ih, g_h):
                g.append(it)
                continue
        groups.append([it])
    out: list[tuple[float, float, float, list[_VBCharTuple]]] = []
    for g in groups:
        g.sort(key=lambda c: c[1])
        gy0 = min(c[2] for c in g)
        gy1 = max(c[4] for c in g)
        out.append((gy0, (gy0 + gy1) / 2.0, gy1, g))
    out.sort(key=lambda item: item[1])
    return out


def _vb_line_chars_to_text(line_chars: list[_VBCharTuple]) -> str:
    """按横坐标间距将单行字符拼接为保留词间空格的文本。"""
    if not line_chars:
        return ""
    ordered = sorted(line_chars, key=lambda c: c[1])
    parts = [ordered[0][5]]
    for prev, cur in zip(ordered, ordered[1:]):
        ref_h = max(4.0, prev[4] - prev[2], cur[4] - cur[2])
        if cur[1] - prev[3] > 0.16 * ref_h:
            parts.append(" ")
        parts.append(cur[5])
    return "".join(parts).strip()


def _vb_chars_to_cell_html(subset: list[_VBCharTuple]) -> str:
    """将单元格字符子集按行转义并用 <br> 连接为 HTML 文本。"""
    lines = _vb_group_chars_into_lines(subset)
    parts = [html.escape(_vb_line_chars_to_text(lc), quote=False) for _, _, _, lc in lines]
    return "<br>".join(p for p in parts if p)


def _vb_line_crosses_boundary(line_chars: list[_VBCharTuple], bx: float, *, max_gap: float = 10.0) -> bool:
    """判断单行连续文本是否跨越指定的列分界横坐标。"""
    nonsp = sorted((c for c in line_chars if not c[5].isspace()), key=lambda c: c[1])
    if len(nonsp) < 2:
        return False
    for c in nonsp:
        if c[1] < bx < c[3]:
            return True
    for prev, cur in zip(nonsp, nonsp[1:]):
        if prev[3] <= bx <= cur[1] and (cur[1] - prev[3]) <= max_gap:
            return True
    return False


def _vb_find_header_col_bounds(
    bands: list[tuple[float, float, list[_VBCharTuple]]],
    tx0: float,
    tx1: float,
) -> tuple[int | None, list[tuple[float, float]]]:
    """定位多列表头色带并结合正文字符密度谷值估计列边界。"""
    hdr_idx: int | None = None
    raw_gaps: list[tuple[float, float]] = []
    for idx, (_ya, _yb, bchars) in enumerate(bands):
        nonsp = sorted((c for c in bchars if not c[5].isspace()), key=lambda c: c[1])
        if len(nonsp) < 4:
            continue
        gaps: list[tuple[float, float]] = []
        max_x1 = nonsp[0][3]
        for c in nonsp[1:]:
            if c[1] - max_x1 >= 12.0:
                gaps.append((max_x1, c[1]))
            max_x1 = max(max_x1, c[3])
        if len(gaps) >= 2:
            hdr_idx = idx
            raw_gaps = gaps
            break
    if hdr_idx is None:
        return None, []

    body_nonsp: list[_VBCharTuple] = []
    for _ya, _yb, bchars in bands[hdr_idx + 1 :]:
        for _ly0, _lcy, _ly1, lchars in _vb_group_chars_into_lines(bchars):
            if all(_vb_line_crosses_boundary(lchars, (g0 + g1) / 2.0) for g0, g1 in raw_gaps):
                continue
            body_nonsp.extend(lchars)

    starts: list[float] = [tx0]
    for g0, g1 in raw_gaps:
        lo = max(tx0 + 2.0, g0 - 2.0)
        hi = min(tx1 - 2.0, g1 + 1.0)
        if hi <= lo:
            starts.append(g1 - 2.0)
            continue
        step = 0.5
        n_bins = max(1, int(math.ceil((hi - lo) / step)))
        counts = [0] * (n_bins + 1)
        for c in body_nonsp:
            if c[3] < lo or c[1] > hi:
                continue
            b0 = max(0, int(math.floor((c[1] - lo) / step)))
            b1 = min(n_bins, int(math.ceil((c[3] - lo) / step)))
            for b in range(b0, b1 + 1):
                counts[b] += 1
        target = g1 - 2.0
        min_cnt = min(counts)
        best_x = target
        best_dist = float("inf")
        for b, cnt in enumerate(counts):
            if cnt == min_cnt:
                x = lo + b * step
                if x <= g1 - 0.5 and abs(x - target) < best_dist:
                    best_dist = abs(x - target)
                    best_x = x
        if best_dist == float("inf"):
            best_x = max(g0 + 0.5, g1 - 2.0)
        starts.append(best_x)

    col_bounds = [(starts[i], starts[i + 1] if i + 1 < len(starts) else tx1) for i in range(len(starts))]
    return hdr_idx, col_bounds


def _vb_assign_col(cx: float, col_bounds: list[tuple[float, float]]) -> int:
    """根据字符中心横坐标将其分配到对应的列索引。"""
    for i, (cx0, cx1) in enumerate(col_bounds):
        if cx0 <= cx < cx1 or (i == len(col_bounds) - 1 and cx >= cx0):
            return i
    return 0


def _try_recover_vector_banded_native_table(
    *,
    table_page: Any,
    vector_geometry: PDFPageVectorGeometry | None,
    table_pixel_bbox: BBox,
    table_pdf_bbox: BBox,
    native_page_size: tuple[float, float],
    angle: int,
    layout_res: Sequence[dict[str, Any]],
    page_blocks: Sequence[dict[str, Any]] | None = None,
    sentinel_map: dict[str, str] | None = None,
    decoded_char_indices: frozenset[int] = frozenset(),
) -> tuple[str | None, str]:
    """尝试执行 Stage-2b 矢量横线与色带原生表格恢复，并经过严格守恒闸门校验。"""
    if not _vector_banded_tables_enabled():
        return None, "disabled"
    if angle != 0:
        return None, "rotated"
    if _table_contains_formula_layout_item(table_pixel_bbox, layout_res):
        return None, "formula_overlap"
    if vector_geometry is None:
        return None, "no_vector_geometry"

    clipped = _clip_table_bbox_for_sibling_captions(table_pdf_bbox, page_blocks, native_page_size)
    tx0, ty0, tx1, ty1 = clipped
    tw = tx1 - tx0
    if tw <= 10.0 or ty1 - ty0 <= 10.0:
        return None, "empty_bbox"

    ocr_entries_sp, _native_ignored, has_unsafe = _extract_slanet_native_table_lines(
        table_page.geometry.chars, clipped, 1.0, 1.0
    )
    if has_unsafe:
        return None, "unsafe_font_or_vertical"

    h_rules: list[float] = []
    banners: list[tuple[float, float, float, float]] = []
    for ln in getattr(vector_geometry, "drawing_lines", ()) or ():
        if getattr(ln, "orientation", "") != "horizontal":
            continue
        rb = _vb_raw_box(getattr(ln, "bbox", None), allow_flat_y=True)
        if rb is None:
            continue
        ox0, ox1 = max(rb[0], tx0), min(rb[2], tx1)
        cy = (rb[1] + rb[3]) / 2.0
        lh = rb[3] - rb[1]
        if ox1 - ox0 >= 0.70 * tw and ty0 - 4.0 <= cy <= ty1 + 4.0:
            if lh >= 6.0:
                banners.append((ox0, rb[1], ox1, rb[3]))
                h_rules.extend([rb[1], rb[3]])
            else:
                h_rules.append(cy)

    for pi in getattr(vector_geometry, "path_infos", ()) or ():
        rects = list(getattr(pi, "rectangle_bboxes", ()) or ())
        if not rects:
            rb = _vb_raw_box(getattr(pi, "bbox", None))
            if rb is not None:
                rects.append(rb)
        for rect in rects:
            rb = _vb_raw_box(rect)
            if rb is None:
                continue
            ox0, ox1 = max(rb[0], tx0), min(rb[2], tx1)
            rh = rb[3] - rb[1]
            if ox1 - ox0 >= 0.70 * tw and 6.0 <= rh <= 45.0 and ty0 - 4.0 <= rb[1] and rb[3] <= ty1 + 4.0:
                banners.append((ox0, rb[1], ox1, rb[3]))
                h_rules.extend([rb[1], rb[3]])

    raw_sorted: list[_VBCharTuple] = []
    for i, c in enumerate(table_page.geometry.chars):
        rm = c.get("text_render_mode") if isinstance(c, dict) else getattr(c, "text_render_mode", None)
        is_vis = c.get("text_is_visible") if isinstance(c, dict) else getattr(c, "text_is_visible", None)
        if rm in (3, 7) or is_vis is False:
            continue
        rb = _vb_raw_box(c.get("bbox") if isinstance(c, dict) else getattr(c, "bbox", None))
        if rb is None:
            continue
        mx, my = (rb[0] + rb[2]) / 2.0, (rb[1] + rb[3]) / 2.0
        if tx0 <= mx <= tx1 and ty0 <= my <= ty1:
            ch = str((c.get("char") if isinstance(c, dict) else getattr(c, "char", "")) or "")
            if not ch or ch == "\x00":
                continue
            if "\u0002" in ch:
                ch = ch.replace("\u0002", "-")
            raw_cidx = c.get("char_idx") if isinstance(c, dict) else getattr(c, "char_idx", None)
            cidx = int(raw_cidx) if isinstance(raw_cidx, int) else i
            raw_sorted.append((cidx, rb[0], rb[1], rb[2], rb[3], ch))
    raw_sorted.sort(key=lambda item: item[0])
    native_full_text = " ".join(html.unescape(entry[1]) for entry in ocr_entries_sp if entry[1])
    tchars = [item for item in raw_sorted if not item[5].isspace()]
    if not tchars:
        return None, "no_chars"

    all_lines = _vb_group_chars_into_lines(tchars)
    safe_h_rules: list[float] = []
    for y in h_rules:
        bisected = [
            (ly0, ly1) for ly0, _lcy, ly1, _lc in all_lines if (ly0 + 0.15 * (ly1 - ly0)) < y < (ly1 - 0.15 * (ly1 - ly0))
        ]
        if bisected:
            by0 = min(item[0] for item in bisected) - 2.0
            by1 = max(item[1] for item in bisected) + 2.0
            banners.append((tx0, by0, tx1, by1))
            safe_h_rules.extend([by0, by1])
        else:
            safe_h_rules.append(y)

    y_cuts = _vb_merge_1d([ty0, ty1, *safe_h_rules], tol=4.5)
    if len(y_cuts) < 4:
        return None, "too_few_y_cuts"

    bands: list[tuple[float, float, list[_VBCharTuple]]] = []
    for ya, yb in zip(y_cuts, y_cuts[1:]):
        if yb - ya < 6.0:
            continue
        bchars = [c for c in tchars if ya <= (c[2] + c[4]) / 2.0 < yb]
        if bchars:
            bands.append((ya, yb, bchars))

    hdr_idx, col_bounds = _vb_find_header_col_bounds(bands, tx0, tx1)
    if hdr_idx is None or len(col_bounds) < 2:
        return None, "no_multicolumn_header"

    n_cols = len(col_bounds)
    hdr_band = bands[hdr_idx]
    hdr_lines = _vb_group_chars_into_lines(hdr_band[2])
    if len(hdr_lines) >= 2:
        for _ly0, _lcy, _ly1, lchars in hdr_lines:
            nonsp = sorted(lchars, key=lambda c: c[1])
            seg_cnt = 1
            for prev, cur in zip(nonsp, nonsp[1:]):
                ref_h = max(4.0, prev[4] - prev[2], cur[4] - cur[2])
                if cur[1] - prev[3] >= max(5.0, 0.75 * ref_h):
                    seg_cnt += 1
            if seg_cnt > n_cols:
                return None, "nested_subheaders"

    hdr_cells: list[list[_VBCharTuple]] = [[] for _ in range(n_cols)]
    for c in hdr_band[2]:
        hdr_cells[_vb_assign_col((c[1] + c[3]) / 2.0, col_bounds)].append(c)
    if sum(1 for cc in hdr_cells if cc) < 2:
        return None, "header_single_col"

    html_rows: list[str] = [f"<tr>{''.join(f'<th>{_vb_chars_to_cell_html(cc)}</th>' for cc in hdr_cells)}</tr>"]

    def _emit_row(cells_by_col: list[list[_VBCharTuple]]) -> None:
        """将按列分桶的字符输出为一行 HTML 表格单元格。"""
        if not any(cells_by_col):
            return
        html_rows.append(f"<tr>{''.join(f'<td>{_vb_chars_to_cell_html(cc)}</td>' for cc in cells_by_col)}</tr>")

    for ya, yb, bchars in bands[hdr_idx + 1 :]:
        b_cy = (ya + yb) / 2.0
        in_banner_rect = any(b[1] - 2.0 <= b_cy <= b[3] + 2.0 for b in banners)
        lines = _vb_group_chars_into_lines(bchars)
        if not lines:
            continue

        if len(lines) == 1:
            lchars = lines[0][3]
            if _vb_line_crosses_boundary(lchars, col_bounds[0][1]) and (
                in_banner_rect or all(_vb_assign_col((c[1] + c[3]) / 2.0, col_bounds) == 0 for c in lchars[:2])
            ):
                html_rows.append(f'<tr><td colspan="{n_cols}">{_vb_chars_to_cell_html(lchars)}</td></tr>')
                continue
            col0_has = any(_vb_assign_col((c[1] + c[3]) / 2.0, col_bounds) == 0 for c in lchars)
            if not col0_has and n_cols >= 3 and _vb_line_crosses_boundary(lchars, col_bounds[1][1]):
                html_rows.append(f'<tr><td></td><td colspan="{n_cols - 1}">{_vb_chars_to_cell_html(lchars)}</td></tr>')
                continue

        if in_banner_rect and all(_vb_line_crosses_boundary(lc, col_bounds[0][1]) for _, _, _, lc in lines):
            html_rows.append(f'<tr><td colspan="{n_cols}">{_vb_chars_to_cell_html(bchars)}</td></tr>')
            continue

        cur_cells: list[list[_VBCharTuple]] = [[] for _ in range(n_cols)]
        prev_col0_has = False
        prev_col0_y1: float | None = None
        prev_col0_text = ""

        for ly0, _lcy, ly1, lchars in lines:
            line_cols: list[list[_VBCharTuple]] = [[] for _ in range(n_cols)]
            for c in lchars:
                line_cols[_vb_assign_col((c[1] + c[3]) / 2.0, col_bounds)].append(c)

            if not line_cols[0] and line_cols[1] and n_cols >= 3 and _vb_line_crosses_boundary(lchars, col_bounds[1][1]):
                _emit_row(cur_cells)
                cur_cells = [[] for _ in range(n_cols)]
                prev_col0_has = False
                prev_col0_y1 = None
                prev_col0_text = ""
                html_rows.append(f'<tr><td></td><td colspan="{n_cols - 1}">{_vb_chars_to_cell_html(lchars)}</td></tr>')
                continue

            col0_text = _vb_line_chars_to_text(line_cols[0])
            if col0_text and any(cur_cells):
                ref_h = max(6.0, ly1 - ly0)
                vert_break = prev_col0_y1 is not None and (ly0 - prev_col0_y1) > 0.9 * ref_h
                starts_fresh_label = col0_text[0].isupper() or col0_text[0].isdigit()
                prev_incomplete = bool(prev_col0_text and _VECTOR_BANDED_CONTINUATION_TAIL_RE.search(prev_col0_text))
                has_peer_col = any(line_cols[k] for k in range(1, n_cols))
                should_split = (
                    (not prev_col0_has)
                    or vert_break
                    or (starts_fresh_label and not prev_incomplete and has_peer_col)
                )
                if should_split:
                    _emit_row(cur_cells)
                    cur_cells = [[] for _ in range(n_cols)]
                    prev_col0_text = ""

            for k in range(n_cols):
                cur_cells[k].extend(line_cols[k])
            if col0_text:
                prev_col0_has = True
                prev_col0_y1 = ly1
                prev_col0_text = f"{prev_col0_text} {col0_text}".strip()
            else:
                prev_col0_has = False

        _emit_row(cur_cells)

    proto_html = f"<table><tbody>{''.join(html_rows)}</tbody></table>"
    if sentinel_map:
        for sentinel, decoded_text in sentinel_map.items():
            proto_html = proto_html.replace(sentinel, html.escape(decoded_text, quote=False))
    reason = _check_slanet_native_table_gate(
        proto_html,
        native_full_text,
        table_page,
        clipped,
        decoded_char_indices=decoded_char_indices,
    )
    if reason is not None:
        return None, reason
    return proto_html, "accepted"


def _apply_native_txt_table_priority(
    model_list: list[list[dict[str, Any]]],
    images_layout_res: list[list[dict[str, Any]]],
    pdf_pages: list[PDFPage],
    images_list: list[dict[str, Any]],
    *,
    effort: Literal["medium", "high"],
    page_text_geometries: list[PDFPageTextGeometry | None] | None = None,
    page_vector_geometries: list[PDFPageVectorGeometry | None] | None = None,
    page_snapshots: PageSnapshotCache | None = None,
    pdf_bytes: bytes | None = None,
    np_images: list[np.ndarray] | None = None,
    page_icon_replacements: list[dict[int, str]] | None = None,
    page_offset: int = 0,
    wireless_table_model_getter: Callable[[], Any] | None = None,
) -> _NativeTablePrioritySummary:
    """在 Medium/High TXT 模型表格识别前回填高置信原生 HTML。"""

    total = 0
    accepted = 0
    complex_fallbacks = 0
    rejected = 0
    errors = 0
    removed_internal_text = 0
    removed_formula_blocks = 0
    removed_formula_layout_items = 0

    for page_idx, (page_blocks, layout_res, pdf_page, image_dict) in enumerate(
        zip(model_list, images_layout_res, pdf_pages, images_list, strict=True)
    ):
        page_size = _normalize_page_size(image_dict["img_pil"])
        table_entries: list[dict[str, Any]] = []
        for block in page_blocks:
            if block.get("type") != BlockType.TABLE:
                continue
            total += 1
            table_bbox = _bbox_to_pixel_bbox(block.get("bbox"), page_size)
            if table_bbox is None:
                rejected += 1
                continue
            table_entries.append(
                {
                    "table_block": block,
                    "table_bbox": table_bbox,
                    "complex_reasons": set(),
                }
            )

        if not table_entries:
            continue

        _mark_native_table_complex_entries(
            table_entries,
            page_blocks,
            page_size,
        )
        for table_entry in table_entries:
            if table_entry["complex_reasons"]:
                logger.debug(
                    "Hybrid native table kept model fallback for complex content: "
                    f"page_idx={page_idx}, bbox={table_entry['table_block'].get('bbox')}, "
                    f"reasons={sorted(table_entry['complex_reasons'])}"
                )
        eligible_entries = [entry for entry in table_entries if not entry["complex_reasons"]]
        complex_fallbacks += len(table_entries) - len(eligible_entries)
        if not eligible_entries:
            continue

        try:
            page_text_geometry = page_text_geometries[page_idx] if page_text_geometries is not None else None
            vector_geometry = page_vector_geometries[page_idx] if page_vector_geometries is not None else None
            snapshot_entry = get_page_snapshot_entry(
                page_snapshots,
                page_idx,
                pdf_page,
                geometry=page_text_geometry,
                vector_geometry=vector_geometry,
            )
            if snapshot_entry is not None:
                # 表格恢复仍消费其真实可变 geometry，但不提前把该兼容副本放进窗口正文缓存。
                full_snapshot = snapshot_entry.get_full_snapshot(pdf_page)
                table_page = prepare_table_page(pdf_page, snapshot=full_snapshot)
                vector_geometry = full_snapshot.vector_geometry
            else:
                if vector_geometry is None:
                    vector_geometry = pdf_page.get_vector_geometry()
                table_page = prepare_table_page(pdf_page, geometry=page_text_geometry, vector_geometry=vector_geometry)
                page_text_geometry = table_page.geometry
                if page_text_geometries is not None:
                    page_text_geometries[page_idx] = page_text_geometry
                if page_vector_geometries is not None:
                    page_vector_geometries[page_idx] = vector_geometry
            native_page_size = table_page.page_size
            render_scale = float(image_dict.get("scale", 1.0) or 1.0)
        except Exception as exc:
            errors += len(eligible_entries)
            logger.warning(
                "Hybrid native table page primitives failed and kept model fallback: "
                f"page_idx={page_idx}, tables={len(eligible_entries)}, error={exc}"
            )
            continue

        page_np_image = np_images[page_idx] if np_images is not None else np.asarray(image_dict["img_pil"])
        icon_replacements = build_page_icon_font_replacements(
            table_page.geometry.chars,
            pdf_bytes,
            page_offset + page_idx,
            page_np_image,
            render_scale,
        )
        if page_icon_replacements is not None:
            page_icon_replacements[page_idx] = icon_replacements
        if icon_replacements:
            patched_chars, sentinel_map = apply_icon_replacements_to_chars(
                table_page.geometry.chars,
                icon_replacements,
                single_char_sentinels=True,
            )
            recovery_page = replace(table_page, geometry=replace(table_page.geometry, chars=patched_chars))
            decoded_char_indices = frozenset(icon_replacements.keys())
        else:
            sentinel_map = {}
            recovery_page = table_page
            decoded_char_indices = frozenset()

        accepted_entries: list[dict[str, Any]] = []
        cached_wireless_model: Any = None
        wireless_model_resolved = False
        for table_entry in eligible_entries:
            table_block = table_entry["table_block"]
            table_bbox = _sidecar_bbox_to_page_bbox(
                table_block.get("bbox"),
                native_page_size,
                render_scale,
            )
            if table_bbox is None:
                rejected += 1
                continue
            table_angle = _normalize_visual_block_angle(table_block.get("angle", 0))
            native_ok = False
            had_error = False
            try:
                result = recover_table_region(recovery_page, table_bbox, angle=table_angle)
            except PDFTableRecoveryError as exc:
                errors += 1
                had_error = True
                logger.warning(
                    "Hybrid native table recovery failed and kept model fallback: "
                    f"page_idx={page_idx}, bbox={table_block.get('bbox')}, error={exc}"
                )
                result = None
            if result is not None and result.html.strip():
                table_html = result.html
                if sentinel_map:
                    for sentinel, decoded_text in sentinel_map.items():
                        table_html = table_html.replace(sentinel, html.escape(decoded_text, quote=False))
                if DISALLOWED_CONTROL_CHAR_RE.search(table_html):
                    logger.debug(
                        "Hybrid native table rejected due to disallowed control characters and kept model fallback: "
                        f"page_idx={page_idx}, bbox={table_block.get('bbox')}"
                    )
                else:
                    rejection_reason = _native_table_rejection_reason(
                        table_html,
                        table_page,
                        table_bbox,
                        decoded_char_indices=decoded_char_indices,
                    )
                    if rejection_reason is None:
                        table_block["content"] = table_html
                        table_block["_table_source"] = "native"
                        accepted_entries.append(table_entry)
                        accepted += 1
                        native_ok = True
                        logger.debug(
                            "Hybrid native table accepted: "
                            f"page_idx={page_idx}, bbox={table_block.get('bbox')}, "
                            f"source={result.source}, confidence={result.confidence:.3f}"
                        )
                    else:
                        logger.debug(
                            f"Hybrid native table rejected ({rejection_reason}) and kept model fallback: "
                            f"page_idx={page_idx}, bbox={table_block.get('bbox')}"
                        )
            else:
                logger.debug(
                    f"Hybrid native table rejected and kept model fallback: page_idx={page_idx}, bbox={table_block.get('bbox')}"
                )

            if (
                not native_ok
                and effort == "high"
                and wireless_table_model_getter is not None
                and _slanet_native_tables_enabled()
            ):
                if not wireless_model_resolved:
                    wireless_model_resolved = True
                    try:
                        cached_wireless_model = wireless_table_model_getter()
                    except Exception as exc:
                        logger.debug(f"Stage-2 slanet table model unavailable: {exc}")
                        cached_wireless_model = None
                try:
                    slanet_html, slanet_reason = _try_recover_slanet_native_table(
                        wireless_table_model=cached_wireless_model,
                        page_np_image=page_np_image,
                        table_pixel_bbox=table_entry["table_bbox"],
                        table_pdf_bbox=table_bbox,
                        table_page=recovery_page,
                        native_page_size=native_page_size,
                        angle=table_angle,
                        layout_res=layout_res,
                        sentinel_map=sentinel_map,
                        decoded_char_indices=decoded_char_indices,
                        page_blocks=page_blocks,
                    )
                except Exception as exc:
                    slanet_html, slanet_reason = None, f"error:{type(exc).__name__}"
                    logger.debug(f"Stage-2 slanet native table failed: page_idx={page_idx}, error={exc}")
                if slanet_html is not None:
                    table_block["content"] = slanet_html
                    table_block["_table_source"] = "native"
                    accepted_entries.append(table_entry)
                    accepted += 1
                    native_ok = True
                    logger.debug(
                        f"Hybrid Stage-2 slanet native table accepted: page_idx={page_idx}, bbox={table_block.get('bbox')}"
                    )
                else:
                    logger.debug(
                        f"Hybrid Stage-2 slanet native table rejected ({slanet_reason}): "
                        f"page_idx={page_idx}, bbox={table_block.get('bbox')}"
                    )

            if not native_ok and effort == "high" and _vector_banded_tables_enabled():
                try:
                    vb_html, vb_reason = _try_recover_vector_banded_native_table(
                        table_page=recovery_page,
                        vector_geometry=vector_geometry,
                        table_pixel_bbox=table_entry["table_bbox"],
                        table_pdf_bbox=table_bbox,
                        native_page_size=native_page_size,
                        angle=table_angle,
                        layout_res=layout_res,
                        page_blocks=page_blocks,
                        sentinel_map=sentinel_map,
                        decoded_char_indices=decoded_char_indices,
                    )
                except Exception as exc:
                    vb_html, vb_reason = None, f"error:{type(exc).__name__}"
                    logger.debug(f"Stage-2b vector-banded native table failed: page_idx={page_idx}, error={exc}")
                if vb_html is not None:
                    table_block["content"] = vb_html
                    table_block["_table_source"] = "native"
                    accepted_entries.append(table_entry)
                    accepted += 1
                    native_ok = True
                    logger.debug(
                        f"Hybrid Stage-2b vector-banded native table accepted: "
                        f"page_idx={page_idx}, bbox={table_block.get('bbox')}"
                    )
                else:
                    logger.debug(
                        f"Hybrid Stage-2b vector-banded native table rejected ({vb_reason}): "
                        f"page_idx={page_idx}, bbox={table_block.get('bbox')}"
                    )

            if not native_ok and not had_error:
                rejected += 1

        page_removed_formula_blocks, page_removed_formula_layout_items = _remove_native_table_formula_items(
            page_blocks,
            layout_res,
            accepted_entries,
            page_size,
        )
        removed_formula_blocks += page_removed_formula_blocks
        removed_formula_layout_items += page_removed_formula_layout_items

        removed_internal_text += _remove_native_table_internal_text_blocks(
            page_blocks,
            accepted_entries,
            page_size,
        )

    return _NativeTablePrioritySummary(
        total=total,
        accepted=accepted,
        complex_fallbacks=complex_fallbacks,
        rejected=rejected,
        errors=errors,
        removed_internal_text=removed_internal_text,
        removed_formula_blocks=removed_formula_blocks,
        removed_formula_layout_items=removed_formula_layout_items,
    )


def _split_native_high_table_blocks(
    model_list: list[list[dict[str, Any]]],
) -> tuple[list[list[dict[str, Any]]], list[list[dict[str, Any]]]]:
    """从 High VLM 输入逐项移除原生命中的表格和目录块，并写入临时源顺序。"""

    preextracted_types = {BlockType.TABLE, BlockType.INDEX}
    vlm_blocks_list: list[list[dict[str, Any]]] = []
    accepted_tables_list: list[list[dict[str, Any]]] = []
    for page_blocks in model_list:
        accepted_tables = [
            block for block in page_blocks if block.get("type") in preextracted_types and _has_non_empty_table_content(block)
        ]
        if not accepted_tables:
            vlm_blocks_list.append(page_blocks)
            accepted_tables_list.append([])
            continue

        accepted_ids = {id(block) for block in accepted_tables}
        vlm_blocks: list[dict[str, Any]] = []
        for source_order, block in enumerate(page_blocks):
            block[_NATIVE_HIGH_SOURCE_ORDER_KEY] = source_order
            if id(block) not in accepted_ids:
                vlm_blocks.append(block)
        vlm_blocks_list.append(vlm_blocks)
        accepted_tables_list.append(accepted_tables)
    return vlm_blocks_list, accepted_tables_list


def _restore_native_high_table_blocks(
    vlm_results: list[Any],
    accepted_tables_list: list[list[dict[str, Any]]],
) -> list[list[Any]]:
    """按临时源顺序把原生表格插回 High VLM 后处理结果。"""

    if len(vlm_results) != len(accepted_tables_list):
        raise ValueError("Hybrid high VLM result count does not match native table page count")

    restored_pages: list[list[Any]] = []
    for page_results, accepted_tables in zip(vlm_results, accepted_tables_list, strict=True):
        restored_blocks = list(page_results)
        for table_block in sorted(
            accepted_tables,
            key=lambda block: int(block[_NATIVE_HIGH_SOURCE_ORDER_KEY]),
        ):
            source_order = int(table_block[_NATIVE_HIGH_SOURCE_ORDER_KEY])
            insert_at = len(restored_blocks)
            for block_idx, block in enumerate(restored_blocks):
                block_order = block.get(_NATIVE_HIGH_SOURCE_ORDER_KEY) if isinstance(block, dict) else None
                if isinstance(block_order, int) and block_order > source_order:
                    insert_at = block_idx
                    break
            restored_blocks.insert(insert_at, table_block)
        restored_pages.append(restored_blocks)
    return restored_pages


def _apply_table_rotate_labels(
    table_items: list[dict[str, Any]],
    rotate_labels: list[str],
) -> None:
    """按分类输入顺序将表格旋转角写回原始 layout 检测项。"""
    if len(rotate_labels) != len(table_items):
        raise ValueError("Hybrid table orientation result count mismatch")
    for table_item, rotate_label in zip(table_items, rotate_labels):
        table_item["layout_item"]["angle"] = int(rotate_label or "0")


def _detect_table_angle_from_pdf_lines(
    pdf_lines: list[dict[str, Any]],
    table_bbox: BBox,
    *,
    page_rotation: int,
) -> int | None:
    """将原生文本角度转换到页面视觉坐标系，满足强众数门槛时返回表格角度。"""
    angle_counts: Counter[int] = Counter()
    for pdf_line in pdf_lines:
        try:
            raw_bbox = pdf_line.get("bbox")
            line_bbox = getattr(raw_bbox, "bbox", raw_bbox)
            if line_bbox is None or len(line_bbox) != 4:
                continue
            x0, y0, x1, y1 = [float(value) for value in line_bbox]
            if x1 <= x0 or y1 <= y0:
                continue

            line_text = "".join(str(pdf_span.get("text", "") or "") for pdf_span in pdf_line.get("spans", [])).strip()
            if not line_text:
                continue

            rotation = float(pdf_line.get("rotation", 0.0) or 0.0)
        except (AttributeError, TypeError, ValueError):
            continue

        if (
            calculate_overlap_area_in_bbox1_area_ratio(
                (x0, y0, x1, y1),
                table_bbox,
            )
            <= TABLE_TEXT_LINE_OVERLAP_THRESHOLD
        ):
            continue
        # 行框已应用页面 /Rotate，但 rotation 仍是原始文本角度；两者相加才是视觉方向。
        visual_angle = (math.degrees(rotation) + page_rotation) % 360
        if not math.isfinite(visual_angle):
            continue

        angle = int(round(visual_angle)) % 360
        if angle in TABLE_TEXT_ORIENTATION_ANGLES and abs((visual_angle - angle + 180) % 360 - 180) < 0.1:
            angle_counts[angle] += 1

    valid_line_count = sum(angle_counts.values())
    if valid_line_count < TABLE_TEXT_ORIENTATION_MIN_VALID_LINES:
        return None

    max_count = max(angle_counts.values())
    dominant_angles = [angle for angle, count in angle_counts.items() if count == max_count]
    if len(dominant_angles) != 1:
        return None
    if max_count / valid_line_count < TABLE_TEXT_ORIENTATION_MIN_DOMINANCE_RATIO:
        return None
    return dominant_angles[0]


def _resolve_txt_table_orientations(
    table_items: list[dict[str, Any]],
    pdf_pages: list[PDFPage],
    images_list: list[dict[str, Any]],
    page_text_geometries: list[PDFPageTextGeometry | None] | None = None,
    *,
    page_snapshots: PageSnapshotCache | None = None,
) -> list[dict[str, Any]]:
    """优先用原生 PDF 文本行写回表格角度，并返回需要视觉兜底的表格。"""
    fallback_table_items: list[dict[str, Any]] = []
    page_lines_cache: dict[int, list[dict[str, Any]] | None] = {}

    for table_item in table_items:
        page_idx = table_item.get("page_idx")
        if not isinstance(page_idx, int) or page_idx < 0 or page_idx >= len(pdf_pages) or page_idx >= len(images_list):
            fallback_table_items.append(table_item)
            continue

        try:
            pdf_page = pdf_pages[page_idx]
            page_rotation = pdf_page.rotation
            render_scale = float(images_list[page_idx].get("scale", 0) or 0)
            table_bbox = _sidecar_bbox_to_page_bbox(
                table_item["layout_item"].get("bbox"),
                tuple(float(value) for value in pdf_page.size),
                render_scale,
            )
        except Exception as exc:
            logger.warning(f"Hybrid txt table orientation falls back to visual model: page_idx={page_idx}, error={exc}")
            fallback_table_items.append(table_item)
            continue

        if table_bbox is None:
            fallback_table_items.append(table_item)
            continue

        if page_idx not in page_lines_cache:
            try:
                geometry = page_text_geometries[page_idx] if page_text_geometries is not None else None
                snapshot_entry = None
                geometry_failed = False
                try:
                    snapshot_entry = get_page_snapshot_entry(page_snapshots, page_idx, pdf_page, geometry=geometry)
                except Exception as exc:
                    geometry_failed = True
                    logger.debug(f"Hybrid table orientation uses plain chars after owned geometry failure: {exc}")
                if snapshot_entry is not None:
                    # 方向投票只需要粗行几何和文字，不物化整页 Char/font，也不读取路径或链接。
                    page_lines_cache[page_idx] = snapshot_entry.text_owner.get_line_summaries(0.7, 0.1)
                else:
                    if geometry is None and page_text_geometries is not None and not geometry_failed:
                        try:
                            geometry = pdf_page.get_chars_with_geometry()
                        except Exception as exc:
                            # 扩展几何失败不应让本来可成功的普通字符投票改走视觉模型。
                            logger.debug(f"Hybrid table orientation uses plain chars after geometry failure: {exc}")
                        else:
                            page_text_geometries[page_idx] = geometry
                    chars = geometry.chars if geometry is not None else pdf_page.get_chars()
                    page_lines_cache[page_idx] = get_lines_from_chars(chars)
            except Exception as exc:
                logger.warning(f"Hybrid txt table orientation falls back to visual model: page_idx={page_idx}, error={exc}")
                page_lines_cache[page_idx] = None

        pdf_lines = page_lines_cache[page_idx]
        if pdf_lines is None:
            fallback_table_items.append(table_item)
            continue

        table_angle = _detect_table_angle_from_pdf_lines(pdf_lines, table_bbox, page_rotation=page_rotation)
        if table_angle is None:
            fallback_table_items.append(table_item)
            continue
        table_item["layout_item"]["angle"] = table_angle

    return fallback_table_items


def _apply_table_orientations(
    table_items: list[dict[str, Any]],
    parse_mode: Literal["txt", "ocr"],
    pdf_pages: list[PDFPage],
    images_list: list[dict[str, Any]],
    hybrid_model: HybridLocalModelContext,
    page_text_geometries: list[PDFPageTextGeometry | None] | None = None,
    *,
    page_snapshots: PageSnapshotCache | None = None,
) -> None:
    """按解析模式写回表格角度，文本证据不足时批量调用视觉方向模型。"""
    if parse_mode == "txt":
        fallback_table_items = _resolve_txt_table_orientations(
            table_items,
            pdf_pages,
            images_list,
            page_text_geometries,
            **({"page_snapshots": page_snapshots} if page_snapshots is not None else {}),
        )
    elif parse_mode == "ocr":
        fallback_table_items = table_items
    else:
        raise ValueError(f"Unsupported parse mode: {parse_mode}")

    if not fallback_table_items:
        return

    rotate_labels = hybrid_model.table_orientation_cls_model.batch_predict(
        fallback_table_items,
        det_batch_size=BATCH_RATIO * OCR_DET_BASE_BATCH_SIZE,
        tqdm_enable=True,
    )
    _apply_table_rotate_labels(fallback_table_items, rotate_labels)


def _table_bbox_intersection(bbox1: BBox, bbox2: BBox) -> BBox | None:
    """计算两个 bbox 的有效交集，无重叠时返回 None。"""
    x0 = max(float(bbox1[0]), float(bbox2[0]))
    y0 = max(float(bbox1[1]), float(bbox2[1]))
    x1 = min(float(bbox1[2]), float(bbox2[2]))
    y1 = min(float(bbox1[3]), float(bbox2[3]))
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def _select_table_owner(
    item_bbox: BBox,
    table_entries: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """为本地 layout 对象匹配所属表格，多表命中时选择交叠面积最大的表格。"""
    center_x, center_y = _table_bbox_center(item_bbox)
    candidates: list[tuple[float, dict[str, Any]]] = []
    for table_entry in table_entries:
        table_bbox = table_entry["table_bbox"]
        if not (
            float(table_bbox[0]) <= center_x <= float(table_bbox[2])
            and float(table_bbox[1]) <= center_y <= float(table_bbox[3])
        ):
            continue
        overlap_bbox = _table_bbox_intersection(item_bbox, table_bbox)
        if overlap_bbox is None:
            continue
        overlap_area = float(overlap_bbox[2] - overlap_bbox[0]) * float(overlap_bbox[3] - overlap_bbox[1])
        candidates.append((overlap_area, table_entry))

    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0])[1]


def _build_table_external_mfr_inputs(
    images_formula_list: list[list[dict[str, Any]]],
    model_list: list[list[dict[str, Any]]],
    page_sizes: list[tuple[int, int]],
) -> list[list[dict[str, Any]]]:
    """按最终版面筛选 High/Xhigh 表外行内公式，保留原始公式供 OCR 遮罩使用。"""
    mfr_inputs: list[list[dict[str, Any]]] = []
    for formulas, blocks, page_size in zip(images_formula_list, model_list, page_sizes, strict=True):
        table_entries = []
        for block in blocks:
            if block.get("type") != BlockType.TABLE:
                continue
            bbox = block.get("bbox")
            if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                continue
            try:
                coordinates = tuple(float(value) for value in bbox)
            except (TypeError, ValueError):
                continue
            if not all(math.isfinite(value) for value in coordinates):
                continue
            if coordinates[2] <= coordinates[0] or coordinates[3] <= coordinates[1]:
                continue
            table_bbox = _bbox_to_pixel_bbox(coordinates, page_size)
            if table_bbox is not None:
                table_entries.append({"table_bbox": table_bbox})

        page_inputs = []
        for formula in formulas:
            if formula.get("label") != "inline_formula":
                continue
            # MFD 框已经处于页面像素空间；表格 angle 不改变其页面上的归属范围。
            formula_bbox = formula.get("bbox")
            if formula_bbox is not None and _select_table_owner(formula_bbox, table_entries) is not None:
                continue
            page_inputs.append({**formula, "bbox": list(formula_bbox) if formula_bbox is not None else None})
        mfr_inputs.append(page_inputs)
    return mfr_inputs


def _collect_medium_table_tasks(
    model_list: list[list[dict[str, Any]]],
    inline_formula_list: list[list[dict[str, Any]]],
    np_images: list[np.ndarray],
) -> list[dict[str, Any]]:
    """从当前窗口 model_list 收集表格任务，并提前消费表内图片和行内公式。"""
    table_tasks: list[dict[str, Any]] = []
    for page_idx, (page_model_list, page_inline_formulas, np_image) in enumerate(
        zip(model_list, inline_formula_list, np_images)
    ):
        image_h, image_w = np_image.shape[:2]
        page_size = (image_w, image_h)
        table_entries: list[dict[str, Any]] = []
        for block in page_model_list:
            if block.get("type") != BlockType.TABLE or _has_non_empty_table_content(block):
                continue
            pixel_bbox = _bbox_to_pixel_bbox(block.get("bbox"), page_size)
            table_bbox = normalize_to_int_bbox(pixel_bbox, image_size=(image_h, image_w))
            if table_bbox is None:
                continue
            x0, y0, x1, y1 = table_bbox
            table_crop = np_image[y0:y1, x0:x1].copy()
            if table_crop.size == 0:
                continue
            table_entries.append(
                {
                    "table_block": block,
                    "table_bbox": table_bbox,
                    "table_crop": table_crop,
                    "angle": _normalize_visual_block_angle(block.get("angle", 0)),
                    "inline_objects": [],
                }
            )

        if not table_entries:
            continue

        consumed_image_ids: set[int] = set()
        consumed_formula_ids: set[int] = set()
        for block in page_model_list:
            if block.get("type") != BlockType.IMAGE:
                continue
            image_bbox = _bbox_to_pixel_bbox(block.get("bbox"), page_size)
            if image_bbox is None:
                continue
            owner = _select_table_owner(image_bbox, table_entries)
            if owner is None:
                continue
            owner["inline_objects"].append(
                {
                    "kind": "image",
                    "page_bbox": image_bbox,
                    "score": float(block.get("score", 1.0) or 0.0),
                }
            )
            consumed_image_ids.add(id(block))

        for formula in page_inline_formulas:
            latex = _normalize_medium_content(formula.get("latex", ""))
            formula_bbox = _bbox_to_pixel_bbox(formula.get("bbox"), page_size)
            if formula_bbox is None:
                continue
            owner = _select_table_owner(formula_bbox, table_entries)
            if owner is None:
                continue
            owner["inline_objects"].append(
                {
                    "kind": "formula",
                    "page_bbox": formula_bbox,
                    "latex": latex,
                    "score": float(formula.get("score", 1.0) or 0.0),
                }
            )
            consumed_formula_ids.add(id(formula))

        # 匹配完成后立即删除原始对象；后续 OCR 或结构识别失败均不回滚。
        page_model_list[:] = [block for block in page_model_list if id(block) not in consumed_image_ids]
        page_inline_formulas[:] = [formula for formula in page_inline_formulas if id(formula) not in consumed_formula_ids]

        for table_entry in table_entries:
            table_bbox = table_entry["table_bbox"]
            table_crop = table_entry["table_crop"]
            angle = table_entry["angle"]
            crop_h, crop_w = table_crop.shape[:2]
            rotated_crop = _rotate_visual_block_image_to_upright(table_crop, angle)
            rotated_h, rotated_w = rotated_crop.shape[:2]
            prepared_objects: list[dict[str, Any]] = []
            for inline_object in table_entry["inline_objects"]:
                overlap_bbox = _table_bbox_intersection(inline_object["page_bbox"], table_bbox)
                if overlap_bbox is None:
                    continue
                relative_bbox = (
                    float(overlap_bbox[0]) - float(table_bbox[0]),
                    float(overlap_bbox[1]) - float(table_bbox[1]),
                    float(overlap_bbox[2]) - float(table_bbox[0]),
                    float(overlap_bbox[3]) - float(table_bbox[1]),
                )
                rotated_bbox = _rotate_medium_table_bbox(relative_bbox, crop_w, crop_h, angle)
                if inline_object["kind"] == "formula":
                    latex = inline_object["latex"]
                    content = f"<eq>{html.escape(latex)}</eq>" if latex else ""
                    token_bbox = rotated_bbox
                else:
                    image_src = _encode_page_crop_as_jpeg_data_uri(np_image, inline_object["page_bbox"], angle)
                    content = f'<img src="{image_src}"/>' if image_src else ""
                    token_bbox = _get_medium_table_virtual_image_bbox(
                        rotated_bbox,
                        (rotated_w, rotated_h),
                    )
                prepared_objects.append(
                    {
                        **inline_object,
                        "mask_bbox": rotated_bbox,
                        "token_bbox": token_bbox,
                        "content": content,
                    }
                )

            table_tasks.append(
                {
                    "page_idx": page_idx,
                    "table_block": table_entry["table_block"],
                    "table_bbox": table_bbox,
                    "angle": angle,
                    "table_img": rotated_crop,
                    "wired_table_img": rotated_crop,
                    "ocr_result": [],
                    "atomic_token_indices": frozenset(),
                    "table_res": {},
                    "inline_objects": prepared_objects,
                }
            )
    return table_tasks


def _sort_medium_table_ocr_result(ocr_result: list[list[Any]], token_kinds: list[str]) -> frozenset[int]:
    """同步排序 OCR token 和对象类型，返回不可拆分对象在三元组列表中的索引。"""

    def sort_key(item: tuple[list[Any], str]) -> tuple[float, float]:
        """提取四点框的最小 y/x，兼容普通列表和 numpy 数组。"""
        box = np.asarray(item[0][0], dtype=np.float32).reshape(-1, 2)
        return float(np.min(box[:, 1])), float(np.min(box[:, 0]))

    sorted_items = sorted(zip(ocr_result, token_kinds, strict=True), key=sort_key)
    ocr_result[:] = [token for token, _ in sorted_items]
    return frozenset(index for index, (_, kind) in enumerate(sorted_items) if kind in {"image", "formula"})


def _prepare_medium_table_ocr_results(
    local_model_context: HybridLocalModelContext,
    table_tasks: list[dict[str, Any]],
) -> None:
    """遮盖表内图片和公式后逐表执行 OCR，并合并内联对象 token。"""
    from ....model.runtime.hybrid import run_ocr_inference

    table_ocr_model = None
    try:
        table_ocr_model = local_model_context.get_ocr_model(
            det_db_box_thresh=0.5,
            det_db_unclip_ratio=1.6,
            enable_merge_det_boxes=False,
        )
    except Exception as exc:
        logger.warning(f"Hybrid medium table OCR model initialization failed: {exc}")

    for table_task in table_tasks:
        ocr_result: list[list[Any]] = []
        token_kinds: list[str] = []
        bgr_image = rgb_to_bgr(table_task["table_img"])
        mask_boxes = [{"bbox": item["mask_bbox"]} for item in table_task["inline_objects"]]
        masked_image = mask_formula_regions_for_ocr_det(bgr_image, mask_boxes)

        if table_ocr_model is not None:
            try:
                page_ocr_results = run_ocr_inference(table_ocr_model.ocr, masked_image)
                raw_ocr_result = page_ocr_results[0] if page_ocr_results else None
                for raw_item in raw_ocr_result or []:
                    if not raw_item or len(raw_item) < 2:
                        continue
                    box, rec_result = raw_item[0], raw_item[1]
                    if not rec_result or len(rec_result) < 2:
                        continue
                    text, score = rec_result[0], rec_result[1]
                    normalized_text = _normalize_medium_content(text)
                    if not normalized_text:
                        continue
                    ocr_result.append(
                        [
                            np.asarray(box, dtype=np.float32),
                            html.escape(normalized_text),
                            float(score or 0.0),
                        ]
                    )
                    token_kinds.append("text")
            except Exception as exc:
                logger.warning(f"Hybrid medium table OCR failed: page_idx={table_task['page_idx']}, error={exc}")

        for inline_object in table_task["inline_objects"]:
            if not inline_object["content"]:
                continue
            ocr_result.append(
                [
                    _medium_bbox_to_quad(inline_object["token_bbox"]),
                    inline_object["content"],
                    inline_object["score"],
                ]
            )
            token_kinds.append(inline_object["kind"])
        table_task["atomic_token_indices"] = _sort_medium_table_ocr_result(ocr_result, token_kinds)
        table_task["ocr_result"] = ocr_result


def _trim_medium_table_html(html_code: Any) -> str:
    """从模型输出中截取核心 table HTML；未带外围标签时保留原字符串。"""
    if not isinstance(html_code, str):
        return ""
    stripped_html = html_code.strip()
    lower_html = stripped_html.lower()
    start_index = lower_html.find("<table")
    end_index = lower_html.rfind("</table>")
    if start_index >= 0 and end_index >= start_index:
        return stripped_html[start_index : end_index + len("</table>")]
    return stripped_html


def _apply_medium_table_recognition(
    local_model_context: HybridLocalModelContext,
    model_list: list[list[dict[str, Any]]],
    inline_formula_list: list[list[dict[str, Any]]],
    np_images: list[np.ndarray],
) -> None:
    """基于 model_list 执行 medium 表格解析，采用分类 batch、无线 batch、有线单表调度。"""
    table_tasks = _collect_medium_table_tasks(model_list, inline_formula_list, np_images)
    if not table_tasks:
        return

    _prepare_medium_table_ocr_results(local_model_context, table_tasks)

    try:
        local_model_context.table_cls_model.batch_predict(table_tasks)
    except Exception as exc:
        # 分类失败不阻断无线模型，未获得分类结果的表格按 wireless-only 处理。
        logger.warning(f"Hybrid medium table classification failed: {exc}")

    try:
        local_model_context.wireless_table_model.batch_predict(table_tasks)
    except Exception as exc:
        logger.warning(f"Hybrid medium wireless table recognition failed: {exc}")

    for table_task in table_tasks:
        cls_label = table_task["table_res"].get("cls_label")
        try:
            cls_score = float(table_task["table_res"].get("cls_score", 0.0) or 0.0)
        except (TypeError, ValueError):
            cls_score = 0.0
        use_wired_model = cls_label == AtomicModelName.WiredTable or (
            cls_label == AtomicModelName.WirelessTable and cls_score < 0.9
        )
        if use_wired_model:
            try:
                wireless_html = table_task["table_res"].get("html", "") or ""
                wired_html = local_model_context.wired_table_model.predict(
                    table_task["wired_table_img"],
                    table_task["ocr_result"],
                    wireless_html,
                    atomic_token_indices=table_task["atomic_token_indices"],
                )
                if wired_html is not None:
                    table_task["table_res"]["html"] = wired_html
            except Exception as exc:
                logger.warning(f"Hybrid medium wired table recognition failed: page_idx={table_task['page_idx']}, error={exc}")

        html_code = _trim_medium_table_html(table_task["table_res"].get("html", ""))
        if html_code:
            table_task["table_block"]["content"] = html_code


def _remove_flash_ocr_table_inner_blocks(
    images_list: list[dict[str, Any]],
    model_list: list[list[dict[str, Any]]],
) -> None:
    """按表格中心点归属规则移除 Flash OCR 表内图片、公式和公式编号块。"""
    inner_block_types = {
        BlockType.IMAGE,
        BlockType.EQUATION,
        RAW_FORMULA_NUMBER,
    }
    for image_dict, page_model_list in zip(images_list, model_list):
        page_size = _normalize_page_size(image_dict["img_pil"])
        table_entries = []
        for block in page_model_list:
            if block.get("type") != BlockType.TABLE:
                continue
            table_bbox = _bbox_to_pixel_bbox(block.get("bbox"), page_size)
            if table_bbox is not None:
                table_entries.append({"table_bbox": table_bbox})

        if not table_entries:
            continue

        retained_blocks = []
        for block in page_model_list:
            if block.get("type") not in inner_block_types:
                retained_blocks.append(block)
                continue
            block_bbox = _bbox_to_pixel_bbox(block.get("bbox"), page_size)
            if block_bbox is None or _select_table_owner(block_bbox, table_entries) is None:
                retained_blocks.append(block)
        page_model_list[:] = retained_blocks


def _fill_flash_ocr_table_contents(
    images_list: list[dict[str, Any]],
    model_list: list[list[dict[str, Any]]],
    local_model_context: HybridLocalModelContext,
) -> None:
    """为 Flash OCR 表格回填 OCR 空间投影文本。"""
    from ....model.runtime.hybrid import run_ocr_inference

    table_entries: list[dict[str, Any]] = []
    for page_idx, page_model_list in enumerate(model_list):
        table_idx = 0
        for block in page_model_list:
            if block.get("type") != BlockType.TABLE:
                continue
            block["content"] = ""
            table_entries.append(
                {
                    "page_idx": page_idx,
                    "table_idx": table_idx,
                    "block": block,
                }
            )
            table_idx += 1

    if not table_entries:
        return

    # 表格一旦认领内部对象便立即从 model_list 删除，后续文本回填失败也不恢复。
    _remove_flash_ocr_table_inner_blocks(images_list, model_list)

    try:
        table_ocr_model = local_model_context.get_ocr_model(
            det_db_box_thresh=0.5,
            det_db_unclip_ratio=1.6,
            enable_merge_det_boxes=False,
        )
    except Exception as exc:
        for table_entry in table_entries:
            logger.warning(
                "Flash OCR table text failed: "
                f"page_idx={table_entry['page_idx']}, "
                f"table_idx={table_entry['table_idx']}, "
                f"bbox={table_entry['block'].get('bbox')}, "
                f"error=OCR model initialization failed: {exc}"
            )
        return

    page_image_cache: dict[int, np.ndarray] = {}
    for table_entry in table_entries:
        page_idx = table_entry["page_idx"]
        table_idx = table_entry["table_idx"]
        table_block = table_entry["block"]
        try:
            if page_idx not in page_image_cache:
                page_image_cache[page_idx] = np.asarray(images_list[page_idx]["img_pil"]).copy()
            np_image = page_image_cache[page_idx]
            image_height, image_width = np_image.shape[:2]
            pixel_bbox = _bbox_to_pixel_bbox(
                table_block.get("bbox"),
                (image_width, image_height),
            )
            table_bbox = normalize_to_int_bbox(
                pixel_bbox,
                image_size=(image_height, image_width),
            )
            if table_bbox is None:
                raise ValueError("invalid table bbox")
            x0, y0, x1, y1 = table_bbox
            table_crop = np_image[y0:y1, x0:x1].copy()
            if table_crop.size == 0:
                raise ValueError("empty table crop")

            angle = _normalize_visual_block_angle(table_block.get("angle", 0))
            rotated_crop = _rotate_visual_block_image_to_upright(table_crop, angle)
            bgr_crop = rgb_to_bgr(rotated_crop)
            page_ocr_results = run_ocr_inference(table_ocr_model.ocr, bgr_crop)
            raw_ocr_result = page_ocr_results[0] if page_ocr_results else None
            rotated_height, rotated_width = rotated_crop.shape[:2]
            table_block["content"] = project_ocr_table_text(
                raw_ocr_result,
                (rotated_width, rotated_height),
            )
            if not table_block["content"]:
                logger.warning(
                    f"Flash OCR table text is empty: page_idx={page_idx}, table_idx={table_idx}, bbox={table_block.get('bbox')}"
                )
        except Exception as exc:
            logger.warning(
                "Flash OCR table text failed: "
                f"page_idx={page_idx}, "
                f"table_idx={table_idx}, bbox={table_block.get('bbox')}, error={exc}"
            )
