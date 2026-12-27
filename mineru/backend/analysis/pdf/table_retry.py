# Copyright (c) Opendatalab. All rights reserved.
"""400-DPI table retry hook for Experiment E1 (enabled by default; set MINERU_EXP_TABLE_400DPI_RETRY=0 to disable)."""

from __future__ import annotations

import os
import re
from collections import Counter
from collections.abc import Sequence
from html.parser import HTMLParser
from typing import Any, Literal

from docvortex.document.pdf import PDFDocument, get_lines_from_chars
from loguru import logger

from ....utils.async_utils import run_sync
from .ocr_guards import (
    detect_crop_edge_ink,
    estimate_visual_table_rows,
    expand_box_for_edge_ink,
    ocr_visual_guards_enabled,
)

_UNICODE_MINUS_BEFORE_NUM_RE = re.compile(r"\u2212(?=\s*(?:\d|\.\d))|(?<!\d)\u2013(?=\s*(?:\d|\.\d))")
_NUM_RE = re.compile(
    r"(?<![A-Za-z0-9_])-(?=\d|\.\d)(?:\d+(?:[.,]\d+)?|\.\d+)%?"
    r"|(?<![A-Za-z0-9_.])(?:\d+(?:[.,]\d+)?|\.\d+)%?"
)


def _extract_normalized_numbers(text: str) -> Counter[str]:
    """在数字前规范化 Unicode 负号与短破折号并统计带符号数值。"""
    if not text:
        return Counter()
    normalized = _UNICODE_MINUS_BEFORE_NUM_RE.sub("-", text)
    return Counter(_NUM_RE.findall(normalized))


def table_retry_enabled() -> bool:
    """判断 400-DPI 表格重试开关（MINERU_EXP_TABLE_400DPI_RETRY）是否启用。"""
    raw = os.getenv("MINERU_EXP_TABLE_400DPI_RETRY")
    if raw is None or not raw.strip():
        return True
    return raw.strip().lower() not in {"0", "false", "no", "off"}


class _TableHeaderGridParser(HTMLParser):
    """解析 HTML 表格矩形度、单元格文本及跨列表头下的空单元格。"""

    def __init__(self) -> None:
        """初始化 HTML 表格网格解析器内部状态。"""
        super().__init__(convert_charrefs=True)
        self.depth = 0
        self.in_row = False
        self.in_cell = False
        self.row_index = -1
        self.row_widths: list[int] = []
        self.occupied: set[tuple[int, int]] = set()
        self.rows: list[list[tuple[int, int, str]]] = []
        self.cell_texts: list[str] = []
        self._cur_parts: list[str] = []
        self._cur_col = 0
        self._cur_colspan = 1
        self.unclosed_stack: list[str] = []
        self.malformed = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """处理 HTML 表格开始标签并追踪行列跨度网格。"""
        t = tag.lower()
        if t == "br" and self.in_cell:
            self._cur_parts.append(" ")
            return
        if t == "table":
            self.depth += 1
            self.unclosed_stack.append(t)
        elif self.depth == 1 and t == "tr":
            self.in_row = True
            self.row_index += 1
            while len(self.rows) <= self.row_index:
                self.rows.append([])
            self.unclosed_stack.append(t)
        elif self.depth == 1 and t in {"td", "th"} and self.in_row:
            self.in_cell = True
            self.unclosed_stack.append(t)
            self._cur_parts = []
            attr_map = {k.lower(): (v or "") for k, v in attrs}
            try:
                colspan = max(1, int(attr_map.get("colspan") or "1"))
                rowspan = max(1, int(attr_map.get("rowspan") or "1"))
            except ValueError:
                self.malformed = True
                colspan, rowspan = 1, 1
            col = 0
            while (self.row_index, col) in self.occupied:
                col += 1
            self._cur_col = col
            self._cur_colspan = colspan
            for dr in range(rowspan):
                r_idx = self.row_index + dr
                while len(self.row_widths) <= r_idx:
                    self.row_widths.append(0)
                for dc in range(colspan):
                    self.occupied.add((r_idx, col + dc))
                self.row_widths[r_idx] = max(self.row_widths[r_idx], col + colspan)

    def handle_endtag(self, tag: str) -> None:
        """处理 HTML 表格结束标签并汇总单元格内容。"""
        t = tag.lower()
        if t in {"td", "th"} and self.in_cell:
            self.in_cell = False
            txt = "".join(self._cur_parts).strip()
            self.cell_texts.append(txt)
            self.rows[self.row_index].append((self._cur_col, self._cur_colspan, txt))
            if self.unclosed_stack and self.unclosed_stack[-1] == t:
                self.unclosed_stack.pop()
            else:
                self.malformed = True
        elif t == "tr" and self.in_row:
            self.in_row = False
            if self.unclosed_stack and self.unclosed_stack[-1] == t:
                self.unclosed_stack.pop()
            else:
                self.malformed = True
        elif t == "table" and self.depth > 0:
            self.depth -= 1
            if self.unclosed_stack and self.unclosed_stack[-1] == t:
                self.unclosed_stack.pop()
            else:
                self.malformed = True

    def handle_data(self, data: str) -> None:
        """收集当前单元格内的可见文本片段。"""
        if self.in_cell:
            self._cur_parts.append(data)


def _analyze_table(html: str, native_text: str) -> dict[str, Any]:
    """计算单个 HTML 表格的结构健康度与原生数值守恒指标。"""
    stripped = html.strip()
    if not stripped:
        return {
            "empty": True,
            "malformed": True,
            "non_rectangular": False,
            "empty_colspan_headers": 0,
            "col_width": 0,
            "row_count": 0,
            "plain_text_len": 0,
            "nonempty_header_cells": 0,
            "native_nums": 0,
            "matched_nums": 0,
            "neg_matched": 0,
            "recall": None,
        }
    parser = _TableHeaderGridParser()
    try:
        parser.feed(stripped)
        parser.close()
    except Exception:
        return {
            "empty": False,
            "malformed": True,
            "non_rectangular": False,
            "empty_colspan_headers": 0,
            "col_width": 0,
            "row_count": 0,
            "plain_text_len": 0,
            "nonempty_header_cells": 0,
            "native_nums": 0,
            "matched_nums": 0,
            "neg_matched": 0,
            "recall": None,
        }
    malformed = bool(parser.malformed or parser.unclosed_stack or parser.depth != 0)
    widths = [w for w in parser.row_widths if w > 0]
    non_rectangular = len(widths) >= 2 and len(set(widths)) > 1
    col_width = max(widths, default=0)
    nonempty_header_cells = sum(1 for row in parser.rows[:3] for _c, _cs, txt in row if txt)

    # Detect empty sub-header cells directly below a non-empty colspan>=2 parent header (ignore top-left corner stubs).
    empty_colspan_headers = 0
    for r_idx in range(min(3, len(parser.rows))):
        row = parser.rows[r_idx]
        if r_idx >= 1 and any(txt for _c, _cs, txt in row):
            prev_spans = [(c, c + cs) for c, cs, txt in parser.rows[r_idx - 1] if cs >= 2 and txt]
            for col, colspan, txt in row:
                if not txt and any(start <= col < end for start, end in prev_spans):
                    empty_colspan_headers += 1

    nat_cnt = _extract_normalized_numbers(native_text) if native_text else Counter()
    htm_cnt = _extract_normalized_numbers(" ".join(parser.cell_texts))
    matched_cnt = (nat_cnt & htm_cnt) if nat_cnt else Counter()
    native_total = sum(nat_cnt.values())
    matched_total = sum(matched_cnt.values())
    neg_matched = sum(v for k, v in matched_cnt.items() if k.startswith("-"))
    recall = (matched_total / native_total) if native_total else None
    return {
        "empty": False,
        "malformed": malformed,
        "non_rectangular": non_rectangular,
        "empty_colspan_headers": empty_colspan_headers,
        "col_width": col_width,
        "row_count": sum(1 for row in parser.rows if any(txt for _c, _cs, txt in row)),
        "plain_text_len": len("".join(parser.cell_texts).strip()),
        "nonempty_header_cells": nonempty_header_cells,
        "native_nums": native_total,
        "matched_nums": matched_total,
        "neg_matched": neg_matched,
        "recall": recall,
    }


def table_retry_reason(html: str, native_text: str = "") -> str | None:
    """判断表格是否需要 400-DPI 二次识别并返回触发原因。"""
    stats = _analyze_table(html, native_text)
    if stats["empty"] or stats["malformed"]:
        return "malformed_or_empty"
    if stats["empty_colspan_headers"] > 0:
        return "empty_header_under_colspan"
    if stats["non_rectangular"]:
        return "non_rectangular"
    if stats["native_nums"] >= 10 and stats["recall"] is not None and stats["recall"] < 0.90:
        return "low_numeric_recall"
    return None


def should_accept_table_retry(
    old_html: str,
    new_html: str,
    native_text: str = "",
    *,
    reason: str = "",
) -> bool:
    """仅当结构与数值守恒严格改善且无退化时接受 400-DPI 表格重试结果。"""
    if not new_html.strip() or new_html == old_html:
        return False
    old_s = _analyze_table(old_html, native_text)
    new_s = _analyze_table(new_html, native_text)
    if new_s["empty"] or new_s["malformed"]:
        return False
    if not old_s["non_rectangular"] and new_s["non_rectangular"]:
        return False
    if reason.startswith("ocr_visual_row_deficit:"):
        return new_s["row_count"] > old_s["row_count"] and new_s["plain_text_len"] >= int(0.9 * old_s["plain_text_len"])
    if new_s["matched_nums"] < old_s["matched_nums"]:
        return False
    if new_s["neg_matched"] < old_s["neg_matched"]:
        return False
    if new_s["col_width"] > old_s["col_width"] and new_s["matched_nums"] <= old_s["matched_nums"]:
        return False
    if (
        old_s["empty_colspan_headers"] > 0
        and new_s["matched_nums"] == old_s["matched_nums"]
        and (
            new_s["col_width"] != old_s["col_width"]
            or new_s["nonempty_header_cells"] <= old_s["nonempty_header_cells"]
        )
    ):
        return False
    is_empty_header_only = (
        not old_s["malformed"]
        and not old_s["non_rectangular"]
        and old_s["empty_colspan_headers"] > 0
        and (old_s["native_nums"] < 10 or (old_s["recall"] is not None and old_s["recall"] >= 0.90))
    )
    if is_empty_header_only:
        if new_s["col_width"] != old_s["col_width"]:
            return False
        if new_s["nonempty_header_cells"] <= old_s["nonempty_header_cells"]:
            return False
    old_key = (
        int(old_s["malformed"]),
        int(old_s["non_rectangular"]),
        int(old_s["empty_colspan_headers"]),
        -int(old_s["matched_nums"]),
    )
    new_key = (
        int(new_s["malformed"]),
        int(new_s["non_rectangular"]),
        int(new_s["empty_colspan_headers"]),
        -int(new_s["matched_nums"]),
    )
    return new_key < old_key


def join_visible_chars_geometrically(selected: list[tuple[float, float, float, float, str]]) -> str:
    """按不雪崩的固定锚点基线聚类可见字符，避免下标标点拉偏行基线。"""
    if not selected:
        return ""
    heights = sorted(max(1.0, item[3] - item[1]) for item in selected)
    med_h = max(4.0, heights[len(heights) // 2])
    selected_sorted = sorted(selected, key=lambda item: (round(item[3], 2), item[0]))
    lines: list[list[tuple[float, float, float, float, str]]] = []
    anchors: list[tuple[float, float]] = []
    for item in selected_sorted:
        _x0, y0, _x1, y1, _ch = item
        cy = (y0 + y1) / 2.0
        ch_h = max(1.0, y1 - y0)
        placed = False
        for li in range(len(lines) - 1, max(-1, len(lines) - 4), -1):
            ay0, ay1 = anchors[li]
            ah = max(med_h, ay1 - ay0)
            if abs(y1 - ay1) <= 0.35 * ah or (ch_h < 0.6 * ah and ay0 - 0.1 * ah <= cy <= ay1 + 0.35 * ah):
                lines[li].append(item)
                if ch_h >= 0.7 * med_h and (ay1 - ay0) < 0.7 * med_h:
                    anchors[li] = (y0, y1)
                placed = True
                break
        if not placed:
            lines.append([item])
            anchors.append((y0, y1))
    out_lines: list[str] = []
    for line in lines:
        line.sort(key=lambda item: item[0])
        line_ref_h = max(med_h, sorted(c[3] - c[1] for c in line)[len(line) // 2])
        parts = [line[0][4]]
        prev = line[0]
        for curr in line[1:]:
            gap = curr[0] - prev[2]
            is_num_punct = curr[4] in ".," and prev[4].isdigit() and gap <= 0.5 * line_ref_h
            if gap > 0.35 * line_ref_h and not is_num_punct and not parts[-1].endswith(" ") and curr[4] != " ":
                parts.append(" ")
            parts.append(curr[4])
            prev = curr
        out_lines.append("".join(parts))
    return "\n".join(out_lines)


def join_char_records_geometrically(char_records: Sequence[dict[str, Any]]) -> str:
    """优先使用 DocVortex Rust get_lines_from_chars 拼接可见字符，失败时回退固定锚点聚类。"""
    sel_raw: list[dict[str, Any]] = []
    selected: list[tuple[float, float, float, float, str]] = []
    for ch_info in char_records:
        if ch_info.get("text_render_mode") in (3, 7) or ch_info.get("text_is_visible") is False:
            continue
        ch = str(ch_info.get("char") or "")
        if not ch or ch in ("\r", "\n"):
            continue
        rb = ch_info.get("bbox")
        if hasattr(rb, "bbox"):
            rb = rb.bbox
        if not isinstance(rb, (list, tuple)) or len(rb) != 4:
            continue
        sel_raw.append(ch_info)
        selected.append((float(rb[0]), float(rb[1]), float(rb[2]), float(rb[3]), ch))
    if not sel_raw:
        return ""
    try:
        rust_lines = get_lines_from_chars(list(sel_raw))
    except (ValueError, KeyError, TypeError, AttributeError):
        return join_visible_chars_geometrically(selected)
    return "\n".join(" ".join(str(sp.get("text") or "") for sp in (ln.get("spans") or [])) for ln in rust_lines)


def _extract_native_table_text(
    page: Any,
    box: tuple[float, float, float, float],
    *,
    chars: Sequence[dict[str, Any]] | None = None,
) -> str:
    """按几何行与间距提取归一化边界框内的可见原生表格文本。"""
    width, height = page.size
    if width <= 0 or height <= 0:
        return ""
    x0, y0, x1, y1 = box
    filtered: list[dict[str, Any]] = []
    source_chars = chars if chars is not None else page.get_chars()
    for ch_info in source_chars:
        if ch_info.get("text_render_mode") in (3, 7) or ch_info.get("text_is_visible") is False:
            continue
        ch = str(ch_info.get("char") or "")
        if not ch or ch in ("\r", "\n"):
            continue
        rb = ch_info.get("bbox")
        if hasattr(rb, "bbox"):
            rb = rb.bbox
        if not isinstance(rb, (list, tuple)) or len(rb) != 4:
            continue
        cx = ((float(rb[0]) + float(rb[2])) / 2.0) / float(width)
        cy = ((float(rb[1]) + float(rb[3])) / 2.0) / float(height)
        if x0 <= cx <= x1 and y0 <= cy <= y1:
            filtered.append(ch_info)
    return join_char_records_geometrically(filtered)


def _prepare_table_retry_crop(
    document: Any,
    page_idx: int,
    block: dict[str, Any],
    base_size: tuple[int, int],
    *,
    parse_mode: Literal["txt", "ocr"] = "txt",
    cached_chars: Sequence[dict[str, Any]] | None = None,
    base_image: Any | None = None,
) -> tuple[Any, str, str] | None:
    """为待重试表格块渲染高分辨率裁剪图像。"""
    if block.get("type") != "table":
        return None
    box = block.get("bbox")
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    norm = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
    if not all(0.0 <= v <= 1.0 for v in norm) or norm[2] <= norm[0] or norm[3] <= norm[1]:
        return None
    page = document[page_idx]
    width, height = page.size
    if width <= 0 or height <= 0:
        return None
    native_text = _extract_native_table_text(page, norm, chars=cached_chars) if parse_mode == "txt" else ""
    old_html = str(block.get("content") or "")
    reason = table_retry_reason(old_html, native_text)
    crop_norm = norm
    edges = (False, False, False, False)
    if parse_mode == "ocr" and ocr_visual_guards_enabled() and base_image is not None:
        bw, bh = base_image.size
        bpix = (
            max(0, min(bw, round(norm[0] * bw))),
            max(0, min(bh, round(norm[1] * bh))),
            max(0, min(bw, round(norm[2] * bw))),
            max(0, min(bh, round(norm[3] * bh))),
        )
        if bpix[2] > bpix[0] and bpix[3] > bpix[1]:
            with base_image.crop(bpix) as bcrop:
                if reason is None:
                    vis_rows = estimate_visual_table_rows(bcrop)
                    html_rows = _analyze_table(old_html, "")["row_count"]
                    if vis_rows >= 4 and html_rows <= max(1, vis_rows // 2):
                        reason = f"ocr_visual_row_deficit:{html_rows}_vs_{vis_rows}"
                if reason is not None:
                    edges = detect_crop_edge_ink(bcrop)
                    if any(edges):
                        crop_norm = expand_box_for_edge_ink(norm, edges, extra=0.035)
    if reason is None:
        return None
    base_scale = base_size[0] / width
    target_scale = min(400.0 / 72.0, 5000.0 / max(width, height))
    if target_scale <= base_scale * 1.1:
        if not (parse_mode == "ocr" and any(edges) and base_image is not None):
            return None
        bw, bh = base_image.size
        pixels = (
            max(0, min(bw, round(crop_norm[0] * bw))),
            max(0, min(bh, round(crop_norm[1] * bh))),
            max(0, min(bw, round(crop_norm[2] * bw))),
            max(0, min(bh, round(crop_norm[3] * bh))),
        )
        if pixels[2] <= pixels[0] or pixels[3] <= pixels[1]:
            return None
        return base_image.crop(pixels), reason, native_text
    with document.render_page(page_idx, scale=target_scale).pil_image as high:
        hw, hh = high.size
        pad_x = 0.0 if any(edges) else 0.02 * (crop_norm[2] - crop_norm[0])
        pad_y = 0.0 if any(edges) else 0.02 * (crop_norm[3] - crop_norm[1])
        pixels = (
            max(0, min(hw, round((crop_norm[0] - pad_x) * hw))),
            max(0, min(hh, round((crop_norm[1] - pad_y) * hh))),
            max(0, min(hw, round((crop_norm[2] + pad_x) * hw))),
            max(0, min(hh, round((crop_norm[3] + pad_y) * hh))),
        )
        if pixels[2] <= pixels[0] or pixels[3] <= pixels[1]:
            return None
        return high.crop(pixels), reason, native_text


def _has_any_table(batch_out: Sequence[Sequence[dict[str, Any]]]) -> bool:
    """判断页面块列表中是否包含任意表格块。"""
    return any(b.get("type") == "table" for group in batch_out for b in group)


def _cached_chars_for(geometries: Sequence[Any] | None, local_idx: int) -> Sequence[dict[str, Any]] | None:
    """从缓存读取或按需提取指定页面的可见原生字符列表。"""
    if geometries is None or local_idx >= len(geometries):
        return None
    geom = geometries[local_idx]
    return getattr(geom, "chars", None) if geom is not None else None


def retry_suspicious_tables(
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
    """同步地以最高 400 DPI 重试可疑表格块（实验 E1）。"""
    if not table_retry_enabled() or not _has_any_table(batch_out):
        return 0
    accepted = 0
    document = PDFDocument(file_bytes, render_max_edge=5000)
    try:
        for local_idx, group in zip(page_indices, batch_out, strict=True):
            page_idx = window_start + local_idx
            base_size = images_pil_list[local_idx].size
            cached_chars = _cached_chars_for(page_text_geometries, local_idx) if parse_mode == "txt" else None
            for block in group:
                prepared = _prepare_table_retry_crop(
                    document,
                    page_idx,
                    block,
                    base_size,
                    parse_mode=parse_mode,
                    cached_chars=cached_chars,
                    base_image=images_pil_list[local_idx],
                )
                if prepared is None:
                    continue
                crop, reason, native_text = prepared
                try:
                    layout = [[{"type": "table", "bbox": [0.0, 0.0, 1.0, 1.0]}]]
                    (again,) = vlm_predictor.batch_extract_with_layout(images=[crop], blocks_list=layout, image_analysis=False)
                finally:
                    crop.close()
                new_html = "\n".join(
                    str(b.get("content") or "") for b in again if isinstance(b, dict) and b.get("type") == "table"
                )
                old_html = str(block.get("content") or "")
                ok = should_accept_table_retry(old_html, new_html, native_text, reason=reason)
                logger.info(
                    "exp.table_400dpi_retry: page_idx={}, reason={}, accepted={}",
                    page_idx,
                    reason,
                    ok,
                )
                if ok:
                    block["content"] = new_html
                    accepted += 1
    finally:
        document.close()
    return accepted


async def aio_retry_suspicious_tables(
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
    """异步地以最高 400 DPI 重试可疑表格块（实验 E1）。"""
    if not table_retry_enabled() or not _has_any_table(batch_out):
        return 0
    accepted = 0
    document = await run_sync(PDFDocument, file_bytes, render_max_edge=5000)
    try:
        for local_idx, group in zip(page_indices, batch_out, strict=True):
            page_idx = window_start + local_idx
            base_size = images_pil_list[local_idx].size
            cached_chars = _cached_chars_for(page_text_geometries, local_idx) if parse_mode == "txt" else None
            for block in group:
                base_img = images_pil_list[local_idx]
                prepared = await run_sync(
                    lambda doc=document, pi=page_idx, blk=block, bs=base_size, pm=parse_mode, cc=cached_chars, bi=base_img: (
                        _prepare_table_retry_crop(doc, pi, blk, bs, parse_mode=pm, cached_chars=cc, base_image=bi)
                    )
                )
                if prepared is None:
                    continue
                crop, reason, native_text = prepared
                try:
                    layout = [[{"type": "table", "bbox": [0.0, 0.0, 1.0, 1.0]}]]
                    (again,) = await vlm_predictor.aio_batch_extract_with_layout(
                        images=[crop], blocks_list=layout, image_analysis=False
                    )
                finally:
                    crop.close()
                new_html = "\n".join(
                    str(b.get("content") or "") for b in again if isinstance(b, dict) and b.get("type") == "table"
                )
                old_html = str(block.get("content") or "")
                ok = should_accept_table_retry(old_html, new_html, native_text, reason=reason)
                logger.info(
                    "exp.table_400dpi_retry: page_idx={}, reason={}, accepted={}",
                    page_idx,
                    reason,
                    ok,
                )
                if ok:
                    block["content"] = new_html
                    accepted += 1
    finally:
        await run_sync(document.close)
    return accepted


__all__ = [
    "aio_retry_suspicious_tables",
    "join_char_records_geometrically",
    "join_visible_chars_geometrically",
    "retry_suspicious_tables",
    "should_accept_table_retry",
    "table_retry_enabled",
    "table_retry_reason",
]
