# Copyright (c) Opendatalab. All rights reserved.
"""文本/公式 Span 构造、组行、post-OCR 与 block content 回填。"""

from __future__ import annotations

import difflib
import math
import re
from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from docvortex.analyzers.pdf import PDF_NATIVE_SCRIPT_MARKUP_KEY, PDFTextEvidence, apply_text_evidence, prepare_text_evidence
from docvortex.content.text import collect_attested_hyphen_compounds, merge_text_line_contents
from docvortex.document.pdf import PDFPage, PDFPageTextGeometry, PDFPageVectorGeometry, get_lines_from_chars
from docvortex.geometry import normalize_bbox
from PIL import Image

from .....model.ocr.image import rotate_vertical_crop_if_needed
from .....model.ocr.results import OcrConfidence
from .....types import BBox, BlockType, ContentType
from ..constants import (
    CODE_CONTENT_BLOCK_TYPES,
    LINE_METADATA_BLOCK_TYPES,
    RAW_CAPTION,
    RAW_FOOTNOTE,
    TITLE_BLOCK_TYPES,
)
from ..model_inputs import _bbox_to_pixel_bbox, _sidecar_bbox_to_page_bbox
from ..snapshots import PageSnapshotCache, get_page_snapshot_entry, get_page_unicode_map_errors
from .lines import group_spans_to_lines
from .models import _AnalyzeLine, _AnalyzeSpan
from .icon_fonts import apply_icon_replacements_to_chars, build_page_icon_font_replacements
from .native import (
    CONTROL_CHAR_FULL_REPLACE_RATIO,
    DISALLOWED_CONTROL_CHAR_RE,
    MAX_NATIVE_TEXT_CHARS_PER_PAGE,
    POST_OCR_FALLBACK_CONTENT_KEY,
    POST_OCR_REASON_CONTROL_CHAR,
    POST_OCR_REASON_KEY,
    SpanBlockMatcher,
    __replace_ligatures,
    __replace_unicode,
    _clear_post_ocr_fallback,
    _extract_rotated_vertical_span_text,
    _is_supported_rotation,
    _replace_private_use_chars,
    _restore_post_ocr_fallback,
    _strip_disallowed_control_chars,
    txt_spans_extract,
)

if TYPE_CHECKING:
    from .....model.runtime.hybrid import HybridLocalModelContext


def _validate_text_formula_window_inputs(
    images_list: list[dict[str, Any]],
    pdf_pages: list[PDFPage],
    model_list: list[list[dict[str, Any]]],
    images_layout_res: list[list[dict[str, Any]]],
) -> None:
    """校验文本公式处理所需的窗口分页数据，避免 zip 静默截断。"""
    page_counts = {
        "images": len(images_list),
        "pdf_pages": len(pdf_pages),
        "model_list": len(model_list),
        "layout": len(images_layout_res),
    }
    if len(set(page_counts.values())) != 1:
        raise ValueError(f"Hybrid text/formula window page count mismatch: {page_counts}")

    for page_idx, image_dict in enumerate(images_list):
        if image_dict.get("img_pil") is None:
            raise ValueError(f"Hybrid text/formula window image is missing img_pil: page_idx={page_idx}")
        scale = float(image_dict.get("scale", 0) or 0)
        if scale <= 0:
            raise ValueError(f"Hybrid text/formula window image scale must be positive: page_idx={page_idx}")


def _build_pdf_text_line_spans(pdf_page: PDFPage) -> list[_AnalyzeSpan]:
    """将标准方向的 共享原生文本行 转为私有 span，并复用现有字符清洗规则。"""
    page_spans: list[_AnalyzeSpan] = []
    for pdf_line in get_lines_from_chars(pdf_page.get_chars()):
        try:
            rotation = float(pdf_line.get("rotation", 0.0) or 0.0)
        except (TypeError, ValueError):
            continue
        if not _is_supported_rotation(rotation):
            continue

        raw_bbox = pdf_line.get("bbox")
        bbox = getattr(raw_bbox, "bbox", raw_bbox)
        try:
            if bbox is None or len(bbox) != 4:
                continue
            x0, y0, x1, y1 = [float(value) for value in bbox]
        except (TypeError, ValueError):
            continue
        if x1 <= x0 or y1 <= y0:
            continue

        content = "".join(str(pdf_span.get("text", "") or "") for pdf_span in pdf_line.get("spans", []))
        content = __replace_unicode(content)
        content = __replace_ligatures(content).strip()
        if not content:
            continue

        page_spans.append(
            _AnalyzeSpan(
                type=ContentType.TEXT,
                bbox=(x0, y0, x1, y1),
                content=content,
                score=1.0,
            )
        )
    return page_spans


def _build_page_text_formula_spans(
    page_inline_formula_list: list[dict[str, Any]],
    page_ocr_res_list: list[dict[str, Any]],
    page_size: tuple[float, float],
    render_scale: float,
) -> list[_AnalyzeSpan]:
    """将当前页行内公式和 OCR 结果转换为私有 span，供正文与公式共同组行。"""
    page_spans: list[_AnalyzeSpan] = []
    for formula in page_inline_formula_list:
        bbox = _sidecar_bbox_to_page_bbox(formula.get("bbox"), page_size, render_scale)
        if bbox is None:
            continue
        page_spans.append(
            _AnalyzeSpan(
                type=ContentType.INLINE_EQUATION,
                bbox=bbox,
                content=str(
                    formula.get("content", "")
                    if formula.get("content_format") == "text_with_inline_math"
                    else formula.get("latex", "") or ""
                ).strip(),
                score=float(formula.get("score", 0.0) or 0.0),
                content_format=(
                    "text_with_inline_math" if formula.get("content_format") == "text_with_inline_math" else "default"
                ),
            )
        )

    for ocr_res in page_ocr_res_list:
        bbox = _sidecar_bbox_to_page_bbox(ocr_res.get("bbox"), page_size, render_scale)
        if bbox is None:
            continue
        page_spans.append(
            _AnalyzeSpan(
                type=ContentType.TEXT,
                bbox=bbox,
                content=str(ocr_res.get("text", "") or ""),
                score=float(ocr_res.get("score", 0.0) or 0.0),
            )
        )
    return page_spans


def _get_page_inline_formula_regions(
    page_inline_formula_list: list[dict[str, Any]],
    page_size: tuple[float, float],
    render_scale: float,
) -> list[BBox]:
    """把当前页 layout/MFR 行内公式统一转换成页面 point bbox。"""

    return [
        bbox
        for formula in page_inline_formula_list
        if (bbox := _sidecar_bbox_to_page_bbox(formula.get("bbox"), page_size, render_scale)) is not None
    ]


def _get_page_table_regions(
    page_model_list: list[dict[str, Any]],
    page_size: tuple[float, float],
) -> list[BBox]:
    """把当前页模型表格 bbox 转成脚本行合并使用的页面 point 区域。"""

    page_width, page_height = page_size
    regions: list[BBox] = []
    for block in page_model_list:
        if block.get("type") != BlockType.TABLE:
            continue
        raw_bbox = block.get("bbox")
        if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 4:
            continue
        try:
            bbox = tuple(float(value) for value in raw_bbox)
        except (TypeError, ValueError):
            continue
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            continue
        if all(0.0 <= value <= 1.0 for value in bbox):
            bbox = (
                bbox[0] * page_width,
                bbox[1] * page_height,
                bbox[2] * page_width,
                bbox[3] * page_height,
            )
        regions.append(bbox)
    return regions


def _protect_code_span_spacing(spans: list[_AnalyzeSpan], blocks: list[dict[str, Any]], page_size: tuple[float, float]) -> None:
    """在整页虚拟文本块回填之前保留实际代码区域，避免新增词界改写代码。"""
    regions = [
        region
        for block in blocks
        if block.get("type") in CODE_CONTENT_BLOCK_TYPES
        and (region := _sidecar_bbox_to_page_bbox(block.get("bbox"), page_size, 1.0)) is not None
    ]
    if not regions:
        return
    for span in spans:
        cx = (span.bbox[0] + span.bbox[2]) / 2
        cy = (span.bbox[1] + span.bbox[3]) / 2
        if any(x0 <= cx <= x1 and y0 <= cy <= y1 for x0, y0, x1, y1 in regions):
            span.metadata["_native_tight_spacing"] = False


def _fill_native_pdf_text_spans(
    pdf_page: PDFPage,
    page_spans: list[_AnalyzeSpan],
    page_pil_image: Image.Image,
    render_scale: float,
    page_size: tuple[float, float],
    *,
    page_text_geometry: PDFPageTextGeometry | None = None,
    detect_scripts: bool = True,
    _native_text: Any = None,
    unicode_map_errors: frozenset[int] = frozenset(),
) -> list[_AnalyzeSpan]:
    """复用原生 PDF 字符回填逻辑，并允许共享同页删除线检测读取的字符。"""
    page_width, page_height = page_size
    virtual_block = (0, 0, page_width, page_height, None, None, None, BlockType.TEXT)
    return txt_spans_extract(
        pdf_page,
        page_spans,
        page_pil_image,
        render_scale,
        [virtual_block],
        [],
        page_chars=page_text_geometry.chars if page_text_geometry is not None else None,
        tight_bboxes=page_text_geometry.tight_bboxes if page_text_geometry is not None else None,
        origins=page_text_geometry.origins if page_text_geometry is not None else None,
        detect_scripts=detect_scripts,
        **({"unicode_map_errors": unicode_map_errors} if unicode_map_errors else {}),
        **({"_native_text": _native_text} if _native_text is not None else {}),
    )


_ADJACENT_FIGURE_LABEL_RE = re.compile(
    r"^(?:Extended Data |Supplementary )?Fig(?:ure)?\.?\s*(\d+[a-z]?)(?:\s*[|:.]|\s+(?-i:[A-Z]))",
    re.IGNORECASE,
)


def _split_adjacent_figure_captions(
    blocks: list[dict[str, Any]], spans: list[_AnalyzeSpan], size: tuple[float, float], geometry: PDFPageTextGeometry | None
) -> None:
    """在将原生字形分配给相邻图块前，拆分被检测器合并的并排图注行。"""
    if geometry is None:
        return
    width, height = size
    for i in reversed(range(2, len(blocks))):
        left, right, caption = blocks[i - 2 : i + 1]
        if caption.get("type") != "caption" or caption.get("content") or caption.get("angle"):
            continue
        if any(b.get("type") not in {BlockType.IMAGE, BlockType.CHART} for b in (left, right)):
            continue
        a, b, c = (normalize_bbox(item.get("bbox")) for item in (left, right, caption))
        if not a or not b or not c or not (0 <= b[0] - a[2] <= 0.06 and abs(a[3] - b[3]) <= 0.02):
            continue
        if not (0 <= c[1] - max(a[3], b[3]) <= 0.03 and abs(c[0] - a[0]) <= 0.04 and abs(c[2] - b[2]) <= 0.04):
            continue
        split = round((a[2] + b[0]) / 2, 5)
        cut = split * width
        caption_spans = [
            s
            for s in spans
            if c[1] * height <= (s.bbox[1] + s.bbox[3]) / 2 <= c[3] * height
            and s.bbox[0] >= (c[0] - 0.01) * width
            and s.bbox[2] <= (c[2] + 0.01) * width
        ]
        if not caption_spans:
            continue
        rows = [s for s in caption_spans if s.bbox[0] < cut < s.bbox[2]]
        if rows:
            if any(s.type != ContentType.TEXT or s.content for s in rows):
                continue
        else:
            if any(s.type != ContentType.TEXT or s.content for s in caption_spans):
                continue
            has_left_span = any(
                (s.bbox[0] + s.bbox[2]) / 2 < cut and s.bbox[2] <= cut + 0.005 * width for s in caption_spans
            )
            has_right_span = any(
                (s.bbox[0] + s.bbox[2]) / 2 > cut and s.bbox[0] >= cut - 0.005 * width for s in caption_spans
            )
            if not (has_left_span and has_right_span):
                continue
        first = min(caption_spans, key=lambda s: s.bbox[1])
        line1_spans = [s for s in caption_spans if s.bbox[1] < first.bbox[3]]
        line1_y0 = min(s.bbox[1] for s in line1_spans)
        line1_y1 = max(s.bbox[3] for s in line1_spans)
        columns: list[list[tuple[float, str]]] = [[], []]
        char_straddles_cut = False
        for char in geometry.chars:
            box = geometry.tight_bboxes.get(char.get("char_idx"))
            if box is None:
                continue
            x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            if not (c[0] * width <= x <= c[2] * width):
                continue
            if any(s.bbox[1] <= y <= s.bbox[3] for s in caption_spans) and box[0] < cut < box[2]:
                char_straddles_cut = True
                break
            if line1_y0 <= y <= line1_y1:
                columns[int(x >= cut)].append((x, str(char.get("char", ""))))
        if char_straddles_cut:
            continue
        labels = [
            _ADJACENT_FIGURE_LABEL_RE.match(" ".join("".join(t for _, t in sorted(col)).split())) for col in columns
        ]
        if not labels[0] or not labels[1] or labels[0][1].casefold() == labels[1][1].casefold():
            continue
        if min(columns[1])[0] - cut > 0.025 * width or min(columns[0])[0] - c[0] * width > 0.025 * width:
            continue
        for row in rows:
            x0, y0, x1, y1 = row.bbox
            spans.append(replace(row, bbox=(cut, y0, x1, y1), metadata=row.metadata.copy()))
            row.bbox = (x0, y0, cut, y1)
        left_caption = deepcopy(caption)
        left_caption["bbox"] = [c[0], c[1], split, c[3]]
        right_caption = deepcopy(caption)
        right_caption["bbox"] = [split, c[1], c[2], c[3]]
        # Reading order must put each caption immediately after its own visual.
        blocks[i - 1 : i + 1] = [
            left_caption,
            right,
            right_caption,
        ]


def _group_page_spans_by_block(
    page_model_list: list[dict[str, Any]],
    page_spans: list[_AnalyzeSpan],
    page_size: tuple[float, float],
    target_block_types: set[str],
) -> dict[int, list[_AnalyzeLine]]:
    """按 block 原始顺序消费 span，并使用现有文本修复逻辑形成真实行。"""
    span_matcher = SpanBlockMatcher(page_spans)
    block_lines: dict[int, list[_AnalyzeLine]] = {}
    for block_idx, block_item in enumerate(page_model_list):
        block_type = str(block_item.get("type") or block_item.get("label") or "")
        if block_type not in target_block_types:
            continue
        block_bbox = _bbox_to_pixel_bbox(block_item.get("bbox"), page_size)
        if block_bbox is None:
            block_lines[block_idx] = []
            continue

        block_lines[block_idx] = group_spans_to_lines(span_matcher.collect_for_block(block_bbox))
    return block_lines


def _recover_rotated_native_text_blocks(
    page_model_list: list[dict[str, Any]],
    block_lines: dict[int, list[_AnalyzeLine]],
    page_size: tuple[float, float],
    geometry: PDFPageTextGeometry | None,
) -> None:
    """直接恢复 90/270 度旋转的非表格原生文本块，避免 ocr_det 裁切丢字。"""
    if geometry is None or not geometry.chars:
        return
    for block_idx, lines in list(block_lines.items()):
        block_item = page_model_list[block_idx]
        block_type = str(block_item.get("type") or block_item.get("label") or "")
        if block_type in CODE_CONTENT_BLOCK_TYPES:
            continue
        existing_content = block_item.get("content")
        if (isinstance(existing_content, str) and existing_content.strip()) or (
            existing_content and not isinstance(existing_content, str)
        ):
            continue
        if any(span.type == ContentType.INLINE_EQUATION for line in lines for span in line.spans):
            continue
        block_bbox = _bbox_to_pixel_bbox(block_item.get("bbox"), page_size)
        if block_bbox is None:
            continue
        rot_text, dom_angle = _extract_rotated_vertical_span_text(block_bbox, geometry.chars)
        if dom_angle in (90, 270) and rot_text and not DISALLOWED_CONTROL_CHAR_RE.search(rot_text):
            block_lines[block_idx] = [
                _AnalyzeLine(
                    bbox=block_bbox,
                    spans=[
                        _AnalyzeSpan(
                            type=ContentType.TEXT,
                            bbox=block_bbox,
                            content=rot_text,
                            score=1.0,
                            metadata={"_vertical_writing_angle": dom_angle},
                        )
                    ],
                )
            ]


def _recover_native_drop_caps(
    page_model_list: list[dict[str, Any]],
    block_lines: dict[int, list[_AnalyzeLine]],
    page_size: tuple[float, float],
    geometry: PDFPageTextGeometry | None,
    excluded_regions: list[BBox],
) -> None:
    """仅补回正文首行紧邻且未被认领的大号首字，组行完成后更新几何避免串行。"""
    if geometry is None:
        return
    claimed: set[int] = set()
    all_spans = [span for lines in block_lines.values() for line in lines for span in line.spans]
    # 先按实际字形高度筛选少量候选，普通页面不为每个正文块重扫全部字符。
    candidate_positions: dict[str, list[int]] = {}
    for position in range(1, len(geometry.chars)):
        cap, following = geometry.chars[position - 1 : position + 1]
        cap_box = geometry.tight_bboxes.get(cap.get("char_idx"))
        next_box = geometry.tight_bboxes.get(following.get("char_idx"))
        if cap_box is not None and next_box is not None and next_box[3] > next_box[1]:
            if cap_box[3] - cap_box[1] >= 1.8 * (next_box[3] - next_box[1]):
                candidate_positions.setdefault(str(following.get("char", "")), []).append(position)
    for block_index, lines in block_lines.items():
        if not lines or page_model_list[block_index].get("type") != BlockType.TEXT:
            continue
        first_line = lines[0]
        if not first_line.spans or first_line.spans[0].type != ContentType.TEXT:
            continue
        first_span = first_line.spans[0]
        if not first_span.content or first_span.image is not None or not first_span.metadata.get("_native_tight_spacing", True):
            continue
        block_bbox = _bbox_to_pixel_bbox(page_model_list[block_index].get("bbox"), page_size)
        if block_bbox is None:
            continue
        for position in candidate_positions.get(first_span.content[0], []):
            following = geometry.chars[position]
            cap = geometry.chars[position - 1]
            cap_text = str(cap.get("char", ""))
            cap_index, next_index = cap.get("char_idx"), following.get("char_idx")
            if (
                len(cap_text) != 1
                or not cap_text.isascii()
                or not cap_text.isalpha()
                or cap_index is None
                or next_index != cap_index + 1
                or cap_index in claimed
                or not _is_char_visible(cap)
            ):
                continue
            cap_bbox = geometry.tight_bboxes.get(cap_index)
            next_bbox = geometry.tight_bboxes.get(next_index)
            if cap_bbox is None or next_bbox is None or not all(math.isfinite(value) for value in (*cap_bbox, *next_bbox)):
                continue
            angles = (float(cap.get("writing_angle", 0)), float(following.get("writing_angle", 0)))
            if any(not math.isfinite(angle) or abs(math.degrees(angle)) > 0.1 for angle in angles):
                continue
            height = next_bbox[3] - next_bbox[1]
            if (
                height <= 0
                or cap_bbox[3] - cap_bbox[1] < 1.8 * height
                or abs(cap_bbox[1] - next_bbox[1]) > 0.25 * height
                or not 0 <= next_bbox[0] - cap_bbox[2] <= 0.5 * height
                or not 0 <= next_bbox[0] - first_span.bbox[0] <= 0.5 * height
                or not first_span.bbox[1] <= (next_bbox[1] + next_bbox[3]) / 2 <= first_span.bbox[3]
                or not (
                    block_bbox[0] <= cap_bbox[0] < cap_bbox[2] <= block_bbox[2]
                    and block_bbox[1] <= cap_bbox[1] < cap_bbox[3] <= block_bbox[3]
                )
            ):
                continue
            center_x, center_y = (cap_bbox[0] + cap_bbox[2]) / 2, (cap_bbox[1] + cap_bbox[3]) / 2
            if any(box[0] <= center_x <= box[2] and box[1] <= center_y <= box[3] for box in excluded_regions):
                continue
            # 已由其他行、公式或相邻栏框完整覆盖的首字不能再补入当前正文。
            if any(span.bbox[0] <= center_x <= span.bbox[2] and span.bbox[1] <= center_y <= span.bbox[3] for span in all_spans):
                continue
            first_span.content = cap_text + first_span.content
            first_span.bbox = (
                min(first_span.bbox[0], cap_bbox[0]),
                min(first_span.bbox[1], cap_bbox[1]),
                max(first_span.bbox[2], cap_bbox[2]),
                max(first_span.bbox[3], cap_bbox[3]),
            )
            first_line.bbox = (
                min(first_line.bbox[0], cap_bbox[0]),
                min(first_line.bbox[1], cap_bbox[1]),
                max(first_line.bbox[2], cap_bbox[2]),
                max(first_line.bbox[3], cap_bbox[3]),
            )
            claimed.add(cap_index)
            break


_CLIPPED_EDGE_BLOCK_TYPES = frozenset(
    {
        BlockType.TEXT,
        BlockType.REF_TEXT,
        BlockType.PAGE_FOOTNOTE,
        BlockType.LIST,
        *TITLE_BLOCK_TYPES,
        RAW_CAPTION,
        RAW_FOOTNOTE,
    }
)


def _char_origin(
    char: dict[str, Any],
    char_idx: int,
    origins: dict[int, tuple[float, float]] | None,
) -> tuple[float, float] | None:
    """读取字符字典中的基线原点坐标元组。"""
    origin = origins.get(char_idx) if origins else None
    if origin is None:
        origin = char.get("origin")
    if not isinstance(origin, (tuple, list)) or len(origin) != 2:
        return None
    ox, oy = float(origin[0]), float(origin[1])
    if not (math.isfinite(ox) and math.isfinite(oy)):
        return None
    return (ox, oy)


def _is_char_visible(char: dict[str, Any]) -> bool:
    """同时检查 DocVortex 可见性标记（text_is_visible / 旧版 visible）与 PDF 渲染模式。"""
    return (
        char.get("text_is_visible") is not False
        and char.get("visible") is not False
        and char.get("text_render_mode") not in (3, 7)
    )


def _is_horizontal_visible_single_char(char: dict[str, Any], tight_bboxes: dict[int, BBox]) -> bool:
    """判断字符记录是否为水平排版的可见单字符。"""
    char_text = str(char.get("char", ""))
    char_idx = char.get("char_idx")
    if (
        len(char_text) != 1
        or char_text.isspace()
        or char_idx is None
        or not _is_char_visible(char)
        or DISALLOWED_CONTROL_CHAR_RE.match(char_text) is not None
    ):
        return False
    try:
        angle = float(char.get("writing_angle", 0.0))
    except (TypeError, ValueError):
        return False
    if not math.isfinite(angle) or abs(math.degrees(angle)) > 0.1:
        return False
    bbox = tight_bboxes.get(char_idx)
    if bbox is None or not all(math.isfinite(value) for value in bbox):
        return False
    return bbox[3] > bbox[1] and bbox[2] > bbox[0]


def _recover_clipped_native_edge_chars(
    page_model_list: list[dict[str, Any]],
    block_lines: dict[int, list[_AnalyzeLine]],
    page_size: tuple[float, float],
    geometry: PDFPageTextGeometry | None,
    excluded_regions: list[BBox],
) -> None:
    """补回因版面框左缘裁切而漏掉、紧邻行首且未被任何块/span认领的原生字符。"""
    if geometry is None or not geometry.chars:
        return
    chars = geometry.chars
    tight_bboxes = geometry.tight_bboxes
    origins = geometry.origins
    all_spans = [span for lines in block_lines.values() for line in lines for span in line.spans]
    all_block_bboxes: list[tuple[int, BBox]] = []
    for idx, block_item in enumerate(page_model_list):
        bbox = _bbox_to_pixel_bbox(block_item.get("bbox"), page_size)
        if bbox is not None:
            all_block_bboxes.append((idx, bbox))

    positions_by_char: dict[str, list[int]] = {}
    for pos, ch in enumerate(chars):
        if _is_horizontal_visible_single_char(ch, tight_bboxes):
            positions_by_char.setdefault(str(ch["char"]), []).append(pos)

    claimed: set[int] = set()
    for block_index, lines in block_lines.items():
        if not lines:
            continue
        block_type = str(page_model_list[block_index].get("type") or page_model_list[block_index].get("label") or "")
        if block_type not in _CLIPPED_EDGE_BLOCK_TYPES:
            continue
        block_bbox = _bbox_to_pixel_bbox(page_model_list[block_index].get("bbox"), page_size)
        if block_bbox is None:
            continue

        for line in lines:
            if not line.spans:
                continue
            first_span = line.spans[0]
            if (
                first_span.type != ContentType.TEXT
                or not first_span.content
                or first_span.image is not None
                or not first_span.metadata.get("_native_tight_spacing", True)
            ):
                continue
            first_ch = first_span.content[0]
            if first_ch == "<" or first_ch.isspace():
                continue

            span_x0, span_y0, span_x1, span_y1 = first_span.bbox
            candidates: list[int] = []
            for pos in positions_by_char.get(first_ch, ()):
                if pos <= 0:
                    continue
                tb = tight_bboxes[chars[pos]["char_idx"]]
                h = tb[3] - tb[1]
                cx, cy = (tb[0] + tb[2]) / 2, (tb[1] + tb[3]) / 2
                if h > 0 and span_x0 <= cx <= span_x1 and span_y0 <= cy <= span_y1 and abs(tb[0] - span_x0) <= 2.0 * h:
                    candidates.append(pos)
            if not candidates:
                continue

            cur_pos = min(candidates, key=lambda p: tight_bboxes[chars[p]["char_idx"]][0])
            cur_ch = chars[cur_pos]
            cur_tb = tight_bboxes[cur_ch["char_idx"]]
            recovered: list[tuple[int, str, BBox]] = []

            for _ in range(3):
                if cur_pos <= 0:
                    break
                prev = chars[cur_pos - 1]
                prev_idx = prev.get("char_idx")
                cur_idx = cur_ch.get("char_idx")
                if prev_idx is None or cur_idx is None or prev_idx != cur_idx - 1 or prev_idx in claimed:
                    break
                if not _is_horizontal_visible_single_char(prev, tight_bboxes):
                    break
                ptb = tight_bboxes[prev_idx]
                cur_h = cur_tb[3] - cur_tb[1]
                prev_h = ptb[3] - ptb[1]
                if cur_h <= 0 or not (0.55 <= prev_h / cur_h <= 1.6):
                    break
                o1 = _char_origin(prev, prev_idx, origins)
                o2 = _char_origin(cur_ch, cur_idx, origins)
                if o1 is None or o2 is None or abs(o1[1] - o2[1]) > 0.15 * cur_h:
                    break
                gap = cur_tb[0] - ptb[2]
                if not (-0.15 * cur_h <= gap <= 0.35 * cur_h):
                    break
                pcx, pcy = (ptb[0] + ptb[2]) / 2, (ptb[1] + ptb[3]) / 2
                if pcx >= span_x0 or block_bbox[0] - ptb[0] > 2.5 * cur_h:
                    break
                if any(box[0] <= pcx <= box[2] and box[1] <= pcy <= box[3] for box in excluded_regions):
                    break
                if any(span.bbox[0] <= pcx <= span.bbox[2] and span.bbox[1] <= pcy <= span.bbox[3] for span in all_spans):
                    break
                if any(
                    other_idx != block_index
                    and other_box[0] <= pcx <= other_box[2]
                    and other_box[1] <= pcy <= other_box[3]
                    for other_idx, other_box in all_block_bboxes
                ):
                    break
                recovered.append((prev_idx, str(prev["char"]), ptb))
                cur_pos -= 1
                cur_ch = prev
                cur_tb = ptb

            if recovered:
                prefix = "".join(ch for _, ch, _ in reversed(recovered))
                first_span.content = prefix + first_span.content
                min_x0 = min(ptb[0] for _, _, ptb in recovered)
                min_y0 = min(ptb[1] for _, _, ptb in recovered)
                max_x1 = max(ptb[2] for _, _, ptb in recovered)
                max_y1 = max(ptb[3] for _, _, ptb in recovered)
                first_span.bbox = (
                    min(first_span.bbox[0], min_x0),
                    min(first_span.bbox[1], min_y0),
                    max(first_span.bbox[2], max_x1),
                    max(first_span.bbox[3], max_y1),
                )
                line.bbox = (
                    min(line.bbox[0], min_x0),
                    min(line.bbox[1], min_y0),
                    max(line.bbox[2], max_x1),
                    max(line.bbox[3], max_y1),
                )
                claimed.update(idx for idx, _, _ in recovered)


def _splice_ocr_control_char_repairs(native_text: str, ocr_text: str) -> str:
    """仅用 OCR 文本修补控制字符损坏片段，完整保留原生纯净文本。"""
    ocr_clean = _strip_disallowed_control_chars(ocr_text).strip()
    ctrl_count = len(DISALLOWED_CONTROL_CHAR_RE.findall(native_text))
    if ctrl_count == 0:
        return native_text
    if not ocr_clean:
        return _strip_disallowed_control_chars(native_text)
    non_ws = sum(1 for ch in native_text if not ch.isspace())
    if non_ws == 0 or (ctrl_count / non_ws) >= CONTROL_CHAR_FULL_REPLACE_RATIO:
        return ocr_clean

    parts: list[str] = []
    matcher = difflib.SequenceMatcher(None, native_text, ocr_clean, autojunk=False)
    for _tag, i1, i2, j1, j2 in matcher.get_opcodes():
        src = native_text[i1:i2]
        if not DISALLOWED_CONTROL_CHAR_RE.search(src):
            parts.append(src)
            continue
        dst = ocr_clean[j1:j2]
        local_ctrls = len(DISALLOWED_CONTROL_CHAR_RE.findall(src))
        if len(dst) <= len(src) + 4 * local_ctrls + 2:
            parts.append(dst)
        else:
            parts.append(_strip_disallowed_control_chars(src))
    return _strip_disallowed_control_chars("".join(parts))


def _apply_window_post_ocr(
    local_model_context: HybridLocalModelContext,
    page_block_lines_list: list[dict[int, list[_AnalyzeLine]]],
) -> None:
    """在当前窗口内识别原生字符不足的 span，保持 finalize 后置 OCR 的回退语义。"""
    from .....model.runtime.hybrid import run_ocr_inference

    need_ocr_spans: list[_AnalyzeSpan] = []
    img_crop_list: list[np.ndarray] = []
    for block_lines in page_block_lines_list:
        for lines in block_lines.values():
            for line in lines:
                for span in line.spans:
                    if span.image is None:
                        continue
                    need_ocr_spans.append(span)
                    img_crop_list.append(rotate_vertical_crop_if_needed(span.image))
                    span.image = None

    if not img_crop_list:
        return
    ocr_res_list = run_ocr_inference(
        local_model_context.ocr_model.ocr,
        img_crop_list,
        det=False,
        tqdm_enable=True,
    )[0]
    if len(ocr_res_list) != len(need_ocr_spans):
        raise ValueError(
            f"Hybrid post-OCR result count mismatch: ocr_res_list={len(ocr_res_list)}, need_ocr_spans={len(need_ocr_spans)}"
        )

    for span, ocr_res in zip(need_ocr_spans, ocr_res_list):
        ocr_text, ocr_score = ocr_res
        if ocr_score > OcrConfidence.min_confidence and (
            POST_OCR_FALLBACK_CONTENT_KEY not in span.metadata or ocr_text.strip()
        ):
            if (
                span.metadata.get(POST_OCR_REASON_KEY) == POST_OCR_REASON_CONTROL_CHAR
                and POST_OCR_FALLBACK_CONTENT_KEY in span.metadata
            ):
                span.content = _splice_ocr_control_char_repairs(
                    str(span.metadata[POST_OCR_FALLBACK_CONTENT_KEY]),
                    ocr_text,
                )
            else:
                span.content = ocr_text
            span.score = float(f"{ocr_score:.3f}")
            _clear_post_ocr_fallback(span)
        elif _restore_post_ocr_fallback(span):
            continue
        else:
            span.content = ""
            span.score = 0.0


_TRAILING_WORD_HYPHEN_RE = re.compile(r"[A-Za-z]{2,}-$")
_LEADING_INLINE_MATH_MINUS_RE = re.compile(r"^\\\(\-\s*(?=[A-Za-z\\])")


def _line_content_parts(line: _AnalyzeLine) -> list[tuple[str, str]]:
    """提取一行内可输出的文本与行内公式，公式统一包装为反斜杠圆括号格式。"""
    parts: list[tuple[str, str]] = []
    for span in line.spans:
        if span.type == ContentType.TEXT:
            content = str(span.content or "").strip()
        elif span.type == ContentType.INLINE_EQUATION:
            latex = str(span.content or "").strip()
            content = latex if span.content_format == "text_with_inline_math" else (f"\\({latex}\\)" if latex else "")
        else:
            continue
        if content:
            parts.append((span.type, content))
    return parts


def _render_line_content(line: _AnalyzeLine) -> str:
    """拼接行内 Span 内容，并在相邻文本与行内公式边界去除重复连字符。"""
    items: list[tuple[_AnalyzeSpan, str]] = []
    for span in line.spans:
        if span.type == ContentType.TEXT:
            content = str(span.content or "").strip()
        elif span.type == ContentType.INLINE_EQUATION:
            latex = str(span.content or "").strip()
            content = latex if span.content_format == "text_with_inline_math" else (f"\\({latex}\\)" if latex else "")
        else:
            continue
        if content:
            items.append((span, content))
    if not items:
        return ""

    rendered_parts = [items[0][1]]
    prev_span, prev_text = items[0]
    for curr_span, curr_text in items[1:]:
        max_height = max(prev_span.bbox[3] - prev_span.bbox[1], curr_span.bbox[3] - curr_span.bbox[1])
        if (
            prev_span.type == ContentType.TEXT
            and curr_span.type == ContentType.INLINE_EQUATION
            and _TRAILING_WORD_HYPHEN_RE.search(prev_text) is not None
            and _LEADING_INLINE_MATH_MINUS_RE.match(curr_text) is not None
            and curr_span.bbox[0] <= prev_span.bbox[2] + max_height * 0.5
        ):
            deduped = _LEADING_INLINE_MATH_MINUS_RE.sub(r"\(", curr_text, count=1)
            rendered_parts.append(deduped)
            prev_span, prev_text = curr_span, deduped
        else:
            rendered_parts.append(" ")
            rendered_parts.append(curr_text)
            prev_span, prev_text = curr_span, curr_text
    return "".join(rendered_parts)


def _replace_residual_private_use_text(block_lines: dict[int, list[_AnalyzeLine]]) -> None:
    """后置 OCR 及失败恢复完成后清理正文 PUA 与残留非法控制字符，避免提前替换影响检测或紧排。"""
    for lines in block_lines.values():
        for line in lines:
            for span in line.spans:
                if span.type == ContentType.TEXT:
                    span.content = _strip_disallowed_control_chars(_replace_private_use_chars(span.content))


_NBSP_SPACE_RE = re.compile(r"\u00a0 +| +\u00a0")


def _normalize_nbsp(text: str) -> str:
    """将不间断空格及其相邻的普通空格折叠为单个普通空格。"""
    return _NBSP_SPACE_RE.sub(" ", text).replace("\u00a0", " ")


def _lines_to_block_content(
    lines: list[_AnalyzeLine],
    block_type: str,
    *,
    attested_compounds: frozenset[tuple[str, str]] | None = None,
) -> str:
    """将真实行折叠为统一 block content，保留目录/代码换行并处理自然语言跨行连接。"""
    rendered_lines = [rendered for line in lines if (rendered := _render_line_content(line))]
    if not rendered_lines:
        return ""

    if block_type == BlockType.INDEX or block_type in CODE_CONTENT_BLOCK_TYPES:
        text = "\n".join(rendered_lines).strip()
        return text if block_type in CODE_CONTENT_BLOCK_TYPES else _normalize_nbsp(text)

    return _normalize_nbsp(merge_text_line_contents(rendered_lines, attested_compounds=attested_compounds))


def _lines_have_native_script_markup(lines: list[_AnalyzeLine]) -> bool:
    """判断组行结果是否实际包含 detector-owned 上下标标签。"""
    return any(
        span.metadata.get(PDF_NATIVE_SCRIPT_MARKUP_KEY) is True and ("<sup>" in span.content or "<sub>" in span.content)
        for line in lines
        for span in line.spans
    )


def _build_ocr_det_line_items(lines: list[_AnalyzeLine], page_size: tuple[float, float]) -> list[dict[str, Any]]:
    """将 Analyze 私有行转换为归一化行框。"""
    line_items = []
    for line in lines:
        normalized_bbox = _page_bbox_to_unit_bbox(line.bbox, page_size)
        if normalized_bbox is not None:
            line_items.append({"bbox": normalized_bbox})
    return line_items


def _apply_block_content_and_line_metadata(
    page_model_list: list[dict[str, Any]],
    block_lines: dict[int, list[_AnalyzeLine]],
    page_size: tuple[float, float],
) -> None:
    """将组行结果回填到 block，并为正文、视觉标题和视觉脚注保存行框。"""
    for block_item in page_model_list:
        block_type = str(block_item.get("type") or block_item.get("label") or "")
        if block_type in LINE_METADATA_BLOCK_TYPES:
            block_item["lines"] = []
        else:
            block_item.pop("lines", None)

    rendered_by_block: dict[int, list[str]] = {}
    attestation_texts: list[str] = [
        block_content
        for block_item in page_model_list
        if isinstance((block_content := block_item.get("content")), str) and "-" in block_content
    ]
    for block_idx, lines in block_lines.items():
        block_item = page_model_list[block_idx]
        block_content = block_item.get("content")
        has_nonempty_content = bool(block_content.strip()) if isinstance(block_content, str) else bool(block_content)
        if not has_nonempty_content:
            rendered_lines = [rendered for line in lines if (rendered := _render_line_content(line))]
            rendered_by_block[block_idx] = rendered_lines
            attestation_texts.extend(rendered_lines)
    attested_compounds = collect_attested_hyphen_compounds(attestation_texts) if attestation_texts else frozenset()

    for block_idx, lines in block_lines.items():
        block_item = page_model_list[block_idx]
        block_type = str(block_item.get("type") or block_item.get("label") or "")
        if block_idx in rendered_by_block:
            rendered_lines = rendered_by_block[block_idx]
            if not rendered_lines:
                block_item["content"] = ""
            elif block_type == BlockType.INDEX or block_type in CODE_CONTENT_BLOCK_TYPES:
                text = "\n".join(rendered_lines).strip()
                block_item["content"] = text if block_type in CODE_CONTENT_BLOCK_TYPES else _normalize_nbsp(text)
            else:
                block_item["content"] = _normalize_nbsp(
                    merge_text_line_contents(rendered_lines, attested_compounds=attested_compounds)
                )
            if _lines_have_native_script_markup(lines):
                block_item[PDF_NATIVE_SCRIPT_MARKUP_KEY] = True

        if block_type in LINE_METADATA_BLOCK_TYPES:
            block_item["lines"] = _build_ocr_det_line_items(lines, page_size)


def _fill_window_block_content_and_lines(
    images_list: list[dict[str, Any]],
    pdf_pages: list[PDFPage],
    model_list: list[list[dict[str, Any]]],
    inline_formula_list: list[list[dict[str, Any]]],
    ocr_res_list: list[list[dict[str, Any]]],
    parse_mode: Literal["txt", "ocr"],
    effort: Literal["flash", "medium", "high", "xhigh"],
    ocr_det_type: set[str],
    local_model_context: HybridLocalModelContext,
    page_text_geometries: list[PDFPageTextGeometry | None] | None = None,
    *,
    page_vector_geometries: list[PDFPageVectorGeometry | None] | None = None,
    page_snapshots: PageSnapshotCache | None = None,
    pdf_bytes: bytes | None = None,
    page_icon_replacements: list[dict[int, str]] | None = None,
    page_offset: int = 0,
) -> list[list[dict[str, Any]]]:
    """按页完成 span 回填与行级元数据构造，返回不含页面级 sidecar 的 model list。"""
    page_counts = {
        "images": len(images_list),
        "pdf_pages": len(pdf_pages),
        "model_list": len(model_list),
        "inline_formulas": len(inline_formula_list),
        "ocr_results": len(ocr_res_list),
    }
    if page_text_geometries is not None:
        page_counts["text_geometries"] = len(page_text_geometries)
    if page_vector_geometries is not None:
        page_counts["vector_geometries"] = len(page_vector_geometries)
    if page_snapshots is not None:
        page_counts["snapshots"] = len(page_snapshots)
    if len(set(page_counts.values())) != 1:
        raise ValueError(f"Hybrid block content page count mismatch: {page_counts}")

    use_shared_script_sidecar = parse_mode == "txt" and effort in {"medium", "high", "xhigh"}
    target_block_types = set(ocr_det_type) | TITLE_BLOCK_TYPES | {BlockType.TEXT}
    page_block_line_results: list[
        tuple[
            list[dict[str, Any]],
            dict[int, list[_AnalyzeLine]],
            tuple[float, float],
            PDFTextEvidence,
        ]
    ] = []
    for page_idx, (image_dict, pdf_page, page_model_list, page_inline_formula_list, page_ocr_res_list) in enumerate(
        zip(
            images_list,
            pdf_pages,
            model_list,
            inline_formula_list,
            ocr_res_list,
            strict=True,
        )
    ):
        page_pil_image = image_dict["img_pil"]
        render_scale = float(image_dict["scale"])
        page_size = (float(pdf_page.size[0]), float(pdf_page.size[1]))
        page_spans = _build_page_text_formula_spans(
            page_inline_formula_list,
            page_ocr_res_list,
            page_size,
            render_scale,
        )
        inline_math_regions = _get_page_inline_formula_regions(
            page_inline_formula_list,
            page_size,
            render_scale,
        )
        table_regions = _get_page_table_regions(
            page_model_list,
            page_size,
        )
        evidence = PDFTextEvidence(page_size)
        if parse_mode == "txt":
            _protect_code_span_spacing(page_spans, page_model_list, page_size)
            native_text_owner = None
            unicode_map_errors: frozenset[int] = frozenset()
            page_text_geometry = page_text_geometries[page_idx] if page_text_geometries is not None else None
            try:
                page_char_count = pdf_page.get_char_count()
            except Exception:
                page_char_count = None
            if (
                not isinstance(page_char_count, int)
                or isinstance(page_char_count, bool)
                or page_char_count <= MAX_NATIVE_TEXT_CHARS_PER_PAGE
            ):
                vector_geometry = page_vector_geometries[page_idx] if page_vector_geometries is not None else None
                snapshot_entry = get_page_snapshot_entry(
                    page_snapshots,
                    page_idx,
                    pdf_page,
                    geometry=page_text_geometry,
                    vector_geometry=vector_geometry,
                )
                if snapshot_entry is not None:
                    if callable(getattr(snapshot_entry.text_owner, "assign_spans", None)) and callable(
                        getattr(snapshot_entry.text_owner, "supports_span_matching", None)
                    ):
                        native_text_owner = snapshot_entry.text_owner
                    evidence = prepare_text_evidence(
                        pdf_page,
                        snapshot=snapshot_entry.get_full_snapshot(pdf_page),
                        excluded_script_regions=inline_math_regions,
                        table_regions=table_regions,
                    )
                else:
                    evidence = prepare_text_evidence(
                        pdf_page,
                        geometry=page_text_geometry,
                        vector_geometry=vector_geometry,
                        excluded_script_regions=inline_math_regions,
                        table_regions=table_regions,
                    )
                if (
                    use_shared_script_sidecar
                    and evidence.geometry is not None
                    and any(span.type == ContentType.TEXT for span in page_spans)
                ):
                    unicode_map_errors = get_page_unicode_map_errors(
                        pdf_page,
                        evidence.geometry,
                        page_snapshots[page_idx] if page_snapshots is not None else None,
                        supplied_geometry=page_text_geometry is not None,
                    )
                page_text_geometry = evidence.geometry
                if page_text_geometries is not None:
                    page_text_geometries[page_idx] = page_text_geometry
            _split_adjacent_figure_captions(page_model_list, page_spans, page_size, page_text_geometry)
            span_geometry = page_text_geometry
            span_native_owner = native_text_owner
            if page_text_geometry is not None and page_text_geometry.chars:
                icon_reps = page_icon_replacements[page_idx] if page_icon_replacements is not None else {}
                if not icon_reps and pdf_bytes is not None:
                    icon_reps = build_page_icon_font_replacements(
                        page_text_geometry.chars,
                        pdf_bytes,
                        page_offset + page_idx,
                        np.asarray(page_pil_image),
                        render_scale,
                    )
                    if page_icon_replacements is not None:
                        page_icon_replacements[page_idx] = icon_reps
                if icon_reps:
                    patched_chars, _ = apply_icon_replacements_to_chars(
                        page_text_geometry.chars,
                        icon_reps,
                        single_char_sentinels=False,
                    )
                    span_geometry = replace(page_text_geometry, chars=patched_chars)
                    span_native_owner = None
            page_spans = _fill_native_pdf_text_spans(
                pdf_page,
                page_spans,
                page_pil_image,
                render_scale,
                page_size,
                page_text_geometry=span_geometry,
                detect_scripts=not use_shared_script_sidecar,
                **({"unicode_map_errors": unicode_map_errors} if unicode_map_errors else {}),
                **({"_native_text": span_native_owner} if span_native_owner is not None else {}),
            )
            # 后续只消费已物化证据；逐页释放 Rust owner，避免与窗口 Python 几何长期双份驻留。
            if page_snapshots is not None:
                entry = page_snapshots[page_idx]
                if entry is not None:
                    entry.close()
                page_snapshots[page_idx] = None

        block_lines = _group_page_spans_by_block(
            page_model_list,
            page_spans,
            page_size,
            target_block_types,
        )
        if parse_mode == "txt":
            _recover_rotated_native_text_blocks(page_model_list, block_lines, page_size, span_geometry)
            _recover_native_drop_caps(
                page_model_list, block_lines, page_size, evidence.geometry, inline_math_regions + table_regions
            )
            _recover_clipped_native_edge_chars(
                page_model_list, block_lines, page_size, evidence.geometry, inline_math_regions + table_regions
            )
        page_block_line_results.append(
            (
                page_model_list,
                block_lines,
                page_size,
                evidence,
            )
        )

    if parse_mode == "txt":
        _apply_window_post_ocr(
            local_model_context,
            [block_lines for _, block_lines, _, _evidence in page_block_line_results],
        )

    for (
        page_model_list,
        block_lines,
        page_size,
        evidence,
    ) in page_block_line_results:
        if parse_mode == "txt":
            _replace_residual_private_use_text(block_lines)
        _apply_block_content_and_line_metadata(
            page_model_list,
            block_lines,
            page_size,
        )
        apply_text_evidence(page_model_list, evidence)
    return model_list


def _page_bbox_to_unit_bbox(bbox: BBox, page_size: tuple[float, float]) -> list[float] | None:
    """将 PDF point bbox 转为页面级 0-1 坐标，并统一保留三位小数。"""
    page_width, page_height = page_size
    if page_width <= 0 or page_height <= 0 or len(bbox) != 4:
        return None
    x0, y0, x1, y1 = [float(value) for value in bbox]
    if x1 <= x0 or y1 <= y0:
        return None
    normalized_bbox = [
        round(max(0.0, min(1.0, x0 / page_width)), 3),
        round(max(0.0, min(1.0, y0 / page_height)), 3),
        round(max(0.0, min(1.0, x1 / page_width)), 3),
        round(max(0.0, min(1.0, y1 / page_height)), 3),
    ]
    if normalized_bbox[2] <= normalized_bbox[0] or normalized_bbox[3] <= normalized_bbox[1]:
        return None
    return normalized_bbox
