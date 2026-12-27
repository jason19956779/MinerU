# Copyright (c) Opendatalab. All rights reserved.
"""Layout、VLM 块转换和页面坐标归一化。"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
import re
from typing import Any

import numpy as np
from docvortex.assets import image_size as _normalize_page_size
from docvortex.geometry import calculate_overlap_area_in_bbox1_area_ratio, normalize_bbox, normalize_to_int_bbox
from PIL import Image

from ....types import BBox, BlockType
from .constants import (
    PAGE_FOOTER_MIN_TOP,
    PAGE_NOTE_FONT_SIZE_RATIO_MAX,
    PAGE_NOTE_MAX_GAP,
    PAGE_NOTE_MIN_TOP,
    PAGE_NOTE_OVERLAP_THRESHOLD,
    PAGE_NOTE_RULE_MAX_GAP,
    VLM_LAYOUT_LABEL_MAP,
    VLM_MODEL_LIST_FIELDS,
    VLM_VISUAL_ANNOTATION_TYPE_MAP,
)
from .images import get_crop_np_img
from .model_inputs import _normalize_layout_bbox_to_unit


def _layout_item_to_content_block(layout_item: dict[str, Any], page_size: tuple[int, int]) -> dict | None:
    """将本地 layout 小模型检测项转换为 mineru-vl-utils 的 ContentBlock。"""
    label = layout_item.get("label") or layout_item.get("type")

    block_type = VLM_LAYOUT_LABEL_MAP.get(str(label))
    if block_type is None:
        return None

    bbox = _normalize_layout_bbox_to_unit(layout_item.get("bbox"), page_size)
    if bbox is None:
        return None

    content_block = {
        "type": block_type,
        "bbox": bbox,
        "angle": layout_item.get("angle", 0),
    }

    if block_type == BlockType.IMAGE and label == "seal":
        content_block["sub_type"] = "seal"

    return content_block


def _get_crop_table_img(
    np_img: np.ndarray,
    table_res_bbox: BBox,
    scale: float = 1,
) -> np.ndarray:
    """按指定缩放裁剪表格图，保持 medium 表格处理只使用当前文件窗口图像。"""
    bbox = normalize_to_int_bbox([float(v) / float(scale) for v in table_res_bbox])
    if bbox is None:
        return np_img[0:0, 0:0]
    return get_crop_np_img(bbox, np_img, scale=scale)


def _collect_table_items(
    images_layout_res: list[list[dict[str, Any]]],
    np_images: list[np.ndarray],
) -> list[dict[str, Any]]:
    """收集各页有效表格检测项及其裁图，供方向分类阶段批量处理。"""
    table_items = []
    for page_idx, (layout_res, np_img) in enumerate(zip(images_layout_res, np_images)):
        for table_res in layout_res:
            if table_res.get("label") != "table":
                continue
            table_img = _get_crop_table_img(np_img=np_img, table_res_bbox=table_res["bbox"])
            if table_img.size == 0:
                continue
            table_items.append(
                {
                    "table_img": table_img,
                    "layout_item": table_res,
                    "page_idx": page_idx,
                }
            )
    return table_items


def _build_vl_style_layout_blocks(
    images_layout_res: list[list[dict[str, Any]]],
    images_pil_list: list[Image.Image],
    *,
    include_footer_images: bool = True,
) -> list[list[Any]]:
    """按页构造 Hybrid high 模式传给 VLM 的外部 layout blocks。"""
    blocks_list: list[list[Any]] = []
    for layout_res, image in zip(images_layout_res, images_pil_list):
        page_size = _normalize_page_size(image)
        page_blocks = []
        for layout_item in layout_res:
            if not include_footer_images and (layout_item.get("label") or layout_item.get("type")) == "footer_image":
                continue
            content_block = _layout_item_to_content_block(layout_item, page_size)
            if content_block is not None:
                page_blocks.append(content_block)
        blocks_list.append(page_blocks)
    return blocks_list


def _convert_vlm_results_to_model_list(
    vlm_results: Iterable[Iterable[Mapping[str, Any]]],
) -> list[list[dict[str, Any]]]:
    """将 VLM 结果投影为允许进入 Analyze 的字段，丢弃未采用的外部属性。"""
    return [
        [
            {field_name: deepcopy(value) for field_name, value in dict(block).items() if field_name in VLM_MODEL_LIST_FIELDS}
            for block in page_blocks
        ]
        for page_blocks in vlm_results
    ]


_PAGE_NOTE_MARKER_CUE = re.compile(
    r"^(?:[1-9]\d?(?:[.)]\s|\s+(?=[A-Za-z]))|[*†‡§¶]|\[[1-9]\d?\]|[a-z][.)]\s)"
)
_PAGE_NOTE_HEADING_CUE = re.compile(
    r"^(?:acknowledg?ments?|correspondence|address all correspondence|author(?:'s|s')? note|"
    r"funding|present address|current address|e-?mail|preprint|submitted|accepted|published|received)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class _PageNoteEvidence:
    """保存用于页脚注释检测的独立 PDF 文本与矢量证据。"""

    horizontal_rules: tuple[BBox, ...] = ()
    body_char_height: float | None = None
    note_char_heights: Mapping[int, float] = field(default_factory=dict)


def _matching_regions(bbox: BBox, blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """返回另一布局检测结果中与目标框高度重叠的区域列表。"""
    return [
        block
        for block in blocks
        if (other := normalize_bbox(block.get("bbox"))) is not None
        and calculate_overlap_area_in_bbox1_area_ratio(bbox, other) >= PAGE_NOTE_OVERLAP_THRESHOLD
        and calculate_overlap_area_in_bbox1_area_ratio(other, bbox) >= PAGE_NOTE_OVERLAP_THRESHOLD
    ]


def _block_plain_text(block: dict[str, Any]) -> str:
    """提取块内纯文本内容并去除首尾空白。"""
    content = block.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "".join(str(item.get("content", "")) for item in content if isinstance(item, dict)).strip()
    return ""


def _previous_bbox(index: int, blocks: list[dict[str, Any]]) -> BBox | None:
    """返回当前索引前最近一个有效块的归一化边界框。"""
    if index <= 0:
        return None
    return normalize_bbox(blocks[index - 1].get("bbox"))


def _has_rule_above(box: BBox, above: BBox | None, rules: Sequence[BBox]) -> bool:
    """判断候选页脚注释区域上方是否存在水平分隔线。"""
    same_column_above = above is not None and min(above[2], box[2]) > max(above[0], box[0])
    for rule in rules:
        if rule[1] > box[1] + 0.005 or box[1] - rule[3] > PAGE_NOTE_RULE_MAX_GAP:
            continue
        if same_column_above and above is not None and rule[3] < above[3] - 0.005:
            continue
        if rule[0] <= box[0] + 0.04 and rule[2] >= box[0] + 0.05:
            return True
    return False


def _has_independent_note_evidence(
    index: int,
    block: dict[str, Any],
    box: BBox,
    above: BBox | None,
    evidence: _PageNoteEvidence | None,
    *,
    allow_heading_cue: bool,
) -> bool:
    """校验候选块是否具有独立于单一检测器的页脚注释证据。"""
    text = _block_plain_text(block)
    if text and (_PAGE_NOTE_MARKER_CUE.match(text) or (allow_heading_cue and _PAGE_NOTE_HEADING_CUE.match(text))):
        return True
    if evidence is None:
        return False
    if _has_rule_above(box, above, evidence.horizontal_rules):
        return True
    body_height = evidence.body_char_height
    note_height = evidence.note_char_heights.get(index)
    return bool(
        body_height is not None
        and body_height > 0
        and note_height is not None
        and note_height <= body_height * PAGE_NOTE_FONT_SIZE_RATIO_MAX
    )


def _has_footer_below(
    index: int,
    box: BBox,
    blocks: list[dict[str, Any]],
    candidates: Mapping[int, tuple[str, BBox]],
) -> bool:
    """判断候选页脚注释块下方是否存在页脚区域。"""
    if index + 1 >= len(blocks):
        return False
    following = blocks[index + 1]
    below = normalize_bbox(following.get("bbox"))
    if below is None:
        return False
    is_footer = following.get("type") == BlockType.FOOTER or (
        index + 1 in candidates and candidates[index + 1][0] == BlockType.FOOTER
    )
    return is_footer and 0 <= below[1] - box[3] <= PAGE_NOTE_MAX_GAP


def _returns_left(
    index: int,
    box: BBox,
    blocks: list[dict[str, Any]],
    candidates: Mapping[int, tuple[str, BBox]],
) -> bool:
    """判断后续块是否回折到左侧列起点。"""
    if index <= 0 or not _has_footer_below(index, box, blocks, candidates):
        return False
    previous = blocks[index - 1]
    above = normalize_bbox(previous.get("bbox"))
    return (
        previous.get("type") == BlockType.TEXT
        and above is not None
        and above[0] > box[2]
        and abs(above[3] - box[3]) < 0.01
    )


def _notes_form_cluster(box_a: BBox, box_b: BBox) -> bool:
    """判断候选页脚注释列表在垂直间距与对齐上是否形成连续簇。"""
    gap = box_b[1] - box_a[3]
    return (
        abs(box_a[0] - box_b[0]) < 0.01
        and box_b[2] <= box_a[2] + 0.01
        and (abs(box_a[2] - box_b[2]) < 0.01 or box_b[2] >= box_b[0] + 0.05)
        and -0.005 <= gap <= PAGE_NOTE_MAX_GAP
    )


def _find_bottom_note_candidates(
    blocks: list[dict[str, Any]], layout: list[dict[str, Any]]
) -> dict[int, tuple[str, BBox]]:
    """扫描页面底部筛选潜在的页脚注释候选块。"""
    candidates: dict[int, tuple[str, BBox]] = {}
    for index, block in enumerate(blocks):
        if block.get("type") != BlockType.TEXT:
            continue
        box = normalize_bbox(block.get("bbox"))
        if box is None or box[1] < PAGE_NOTE_MIN_TOP or box[3] > 1:
            continue
        matches = _matching_regions(box, layout)
        if len(matches) != 1:
            continue
        role = matches[0].get("type")
        if role not in (BlockType.PAGE_FOOTNOTE, BlockType.FOOTER):
            continue
        region = normalize_bbox(matches[0].get("bbox"))
        if region and region[1] >= PAGE_NOTE_MIN_TOP and region[3] <= 1 and len(_matching_regions(region, blocks)) == 1:
            candidates[index] = role, box
    return candidates


def _restore_page_note_types(
    blocks: list[dict[str, Any]],
    layout: list[dict[str, Any]],
    *,
    evidence: _PageNoteEvidence | None = None,
) -> None:
    """在双检测器与独立证据共同支持下恢复底部页脚注释块类型。"""
    candidates = _find_bottom_note_candidates(blocks, layout)
    footnote_indices = sorted(index for index, (role, _) in candidates.items() if role == BlockType.PAGE_FOOTNOTE)
    clusters: list[list[int]] = []
    for index in footnote_indices:
        if (
            clusters
            and index == clusters[-1][-1] + 1
            and _notes_form_cluster(candidates[clusters[-1][-1]][1], candidates[index][1])
        ):
            clusters[-1].append(index)
        else:
            clusters.append([index])

    for cluster in clusters:
        if len(cluster) == 1:
            index = cluster[0]
            box = candidates[index][1]
            restore = _returns_left(index, box, blocks, candidates) or _has_independent_note_evidence(
                index,
                blocks[index],
                box,
                _previous_bbox(index, blocks),
                evidence,
                allow_heading_cue=False,
            )
        else:
            top_idx = cluster[0]
            top_box = candidates[top_idx][1]
            above_top = _previous_bbox(top_idx, blocks)
            shifted_cluster = bool(
                top_idx > 0
                and blocks[top_idx - 1].get("type") == BlockType.TEXT
                and above_top is not None
                and abs(top_box[0] - above_top[0]) >= 0.015
                and (top_box[1] - above_top[3]) > (candidates[cluster[1]][1][1] - top_box[3] + 0.005)
            )
            restore = (
                shifted_cluster
                or _has_footer_below(cluster[-1], candidates[cluster[-1]][1], blocks, candidates)
                or any(
                    _returns_left(idx, candidates[idx][1], blocks, candidates)
                    or _has_independent_note_evidence(
                        idx,
                        blocks[idx],
                        candidates[idx][1],
                        _previous_bbox(idx, blocks),
                        evidence,
                        allow_heading_cue=True,
                    )
                    for idx in cluster
                )
            )
        if not restore:
            continue
        for index in cluster:
            blocks[index]["type"] = BlockType.PAGE_FOOTNOTE
            blocks[index]["_restored_page_note"] = True

    for index, (role, box) in candidates.items():
        if role != BlockType.FOOTER or not index or index + 1 >= len(blocks):
            continue
        previous, following = blocks[index - 1], blocks[index + 1]
        above = normalize_bbox(previous.get("bbox"))
        below = normalize_bbox(following.get("bbox"))
        if not above or not below:
            continue
        if (
            previous.get("type") == BlockType.PAGE_FOOTNOTE
            and following.get("type") == BlockType.PAGE_NUMBER
            and box[1] >= PAGE_FOOTER_MIN_TOP
            and box[3] - box[1] <= 0.025
            and abs(box[0] + box[2] - 1) <= 0.08
            and 0 <= box[1] - above[3] <= PAGE_NOTE_MAX_GAP
            and 0 <= below[1] - box[3] <= PAGE_NOTE_MAX_GAP
        ):
            blocks[index]["type"] = BlockType.FOOTER
            blocks[index]["_restored_page_note"] = True


def _normalize_xhigh_vlm_blocks(model_list: list[list[dict[str, Any]]]) -> None:
    """归一化 xhigh VLM 的视觉注释类型。"""
    for page_model_list in model_list:
        for block in page_model_list:
            normalized_type = VLM_VISUAL_ANNOTATION_TYPE_MAP.get(block.get("type"))
            if normalized_type is not None:
                block["type"] = normalized_type
