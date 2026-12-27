# Copyright (c) Opendatalab. All rights reserved.
"""OCR 检测、识别、置信度过滤与印章 OCR。"""

from __future__ import annotations



from dataclasses import dataclass
import math
import os
import re
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from docvortex.document.pdf import PDFPage, PDFPageTextGeometry, get_lines_from_chars
from docvortex.geometry import normalize_to_int_bbox
from tqdm import tqdm

from ....model.ocr.geometry import merge_det_boxes, sorted_boxes, update_det_boxes
from ....model.ocr.image import mask_formula_regions_for_ocr_det, rgb_to_bgr
from ....model.ocr.results import OcrConfidence, get_adjusted_mfdetrec_res, get_ocr_result_list
from ....types import BlockType
from .constants import (
    BATCH_RATIO,
    OCR_DET_BASE_BATCH_SIZE,
    PIPELINE_DET_TYPE,
    VLM_OCR_DET_TYPE,
    VLM_TXT_DET_TYPE,
)
from .images import crop_img
from .model_inputs import _bbox_to_pixel_bbox, _normalize_medium_content
from .snapshots import PageSnapshotCache, get_page_snapshot_entry

if TYPE_CHECKING:
    from ....model.runtime.hybrid import HybridLocalModelContext



@dataclass
class _OcrDetCrop:
    """保存一次 OCR det 裁剪的中间数据。"""

    bgr_image: Any
    useful_list: list[Any]
    adjusted_mfdetrec_res: list[Any]
    page_ocr_res_list: list[dict[str, Any]]


def _build_ocr_det_type_and_mfr_enable(
    parse_mode: Literal["txt", "ocr"],
    effort: Literal["medium", "high", "xhigh"],
) -> tuple[set[str], bool]:
    """返回 OCR 检测块类型，以及是否需要执行小模型公式识别。"""
    if parse_mode not in ("txt", "ocr"):
        raise ValueError(f"Unsupported parse mode: {parse_mode}")
    if effort not in ("medium", "high", "xhigh"):
        raise ValueError(f"Unsupported analyze effort: {effort}")

    if effort == "medium":
        return PIPELINE_DET_TYPE, True
    if parse_mode == "txt":
        return VLM_TXT_DET_TYPE, False
    return VLM_OCR_DET_TYPE, False


def _set_temp_pixel_bbox(res: dict[str, Any], pixel_bbox: list[int]) -> None:
    """临时切换为像素 bbox，便于复用已有裁剪逻辑。"""
    res["_normalized_bbox"] = list(res["bbox"])
    res["bbox"] = pixel_bbox


def _restore_normalized_bbox(res: dict[str, Any]) -> None:
    """恢复归一化 bbox，避免 OCR det 过程污染 Hybrid 输出。"""
    normalized_bbox = res.pop("_normalized_bbox", None)
    if normalized_bbox is not None:
        res["bbox"] = normalized_bbox


def _collect_ocr_det_crops(
    np_images: list[Any],
    model_list: list[list[dict[str, Any]]],
    mfd_res: list[Any],
    ocr_det_type: set[str],
) -> tuple[list[list[dict[str, Any]]], list[_OcrDetCrop]]:
    """收集 OCR det 需要处理的裁剪图，并为每页预建 sidecar 结果列表。"""
    ocr_res_list: list[list[dict[str, Any]]] = []
    crops: list[_OcrDetCrop] = []

    for np_image, page_mfd_res, page_results in zip(np_images, mfd_res, model_list):
        page_ocr_res_list: list[dict[str, Any]] = []
        ocr_res_list.append(page_ocr_res_list)
        img_height, img_width = np_image.shape[:2]
        for res in page_results:
            if res["type"] not in ocr_det_type:
                continue
            x0 = max(0, int(res["bbox"][0] * img_width))
            y0 = max(0, int(res["bbox"][1] * img_height))
            x1 = min(img_width, int(res["bbox"][2] * img_width))
            y1 = min(img_height, int(res["bbox"][3] * img_height))
            if x1 <= x0 or y1 <= y0:
                continue
            _set_temp_pixel_bbox(res, [x0, y0, x1, y1])
            try:
                new_image, useful_list = crop_img(res, np_image, crop_paste_x=50, crop_paste_y=50)
            finally:
                _restore_normalized_bbox(res)
            adjusted_mfdetrec_res = get_adjusted_mfdetrec_res(page_mfd_res, useful_list)
            bgr_image = rgb_to_bgr(new_image)  # type: ignore
            bgr_image = mask_formula_regions_for_ocr_det(bgr_image, adjusted_mfdetrec_res)
            crops.append(
                _OcrDetCrop(
                    bgr_image=bgr_image,
                    useful_list=useful_list,
                    adjusted_mfdetrec_res=adjusted_mfdetrec_res,
                    page_ocr_res_list=page_ocr_res_list,
                )
            )

    return ocr_res_list, crops


def _normalize_batch_ocr_det_boxes(dt_boxes: Any, adjusted_mfdetrec_res: list[Any]) -> list[Any]:
    """对 batch OCR det 的检测框排序、合并，并按公式位置修正。"""
    if dt_boxes is None or len(dt_boxes) == 0:
        return []

    dt_boxes_sorted = sorted_boxes(dt_boxes)
    dt_boxes_merged = merge_det_boxes(dt_boxes_sorted) if dt_boxes_sorted else []
    if dt_boxes_merged and adjusted_mfdetrec_res:
        return update_det_boxes(dt_boxes_merged, adjusted_mfdetrec_res)
    return dt_boxes_merged


def _append_ocr_det_result(
    crop: _OcrDetCrop,
    ocr_res: Any,
    need_rec_img: bool,
) -> None:
    """将 OCR det 原始框转换为 Hybrid ocr_text sidecar 并写回对应页。"""
    if not ocr_res:
        return
    ocr_result_list = get_ocr_result_list(
        ocr_res,
        crop.useful_list,
        need_rec_img,
        crop.bgr_image,
    )
    crop.page_ocr_res_list.extend(ocr_result_list)


def _native_ocr_det_bypass_enabled() -> bool:
    """判断纯净原生 TXT 块跳过 CPU ocr_det 的环境变量开关是否启用。"""
    raw = os.getenv("MINERU_NATIVE_OCR_DET_BYPASS")
    if raw is None:
        return True
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _char_rotation_deg(char_info: Any) -> float:
    """提取字符书写方向或旋转角度相对水平线的最小绝对角度（度）。"""
    raw_w = char_info.get("writing_angle") if isinstance(char_info, dict) else getattr(char_info, "writing_angle", None)
    raw_r = char_info.get("rotation") if isinstance(char_info, dict) else getattr(char_info, "rotation", None)
    raw = float(raw_w) if raw_w is not None and float(raw_w or 0.0) != 0.0 else float(raw_r or 0.0)
    deg = abs(math.degrees(raw)) % 360.0
    return min(deg, 360.0 - deg)


def _boxes_intersect(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    """判断两个矩形框是否存在正面积交集。"""
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


_TRACKED_SINGLE_RUN_RE = re.compile(r"\b(?:[A-Za-z]\s+){2,}[A-Za-z]\b")


def _has_tracked_smallcaps_risk(clipped_lines: list[tuple[float, float, float, float, str]]) -> bool:
    """判断块内裁剪文本行或其同行相邻片段是否含疑似拆分的小型大写序列。"""
    for _ix0, _iy0, _ix1, _iy1, line_text in clipped_lines:
        if _TRACKED_SINGLE_RUN_RE.search(line_text) is not None:
            return True

    if len(clipped_lines) < 2:
        return False

    for i, (ax0, ay0, ax1, ay1, atext) in enumerate(clipped_lines):
        acy = (ay0 + ay1) / 2.0
        ah = ay1 - ay0
        row = [(ax0, ay0, ax1, ay1, atext)]
        for j, (bx0, by0, bx1, by1, btext) in enumerate(clipped_lines):
            if i == j:
                continue
            bcy = (by0 + by1) / 2.0
            bh = by1 - by0
            if abs(acy - bcy) <= 0.5 * max(ah, bh):
                row.append((bx0, by0, bx1, by1, btext))
        if len(row) < 2:
            continue
        row.sort(key=lambda item: item[0])
        run_parts = [row[0][4].strip()]
        prev = row[0]
        for curr in row[1:]:
            ref_h = max(prev[3] - prev[1], curr[3] - curr[1], 1.0)
            if curr[0] - prev[2] <= 3.0 * ref_h:
                run_parts.append(curr[4].strip())
            else:
                if _TRACKED_SINGLE_RUN_RE.search(" ".join(p for p in run_parts if p)) is not None:
                    return True
                run_parts = [curr[4].strip()]
            prev = curr
        if _TRACKED_SINGLE_RUN_RE.search(" ".join(p for p in run_parts if p)) is not None:
            return True
    return False


def _partition_native_txt_ocr_det_blocks(
    model_list: list[list[dict[str, Any]]],
    mfd_res: list[list[dict[str, Any]]],
    ocr_det_type: set[str],
    *,
    images_list: list[dict[str, Any]],
    pdf_pages: list[PDFPage],
    page_text_geometries: list[PDFPageTextGeometry | None] | None = None,
    page_snapshots: PageSnapshotCache | None = None,
) -> tuple[list[list[dict[str, Any]]], list[list[dict[str, Any]]]]:
    """对无公式且无旋转字符的纯净正立原生 TXT 块跳过 CPU ocr_det。"""
    if not _native_ocr_det_bypass_enabled():
        return model_list, [[] for _ in model_list]

    filtered_model_list: list[list[dict[str, Any]]] = []
    native_ocr_res_list: list[list[dict[str, Any]]] = []

    for page_idx, (page_blocks, page_mfd, image_dict, pdf_page) in enumerate(
        zip(model_list, mfd_res, images_list, pdf_pages, strict=True)
    ):
        page_native: list[dict[str, Any]] = []
        raw_size = getattr(pdf_page, "size", None)
        render_scale = float(image_dict.get("scale", 0) or 0)
        pil_img = image_dict.get("img_pil")
        if pil_img is None or render_scale <= 0 or not isinstance(raw_size, (list, tuple)) or len(raw_size) != 2:
            filtered_model_list.append(page_blocks)
            native_ocr_res_list.append(page_native)
            continue

        page_w, page_h = float(raw_size[0]), float(raw_size[1])
        img_w, img_h = pil_img.size
        if page_w <= 0 or page_h <= 0 or img_w <= 0 or img_h <= 0:
            filtered_model_list.append(page_blocks)
            native_ocr_res_list.append(page_native)
            continue

        # Read-only lookup: never mutate caller page_text_geometries list.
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
            filtered_model_list.append(page_blocks)
            native_ocr_res_list.append(page_native)
            continue

        mfd_pixel_boxes: list[tuple[float, float, float, float]] = []
        for item in page_mfd:
            raw_box = item.get("bbox")
            if isinstance(raw_box, (list, tuple)) and len(raw_box) == 4:
                mfd_pixel_boxes.append(tuple(float(v) for v in raw_box))

        visible_raw_with_center: list[tuple[Any, float, float]] = []
        vis_chars: list[tuple[float, float, float, float, bool]] = []
        for ch_info in geometry.chars:
            rm = ch_info.get("text_render_mode") if isinstance(ch_info, dict) else getattr(ch_info, "text_render_mode", None)
            is_vis = ch_info.get("text_is_visible") if isinstance(ch_info, dict) else getattr(ch_info, "text_is_visible", None)
            if rm in (3, 7) or is_vis is False:
                continue
            rb = ch_info.get("bbox") if isinstance(ch_info, dict) else getattr(ch_info, "bbox", None)
            if hasattr(rb, "bbox"):
                rb = rb.bbox
            if not isinstance(rb, (list, tuple)) or len(rb) != 4:
                continue
            x0, y0, x1, y1 = float(rb[0]), float(rb[1]), float(rb[2]), float(rb[3])
            cx = (x0 + x1) / 2.0
            cy = (y0 + y1) / 2.0
            visible_raw_with_center.append((ch_info, cx, cy))
            ch = str((ch_info.get("char") if isinstance(ch_info, dict) else getattr(ch_info, "char", "")) or "")
            if not ch or ch.isspace():
                continue
            ch_h = max(0.0, y1 - y0)
            map_err = bool(
                ch_info.get("unicode_map_error") if isinstance(ch_info, dict) else getattr(ch_info, "unicode_map_error", False)
            )
            is_corrupt = map_err or any(
                0xE000 <= ord(c) <= 0xF8FF or (ord(c) < 0x20 and c not in "\t\n\r") or ord(c) == 0x7F for c in ch
            )
            vis_chars.append((cx, cy, _char_rotation_deg(ch_info), ch_h, is_corrupt))

        remaining_blocks: list[dict[str, Any]] = []
        for block in page_blocks:
            btype = block.get("type")
            if btype not in ocr_det_type:
                remaining_blocks.append(block)
                continue
            if btype == BlockType.CODE or int(block.get("angle") or 0) != 0:
                remaining_blocks.append(block)
                continue
            raw_bbox = block.get("bbox")
            if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 4:
                remaining_blocks.append(block)
                continue
            ub = tuple(float(v) for v in raw_bbox)
            if ub[2] <= ub[0] or ub[3] <= ub[1]:
                remaining_blocks.append(block)
                continue
            pbox = (ub[0] * img_w, ub[1] * img_h, ub[2] * img_w, ub[3] * img_h)
            if any(_boxes_intersect(pbox, mbox) for mbox in mfd_pixel_boxes):
                remaining_blocks.append(block)
                continue

            bx0, by0, bx1, by1 = ub[0] * page_w, ub[1] * page_h, ub[2] * page_w, ub[3] * page_h
            block_chars = [item for item in vis_chars if bx0 <= item[0] <= bx1 and by0 <= item[1] <= by1]
            if not block_chars or any(rot > 0.1 or is_corrupt for _, _, rot, _, is_corrupt in block_chars):
                remaining_blocks.append(block)
                continue

            block_raw_chars = [ch_info for ch_info, cx, cy in visible_raw_with_center if bx0 <= cx <= bx1 and by0 <= cy <= by1]
            pdf_lines = get_lines_from_chars(block_raw_chars)
            clipped: list[tuple[float, float, float, float, str]] = []
            for pdf_line in pdf_lines:
                rb = pdf_line.get("bbox")
                rb = getattr(rb, "bbox", rb)
                if not isinstance(rb, (list, tuple)) or len(rb) != 4:
                    continue
                lx0, ly0, lx1, ly1 = (float(v) for v in rb)
                if lx1 <= lx0 or ly1 <= ly0:
                    continue
                line_text = "".join(str(part.get("text", "") or "") for part in pdf_line.get("spans", []))
                ix0, iy0 = max(lx0, bx0), max(ly0, by0)
                ix1, iy1 = min(lx1, bx1), min(ly1, by1)
                if (
                    ix1 > ix0
                    and iy1 > iy0
                    and (iy1 - iy0) >= 0.35 * (ly1 - ly0)
                    and any(ix0 <= cx <= ix1 and iy0 <= cy <= iy1 for cx, cy, _, _, _ in block_chars)
                ):
                    clipped.append((ix0, iy0, ix1, iy1, line_text))
            if not clipped:
                remaining_blocks.append(block)
                continue

            from statistics import median

            char_heights = [ch_h for _, _, _, ch_h, _ in block_chars if ch_h > 0]
            if char_heights:
                med_h = median(char_heights)
                if any((ly1 - ly0) > 2.5 * med_h for _lx0, ly0, _lx1, ly1, _lt in clipped):
                    remaining_blocks.append(block)
                    continue

            if _has_tracked_smallcaps_risk(clipped):
                remaining_blocks.append(block)
                continue

            covered = sum(
                1 for cx, cy, _, _, _ in block_chars if any(c[0] <= cx <= c[2] and c[1] <= cy <= c[3] for c in clipped)
            )
            if covered / len(block_chars) < 0.95:
                remaining_blocks.append(block)
                continue

            for ix0, iy0, ix1, iy1, _line_text in clipped:
                px0, py0 = ix0 * render_scale, iy0 * render_scale
                px1, py1 = ix1 * render_scale, iy1 * render_scale
                page_native.append(
                    {
                        "bbox": [px0, py0, px1, py1],
                        "poly": [px0, py0, px1, py0, px1, py1, px0, py1],
                        "text": "",
                        "score": 1.0,
                    }
                )

        filtered_model_list.append(remaining_blocks)
        native_ocr_res_list.append(page_native)

    return filtered_model_list, native_ocr_res_list


def _ocr_det(
    local_model_context: HybridLocalModelContext,
    np_images: list[np.ndarray],
    model_list: list[list[dict[str, Any]]],
    mfd_res: list[Any],
    need_rec_img: bool,
    ocr_det_type: set[str],
) -> list[list[dict[str, Any]]]:
    """执行 Hybrid OCR det sidecar 生成，按运行时配置选择单图或 batch 模式。"""
    ocr_res_list, crops = _collect_ocr_det_crops(np_images, model_list, mfd_res, ocr_det_type)

    if crops:
        batch_images = [crop.bgr_image for crop in crops]
        det_batch_size = min(len(batch_images), BATCH_RATIO * OCR_DET_BASE_BATCH_SIZE)
        batch_results = local_model_context.ocr_model.text_detector.batch_predict(
            batch_images,
            det_batch_size,
            tqdm_enable=True,
            tqdm_desc="OCR-det",
        )

        for crop, (dt_boxes, _) in zip(crops, batch_results):
            dt_boxes_final = _normalize_batch_ocr_det_boxes(dt_boxes, crop.adjusted_mfdetrec_res)
            if dt_boxes_final:
                ocr_res = [box.tolist() if hasattr(box, "tolist") else box for box in dt_boxes_final]
                _append_ocr_det_result(crop, ocr_res, need_rec_img)
    return ocr_res_list


def _collect_ocr_rec_inputs(
    ocr_res_list: list[list[dict[str, Any]]],
) -> tuple[list[tuple[list[dict[str, Any]], dict[str, Any]]], list[Any]]:
    """收集需要 OCR rec 的裁剪图，同时从 sidecar 中移除临时图像对象。"""
    need_ocr_list = []
    img_crop_list = []
    for page_ocr_res_list in ocr_res_list:
        for ocr_res in page_ocr_res_list:
            if "np_img" in ocr_res:
                need_ocr_list.append((page_ocr_res_list, ocr_res))
                img_crop_list.append(ocr_res.pop("np_img"))
    return need_ocr_list, img_crop_list


def _should_remove_low_confidence_ocr_text(ocr_text: str, ocr_score: float, ocr_res: dict[str, Any]) -> bool:
    """判断 OCR rec 结果是否应因低置信或竖排噪声被丢弃。"""
    if ocr_score < OcrConfidence.min_confidence:
        return True

    layout_res_bbox = ocr_res.get("bbox")
    if layout_res_bbox is None and ocr_res.get("poly") is not None:
        layout_res_bbox = [
            ocr_res["poly"][0],
            ocr_res["poly"][1],
            ocr_res["poly"][4],
            ocr_res["poly"][5],
        ]
    if layout_res_bbox is None:
        return True

    layout_res_width = layout_res_bbox[2] - layout_res_bbox[0]
    layout_res_height = layout_res_bbox[3] - layout_res_bbox[1]
    return (
        ocr_text
        in [
            "（204号",
            "（20",
            "（2",
            "（2号",
            "（20号",
            "号",
            "（204",
            "(cid:)",
            "(ci:)",
            "(cd:1)",
            "cd:)",
            "c)",
            "(cd:)",
            "c",
            "id:)",
            ":)",
            "√:)",
            "√i:)",
            "−i:)",
            "−:",
            "i:)",
        ]
        and ocr_score < 0.8
        and layout_res_width < layout_res_height
    )


def _apply_ocr_rec_results(
    local_model_context: HybridLocalModelContext,
    ocr_res_list: list[list[dict[str, Any]]],
) -> None:
    """执行 OCR rec 并把文本写回 sidecar，结果数量异常时显式报错。"""
    need_ocr_list, img_crop_list = _collect_ocr_rec_inputs(ocr_res_list)
    if not img_crop_list:
        return

    ocr_result_list = local_model_context.ocr_model.ocr(
        img_crop_list,
        det=False,
        tqdm_enable=True,
    )[0]

    if len(ocr_result_list) != len(need_ocr_list):
        raise ValueError(
            f"Hybrid OCR rec result count mismatch: ocr_result_list={len(ocr_result_list)}, need_ocr_list={len(need_ocr_list)}"
        )

    items_to_remove = []
    for index, (page_ocr_res_list, need_ocr_res) in enumerate(need_ocr_list):
        ocr_text, ocr_score = ocr_result_list[index]
        need_ocr_res["text"] = ocr_text
        need_ocr_res["score"] = float(f"{ocr_score:.3f}")
        if _should_remove_low_confidence_ocr_text(ocr_text, ocr_score, need_ocr_res):
            items_to_remove.append((page_ocr_res_list, need_ocr_res))

    for page_ocr_res_list, need_ocr_res in items_to_remove:
        if need_ocr_res in page_ocr_res_list:
            page_ocr_res_list.remove(need_ocr_res)


def _apply_seal_ocr(
    local_model_context: HybridLocalModelContext,
    model_list: list[list[dict[str, Any]]],
    np_images: list[np.ndarray],
) -> None:
    """对 medium/high 最终 seal block 逐张执行专用 OCR，并将多段文本按行写回 content。"""
    if len(model_list) != len(np_images):
        raise ValueError(f"Hybrid seal OCR page count mismatch: model_list={len(model_list)}, images={len(np_images)}")

    seal_tasks: list[tuple[dict[str, Any], np.ndarray]] = []
    for page_model_list, np_img in zip(model_list, np_images):
        image_h, image_w = np_img.shape[:2]
        for block_item in page_model_list:
            if block_item.get("type") != BlockType.IMAGE or block_item.get("sub_type") != "seal":
                continue

            seal_bbox = normalize_to_int_bbox(
                _bbox_to_pixel_bbox(block_item.get("bbox"), (image_w, image_h)),
                image_size=(image_h, image_w),
            )
            if seal_bbox is None:
                continue

            x0, y0, x1, y1 = seal_bbox
            seal_crop_rgb = np_img[y0:y1, x0:x1]
            if seal_crop_rgb.size == 0:
                continue

            seal_crop_bgr = rgb_to_bgr(seal_crop_rgb)
            seal_tasks.append((block_item, seal_crop_bgr))

    if not seal_tasks:
        return

    seal_model = local_model_context.seal_model
    for block_item, seal_crop_bgr in tqdm(
        seal_tasks,
        total=len(seal_tasks),
        desc="OCR-seal",
    ):
        seal_ocr_results = seal_model.ocr(seal_crop_bgr)
        seal_ocr_result = seal_ocr_results[0] if seal_ocr_results else []

        seal_texts = []
        for seal_item in seal_ocr_result or []:
            if not isinstance(seal_item, (list, tuple)) or len(seal_item) != 2:
                continue
            rec_result = seal_item[1]
            if not isinstance(rec_result, (list, tuple)) or not rec_result:
                continue
            seal_text = _normalize_medium_content(rec_result[0])
            if seal_text:
                seal_texts.append(seal_text)

        seal_content = "\n".join(seal_texts)
        if seal_content:
            block_item["content"] = seal_content
