# Copyright (c) Opendatalab. All rights reserved.
"""Compile pre-experiment PI gold-standard verification packs (G01-G05) with zoomed context PNGs."""

from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path
from time import perf_counter
from typing import Any

from .common import (
    BENCHPDF_DIR,
    BENCHPDF_HYBRID_DIR,
    DEFAULT_INVENTORY_PATH,
    DEFAULT_SPLITS_PATH,
    REPO_ROOT,
    collect_provenance,
    find_existing_captures,
    read_json,
    write_json,
)
from .corpus import _quiet_pypdf_logger
from .oracles import (
    _CID_RE,
    _CTRL_RE,
    _HYPHEN_SPACE_RE,
    _NUM_TOKEN_RE,
    _PUA_RE,
    _SHATTERED_SMALLCAPS_RE,
    _SPACED_DEC_RE,
    _HtmlTableGridParser,
    _extract_bbox_text,
    _iter_visible_text_units,
    _plain_from_spans,
)
from .md_table_render import render_markdown_table_png
from .pdf_layer_audit import DEFAULT_LAYER_AUDIT_PATH, audit_corpus_layers
from .review_gold_gui import GOLD_VERIFICATION_ROOT, _load_silver_reviewer

_COLOR_BLUE = (29, 78, 216)
_COLOR_AMBER = (217, 119, 6)
_COLOR_GREEN = (22, 163, 74)
_COLOR_RED = (220, 38, 38)
_WHITE = (255, 255, 255)
_DARK_DIVIDER = (55, 65, 81)
_ALLOWED_CTRL: frozenset[int] = frozenset({9, 10, 13})

_NOTE_MARKER_RE = re.compile(
    r"^(?:[1-9]\d?(?:[.)]\s|\s+(?=[A-Za-z]))|[*†‡§¶]|\[[1-9]\d?\]|[a-z][.)]\s)"
)
_NOTE_HEADING_RE = re.compile(
    r"^(?:acknowledg?ments?|correspondence|address all correspondence|author(?:'s|s')? note|"
    r"funding|present address|current address|e-?mail|preprint|submitted|accepted|published|received|doi:|http|©|copyright)\b",
    re.IGNORECASE,
)


def _rel_str(path: Path) -> str:
    """Return a forward-slash repo-relative path string when inside REPO_ROOT."""
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def _render_pdf_page(pdf_doc: Any, page_idx: int, dpi: float) -> Any:
    """Render a 0-based PDF page to an RGB PIL Image."""
    safe_idx = max(0, min(len(pdf_doc) - 1, page_idx))
    bitmap = pdf_doc[safe_idx].render(scale=dpi / 72.0)
    try:
        return bitmap.to_pil().convert("RGB")
    finally:
        bitmap.close()


def _resize_to_fit(image: Any, max_width: int, max_height: int | None = None) -> Any:
    """Resize image down proportionally to fit within (max_width, max_height)."""
    from PIL import Image

    scale = min(1.0, max_width / max(1, image.width))
    if max_height is not None:
        scale = min(scale, max_height / max(1, image.height))
    if scale >= 0.999:
        return image
    return image.resize((max(2, round(image.width * scale)), max(2, round(image.height * scale))), Image.Resampling.LANCZOS)


def _draw_box(
    image: Any,
    bbox: list[float] | tuple[float, ...],
    label: str,
    color: tuple[int, int, int],
    width_px: int = 3,
) -> None:
    """Draw a normalized [x0, y0, x1, y1] bounding box and compact badge onto an image."""
    from PIL import ImageDraw, ImageFont

    if len(bbox) != 4:
        return
    w, h = image.size
    x0 = max(0, min(w - 2, round(float(bbox[0]) * w)))
    y0 = max(0, min(h - 2, round(float(bbox[1]) * h)))
    x1 = max(x0 + 2, min(w - 1, round(float(bbox[2]) * w)))
    y1 = max(y0 + 2, min(h - 1, round(float(bbox[3]) * h)))
    draw = ImageDraw.Draw(image)
    draw.rectangle([x0, y0, x1, y1], outline=color, width=width_px)
    if not label:
        return
    font = ImageFont.load_default()
    tb = draw.textbbox((0, 0), label, font=font)
    bw = (tb[2] - tb[0]) + 8
    bh = (tb[3] - tb[1]) + 4
    bx0 = max(0, min(w - bw, x0))
    by0 = max(0, y0 - bh if y0 >= bh else y0)
    draw.rectangle([bx0, by0, bx0 + bw, by0 + bh], fill=color)
    draw.text((bx0 + 4, by0 + 2), label, fill=_WHITE, font=font)


def _merge_line_rects(boxes: list[tuple[float, float, float, float]]) -> list[tuple[float, float, float, float]]:
    """Merge horizontally adjacent character boxes on the same line into compact overlay bars."""
    if not boxes:
        return []
    ordered = sorted(boxes, key=lambda b: (round((b[1] + b[3]) / 2.0, 3), b[0]))
    merged: list[list[float]] = []
    for x0, y0, x1, y1 in ordered:
        if not merged:
            merged.append([x0, y0, x1, y1])
            continue
        prev = merged[-1]
        prev_h = max(0.004, prev[3] - prev[1])
        same_line = abs(((y0 + y1) / 2.0) - ((prev[1] + prev[3]) / 2.0)) <= prev_h * 0.65
        if same_line and x0 <= prev[2] + max(0.012, prev_h * 0.9):
            prev[0] = min(prev[0], x0)
            prev[1] = min(prev[1], y0)
            prev[2] = max(prev[2], x1)
            prev[3] = max(prev[3], y1)
        else:
            merged.append([x0, y0, x1, y1])
    return [(m[0], m[1], m[2], m[3]) for m in merged]


def _draw_selectable_text_overlay(
    image: Any,
    dv_doc: Any,
    page_idx: int,
    crop_region: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    *,
    uncovered_only_boxes: list[tuple[float, float, float, float]] | None = None,
) -> Any:
    """Alpha-blend selectable-text highlights: green=visible, amber=Tr=3 OCR, red=ctrl/error."""
    from PIL import Image, ImageDraw

    if dv_doc is None or page_idx < 0 or page_idx >= dv_doc.page_count:
        return image
    pw, ph = dv_doc.page_size(page_idx)
    if pw <= 0 or ph <= 0:
        return image

    cx0, cy0, cx1, cy1 = crop_region
    cw = max(1e-9, cx1 - cx0)
    ch = max(1e-9, cy1 - cy0)
    vis_boxes: list[tuple[float, float, float, float]] = []
    inv_boxes: list[tuple[float, float, float, float]] = []
    err_boxes: list[tuple[float, float, float, float]] = []

    for ch_info in dv_doc[page_idx].get_chars():
        raw_char = str(ch_info.get("char") or "")
        if not raw_char.strip():
            continue
        rb = ch_info.get("bbox")
        if hasattr(rb, "bbox"):
            rb = rb.bbox
        if not isinstance(rb, (list, tuple)) or len(rb) != 4:
            continue
        nx0, ny0 = float(rb[0]) / float(pw), float(rb[1]) / float(ph)
        nx1, ny1 = float(rb[2]) / float(pw), float(rb[3]) / float(ph)
        if nx1 <= cx0 or nx0 >= cx1 or ny1 <= cy0 or ny0 >= cy1:
            continue
        rect = (
            max(0.0, (nx0 - cx0) / cw),
            max(0.0, (ny0 - cy0) / ch),
            min(1.0, (nx1 - cx0) / cw),
            min(1.0, (ny1 - cy0) / ch),
        )
        rm = ch_info.get("text_render_mode")
        if rm in (3, 7) or ch_info.get("text_is_visible") is False:
            inv_boxes.append(rect)
            continue
        is_err = any(
            ord(c) == 0xFFFD or ((0 <= ord(c) < 32 or 127 <= ord(c) <= 159) and ord(c) not in _ALLOWED_CTRL)
            for c in raw_char
        )
        if is_err:
            err_boxes.append(rect)
        else:
            vis_boxes.append(rect)

    base = image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = base.size

    for rx0, ry0, rx1, ry1 in _merge_line_rects(vis_boxes):
        draw.rectangle([round(rx0 * w), round(ry0 * h), round(rx1 * w), round(ry1 * h)], fill=(34, 197, 94, 70))
    for rx0, ry0, rx1, ry1 in _merge_line_rects(inv_boxes):
        draw.rectangle([round(rx0 * w), round(ry0 * h), round(rx1 * w), round(ry1 * h)], fill=(245, 158, 11, 80))
    for rx0, ry0, rx1, ry1 in err_boxes:
        draw.rectangle(
            [max(0, round(rx0 * w) - 1), max(0, round(ry0 * h) - 1), min(w - 1, round(rx1 * w) + 1), min(h - 1, round(ry1 * h) + 1)],
            fill=(239, 68, 68, 140),
            outline=(220, 38, 38, 235),
            width=2,
        )
    if uncovered_only_boxes:
        for ux0, uy0, ux1, uy1 in uncovered_only_boxes:
            draw.rectangle(
                [round(ux0 * w), round(uy0 * h), round(ux1 * w), round(uy1 * h)],
                fill=(239, 68, 68, 95),
                outline=(220, 38, 38, 240),
                width=2,
            )

    return Image.alpha_composite(base, overlay).convert("RGB")


def _prepend_legend_bar(image: Any, text: str) -> Any:
    """Attach a crisp dark legend strip above an overlay PNG."""
    from PIL import Image, ImageDraw, ImageFont

    bar_h = 26
    canvas = Image.new("RGB", (image.width, image.height + bar_h), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((10, 7), text, fill=(241, 245, 249), font=font)
    canvas.paste(image, (0, bar_h))
    return canvas


def _compute_context_viewport(
    bbox: list[float] | tuple[float, ...],
    *,
    pad_x: float = 0.08,
    pad_top: float = 0.10,
    pad_bottom: float = 0.08,
    min_w: float = 0.55,
    min_h: float = 0.28,
    max_h: float = 0.52,
) -> tuple[float, float, float, float]:
    """Compute a readable normalized crop viewport around bbox preserving surrounding context."""
    x0, y0, x1, y1 = [float(v) for v in bbox]
    vx0 = max(0.0, x0 - pad_x)
    vx1 = min(1.0, x1 + pad_x)
    vy0 = max(0.0, y0 - pad_top)
    vy1 = min(1.0, y1 + pad_bottom)

    if vx1 - vx0 < min_w:
        mid_x = (vx0 + vx1) / 2.0
        vx0 = max(0.0, mid_x - min_w / 2.0)
        vx1 = min(1.0, vx0 + min_w)
        if vx1 - vx0 < min_w:
            vx0 = max(0.0, vx1 - min_w)
    if vy1 - vy0 < min_h:
        mid_y = (vy0 + vy1) / 2.0
        vy0 = max(0.0, mid_y - min_h / 2.0)
        vy1 = min(1.0, vy0 + min_h)
        if vy1 - vy0 < min_h:
            vy0 = max(0.0, vy1 - min_h)
    if (y1 - y0) <= max_h and (vy1 - vy0) > max_h:
        mid_y = (y0 + y1) / 2.0
        vy0 = max(0.0, mid_y - max_h / 2.0)
        vy1 = min(1.0, vy0 + max_h)
        if vy1 - vy0 < max_h:
            vy0 = max(0.0, vy1 - max_h)
    return vx0, vy0, vx1, vy1


def _to_crop_coords(
    bbox: list[float] | tuple[float, ...],
    viewport: tuple[float, float, float, float],
) -> tuple[float, float, float, float] | None:
    """Project a page-normalized bbox into viewport-normalized coordinates if intersecting."""
    vx0, vy0, vx1, vy1 = viewport
    x0, y0, x1, y1 = [float(v) for v in bbox]
    if x1 <= vx0 or x0 >= vx1 or y1 <= vy0 or y0 >= vy1:
        return None
    vw = max(1e-9, vx1 - vx0)
    vh = max(1e-9, vy1 - vy0)
    return (
        max(0.0, (x0 - vx0) / vw),
        max(0.0, (y0 - vy0) / vh),
        min(1.0, (x1 - vx0) / vw),
        min(1.0, (y1 - vy0) / vh),
    )


def _save_context_crop(
    pdf_doc: Any,
    page_idx: int,
    bbox: list[float] | tuple[float, ...],
    out_path: Path,
    *,
    dpi: float = 220.0,
    pad_x: float = 0.08,
    pad_top: float = 0.10,
    pad_bottom: float = 0.08,
    min_w: float = 0.55,
    min_h: float = 0.28,
    max_h: float = 0.52,
    box_color: tuple[int, int, int] = _COLOR_BLUE,
    box_label: str = "",
    extra_boxes: list[tuple[list[float] | tuple[float, ...], str, tuple[int, int, int]]] | None = None,
    dv_doc: Any | None = None,
    legend_text: str = "",
    max_width: int = 1600,
    max_height: int = 1200,
) -> None:
    """Render a readable context-zoomed crop with optional extra boxes and selectable-text overlay."""
    viewport = _compute_context_viewport(
        bbox, pad_x=pad_x, pad_top=pad_top, pad_bottom=pad_bottom, min_w=min_w, min_h=min_h, max_h=max_h
    )
    page_img = _render_pdf_page(pdf_doc, page_idx, dpi=dpi)
    try:
        w, h = page_img.size
        px0, py0 = max(0, round(viewport[0] * w)), max(0, round(viewport[1] * h))
        px1, py1 = min(w, max(px0 + 4, round(viewport[2] * w))), min(h, max(py0 + 4, round(viewport[3] * h)))
        crop = page_img.crop((px0, py0, px1, py1)).copy()
        if dv_doc is not None:
            crop = _draw_selectable_text_overlay(crop, dv_doc, page_idx, viewport)
        for eb, elabel, ecolor in extra_boxes or []:
            rel_eb = _to_crop_coords(eb, viewport)
            if rel_eb is not None:
                _draw_box(crop, rel_eb, elabel, ecolor, width_px=3)
        rel_target = _to_crop_coords(bbox, viewport)
        if rel_target is not None and box_label:
            _draw_box(crop, rel_target, box_label, box_color, width_px=3)
        crop = _resize_to_fit(crop, max_width, max_height)
        if legend_text:
            crop = _prepend_legend_bar(crop, legend_text)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        crop.save(out_path, format="PNG", optimize=True)
    finally:
        page_img.close()


def _save_full_page_with_boxes(
    pdf_doc: Any,
    page_idx: int,
    boxes: list[tuple[list[float] | tuple[float, ...], str, tuple[int, int, int]]],
    out_path: Path,
    *,
    dpi: float = 115.0,
    max_width: int = 1280,
    dv_doc: Any | None = None,
    legend_text: str = "",
) -> None:
    """Render one full PDF page with optional selectable-text overlay and annotated boxes."""
    page_img = _render_pdf_page(pdf_doc, page_idx, dpi=dpi)
    try:
        if dv_doc is not None:
            page_img = _draw_selectable_text_overlay(page_img, dv_doc, page_idx, (0.0, 0.0, 1.0, 1.0))
        for bbox, label, color in boxes:
            _draw_box(page_img, bbox, label, color, width_px=3)
        page_img = _resize_to_fit(page_img, max_width)
        if legend_text:
            page_img = _prepend_legend_bar(page_img, legend_text)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        page_img.save(out_path, format="PNG", optimize=True)
    finally:
        page_img.close()


def _write_pack(pack_dir: Path, schema: dict[str, Any], tasks: list[dict[str, Any]]) -> dict[str, Any]:
    """Write schema.json and tasks.jsonl atomically (never touches gold.jsonl)."""
    reviewer = _load_silver_reviewer()
    pack_dir.mkdir(parents=True, exist_ok=True)
    for idx, task in enumerate(tasks):
        task["case_index"] = idx
    write_json(pack_dir / "schema.json", schema)
    reviewer._atomic_write_jsonl(pack_dir / "tasks.jsonl", tasks)
    return {
        "pack_id": schema["pack_id"],
        "experiment_id": schema["experiment_id"],
        "total": len(tasks),
        "tier_1": sum(1 for t in tasks if int(t["review_tier"]) == 1),
        "tier_2": sum(1 for t in tasks if int(t["review_tier"]) == 2),
        "dev": sum(1 for t in tasks if t["split"] == "dev"),
        "locked_test": sum(1 for t in tasks if t["split"] == "locked_test"),
        "subtasks": dict(Counter(str(t["subtask"]) for t in tasks)),
    }


def _load_capture_context() -> tuple[dict[str, dict[str, Any]], dict[str, str], dict[str, dict[str, Any]]]:
    """Load inventory by sha256, split mapping by sha256, and matched existing captures."""
    inv = read_json(DEFAULT_INVENTORY_PATH)
    splits = read_json(DEFAULT_SPLITS_PATH)
    inv_by_sha = {str(r["sha256"]): r for r in inv.get("records", [])}
    split_by_sha: dict[str, str] = {}
    for rec in splits.get("dev", []):
        split_by_sha[str(rec["sha256"])] = "dev"
    for rec in splits.get("locked_test", []):
        split_by_sha[str(rec["sha256"])] = "locked_test"
    captures = find_existing_captures(BENCHPDF_HYBRID_DIR)
    return inv_by_sha, split_by_sha, captures


def _block_text_preview(blk: Any, limit: int = 1200) -> str:
    txt, math_list = _plain_from_spans(getattr(blk, "content", []))
    joined = txt
    if math_list:
        joined += f"\n[inline_math: {len(math_list)}] " + " | ".join(math_list[:5])
    return joined.strip()[:limit]


def _build_g01_stage1b_roles(
    inv_by_sha: dict[str, dict[str, Any]],
    split_by_sha: dict[str, str],
    captures: dict[str, dict[str, Any]],
    *,
    blind: bool = False,
) -> dict[str, Any]:
    """Compile G01 with context-zoomed 220 DPI crops (preserves all stable_ids and gold.jsonl)."""
    import pypdfium2 as pdfium
    from docvortex.document.pdf import PDFDocument
    from docvortex.postprocess.hybrid import extract_shaded_container_rects, project_hybrid_middle_json
    from docvortex.schema import ModelJson

    pack_dir = GOLD_VERIFICATION_ROOT / "G01_stage1b_roles"
    img_dir = pack_dir / "images"
    schema = {
        "pack_id": "G01_stage1b_roles",
        "experiment_id": "E01",
        "title": "Stage 1B Role & Container Preservation",
        "question": "Should this block be PRESERVED in Default Markdown (body/callout or caption) or SUPPRESSED (header/footer/marginal aside)?",
        "default_view": "crop",
        "default_show_text": True,
        "positive_labels": [1, 2],
        "labels": {
            "1": {"name": "preserve_content", "badge": "PRESERVE CONTENT (1)", "color": "#34D399"},
            "2": {"name": "preserve_caption", "badge": "PRESERVE CAPTION (2)", "color": "#60A5FA"},
            "0": {"name": "suppress_auxiliary", "badge": "SUPPRESS AUXILIARY (0)", "color": "#F87171"},
        },
    }

    tasks: list[dict[str, Any]] = []
    native_aside_controls: list[dict[str, Any]] = []
    for digest, cap in sorted(captures.items(), key=lambda kv: str(kv[1]["slug"])):
        if cap.get("error") is not None:
            continue
        inv_rec = inv_by_sha.get(digest)
        pdf_path = (BENCHPDF_DIR / inv_rec["canonical_filename"]) if inv_rec is not None else (BENCHPDF_DIR / str(cap.get("source_pdf") or ""))
        if not pdf_path.is_file():
            continue
        mode = str(cap.get("resolved_mode") or "txt")
        model = ModelJson.model_validate(read_json(Path(cap["model_json_path"])))
        raw_bytes = pdf_path.read_bytes()

        dv_doc = PDFDocument(raw_bytes)
        try:
            page_containers = (
                extract_shaded_container_rects(dv_doc, model.resolved_page_indices) if mode == "txt" else None
            )
        finally:
            dv_doc.close()

        middle, rep = project_hybrid_middle_json(
            model,
            continuation_resolver=None,
            resolver_mode="hybrid",
            page_containers=page_containers,
            enable_stage1b_roles=True,
        )
        s1b = rep.get("stage1b_roles") or {}
        reclassified = list(s1b.get("reclassified") or [])
        swallowed = list(s1b.get("swallowed_footers") or [])
        reclass_by_id = {str(r["id"]): r for r in reclassified}
        swallowed_set = set(swallowed)

        blk_lookup: dict[str, tuple[int, Any]] = {}
        for page in middle.pages:
            pidx = int(page.page_idx)
            for blk in page.blocks:
                blk_lookup[f"{pidx}/{blk.index}"] = (pidx, blk)

        need_pdf = bool(reclassified or swallowed)
        control_candidates: list[tuple[str, int, Any]] = []
        if len(native_aside_controls) < 20:
            for bid, (pidx, blk) in blk_lookup.items():
                btype = str(getattr(blk.type, "value", blk.type))
                if btype == "aside_text" and bid not in reclass_by_id and len(control_candidates) < 2:
                    control_candidates.append((bid, pidx, blk))
                    need_pdf = True

        if not need_pdf:
            continue

        pdf_doc = pdfium.PdfDocument(raw_bytes)
        try:
            for entry in reclassified:
                bid = str(entry["id"])
                if bid not in blk_lookup:
                    continue
                pidx, blk = blk_lookup[bid]
                bbox = list(getattr(blk, "bbox", None) or [])
                if len(bbox) != 4:
                    continue
                reason = str(entry.get("reason") or "unknown")
                new_type = str(entry.get("new_type") or "")
                shaded_boxes: list[tuple[list[float] | tuple[float, ...], str, tuple[int, int, int]]] = []
                for rect in (page_containers or {}).get(pidx, []):
                    if rect[0] <= (bbox[0] + bbox[2]) / 2 <= rect[2] and rect[1] <= (bbox[1] + bbox[3]) / 2 <= rect[3]:
                        shaded_boxes.append((rect, "SHADED", _COLOR_AMBER))

                slug = str(cap["slug"])
                sid = f"G01:{slug}:{bid}:{reason}"
                stem = sid.replace(":", "_").replace("/", "_")
                fp_path = img_dir / f"{stem}_full.png"
                cr_path = img_dir / f"{stem}_crop.png"
                full_boxes = (
                    [(bbox, "TARGET", _COLOR_BLUE)]
                    if blind
                    else [*shaded_boxes, (bbox, f"S1B->{new_type}", _COLOR_BLUE)]
                )
                _save_full_page_with_boxes(pdf_doc, pidx, full_boxes, fp_path)
                _save_context_crop(
                    pdf_doc,
                    pidx,
                    bbox,
                    cr_path,
                    dpi=220.0,
                    pad_x=0.08,
                    pad_top=0.10,
                    pad_bottom=0.08,
                    min_w=0.58,
                    min_h=0.28,
                    max_h=0.52,
                    box_color=_COLOR_BLUE,
                    box_label="TARGET" if blind else reason,
                    extra_boxes=None if blind else shaded_boxes,
                )
                tasks.append(
                    {
                        "stable_id": sid,
                        "pack_id": "G01_stage1b_roles",
                        "split": split_by_sha.get(digest, "dev"),
                        "sha256": digest,
                        "slug": slug,
                        "page_1based": pidx + 1,
                        "item_key": bid,
                        "review_tier": 1,
                        "subtask": reason,
                        "proposal_label": 0,
                        "proposal_rationale": f"Current Stage 1B reclassifies this block to '{new_type}' ({reason}), suppressing it in Default Markdown.",
                        "evidence_summary": f"new_type={new_type}, reason={reason}, mode={mode}",
                        "evidence_detail": _block_text_preview(blk),
                        "full_page_image_path": _rel_str(fp_path),
                        "crop_image_path": _rel_str(cr_path),
                    }
                )

            for bid in sorted(swallowed_set):
                if bid not in blk_lookup:
                    continue
                pidx, blk = blk_lookup[bid]
                bbox = list(getattr(blk, "bbox", None) or [])
                if len(bbox) != 4:
                    continue
                slug = str(cap["slug"])
                sid = f"G01:{slug}:{bid}:swallowed_footer"
                stem = sid.replace(":", "_").replace("/", "_")
                fp_path = img_dir / f"{stem}_full.png"
                cr_path = img_dir / f"{stem}_crop.png"
                sw_color = _COLOR_BLUE if blind else _COLOR_RED
                sw_label = "TARGET" if blind else "SWALLOWED_FOOTER"
                _save_full_page_with_boxes(pdf_doc, pidx, [(bbox, sw_label, sw_color)], fp_path)
                _save_context_crop(
                    pdf_doc,
                    pidx,
                    bbox,
                    cr_path,
                    dpi=220.0,
                    pad_x=0.08,
                    pad_top=0.08,
                    pad_bottom=0.08,
                    box_color=sw_color,
                    box_label="TARGET" if blind else "swallowed_footer",
                )
                tasks.append(
                    {
                        "stable_id": sid,
                        "pack_id": "G01_stage1b_roles",
                        "split": split_by_sha.get(digest, "dev"),
                        "sha256": digest,
                        "slug": slug,
                        "page_1based": pidx + 1,
                        "item_key": bid,
                        "review_tier": 1,
                        "subtask": "swallowed_footer",
                        "proposal_label": 1,
                        "proposal_rationale": "Stage 1B flagged a repeating footer fused into this body block; currently kept visible as text.",
                        "evidence_summary": f"swallowed_footer, mode={mode}",
                        "evidence_detail": _block_text_preview(blk),
                        "full_page_image_path": _rel_str(fp_path),
                        "crop_image_path": _rel_str(cr_path),
                    }
                )

            for bid, pidx, blk in control_candidates:
                if len(native_aside_controls) >= 20:
                    break
                bbox = list(getattr(blk, "bbox", None) or [])
                if len(bbox) != 4:
                    continue
                slug = str(cap["slug"])
                sid = f"G01:{slug}:{bid}:native_aside_ctrl"
                stem = sid.replace(":", "_").replace("/", "_")
                fp_path = img_dir / f"{stem}_full.png"
                cr_path = img_dir / f"{stem}_crop.png"
                _save_full_page_with_boxes(pdf_doc, pidx, [(bbox, "TARGET" if blind else "ASIDE_CTRL", _COLOR_BLUE)], fp_path)
                _save_context_crop(
                    pdf_doc,
                    pidx,
                    bbox,
                    cr_path,
                    dpi=220.0,
                    pad_x=0.08,
                    pad_top=0.10,
                    pad_bottom=0.08,
                    box_color=_COLOR_BLUE,
                    box_label="TARGET" if blind else "native_aside",
                )
                native_aside_controls.append(
                    {
                        "stable_id": sid,
                        "pack_id": "G01_stage1b_roles",
                        "split": split_by_sha.get(digest, "dev"),
                        "sha256": digest,
                        "slug": slug,
                        "page_1based": pidx + 1,
                        "item_key": bid,
                        "review_tier": 2,
                        "subtask": "native_aside_control",
                        "proposal_label": 0,
                        "proposal_rationale": "Layout detector natively labeled this block as aside_text (not touched by Stage 1B); suppressed in Default Markdown.",
                        "evidence_summary": f"native_aside_control, mode={mode}",
                        "evidence_detail": _block_text_preview(blk),
                        "full_page_image_path": _rel_str(fp_path),
                        "crop_image_path": _rel_str(cr_path),
                    }
                )
        finally:
            pdf_doc.close()

    tasks.extend(native_aside_controls)
    return _write_pack(pack_dir, schema, tasks)


def _build_g02_ocr_routing(split_by_sha: dict[str, str], *, blind: bool = False) -> dict[str, Any]:
    """Compile G02: optional 5-case spot-check of digital PDFs misrouted to OCR with text overlays."""
    import pypdfium2 as pdfium
    from docvortex.document.pdf import PDFDocument
    from PIL import Image, ImageDraw

    pack_dir = GOLD_VERIFICATION_ROOT / "G02_ocr_routing"
    img_dir = pack_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for stale in img_dir.glob("*.png"):
        stale.unlink()

    layer_payload = (
        read_json(DEFAULT_LAYER_AUDIT_PATH)
        if DEFAULT_LAYER_AUDIT_PATH.is_file()
        else audit_corpus_layers(DEFAULT_INVENTORY_PATH, DEFAULT_LAYER_AUDIT_PATH)
    )
    flagged_slugs = set(layer_payload.get("misrouted_digital_slugs") or [])
    flagged_docs = [d for d in layer_payload.get("documents", []) if d["slug"] in flagged_slugs]

    schema = {
        "pack_id": "G02_ocr_routing",
        "experiment_id": "E02",
        "title": "Optional Spot-Check: Digital PDFs Misrouted to OCR (Selectable Text Highlighted)",
        "question": "GREEN = visible selectable text, RED = control/map-error, UNCOLORED = non-selectable image. Is this PDF safe for TXT ([1]), needs PARTIAL OCR ([2]), or FULL OCR ([0])?",
        "default_view": "crop",
        "default_show_text": True,
        "positive_labels": [1],
        "labels": {
            "1": {"name": "digital_txt", "badge": "DIGITAL TXT (1)", "color": "#34D399"},
            "2": {"name": "mixed_partial_ocr", "badge": "MIXED PARTIAL OCR (2)", "color": "#FBBF24"},
            "0": {"name": "needs_full_ocr", "badge": "NEEDS FULL OCR (0)", "color": "#F87171"},
        },
    }
    legend = "GREEN = visible selectable text  |  AMBER = invisible Tr=3 OCR text  |  RED = control/map-error  |  UNCOLORED = image/non-selectable"

    tasks: list[dict[str, Any]] = []
    for rec in sorted(flagged_docs, key=lambda r: str(r["slug"])):
        digest = str(rec["sha256"])
        slug = str(rec["slug"])
        pdf_path = BENCHPDF_DIR / Path(rec["path"].replace(chr(92), "/")).name
        raw_bytes = pdf_path.read_bytes()
        sampled = list(rec.get("sampled_pages") or [0])
        second_idx = sampled[min(1, len(sampled) - 1)] if len(sampled) > 1 else 0
        if int(rec.get("page_count", 1)) >= 6 and second_idx == 0:
            second_idx = min(int(rec["page_count"]) - 1, 5)
        # Prefer the sampled page with the highest map/control error count if any.
        per_page = list(rec.get("per_page") or [])
        if per_page:
            worst = max(per_page, key=lambda p: (int(p.get("unicode_map_error_chars", 0)), int(p.get("ctrl_chars", 0)), int(p.get("page_idx", 0))))
            if int(worst.get("unicode_map_error_chars", 0)) > 0 or int(worst.get("ctrl_chars", 0)) > 0:
                second_idx = int(worst["page_idx"])

        dv_doc = PDFDocument(raw_bytes)
        pdf_doc = pdfium.PdfDocument(raw_bytes)
        native_snippet = ""
        try:
            left_img = _draw_selectable_text_overlay(_render_pdf_page(pdf_doc, 0, dpi=115.0), dv_doc, 0)
            right_img = _draw_selectable_text_overlay(_render_pdf_page(pdf_doc, second_idx, dpi=115.0), dv_doc, second_idx)
            try:
                divider_w = 10
                canvas = Image.new("RGB", (left_img.width + divider_w + right_img.width, max(left_img.height, right_img.height)), _WHITE)
                canvas.paste(left_img, (0, 0))
                ImageDraw.Draw(canvas).rectangle([left_img.width, 0, left_img.width + divider_w - 1, canvas.height - 1], fill=_DARK_DIVIDER)
                canvas.paste(right_img, (left_img.width + divider_w, 0))
                canvas = _resize_to_fit(canvas, 1520)
                canvas = _prepend_legend_bar(canvas, legend)
                fp_path = img_dir / f"G02_{slug}_full.png"
                fp_path.parent.mkdir(parents=True, exist_ok=True)
                canvas.save(fp_path, format="PNG", optimize=True)
            finally:
                left_img.close()
                right_img.close()

            cr_path = img_dir / f"G02_{slug}_crop.png"
            _save_context_crop(
                pdf_doc,
                second_idx,
                [0.10, 0.25, 0.90, 0.56],
                cr_path,
                dpi=220.0,
                pad_x=0.05,
                pad_top=0.06,
                pad_bottom=0.06,
                min_w=0.80,
                min_h=0.38,
                max_h=0.48,
                dv_doc=dv_doc,
                legend_text=legend,
            )

            tp = pdf_doc[second_idx].get_textpage()
            try:
                native_snippet = " ".join((tp.get_text_range() or "").split())[:350]
            finally:
                tp.close()
        finally:
            pdf_doc.close()
            dv_doc.close()

        reason = str(rec.get("classify_reason") or "unknown")
        detail = (
            f"file={rec['canonical_filename']}\n"
            f"classify_mode={rec['classify_mode']} | reason={reason} | layer_verdict={rec['layer_verdict']}\n"
            f"visible_chars={rec['visible_chars']} | invisible_ocr_chars={rec['invisible_ocr_chars']} "
            f"(inv_ratio={rec['invisible_ratio']})\n"
            f"ctrl_chars={rec['ctrl_chars']} | pua_chars={rec['pua_chars']} | "
            f"unicode_map_errors={rec['unicode_map_error_chars']} ({rec['unicode_map_source']})\n"
            f"native_text_sample (p.{second_idx + 1}): {native_snippet or '<empty>'}"
        )
        tasks.append(
            {
                "stable_id": f"G02:{slug}:{digest[:10]}",
                "pack_id": "G02_ocr_routing",
                "split": split_by_sha.get(digest, "dev"),
                "sha256": digest,
                "slug": slug,
                "page_1based": second_idx + 1,
                "item_key": f"p1+p{second_idx + 1}",
                "review_tier": 1,
                "subtask": reason,
                "proposal_label": 0,
                "proposal_rationale": f"Current doc.classify() routes entire PDF to 'ocr' ({reason}), yet automated layer audit found {rec['visible_chars']} visible selectable chars (0% Tr=3).",
                "evidence_summary": f"reason={reason}, vis={rec['visible_chars']}, inv={rec['invisible_ocr_chars']}, map_err={rec['unicode_map_error_chars']}",
                "evidence_detail": detail,
                "full_page_image_path": _rel_str(fp_path),
                "crop_image_path": _rel_str(cr_path),
            }
        )
    return _write_pack(pack_dir, schema, tasks)


_G03_PLAIN_ENGLISH: dict[str, str] = {
    "ctrl_char": "Garbled or missing symbol (unreadable character code)",
    "pua_char": "Unrecognized special symbol",
    "cid_pattern": "Raw font ID tag instead of real text",
    "spaced_decimal": "Extra spaces inside a number or formula (e.g. 1 . 6 7)",
    "shattered_smallcaps": "Word split into single letters with extra spaces (e.g. A I Sc ient ist)",
    "hyphen_space": "Extra space after a hyphen inside a word",
}


def _build_g03_glyph_and_spacing(
    inv_by_sha: dict[str, dict[str, Any]],
    split_by_sha: dict[str, str],
    captures: dict[str, dict[str, Any]],
    *,
    blind: bool = False,
) -> dict[str, Any]:
    """Compile G03: plain-English text & symbol error checks with 260 DPI zoomed crops."""
    import pypdfium2 as pdfium
    from docvortex.postprocess.hybrid import project_hybrid_middle_json
    from docvortex.schema import ModelJson

    pack_dir = GOLD_VERIFICATION_ROOT / "G03_glyph_and_spacing"
    img_dir = pack_dir / "images"
    schema = {
        "pack_id": "G03_glyph_and_spacing",
        "experiment_id": "E02+E03",
        "title": "Text & Symbol Errors",
        "question": "Compare the extracted text on the right with the PDF image on the left. Is the extracted text WRONG ([1]) or OK ([0])?",
        "default_view": "crop",
        "default_show_text": True,
        "sidebar_ratio": 0.34,
        "positive_labels": [1],
        "labels": {
            "1": {"name": "wrong", "badge": "WRONG — Needs Fix (1)", "color": "#F87171"},
            "0": {"name": "ok", "badge": "OK — Matches PDF (0)", "color": "#34D399"},
        },
    }

    tasks: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for digest, cap in sorted(captures.items(), key=lambda kv: str(kv[1]["slug"])):
        if cap.get("error") is not None:
            continue
        inv_rec = inv_by_sha.get(digest)
        pdf_path = (BENCHPDF_DIR / inv_rec["canonical_filename"]) if inv_rec is not None else (BENCHPDF_DIR / str(cap.get("source_pdf") or ""))
        if not pdf_path.is_file():
            continue
        model = ModelJson.model_validate(read_json(Path(cap["model_json_path"])))
        middle, _ = project_hybrid_middle_json(model, continuation_resolver=None, resolver_mode="hybrid")
        bbox_lookup: dict[tuple[int, int], tuple[float, ...]] = {}
        for pg in middle.pages:
            for blk in pg.blocks:
                bb = getattr(blk, "bbox", None)
                if isinstance(bb, (list, tuple)) and len(bb) == 4:
                    bbox_lookup[(int(pg.page_idx), int(blk.index))] = tuple(float(v) for v in bb)

        found_items: list[tuple[int, int, str, str, str]] = []
        for page_idx, bidx, btype, text, math_list in _iter_visible_text_units(middle):
            if btype == "equation":
                for expr in math_list:
                    if _SPACED_DEC_RE.search(expr):
                        found_items.append((page_idx, bidx, "spaced_decimal", expr, expr))
                continue
            for expr in math_list:
                if _SPACED_DEC_RE.search(expr):
                    found_items.append((page_idx, bidx, "spaced_decimal", expr, f"MATH: {expr}"))
            if not text:
                continue
            m = _CTRL_RE.search(text)
            if m is not None:
                s = max(0, m.start() - 40)
                found_items.append((page_idx, bidx, "ctrl_char", repr(text[s : m.end() + 40]), repr(text[:400])))
            m = _PUA_RE.search(text)
            if m is not None:
                s = max(0, m.start() - 40)
                found_items.append((page_idx, bidx, "pua_char", repr(text[s : m.end() + 40]), repr(text[:400])))
            if _CID_RE.search(text):
                found_items.append((page_idx, bidx, "cid_pattern", text[:120], text[:400]))
            if btype != "code_body":
                sh = _SHATTERED_SMALLCAPS_RE.search(text)
                if sh is not None:
                    s = max(0, sh.start() - 30)
                    found_items.append((page_idx, bidx, "shattered_smallcaps", text[s : sh.end() + 30], text[:400]))
                hy = _HYPHEN_SPACE_RE.search(text)
                if hy is not None:
                    s = max(0, hy.start() - 30)
                    found_items.append((page_idx, bidx, "hyphen_space", text[s : hy.end() + 30], text[:400]))

        if not found_items:
            continue

        pdf_doc = pdfium.PdfDocument(pdf_path.read_bytes())
        try:
            slug = str(cap["slug"])
            for page_idx, bidx, kind, hit_snip, detail_text in found_items:
                sid = f"G03:{slug}:{page_idx}/{bidx}:{kind}"
                if sid in seen_ids:
                    continue
                seen_ids.add(sid)
                bbox = bbox_lookup.get((page_idx, bidx))
                if bbox is None:
                    continue
                stem = sid.replace(":", "_").replace("/", "_")
                fp_path = img_dir / f"{stem}_full.png"
                cr_path = img_dir / f"{stem}_crop.png"
                g03_color = _COLOR_BLUE if blind else _COLOR_RED
                g03_label = "TARGET" if blind else kind
                _save_full_page_with_boxes(pdf_doc, page_idx, [(bbox, g03_label, g03_color)], fp_path)
                _save_context_crop(
                    pdf_doc,
                    page_idx,
                    bbox,
                    cr_path,
                    dpi=260.0,
                    pad_x=0.06,
                    pad_top=0.07,
                    pad_bottom=0.07,
                    min_w=0.58,
                    min_h=0.22,
                    max_h=0.42,
                    box_color=g03_color,
                    box_label=g03_label,
                )
                plain_reason = _G03_PLAIN_ENGLISH.get(kind, kind)
                tier = 1 if kind in {"ctrl_char", "pua_char", "cid_pattern", "spaced_decimal"} else 2
                tasks.append(
                    {
                        "stable_id": sid,
                        "pack_id": "G03_glyph_and_spacing",
                        "split": split_by_sha.get(digest, "dev"),
                        "sha256": digest,
                        "slug": slug,
                        "page_1based": page_idx + 1,
                        "item_key": f"{page_idx}/{bidx}",
                        "review_tier": tier,
                        "subtask": kind,
                        "proposal_label": 1,
                        "proposal_rationale": f"Flagged issue: {plain_reason}. Press [1] if wrong, [0] if it actually matches the PDF, [c] to type the right text.",
                        "evidence_summary": plain_reason,
                        "evidence_detail": f"SUSPECT PART:\n  {hit_snip}\n\nEXTRACTED TEXT:\n  {detail_text}",
                        "full_page_image_path": _rel_str(fp_path),
                        "crop_image_path": _rel_str(cr_path),
                    }
                )
        finally:
            pdf_doc.close()
    return _write_pack(pack_dir, schema, tasks)


def _cluster_uncovered_points(points: list[tuple[float, float]]) -> list[list[float]]:
    """Group nearby normalized uncovered-char centers into coarse bounding rectangles."""
    if not points:
        return []
    cells: dict[tuple[int, int], list[tuple[float, float]]] = {}
    for cx, cy in points:
        cells.setdefault((int(cx * 20), int(cy * 25)), []).append((cx, cy))
    visited: set[tuple[int, int]] = set()
    clusters: list[list[float]] = []
    for cell in sorted(cells.keys()):
        if cell in visited:
            continue
        stack = [cell]
        visited.add(cell)
        pts: list[tuple[float, float]] = []
        while stack:
            gx, gy = stack.pop()
            pts.extend(cells[(gx, gy)])
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nb = (gx + dx, gy + dy)
                    if nb in cells and nb not in visited:
                        visited.add(nb)
                        stack.append(nb)
        if len(pts) >= 3:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            clusters.append([max(0.0, min(xs) - 0.01), max(0.0, min(ys) - 0.008), min(1.0, max(xs) + 0.01), min(1.0, max(ys) + 0.008)])
    clusters.sort(key=lambda b: -((b[2] - b[0]) * (b[3] - b[1])))
    return clusters[:8]


def _build_g04_layout_and_notes(
    inv_by_sha: dict[str, dict[str, Any]],
    split_by_sha: dict[str, str],
    captures: dict[str, dict[str, Any]],
    *,
    blind: bool = False,
) -> dict[str, Any]:
    """Compile G04 with selectable-text overlay on uncovered pages and zoomed bottom-note crops."""
    import pypdfium2 as pdfium
    from docvortex.document.pdf import PDFDocument
    from docvortex.schema import ModelJson

    pack_dir = GOLD_VERIFICATION_ROOT / "G04_layout_and_notes"
    img_dir = pack_dir / "images"
    schema = {
        "pack_id": "G04_layout_and_notes",
        "experiment_id": "E05",
        "title": "Page Notes, Missed Text & Watermarks",
        "question": "What is the highlighted text on the PDF page?",
        "default_view": "crop",
        "default_show_text": True,
        "sidebar_ratio": 0.32,
        "positive_labels": [1, 2, 3],
        "labels": {
            "1": {"name": "footnote_or_note", "badge": "FOOTNOTE / AUTHOR NOTE (1)", "color": "#34D399"},
            "2": {"name": "missed_main_text", "badge": "MISSED MAIN TEXT (2)", "color": "#60A5FA"},
            "3": {"name": "ignore_noise", "badge": "WATERMARK / FOOTER / DECORATION (3)", "color": "#FBBF24"},
            "0": {"name": "normal_body_text", "badge": "NORMAL BODY TEXT (0)", "color": "#F87171"},
        },
    }
    uncov_legend = "GREEN = covered selectable text  |  RED = uncovered visible native chars outside all detected boxes"

    tasks: list[dict[str, Any]] = []
    cue_candidates: list[dict[str, Any]] = []
    body_controls: list[dict[str, Any]] = []

    for digest, cap in sorted(captures.items(), key=lambda kv: str(kv[1]["slug"])):
        if cap.get("error") is not None:
            continue
        inv_rec = inv_by_sha.get(digest)
        pdf_path = (BENCHPDF_DIR / inv_rec["canonical_filename"]) if inv_rec is not None else (BENCHPDF_DIR / str(cap.get("source_pdf") or ""))
        if not pdf_path.is_file():
            continue
        mode = str(cap.get("resolved_mode") or "txt")
        model = ModelJson.model_validate(read_json(Path(cap["model_json_path"])))
        raw_bytes = pdf_path.read_bytes()
        slug = str(cap["slug"])

        uncovered_pages: list[tuple[int, int, list[list[float]], list[list[float]], str]] = []
        if mode == "txt":
            dv_doc = PDFDocument(raw_bytes)
            try:
                for pidx, blocks in zip(model.resolved_page_indices, model.pages, strict=True):
                    if pidx >= dv_doc.page_count:
                        continue
                    pw, ph = dv_doc.page_size(pidx)
                    if pw <= 0 or ph <= 0:
                        continue
                    boxes = [
                        [float(v) for v in blk["bbox"]]
                        for blk in blocks
                        if isinstance(blk.get("bbox"), (list, tuple)) and len(blk["bbox"]) == 4
                    ]
                    unc_pts: list[tuple[float, float]] = []
                    unc_chars: list[str] = []
                    for ch_info in dv_doc[pidx].get_chars():
                        if ch_info.get("text_render_mode") in (3, 7) or ch_info.get("text_is_visible") is False:
                            continue
                        glyph = str(ch_info.get("char") or "")
                        if not glyph.strip():
                            continue
                        rb = ch_info.get("bbox")
                        if hasattr(rb, "bbox"):
                            rb = rb.bbox
                        if not isinstance(rb, (list, tuple)) or len(rb) != 4:
                            continue
                        cx = ((float(rb[0]) + float(rb[2])) / 2.0) / float(pw)
                        cy = ((float(rb[1]) + float(rb[3])) / 2.0) / float(ph)
                        if not (0.05 <= cy <= 0.96):
                            continue
                        if not any(kb[0] <= cx <= kb[2] and kb[1] <= cy <= kb[3] for kb in boxes):
                            unc_pts.append((cx, cy))
                            if len(unc_chars) < 200:
                                unc_chars.append(glyph)
                    if len(unc_pts) >= 15:
                        uncovered_pages.append((pidx, len(unc_pts), boxes, _cluster_uncovered_points(unc_pts), "".join(unc_chars)))
            finally:
                dv_doc.close()

        if uncovered_pages:
            dv_doc = PDFDocument(raw_bytes)
            pdf_doc = pdfium.PdfDocument(raw_bytes)
            try:
                for pidx, count, existing_boxes, clusters, preview in uncovered_pages:
                    sid = f"G04:{slug}:p{pidx + 1}:uncovered"
                    stem = sid.replace(":", "_").replace("/", "_")
                    fp_path = img_dir / f"{stem}_full.png"
                    cr_path = img_dir / f"{stem}_crop.png"
                    draw_boxes: list[tuple[list[float] | tuple[float, ...], str, tuple[int, int, int]]] = [
                        (bb, "", _COLOR_GREEN) for bb in existing_boxes
                    ]
                    uncov_color = _COLOR_BLUE if blind else _COLOR_RED
                    for cl in clusters:
                        draw_boxes.append((cl, "TARGET" if blind else "UNCOV", uncov_color))
                    _save_full_page_with_boxes(pdf_doc, pidx, draw_boxes, fp_path, dv_doc=dv_doc, legend_text=uncov_legend)
                    zoom_box = clusters[0] if clusters else [0.05, 0.05, 0.95, 0.95]
                    _save_context_crop(
                        pdf_doc,
                        pidx,
                        zoom_box,
                        cr_path,
                        dpi=220.0,
                        pad_x=0.08,
                        pad_top=0.08,
                        pad_bottom=0.08,
                        min_w=0.58,
                        min_h=0.28,
                        max_h=0.50,
                        box_color=uncov_color,
                        box_label="TARGET" if blind else "uncovered",
                        extra_boxes=[(bb, "", _COLOR_GREEN) for bb in existing_boxes],
                        dv_doc=dv_doc,
                        legend_text=uncov_legend,
                    )
                    tasks.append(
                        {
                            "stable_id": sid,
                            "pack_id": "G04_layout_and_notes",
                            "split": split_by_sha.get(digest, "dev"),
                            "sha256": digest,
                            "slug": slug,
                            "page_1based": pidx + 1,
                            "item_key": f"p{pidx + 1}",
                            "review_tier": 1,
                            "subtask": "uncovered_chars",
                            "proposal_label": 2,
                            "proposal_rationale": "This text is outside all detected boxes (green = detected, red = missed). Pick [2] if it is real main text, or [3] if it is a watermark, margin stamp, or decoration.",
                            "evidence_summary": f"missed_text_chars={count}, areas={len(clusters)}",
                            "evidence_detail": f"MISSED TEXT PREVIEW ({count} chars):\n{preview}",
                            "full_page_image_path": _rel_str(fp_path),
                            "crop_image_path": _rel_str(cr_path),
                        }
                    )
            finally:
                pdf_doc.close()
                dv_doc.close()

        for pidx, blocks in zip(model.resolved_page_indices, model.pages, strict=True):
            for bpos, blk in enumerate(blocks):
                if blk.get("type") != "text":
                    continue
                bb = blk.get("bbox")
                if not isinstance(bb, (list, tuple)) or len(bb) != 4:
                    continue
                bbox = [float(v) for v in bb]
                if bbox[1] < 0.80:
                    continue
                txt, _ = _plain_from_spans(blk.get("content"))
                txt_s = txt.strip()
                if not txt_s:
                    continue
                height = bbox[3] - bbox[1]
                is_cue = bool(
                    _NOTE_MARKER_RE.match(txt_s)
                    or _NOTE_HEADING_RE.match(txt_s)
                    or bbox[1] >= 0.87
                    or (height < 0.04 and len(txt_s) <= 220)
                )
                entry = {
                    "digest": digest,
                    "slug": slug,
                    "pdf_path": pdf_path,
                    "mode": mode,
                    "page_idx": int(pidx),
                    "block_pos": bpos,
                    "bbox": bbox,
                    "text": txt_s[:800],
                    "is_cue": is_cue,
                }
                if is_cue:
                    cue_candidates.append(entry)
                else:
                    body_controls.append(entry)

    cue_candidates.sort(key=lambda e: (-e["bbox"][1], e["slug"], e["page_idx"], e["block_pos"]))
    picked_cues: list[dict[str, Any]] = []
    seen_slug_cue: Counter[str] = Counter()
    for e in cue_candidates:
        if len(picked_cues) >= 26:
            break
        if seen_slug_cue[e["slug"]] >= 2:
            continue
        seen_slug_cue[e["slug"]] += 1
        picked_cues.append(e)
    if len(picked_cues) < 26:
        used = {(e["slug"], e["page_idx"], e["block_pos"]) for e in picked_cues}
        for e in cue_candidates:
            if len(picked_cues) >= 26:
                break
            if (e["slug"], e["page_idx"], e["block_pos"]) not in used:
                picked_cues.append(e)

    body_controls.sort(key=lambda e: (e["slug"], e["page_idx"], e["block_pos"]))
    picked_body: list[dict[str, Any]] = []
    seen_slug_body: Counter[str] = Counter()
    for e in body_controls:
        if len(picked_body) >= 20:
            break
        if seen_slug_body[e["slug"]] >= 1:
            continue
        seen_slug_body[e["slug"]] += 1
        picked_body.append(e)

    pdf_cache: dict[str, Any] = {}
    try:
        for tier, subtask, group in ((1, "bottom_note_cue", picked_cues), (2, "bottom_body_control", picked_body)):
            for e in group:
                slug = e["slug"]
                if slug not in pdf_cache:
                    pdf_cache[slug] = pdfium.PdfDocument(Path(e["pdf_path"]).read_bytes())
                pdf_doc = pdf_cache[slug]
                pidx = e["page_idx"]
                bpos = e["block_pos"]
                bbox = e["bbox"]
                sid = f"G04:{slug}:{pidx}/{bpos}:{subtask}"
                stem = sid.replace(":", "_").replace("/", "_")
                fp_path = img_dir / f"{stem}_full.png"
                cr_path = img_dir / f"{stem}_crop.png"
                _save_full_page_with_boxes(pdf_doc, pidx, [(bbox, "TARGET" if blind else "BOTTOM_TEXT", _COLOR_BLUE)], fp_path)
                _save_context_crop(
                    pdf_doc,
                    pidx,
                    bbox,
                    cr_path,
                    dpi=220.0,
                    pad_x=0.10,
                    pad_top=0.14,
                    pad_bottom=0.08,
                    min_w=0.60,
                    min_h=0.26,
                    max_h=0.45,
                    box_color=_COLOR_BLUE,
                    box_label="TARGET" if blind else subtask,
                )
                tasks.append(
                    {
                        "stable_id": sid,
                        "pack_id": "G04_layout_and_notes",
                        "split": split_by_sha.get(e["digest"], "dev"),
                        "sha256": e["digest"],
                        "slug": slug,
                        "page_1based": pidx + 1,
                        "item_key": f"{pidx}/{bpos}",
                        "review_tier": tier,
                        "subtask": subtask,
                        "proposal_label": 0,
                        "proposal_rationale": "Currently kept as normal body text. Pick [0] if it is normal body text, [1] if it is a footnote/author note, or [3] if it is a footer/copyright/watermark.",
                        "evidence_summary": f"{subtask}, y0={bbox[1]:.3f}, mode={e['mode']}",
                        "evidence_detail": e["text"],
                        "full_page_image_path": _rel_str(fp_path),
                        "crop_image_path": _rel_str(cr_path),
                    }
                )
    finally:
        for pdf_doc in pdf_cache.values():
            pdf_doc.close()

    return _write_pack(pack_dir, schema, tasks)


def _render_single_table_markdown(table_block: Any, page_idx: int) -> str:
    """Render one TableBlock to Markdown via DocVortex public render_markdown API."""
    from docvortex.render.contracts import RenderMode
    from docvortex.render.markdown import render_markdown
    from docvortex.schema import DocumentMetadata, MiddleJson, PageInfo, Producer

    single = MiddleJson(
        pages=[PageInfo(page_idx=page_idx, blocks=[table_block])],
        metadata=DocumentMetadata(file_suffix="pdf", producer=Producer(name="mineru", version="gold-audit")),
        is_full_document=False,
    )
    return render_markdown(single, mode=RenderMode.DEFAULT)


def _build_g05_table_quality(
    inv_by_sha: dict[str, dict[str, Any]],
    split_by_sha: dict[str, str],
    captures: dict[str, dict[str, Any]],
    *,
    blind: bool = False,
) -> dict[str, Any]:
    """Compile G05: all 46 tables with 200 DPI context crops and Markdown diff sidebar."""
    import pypdfium2 as pdfium
    from docvortex.document.pdf import PDFDocument
    from docvortex.postprocess.hybrid import project_hybrid_middle_json
    from docvortex.schema import ModelJson

    pack_dir = GOLD_VERIFICATION_ROOT / "G05_table_quality"
    img_dir = pack_dir / "images"
    schema = {
        "pack_id": "G05_table_quality",
        "experiment_id": "E06",
        "title": "Table Check (PDF Left vs. Rendered Markdown Right)",
        "question": "Compare the PDF table (left) with the rendered HTML table (right). Drag center divider to resize; use A-/A+ or [/] to adjust font size; press [t] for raw Markdown.",
        "default_view": "crop",
        "default_show_text": True,
        "sidebar_ratio": 0.50,
        "positive_labels": [1, 2],
        "labels": {
            "1": {"name": "accurate", "badge": "ACCURATE (1)", "color": "#34D399"},
            "2": {"name": "minor_format_only", "badge": "MINOR FORMAT ONLY (2)", "color": "#FBBF24"},
            "0": {"name": "defective", "badge": "DEFECTIVE (0)", "color": "#F87171"},
        },
    }

    tasks: list[dict[str, Any]] = []
    for digest, cap in sorted(captures.items(), key=lambda kv: str(kv[1]["slug"])):
        if cap.get("error") is not None:
            continue
        inv_rec = inv_by_sha.get(digest)
        pdf_path = (BENCHPDF_DIR / inv_rec["canonical_filename"]) if inv_rec is not None else (BENCHPDF_DIR / str(cap.get("source_pdf") or ""))
        if not pdf_path.is_file():
            continue
        mode = str(cap.get("resolved_mode") or "txt")
        model = ModelJson.model_validate(read_json(Path(cap["model_json_path"])))
        middle, _ = project_hybrid_middle_json(model, continuation_resolver=None, resolver_mode="hybrid")
        tables: list[tuple[int, Any]] = []
        for pg in middle.pages:
            for blk in pg.blocks:
                if str(getattr(blk.type, "value", blk.type)) == "table":
                    tables.append((int(pg.page_idx), blk))
        if not tables:
            continue

        raw_bytes = pdf_path.read_bytes()
        dv_doc = PDFDocument(raw_bytes) if mode == "txt" else None
        pdf_doc = pdfium.PdfDocument(raw_bytes)
        try:
            slug = str(cap["slug"])
            for pidx, blk in tables:
                bbox = list(getattr(blk, "bbox", None) or [])
                if len(bbox) != 4:
                    continue
                html_body = ""
                for child in getattr(blk, "content", []) or []:
                    if str(getattr(child.type, "value", child.type)) == "table_body":
                        html_body = str(getattr(child, "content", "") or "")
                        break
                parser = _HtmlTableGridParser()
                malformed = False
                if html_body.strip():
                    try:
                        parser.feed(html_body)
                        parser.close()
                        malformed = bool(parser.malformed or parser.unclosed_stack or parser.depth != 0)
                    except Exception:
                        malformed = True
                empty = not html_body.strip()
                widths = [w for w in parser.row_widths if w > 0]
                non_rect = len(set(widths)) > 1

                native_total = 0
                matched_total = 0
                missing_nums: list[str] = []
                recall: float | None = None
                if dv_doc is not None and not empty:
                    native_txt = _extract_bbox_text(dv_doc, pidx, [float(v) for v in bbox])
                    nat_cnt = Counter(_NUM_TOKEN_RE.findall(native_txt))
                    htm_cnt = Counter(_NUM_TOKEN_RE.findall(" ".join(parser.cell_texts)))
                    matched_total = sum((nat_cnt & htm_cnt).values())
                    native_total = sum(nat_cnt.values())
                    if native_total > 0:
                        recall = round(matched_total / native_total, 4)
                    diff = nat_cnt - htm_cnt
                    missing_nums = list(diff.elements())[:15]

                flagged = empty or malformed or non_rect or (recall is not None and recall < 0.95)
                tier = 1 if flagged else 2
                subtask = (
                    "empty_or_malformed"
                    if (empty or malformed)
                    else "non_rectangular"
                    if non_rect
                    else "low_numeric_recall"
                    if (recall is not None and recall < 0.95)
                    else "clean_candidate"
                )
                md_table = _render_single_table_markdown(blk, pidx)
                detail = (
                    f"STATUS: empty={empty}, malformed={malformed}, non_rect={non_rect}, widths={widths}\n"
                    f"NUMERIC RECALL: {recall} ({matched_total}/{native_total})"
                    + (f" | MISSING: {missing_nums}" if missing_nums else "")
                    + f"\n\nEXTRACTED MARKDOWN:\n{md_table}"
                )
                sid = f"G05:{slug}:{pidx}/{blk.index}"
                stem = sid.replace(":", "_").replace("/", "_")
                fp_path = img_dir / f"{stem}_full.png"
                cr_path = img_dir / f"{stem}_crop.png"
                md_img_path = img_dir / f"{stem}_rendered_md.png"
                color = _COLOR_BLUE if blind else (_COLOR_RED if flagged else _COLOR_BLUE)
                box_label = "TARGET" if blind else subtask
                full_label = "TARGET" if blind else f"TABLE({subtask})"
                _save_full_page_with_boxes(pdf_doc, pidx, [(bbox, full_label, color)], fp_path)
                _save_context_crop(
                    pdf_doc,
                    pidx,
                    bbox,
                    cr_path,
                    dpi=200.0,
                    pad_x=0.04,
                    pad_top=0.08,
                    pad_bottom=0.06,
                    min_w=0.60,
                    min_h=0.28,
                    max_h=0.65,
                    box_color=color,
                    box_label=box_label,
                )
                banner = (
                    "RENDERED MARKDOWN TABLE"
                    if blind
                    else f"RENDERED MARKDOWN TABLE  |  {subtask}"
                    + (f"  |  numbers matched: {matched_total}/{native_total}" if native_total > 0 else "")
                )
                render_markdown_table_png(md_table, md_img_path, header_banner=banner, target_width=1280)
                tasks.append(
                    {
                        "stable_id": sid,
                        "pack_id": "G05_table_quality",
                        "split": split_by_sha.get(digest, "dev"),
                        "sha256": digest,
                        "slug": slug,
                        "page_1based": pidx + 1,
                        "item_key": f"{pidx}/{blk.index}",
                        "review_tier": tier,
                        "subtask": subtask,
                        "proposal_label": 0 if flagged else 1,
                        "proposal_rationale": f"Auto-check flagged this table as '{subtask}' (numbers matched={matched_total}/{native_total}, non_rect={non_rect}).",
                        "evidence_summary": f"{subtask}, recall={recall}, mode={mode}",
                        "evidence_detail": detail,
                        "markdown_source": md_table,
                        "full_page_image_path": _rel_str(fp_path),
                        "crop_image_path": _rel_str(cr_path),
                        "rendered_md_image_path": _rel_str(md_img_path),
                    }
                )
        finally:
            pdf_doc.close()
            if dv_doc is not None:
                dv_doc.close()

    return _write_pack(pack_dir, schema, tasks)


def _write_master_docs(pack_summaries: list[dict[str, Any]], elapsed: float) -> None:
    """Write master manifest.json and PI README.md under gold_verification/."""
    manifest = {
        "provenance": collect_provenance(),
        "elapsed_seconds": round(elapsed, 3),
        "total_cases": sum(s["total"] for s in pack_summaries),
        "packs": pack_summaries,
    }
    write_json(GOLD_VERIFICATION_ROOT / "manifest.json", manifest)

    lines = [
        "# PI Gold-Standard Verification Package (`G01`–`G05`)",
        "",
        "Pre-experiment verification packs for computing unbiased `TP, TN, FP, FN` across the Hybrid Grand Experiment Series.",
        "Reuses the full-screen dark Tkinter GUI infrastructure from `tools/review_silver_dataset.py`, upgraded with:",
        "- Default **context-zoomed 200–260 DPI crops** (`[f]` toggles full page)",
        "- **Right-hand scrollable evidence sidebar** (`[t]` toggles) keeping ~82%+ screen height for the PDF viewport",
        "- **Interactive zoom & pan**: `[+]` / `[-]` / `[z]` (cycle `1.0x → 1.4x → 1.85x → 2.4x`), mouse wheel zoom, click-drag pan, arrow-key scroll",
        "",
        "## Pack Status & Launch Commands",
        "",
        "| Pack | Exp | Cases | Status / Role | Launch GUI |",
        "| :--- | :--- | ---: | :--- | :--- |",
    ]
    for s in pack_summaries:
        note = (
            "Completed (`88/88` preserved in `gold.jsonl`)"
            if s["pack_id"] == "G01_stage1b_roles"
            else "Completed (`5/5` preserved in `gold.jsonl`; automated via `pdf_layer_audit.py`)"
            if s["pack_id"] == "G02_ocr_routing"
            else f"Pending PI review (T1={s['tier_1']}, T2={s['tier_2']})"
        )
        cmd = f"`.venv\\Scripts\\python.exe -m tools.hybrid_series.review_gold_gui --pack {s['pack_id']} --gui`"
        lines.append(f"| `{s['pack_id']}` | `{s['experiment_id']}` | {s['total']} | {note} | {cmd} |")

    lines.extend(
        [
            "",
            "## Automated PDF Selectable-Text Layer Analyzer (`G02`)",
            "",
            "```powershell",
            ".venv\\Scripts\\python.exe -m tools.hybrid_series.pdf_layer_audit",
            "```",
            "",
            "Report written to `experiment/hybrid_series/E02_corruption_and_routing/reports/pdf_layer_audit_110.json`.",
            "In `G02` and `G04` uncovered-char PNGs: **GREEN** = visible selectable text, **AMBER** = invisible `Tr=3` OCR text, **RED** = control/map-error or uncovered visible text, **UNCOLORED** = image/non-selectable.",
            "",
            "## Keyboard Controls",
            "",
            "- `[Enter]` / `[y]` / `[a]`: Approve system proposal (disabled when `--blind` is passed)",
            "- `[1]`, `[2]`, `[0]`: Assign label directly (clickable buttons also provided)",
            "- `[f]` / `[v]`: Switch between **Full Page** and **Context-Zoomed Crop** PNG",
            "- `[+]` / `[-]` / `[z]` / MouseWheel: Zoom in/out (`1.0x`–`3.0x`); drag or arrow keys to pan",
            "- `[t]`: Toggle right-hand Evidence sidebar (or toggle **Rendered Markdown Table** vs. **Raw Markdown** in `G05`)",
            "- Drag center divider: Resize left PDF vs. right panel (`G05` starts at 50% / 50% center)",
            "- `[c]`: Add note or exact ground-truth replacement text",
            "- `[s]` / `[b]` / `[q or Esc]`: Skip / Back / Quit & save",
            "",
            "## Check Progress & Compute TP/TN/FP/FN Confusion Matrices",
            "",
            "```powershell",
            ".venv\\Scripts\\python.exe -m tools.hybrid_series.review_gold_gui --all-packs --stats",
            ".venv\\Scripts\\python.exe -m tools.hybrid_series.review_gold_gui --all-packs --score --score-out experiment\\hybrid_series\\gold_verification\\scores.json",
            "```",
        ]
    )
    (GOLD_VERIFICATION_ROOT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _summarize_existing_pack(pack_id: str) -> dict[str, Any]:
    """Read summary metadata from an already-compiled pack without modifying any file."""
    reviewer = _load_silver_reviewer()
    pack_dir = GOLD_VERIFICATION_ROOT / pack_id
    schema = read_json(pack_dir / "schema.json")
    tasks = reviewer._load_jsonl(pack_dir / "tasks.jsonl")
    return {
        "pack_id": str(schema["pack_id"]),
        "experiment_id": str(schema["experiment_id"]),
        "total": len(tasks),
        "tier_1": sum(1 for t in tasks if int(t["review_tier"]) == 1),
        "tier_2": sum(1 for t in tasks if int(t["review_tier"]) == 2),
        "dev": sum(1 for t in tasks if t["split"] == "dev"),
        "locked_test": sum(1 for t in tasks if t["split"] == "locked_test"),
        "subtasks": dict(Counter(str(t["subtask"]) for t in tasks)),
    }


def compile_all_packs(pack_ids: list[str] | None = None, *, blind: bool = False) -> list[dict[str, Any]]:
    """Compile selected (or all) G01-G05 gold verification packs while preserving gold.jsonl."""
    started = perf_counter()
    selected = set(pack_ids) if pack_ids else {
        "G01_stage1b_roles",
        "G02_ocr_routing",
        "G03_glyph_and_spacing",
        "G04_layout_and_notes",
        "G05_table_quality",
    }
    summaries: list[dict[str, Any]] = []
    with _quiet_pypdf_logger():
        inv_by_sha, split_by_sha, captures = _load_capture_context()
        builders = [
            ("G01_stage1b_roles", lambda: _build_g01_stage1b_roles(inv_by_sha, split_by_sha, captures, blind=blind)),
            ("G02_ocr_routing", lambda: _build_g02_ocr_routing(split_by_sha, blind=blind)),
            ("G03_glyph_and_spacing", lambda: _build_g03_glyph_and_spacing(inv_by_sha, split_by_sha, captures, blind=blind)),
            ("G04_layout_and_notes", lambda: _build_g04_layout_and_notes(inv_by_sha, split_by_sha, captures, blind=blind)),
            ("G05_table_quality", lambda: _build_g05_table_quality(inv_by_sha, split_by_sha, captures, blind=blind)),
        ]
        for pid, fn in builders:
            if pid in selected:
                summaries.append(fn())
            elif (GOLD_VERIFICATION_ROOT / pid / "schema.json").is_file():
                summaries.append(_summarize_existing_pack(pid))
    elapsed = perf_counter() - started
    _write_master_docs(summaries, elapsed)
    return summaries


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for compiling PI gold verification packs."""
    parser = argparse.ArgumentParser(description="Compile G01-G05 PI gold verification packs with zoomed PNG evidence.")
    parser.add_argument(
        "--packs",
        nargs="*",
        default=None,
        help="Optional subset of pack IDs to recompile (leaving others untouched).",
    )
    parser.add_argument(
        "--blind",
        action="store_true",
        help="Render neutral TARGET boxes and banners without system/verdict labels.",
    )
    args = parser.parse_args(argv)
    summaries = compile_all_packs(args.packs, blind=args.blind)
    print("=== Compiled PI Gold Verification Packs ===")
    for s in summaries:
        print(
            f"  {s['pack_id']:24s} ({s['experiment_id']:7s}): "
            f"total={s['total']:3d} (T1={s['tier_1']:2d}, T2={s['tier_2']:2d}, dev={s['dev']:2d}, locked={s['locked_test']:2d})"
        )
    print(f"Total cases: {sum(s['total'] for s in summaries)} -> {GOLD_VERIFICATION_ROOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "compile_all_packs",
]
