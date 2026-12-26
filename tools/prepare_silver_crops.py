"""Prepare leak-free JSONL inputs and annotated PDF PNGs for silver paragraph-linking evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Literal

import pypdfium2 as pdfium
from PIL import Image, ImageDraw, ImageFont

_REPO_ROOT = Path(__file__).resolve().parents[1]

RenderMode = Literal["full_page", "seam_crop", "none"]

_PREV_COLOR = (29, 78, 216)  # #1D4ED8
_NEXT_COLOR = (220, 38, 38)  # #DC2626
_VERTICAL_DIVIDER_COLOR = (60, 60, 60)
_HORIZONTAL_BANNER_COLOR = (51, 65, 85)
_WHITE = (255, 255, 255)

_BOUNDARY_BANNERS: dict[str, str] = {
    "next_page": "--- PAGE BREAK ---",
    "same_page_column": "--- COLUMN BREAK ---",
    "cross_figure_page": "--- CROSS-FIGURE PAGE BREAK ---",
}

_NEUTRAL_FIELDS: tuple[str, ...] = (
    "source_file",
    "slug",
    "mode",
    "key",
    "candidate",
    "page_gap",
    "boundary",
)


def _parse_block_ref(ref: str) -> tuple[int, int]:
    """Parse a '<page_idx>/<block_idx>' reference into a tuple of ints."""
    page_str, block_str = ref.split("/", maxsplit=1)
    return int(page_str), int(block_str)


def _cap_previous_text(text: str, limit: int = 1000) -> str:
    """Cap previous_text to its trailing `limit` characters with an ellipsis prefix."""
    if len(text) <= limit:
        return text
    return "..." + text[-limit:]


def _cap_next_text(text: str, limit: int = 1000) -> str:
    """Cap next_text to its leading `limit` characters with an ellipsis suffix."""
    if len(text) <= limit:
        return text
    return text[:limit] + "..."


def _load_reconstructed_pages(
    model_json_path: Path,
) -> tuple[dict[tuple[int, int], dict[str, Any]], dict[int, list[dict[str, Any]]]]:
    """Reconstruct the disabled-resolver geometry used to extract paragraph candidates."""
    from docvortex.postprocess.hybrid import project_hybrid_middle_json
    from docvortex.schema import ModelJson

    raw = json.loads(model_json_path.read_bytes())
    raw["extensions"] = {}
    middle, report = project_hybrid_middle_json(ModelJson.model_validate(raw), resolver_mode="disabled")
    if report.get("tagged_fallback"):
        raise ValueError("Tagged captures cannot be aligned with paragraph review cases")
    pages = [page.model_dump(mode="json") for page in middle.pages]

    block_by_id: dict[tuple[int, int], dict[str, Any]] = {}
    page_blocks_by_idx: dict[int, list[dict[str, Any]]] = {}
    for page in pages:
        page_idx = int(page["page_idx"])
        blocks = list(page["blocks"])
        page_blocks_by_idx[page_idx] = blocks
        for block in blocks:
            block_by_id[(page_idx, int(block["index"]))] = block
    return block_by_id, page_blocks_by_idx


def _render_pdf_page(pdf_doc: pdfium.PdfDocument, page_idx: int, dpi: float) -> Image.Image:
    """Render a single 0-based PDF page at the given DPI to an RGB PIL Image."""
    if page_idx < 0 or page_idx >= len(pdf_doc):
        raise IndexError(f"PDF page_idx {page_idx} out of range (num_pages={len(pdf_doc)})")
    scale = dpi / 72.0
    bitmap = pdf_doc[page_idx].render(scale=scale)
    try:
        pil_img = bitmap.to_pil()
        return pil_img.convert("RGB")
    finally:
        bitmap.close()


def _draw_annotated_box(
    image: Image.Image,
    bbox: list[float],
    label: str,
    color: tuple[int, int, int],
) -> None:
    """Draw a bounding box overlay and top-left badge onto `image` in place."""
    if len(bbox) != 4:
        raise ValueError(f"Expected 4-element normalized bbox, got {bbox!r}")
    width, height = image.size
    x0 = max(0, min(width - 2, round(bbox[0] * width)))
    y0 = max(0, min(height - 2, round(bbox[1] * height)))
    x1 = max(x0 + 2, min(width - 1, round(bbox[2] * width)))
    y1 = max(y0 + 2, min(height - 1, round(bbox[3] * height)))

    draw = ImageDraw.Draw(image)
    draw.rectangle([x0, y0, x1, y1], outline=color, width=3)

    font = ImageFont.load_default()
    text_bbox = draw.textbbox((0, 0), label, font=font)
    badge_w = (text_bbox[2] - text_bbox[0]) + 8
    badge_h = (text_bbox[3] - text_bbox[1]) + 4
    badge_x0 = max(0, min(width - badge_w, x0))
    badge_y0 = max(0, y0 - badge_h if y0 >= badge_h else y0)
    draw.rectangle([badge_x0, badge_y0, badge_x0 + badge_w, badge_y0 + badge_h], fill=color)
    draw.text((badge_x0 + 4, badge_y0 + 2), label, fill=_WHITE, font=font)


def _column_horizontal_bounds(
    bbox: list[float],
    page_blocks: list[dict[str, Any]],
) -> tuple[float, float]:
    """Preserve full column width so left indentation and right margin fill remain visible."""
    x0, _, x1, _ = bbox
    if (x1 - x0) > 0.55:
        return 0.0, 1.0

    overlapping_x0: list[float] = [x0]
    overlapping_x1: list[float] = [x1]
    for block in page_blocks:
        if block.get("type") != "text":
            continue
        other = block.get("bbox")
        if not isinstance(other, list) or len(other) != 4:
            continue
        bx0, _, bx1, _ = other
        if min(bx1, x1) > max(bx0, x0):
            overlapping_x0.append(float(bx0))
            overlapping_x1.append(float(bx1))

    col_x0 = max(0.0, min(min(overlapping_x0) - 0.03, x0 - 0.03))
    col_x1 = min(1.0, max(max(overlapping_x1) + 0.03, x1 + 0.03))
    return col_x0, col_x1


def _seam_crop_band(
    image: Image.Image,
    bbox: list[float],
    page_blocks: list[dict[str, Any]],
    *,
    anchor: Literal["bottom", "top"],
    max_width: int = 768,
) -> Image.Image:
    """Crop the seam region around a block preserving full column horizontal span."""
    col_x0, col_x1 = _column_horizontal_bounds(bbox, page_blocks)
    _, by0, _, by1 = bbox
    if anchor == "bottom":
        top = max(0.0, min(by0 - 0.03, by1 - 0.28))
        bottom = min(1.0, by1 + 0.08)
        if bottom - top > 0.36:
            top = max(0.0, bottom - 0.36)
    else:
        top = max(0.0, by0 - 0.08)
        bottom = min(1.0, max(by1 + 0.03, by0 + 0.28))
        if bottom - top > 0.36:
            bottom = min(1.0, top + 0.36)

    width, height = image.size
    left_px = max(0, round(col_x0 * width))
    right_px = min(width, round(col_x1 * width))
    top_px = max(0, round(top * height))
    bottom_px = min(height, round(bottom * height))
    cropped = image.crop((left_px, top_px, max(left_px + 2, right_px), max(top_px + 2, bottom_px)))

    if cropped.width > max_width:
        new_height = max(2, round(cropped.height * (max_width / cropped.width)))
        cropped = cropped.resize((max_width, new_height), Image.Resampling.LANCZOS)
    return cropped


def _render_full_page_pair(
    pdf_doc: pdfium.PdfDocument,
    prev_page: int,
    prev_bbox: list[float],
    next_page: int,
    next_bbox: list[float],
) -> Image.Image:
    """Render annotated full page (or side-by-side stitched pages) at 115 DPI."""
    dpi = 115.0
    if prev_page == next_page:
        page_img = _render_pdf_page(pdf_doc, prev_page, dpi)
        _draw_annotated_box(page_img, prev_bbox, "PREV", _PREV_COLOR)
        _draw_annotated_box(page_img, next_bbox, "NEXT", _NEXT_COLOR)
        return page_img

    left_img = _render_pdf_page(pdf_doc, prev_page, dpi)
    _draw_annotated_box(left_img, prev_bbox, "PREV", _PREV_COLOR)
    right_img = _render_pdf_page(pdf_doc, next_page, dpi)
    _draw_annotated_box(right_img, next_bbox, "NEXT", _NEXT_COLOR)

    divider_w = 12
    canvas_w = left_img.width + divider_w + right_img.width
    canvas_h = max(left_img.height, right_img.height)
    canvas = Image.new("RGB", (canvas_w, canvas_h), _WHITE)
    canvas.paste(left_img, (0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([left_img.width, 0, left_img.width + divider_w - 1, canvas_h - 1], fill=_VERTICAL_DIVIDER_COLOR)
    canvas.paste(right_img, (left_img.width + divider_w, 0))
    return canvas


def _render_seam_crop_pair(
    pdf_doc: pdfium.PdfDocument,
    prev_page: int,
    prev_bbox: list[float],
    prev_page_blocks: list[dict[str, Any]],
    next_page: int,
    next_bbox: list[float],
    next_page_blocks: list[dict[str, Any]],
    boundary: str,
) -> Image.Image:
    """Render 144 DPI column-width seam crops stacked with an explicit break banner."""
    dpi = 144.0
    if prev_page == next_page:
        shared_img = _render_pdf_page(pdf_doc, prev_page, dpi)
        _draw_annotated_box(shared_img, prev_bbox, "PREV", _PREV_COLOR)
        _draw_annotated_box(shared_img, next_bbox, "NEXT", _NEXT_COLOR)
        prev_band = _seam_crop_band(shared_img, prev_bbox, prev_page_blocks, anchor="bottom")
        next_band = _seam_crop_band(shared_img, next_bbox, next_page_blocks, anchor="top")
    else:
        prev_img = _render_pdf_page(pdf_doc, prev_page, dpi)
        _draw_annotated_box(prev_img, prev_bbox, "PREV", _PREV_COLOR)
        next_img = _render_pdf_page(pdf_doc, next_page, dpi)
        _draw_annotated_box(next_img, next_bbox, "NEXT", _NEXT_COLOR)
        prev_band = _seam_crop_band(prev_img, prev_bbox, prev_page_blocks, anchor="bottom")
        next_band = _seam_crop_band(next_img, next_bbox, next_page_blocks, anchor="top")

    banner_h = 22
    canvas_w = max(prev_band.width, next_band.width)
    canvas_h = prev_band.height + banner_h + next_band.height
    canvas = Image.new("RGB", (canvas_w, canvas_h), _WHITE)
    canvas.paste(prev_band, (0, 0))

    draw = ImageDraw.Draw(canvas)
    banner_y0 = prev_band.height
    banner_y1 = prev_band.height + banner_h - 1
    draw.rectangle([0, banner_y0, canvas_w - 1, banner_y1], fill=_HORIZONTAL_BANNER_COLOR)

    banner_text = _BOUNDARY_BANNERS.get(boundary, "--- BOUNDARY BREAK ---")
    font = ImageFont.load_default()
    text_bbox = draw.textbbox((0, 0), banner_text, font=font)
    text_w = text_bbox[2] - text_bbox[0]
    text_h = text_bbox[3] - text_bbox[1]
    text_x = max(4, (canvas_w - text_w) // 2)
    text_y = banner_y0 + max(1, (banner_h - text_h) // 2)
    draw.text((text_x, text_y), banner_text, fill=_WHITE, font=font)

    canvas.paste(next_band, (0, prev_band.height + banner_h))
    return canvas


def _parse_index_list(raw: str | None) -> list[int] | None:
    """Parse a comma-separated list of integer indices."""
    if raw is None or not raw.strip():
        return None
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def prepare_inputs(
    *,
    candidates_path: Path,
    capture_summary_path: Path,
    pdf_dir: Path,
    output_jsonl_path: Path,
    output_image_dir: Path,
    indices: list[int] | None = None,
    seam_crop_indices: set[int] | None = None,
    default_render_mode: RenderMode = "full_page",
) -> list[dict[str, Any]]:
    """Build leak-free candidate JSONL and optional annotated PNG crops."""
    all_rows = [
        json.loads(line)
        for line in candidates_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    selected_indices = list(range(len(all_rows))) if indices is None else indices
    seam_overrides = seam_crop_indices or set()

    summary_entries = json.loads(capture_summary_path.read_text(encoding="utf-8"))
    pdf_by_slug: dict[str, Path] = {
        str(entry["slug"]): (pdf_dir / str(entry["source_pdf"])).resolve() for entry in summary_entries
    }

    if default_render_mode != "none" or seam_overrides:
        output_image_dir.mkdir(parents=True, exist_ok=True)
    output_jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    reconstructed_cache: dict[str, tuple[dict[tuple[int, int], dict[str, Any]], dict[int, list[dict[str, Any]]]]] = {}
    pdf_doc_cache: dict[str, pdfium.PdfDocument] = {}
    prepared_rows: list[dict[str, Any]] = []

    try:
        for case_index in selected_indices:
            if case_index < 0 or case_index >= len(all_rows):
                raise IndexError(f"case_index {case_index} out of bounds for {len(all_rows)} rows")
            row = all_rows[case_index]
            slug = str(row["slug"])
            render_mode: RenderMode = "seam_crop" if case_index in seam_overrides else default_render_mode

            out_row: dict[str, Any] = {
                "case_index": case_index,
                **{field: row[field] for field in _NEUTRAL_FIELDS},
                "previous_text": _cap_previous_text(str(row["previous_text"])),
                "next_text": _cap_next_text(str(row["next_text"])),
                "render_mode": render_mode,
                "image_path": None,
                "image_width": None,
                "image_height": None,
                "image_bytes": None,
            }

            if render_mode != "none":
                model_path = Path(str(row["source_file"]).replace(chr(92), "/"))
                if model_path == Path("experiment/benchpdf-hybrid") / slug / "model.json":
                    model_path = (candidates_path.parent / slug / "model.json").resolve()
                if not model_path.is_absolute():
                    model_path = (_REPO_ROOT / model_path).resolve()
                if slug not in reconstructed_cache:
                    reconstructed_cache[slug] = _load_reconstructed_pages(model_path)
                block_by_id, page_blocks_by_idx = reconstructed_cache[slug]

                if slug not in pdf_doc_cache:
                    # A later partial capture can replace the summary. Recover the original PDF by capture identity.
                    if slug not in pdf_by_slug:
                        meta = json.loads(model_path.with_name("capture_meta.json").read_bytes())
                        if meta["slug"] != slug or Path(meta["source_pdf"]).name != meta["source_pdf"]:
                            raise ValueError(f"Wrong capture for {slug}")
                        pdf_by_slug[slug] = pdf_dir / meta["source_pdf"]
                    pdf_path = pdf_by_slug[slug]
                    if not pdf_path.is_file():
                        raise FileNotFoundError(f"Source PDF missing for slug {slug}: {pdf_path}")
                    pdf_doc_cache[slug] = pdfium.PdfDocument(str(pdf_path))
                pdf_doc = pdf_doc_cache[slug]

                prev_ref = _parse_block_ref(str(row["candidate"]))
                next_ref = _parse_block_ref(str(row["key"]))
                if prev_ref not in block_by_id:
                    raise KeyError(f"Candidate block {prev_ref} not found in reconstructed pages for {slug}")
                if next_ref not in block_by_id:
                    raise KeyError(f"Key block {next_ref} not found in reconstructed pages for {slug}")

                prev_bbox = [float(v) for v in block_by_id[prev_ref]["bbox"]]
                next_bbox = [float(v) for v in block_by_id[next_ref]["bbox"]]

                if render_mode == "full_page":
                    image = _render_full_page_pair(pdf_doc, prev_ref[0], prev_bbox, next_ref[0], next_bbox)
                else:
                    image = _render_seam_crop_pair(
                        pdf_doc,
                        prev_ref[0],
                        prev_bbox,
                        page_blocks_by_idx[prev_ref[0]],
                        next_ref[0],
                        next_bbox,
                        page_blocks_by_idx[next_ref[0]],
                        str(row["boundary"]),
                    )

                img_path = (output_image_dir / f"case_{case_index:04d}_{render_mode}.png").resolve()
                image.save(img_path, format="PNG", optimize=True)
                out_row["image_path"] = str(img_path)
                out_row["image_width"] = image.width
                out_row["image_height"] = image.height
                out_row["image_bytes"] = img_path.stat().st_size

            prepared_rows.append(out_row)
    finally:
        for pdf_doc in pdf_doc_cache.values():
            pdf_doc.close()

    with output_jsonl_path.open("w", encoding="utf-8") as handle:
        for item in prepared_rows:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    return prepared_rows


def _build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(description="Prepare leak-free JSONL inputs and annotated PDF PNGs.")
    parser.add_argument(
        "--candidates",
        type=Path,
        default=Path("benchmark/work/review/benchpdf-hybrid/candidates_54.jsonl"),
        help="Input candidates JSONL path.",
    )
    parser.add_argument(
        "--capture-summary",
        type=Path,
        default=Path("benchmark/work/review/benchpdf-hybrid/capture_summary.json"),
        help="Capture summary JSON mapping slug to source PDF.",
    )
    parser.add_argument(
        "--pdf-dir",
        type=Path,
        default=Path("benchmark/work/review/benchpdf"),
        help="Directory holding source PDF files.",
    )
    parser.add_argument(
        "--output-jsonl",
        type=Path,
        required=True,
        help="Destination leak-free JSONL path.",
    )
    parser.add_argument(
        "--output-image-dir",
        type=Path,
        required=True,
        help="Directory where annotated PNG crops are written.",
    )
    parser.add_argument(
        "--indices",
        type=str,
        default="",
        help="Optional comma-separated 0-based row indices to process.",
    )
    parser.add_argument(
        "--seam-crop-indices",
        type=str,
        default="",
        help="Optional comma-separated 0-based row indices overridden to seam_crop mode.",
    )
    parser.add_argument(
        "--render-mode",
        choices=("full_page", "seam_crop", "none"),
        default="full_page",
        help="Default image rendering mode when not overridden by --seam-crop-indices.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = _build_parser().parse_args(argv)
    indices = _parse_index_list(args.indices)
    seam_crop_list = _parse_index_list(args.seam_crop_indices) or []
    rows = prepare_inputs(
        candidates_path=args.candidates,
        capture_summary_path=args.capture_summary,
        pdf_dir=args.pdf_dir,
        output_jsonl_path=args.output_jsonl,
        output_image_dir=args.output_image_dir,
        indices=indices,
        seam_crop_indices=set(seam_crop_list),
        default_render_mode=args.render_mode,
    )
    print(f"Prepared {len(rows)} inputs -> {args.output_jsonl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
