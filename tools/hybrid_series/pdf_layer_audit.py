# Copyright (c) Opendatalab. All rights reserved.
"""Deterministic PDF selectable-text layer analyzer distinguishing digital text from Tr=3 scans."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any

from .common import BENCHPDF_DIR, DEFAULT_INVENTORY_PATH, SERIES_ROOT, collect_provenance, read_json, write_json
from .corpus import _quiet_pypdf_logger, _sample_indices

DEFAULT_LAYER_AUDIT_PATH: Path = (
    SERIES_ROOT / "E02_corruption_and_routing" / "reports" / "pdf_layer_audit_110.json"
)
_ALLOWED_CONTROL_CODES: frozenset[int] = frozenset({9, 10, 13})
_PUA_START = 0xE000
_PUA_END = 0xF8FF


def _count_pdfium_unicode_map_errors(pdf_bytes: bytes, page_indices: list[int]) -> dict[int, int] | None:
    """Count PDFium FPDFText_HasUnicodeMapError characters per sampled page if available."""
    try:
        import pypdfium2 as pdfium
        import pypdfium2.raw as pdfium_c
    except ImportError:
        return None

    has_fn = getattr(pdfium_c, "FPDFText_HasUnicodeMapError", None)
    if has_fn is None:
        return None

    result: dict[int, int] = {}
    pdf_doc = pdfium.PdfDocument(pdf_bytes)
    try:
        for pidx in page_indices:
            if pidx < 0 or pidx >= len(pdf_doc):
                continue
            page = pdf_doc[pidx]
            textpage = page.get_textpage()
            try:
                raw_tp = getattr(textpage, "raw", None)
                if raw_tp is None:
                    return None
                n_chars = int(textpage.count_chars())
                errs = 0
                for c_idx in range(n_chars):
                    if int(has_fn(raw_tp, c_idx)) == 1:
                        errs += 1
                result[pidx] = errs
            finally:
                textpage.close()
                page.close()
    except Exception:
        return None
    finally:
        pdf_doc.close()
    return result


def classify_layer_counts(visible_chars: int, invisible_ocr_chars: int) -> str:
    """Classify PDF layer regime strictly from visible vs. invisible OCR char totals."""
    total = visible_chars + invisible_ocr_chars
    if total < 100:
        return "scan_no_text"
    inv_ratio = invisible_ocr_chars / total
    if inv_ratio >= 0.80:
        return "scan_with_invisible_ocr_layer"
    if inv_ratio <= 0.10 and visible_chars >= 100:
        return "digital_visible_text"
    return "mixed_layers"


def audit_pdf_selectable_layers(
    pdf_path: Path,
    sample_pages: list[int] | None = None,
    *,
    max_sample_pages: int = 8,
) -> dict[str, Any]:
    """Inspect visible selectable text, invisible Tr=3 OCR chars, and encoding errors."""
    from docvortex.document.pdf import PDFDocument

    raw_bytes = pdf_path.read_bytes()
    doc = PDFDocument(raw_bytes)
    try:
        page_count = int(doc.page_count)
        pages = (
            [p for p in sample_pages if 0 <= p < page_count]
            if sample_pages is not None
            else _sample_indices(page_count, max_sample_pages)
        )
        if not pages and page_count > 0:
            pages = [0]

        pdfium_map_errors = _count_pdfium_unicode_map_errors(raw_bytes, pages)
        per_page: list[dict[str, Any]] = []
        tot_vis = 0
        tot_inv = 0
        tot_ctrl = 0
        tot_pua = 0
        tot_map_err = 0

        for pidx in pages:
            vis = 0
            inv = 0
            ctrl = 0
            pua = 0
            fallback_map_err = 0
            for ch_info in doc[pidx].get_chars():
                raw_char = str(ch_info.get("char") or "")
                if not raw_char.strip():
                    continue
                rm = ch_info.get("text_render_mode")
                is_hidden = rm in (3, 7) or ch_info.get("text_is_visible") is False
                if is_hidden:
                    inv += len(raw_char)
                    continue
                vis += len(raw_char)
                for ch in raw_char:
                    code = ord(ch)
                    if code == 0xFFFD or ((0 <= code < 32 or 127 <= code <= 159) and code not in _ALLOWED_CONTROL_CODES):
                        ctrl += 1
                        fallback_map_err += 1
                    elif _PUA_START <= code <= _PUA_END:
                        pua += 1
            map_err = (
                int(pdfium_map_errors.get(pidx, fallback_map_err))
                if pdfium_map_errors is not None
                else fallback_map_err
            )
            page_tot = vis + inv
            per_page.append(
                {
                    "page_idx": pidx,
                    "page_1based": pidx + 1,
                    "visible_chars": vis,
                    "invisible_ocr_chars": inv,
                    "invisible_ratio": round(inv / page_tot, 4) if page_tot else 0.0,
                    "ctrl_chars": ctrl,
                    "pua_chars": pua,
                    "unicode_map_error_chars": map_err,
                    "page_verdict": classify_layer_counts(vis, inv),
                }
            )
            tot_vis += vis
            tot_inv += inv
            tot_ctrl += ctrl
            tot_pua += pua
            tot_map_err += map_err

        total = tot_vis + tot_inv
        inv_ratio = round(tot_inv / total, 4) if total else 0.0
        return {
            "page_count": page_count,
            "sampled_pages": pages,
            "visible_chars": tot_vis,
            "invisible_ocr_chars": tot_inv,
            "invisible_ratio": inv_ratio,
            "ctrl_chars": tot_ctrl,
            "pua_chars": tot_pua,
            "unicode_map_error_chars": tot_map_err,
            "unicode_map_source": "pdfium_raw" if pdfium_map_errors is not None else "ctrl_fallback",
            "layer_verdict": classify_layer_counts(tot_vis, tot_inv),
            "per_page": per_page,
        }
    finally:
        doc.close()


def audit_corpus_layers(
    inventory_path: Path = DEFAULT_INVENTORY_PATH,
    output_path: Path = DEFAULT_LAYER_AUDIT_PATH,
) -> dict[str, Any]:
    """Audit selectable-text layers for all 110 unique PDFs and flag routing mismatches."""
    inv = read_json(inventory_path)
    records = list(inv.get("records") or [])
    results: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    verdict_counts: Counter[str] = Counter()
    misrouted_digital: list[dict[str, Any]] = []
    misrouted_txt: list[dict[str, Any]] = []

    with _quiet_pypdf_logger():
        for rec in records:
            pdf_path = BENCHPDF_DIR / rec["canonical_filename"] if inventory_path == DEFAULT_INVENTORY_PATH else Path(rec["path"])
            try:
                sample_pages = list(rec.get("sampled_pages") or []) or None
                layer = audit_pdf_selectable_layers(pdf_path, sample_pages=sample_pages)
            except Exception as exc:
                errors.append({"slug": rec["slug"], "error": f"{type(exc).__name__}: {exc}"})
                continue
            verdict = layer["layer_verdict"]
            verdict_counts[verdict] += 1
            mode = str(rec.get("classify_mode") or "ocr")
            row = {
                "sha256": rec["sha256"],
                "slug": rec["slug"],
                "canonical_filename": rec["canonical_filename"],
                "path": str(pdf_path),
                "classify_mode": mode,
                "classify_reason": rec.get("classify_reason"),
                **layer,
            }
            results.append(row)
            if mode == "ocr" and verdict == "digital_visible_text":
                misrouted_digital.append(row)
            elif mode == "txt" and verdict != "digital_visible_text":
                misrouted_txt.append(row)

    payload = {
        "provenance": collect_provenance(),
        "total_audited": len(results),
        "error_count": len(errors),
        "errors": errors,
        "verdict_counts": dict(verdict_counts),
        "misrouted_digital_count": len(misrouted_digital),
        "misrouted_digital_slugs": [r["slug"] for r in misrouted_digital],
        "misrouted_txt_count": len(misrouted_txt),
        "misrouted_txt_slugs": [r["slug"] for r in misrouted_txt],
        "documents": results,
    }
    write_json(output_path, payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for auditing selectable-text layers across all unique benchpdf PDFs."""
    parser = argparse.ArgumentParser(description="Deterministic PDF selectable-text layer analyzer.")
    parser.add_argument("--inventory", type=Path, default=DEFAULT_INVENTORY_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_LAYER_AUDIT_PATH)
    args = parser.parse_args(argv)
    payload = audit_corpus_layers(args.inventory, args.output)
    print("=== PDF Selectable-Text Layer Audit ===")
    print(f"  Audited / Errors              : {payload['total_audited']} / {payload['error_count']}")
    print(f"  Verdict counts                : {payload['verdict_counts']}")
    print(f"  OCR-routed but digital text   : {payload['misrouted_digital_count']} -> {payload['misrouted_digital_slugs']}")
    print(f"  TXT-routed but non-digital    : {payload['misrouted_txt_count']} -> {payload['misrouted_txt_slugs']}")
    print(f"  Report                        : {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "DEFAULT_LAYER_AUDIT_PATH",
    "audit_corpus_layers",
    "audit_pdf_selectable_layers",
    "classify_layer_counts",
]
