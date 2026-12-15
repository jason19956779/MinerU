"""Warm-model batch ModelJson capture script for experimental Hybrid mode."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DOCVORTEX_ROOT = _REPO_ROOT.parent / "DocVortex"


def _load_compare_pdf_pipeline() -> Any:
    """Load MinerU/tools/compare_pdf_pipeline.py explicitly without DocVortex/tools shadowing."""
    docvortex_str = str(_DOCVORTEX_ROOT)
    if _DOCVORTEX_ROOT.is_dir() and docvortex_str not in sys.path:
        sys.path.append(docvortex_str)
    module_path = Path(__file__).resolve().parent / "compare_pdf_pipeline.py"
    spec = importlib.util.spec_from_file_location("_mineru_compare_pdf_pipeline", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load compare_pdf_pipeline from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _slug_for_pdf(pdf_path: Path, digest: str) -> str:
    """Generate a stable, short ASCII directory slug for a PDF."""
    doc_match = re.match(r"^\[?(DOC-\d+)\]?", pdf_path.stem, re.IGNORECASE)
    if doc_match:
        return doc_match.group(1).lower()
    cleaned = re.sub(r"[^A-Za-z0-9]+", "-", pdf_path.stem.lower()).strip("-")
    prefix = cleaned[:40].rstrip("-") or "doc"
    return f"{prefix}-{digest[:8]}"


def _resolve_targets(
    input_dir: Path,
    manifest_path: Path | None,
    max_pages: int,
) -> list[tuple[Path, list[int] | None]]:
    """Resolve (pdf_path, 1-based page list or None) pairs from manifest or directory scan."""
    if manifest_path is not None:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError(f"Expected JSON object mapping filename -> page list in {manifest_path}")
        targets: list[tuple[Path, list[int] | None]] = []
        for filename, pages in manifest.items():
            pdf_path = input_dir / filename
            if not pdf_path.is_file():
                raise FileNotFoundError(f"Manifest entry missing PDF: {pdf_path}")
            if not isinstance(pages, list) or not pages or not all(isinstance(p, int) and p >= 1 for p in pages):
                raise ValueError(f"Invalid 1-based page list for {filename}: {pages!r}")
            targets.append((pdf_path, list(pages)))
        return targets

    return [(pdf_path, list(range(1, max_pages + 1))) for pdf_path in sorted(input_dir.glob("*.pdf"))]


def capture_corpus(
    input_dir: Path,
    output_dir: Path,
    *,
    manifest_path: Path | None = None,
    max_pages: int = 8,
    mode: str = "auto",
    skip_existing: bool = False,
    enable_image_analysis: bool = False,
) -> list[dict[str, Any]]:
    """Capture Hybrid (candidate) ModelJson captures reusing warm local ONNX + VLM models."""
    from docvortex.schema import ModelJson

    from mineru.backend.analysis.pdf.normalization import _normalize_pdf_model_list
    from mineru.backend.analysis.pdf.pipeline import _close_analysis, _PDFAnalysis, _prepare_analysis
    from mineru.backend.analysis.pdf.window import _ProcessingWindow
    from mineru.config import get_config
    from mineru.model.runtime.ownership import runtime_document_scope
    from mineru.model.vlm.runtime import shutdown_cached_models

    compare_mod = _load_compare_pdf_pipeline()
    config = get_config().model.vlm
    if config.server_url:
        raise ValueError("Local VLM required (model.vlm.server_url must be empty)")

    targets = _resolve_targets(input_dir, manifest_path, max_pages)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary: list[dict[str, Any]] = []
    mineru_ver = version("mineru")

    try:
        for idx, (pdf_path, requested_pages) in enumerate(targets, start=1):
            data = pdf_path.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            slug = _slug_for_pdf(pdf_path, digest)
            out_folder = output_dir / slug
            model_file = out_folder / "model.json"
            meta_file = out_folder / "capture_meta.json"

            if skip_existing and model_file.is_file():
                meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.is_file() else {"slug": slug}
                print(f"[{idx}/{len(targets)}] {slug}: skipped (existing)", flush=True)
                summary.append(meta)
                continue

            out_folder.mkdir(parents=True, exist_ok=True)
            started = perf_counter()
            meta_record: dict[str, Any] = {
                "slug": slug,
                "source_pdf": pdf_path.name,
                "sha256": digest,
                "requested_pages": requested_pages,
                "resolved_mode": None,
                "seconds": 0.0,
                "error": None,
            }
            try:
                with runtime_document_scope():
                    state = _PDFAnalysis()
                    try:
                        _prepare_analysis(state, data, "high", mode, config)
                        assert state.document is not None
                        page_count = state.document.page_count
                        meta_record["resolved_mode"] = state.parse_mode
                        indices = [p - 1 for p in (requested_pages or range(1, page_count + 1)) if p <= page_count]
                        if not indices:
                            raise ValueError(f"No valid pages in {requested_pages} for page_count={page_count}")
                        meta_record["pages"] = [i + 1 for i in indices]
                        pages: list[list[dict[str, Any]]] = []
                        for pos, page_idx in enumerate(indices):
                            window = _ProcessingWindow(pos, len(indices), page_idx, page_idx)
                            trace_row: dict[str, Any] = {"page": page_idx + 1}
                            (page_blocks,) = compare_mod._candidate(
                                state,
                                data,
                                window,
                                trace_row,
                                image_analysis=enable_image_analysis,
                            )
                            pages.append(page_blocks)
                        _normalize_pdf_model_list(pages)
                        model = ModelJson(
                            pages=pages,
                            page_index_map=[] if len(indices) == page_count and indices == list(range(page_count)) else indices,
                            metadata={"file_suffix": "pdf", "producer": {"name": "mineru", "version": mineru_ver}},
                        )
                    finally:
                        _close_analysis(state)
                model_file.write_text(json.dumps(model.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
                meta_record["seconds"] = round(perf_counter() - started, 3)
                meta_file.write_text(json.dumps(meta_record, ensure_ascii=False, indent=2), encoding="utf-8")
                print(
                    f"[{idx}/{len(targets)}] {slug}: {len(indices)} pages, mode={meta_record['resolved_mode']}, "
                    f"{meta_record['seconds']:.1f}s",
                    flush=True,
                )
            except Exception as exc:
                meta_record["seconds"] = round(perf_counter() - started, 3)
                meta_record["error"] = f"{type(exc).__name__}: {exc}"
                meta_file.write_text(json.dumps(meta_record, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"[{idx}/{len(targets)}] {slug}: ERROR {meta_record['error']}", flush=True)
            summary.append(meta_record)
    finally:
        shutdown_cached_models()

    (output_dir / "capture_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path, help="Directory containing source PDFs")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for ModelJson captures")
    parser.add_argument("--manifest", type=Path, default=None, help="JSON mapping filename -> 1-based page list")
    parser.add_argument("--max-pages", type=int, default=8, help="Max pages per PDF when --manifest is omitted")
    parser.add_argument("--mode", choices=["auto", "txt", "ocr"], default="auto")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--enable-image-analysis", action="store_true")
    args = parser.parse_args()

    capture_corpus(
        args.input_dir,
        args.output_dir,
        manifest_path=args.manifest,
        max_pages=args.max_pages,
        mode=args.mode,
        skip_existing=args.skip_existing,
        enable_image_analysis=args.enable_image_analysis,
    )


if __name__ == "__main__":
    main()
