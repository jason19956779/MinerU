"""Experiment F. Run one isolated PDF-to-Markdown condition with original page indices."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
from difflib import SequenceMatcher
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any

from docvortex.postprocess.document import model_json_to_middle_json
from docvortex.schema import ModelJson
from PIL.Image import Image

from mineru.backend.analysis.pdf.normalization import _normalize_pdf_model_list
from mineru.backend.analysis.pdf.pipeline import _close_analysis, _PDFAnalysis, _prepare_analysis
from mineru.backend.analysis.pdf.window import (
    _finish_pdf_window,
    _inference_options,
    _prepare_pdf_window,
    _prepare_window_result,
    _process_pdf_window,
    _ProcessingWindow,
)
from mineru.config import get_config
from mineru.model.runtime.execution import local_model_stage
from mineru.model.runtime.ownership import runtime_document_scope
from mineru.model.vlm.contracts import VlmPredictor
from mineru.model.vlm.runtime import shutdown_cached_models
from mineru.parser.base import ParseResult
from mineru.parser.page_range import parse_page_range

Record = dict[str, Any]


def _peak_bytes() -> int:
    import sys

    if sys.platform != "win32":
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    import ctypes

    class Counters(ctypes.Structure):
        _fields_ = [
            ("size", ctypes.c_uint32),
            ("faults", ctypes.c_uint32),
            ("peak", ctypes.c_size_t),
            ("rest", ctypes.c_size_t * 7),
        ]

    counters = Counters()
    counters.size = ctypes.sizeof(counters)
    if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1), ctypes.byref(counters), counters.size):
        raise ctypes.WinError()
    return counters.peak


def _inline(page: list[Record]) -> str | None:
    if len(page) != 1 or page[0].get("type") != "equation":
        return None
    value = (page[0].get("content") or "").strip()
    if not value.startswith(r"\[") or not value.endswith(r"\]"):
        return None
    body = value[2:-2].strip()
    return r"\(" + body + r"\)" if body and body != "[Non-Text]" else None


def _segment(state: _PDFAnalysis, index: int, layout: list[Record], blocks: list[Record]) -> list[Record]:
    from check_academic_pdf_segmentation import _extract, _ink
    from tools.replay_pdf_segmentation import plan

    decisions = []
    document = state.document
    for i in reversed(range(2, len(layout))):
        a, b, c = layout[i - 2 : i + 1]
        if c["type"] != "caption" or any(v["type"] not in {"image", "chart"} for v in [a, b]):
            continue
        boxes = [v["bbox"] for v in (a, b, c)]
        geometry = document.get_page_chars_with_geometry(index)
        source = _ink(geometry, document.page_size(index), boxes[2])
        proposal = plan({**source, "boxes": boxes})
        cut = proposal["cut"]
        decision = {"boxes": boxes, "reason": proposal["reason"], "cut": cut, "applied": False}
        decisions.append(decision)
        if cut is None:
            continue
        # Only retry an intact, still-unsplit plain caption. Never overwrite math or styled spans.
        matches = [
            j
            for j in range(2, len(blocks))
            if [v["bbox"] for v in blocks[j - 2 : j + 1]] == boxes
            and [v["type"] for v in blocks[j - 2 : j + 1]] == [v["type"] for v in (a, b, c)]
        ]
        if len(matches) != 1:
            continue
        j = matches[0]
        caption = blocks[j]
        spans = caption.get("content")
        if (
            not isinstance(spans, list)
            or not spans
            or any(s.get("type") != "text" or set(s) - {"content", "type"} for s in spans)
        ):
            continue
        parts = _extract(document, index, geometry, boxes, proposal["rows"], cut, [a, b])
        if len(parts) != 2 or any(not p["text"].strip() for p in parts):
            continue
        original = "".join(s["content"] for s in spans)
        if sorted("".join(original.split())) != sorted("".join("".join(p["text"].split()) for p in parts)):
            continue
        left, right = [
            {"type": "caption", "bbox": p["bbox"], "content": [{"type": "text", "content": p["text"]}]} for p in parts
        ]
        blocks[j - 1 : j + 1] = [left, blocks[j - 1], right]
        decision["applied"] = True
    return decisions


_LABEL = re.compile(r"\bFig(?:ure)?\.?\s+(\d+[a-z]?)\s*[:|.]\s+", re.I)


def _gutter(image: Image, boxes: list[list[float]]) -> float | None:
    import numpy as np

    a, b, c = boxes
    if not (
        0 <= b[0] - a[2] <= 0.06
        and abs(a[3] - b[3]) <= 0.025
        and 0 <= c[1] - max(a[3], b[3]) <= 0.03
        and abs(c[0] - a[0]) <= 0.04
        and abs(c[2] - b[2]) <= 0.04
    ):
        return None
    w, h = image.size
    mid = (a[2] + b[0]) / 2
    x0, x1 = round(c[0] * w), round(c[2] * w)
    with image.crop((x0, round(c[1] * h), x1, round(c[3] * h))) as crop, crop.convert("L") as gray:
        ink = np.flatnonzero((np.asarray(gray) < 185).any(axis=0)) + x0
    cuts = [
        float((left + right) / (2 * w))
        for left, right in zip(ink, ink[1:])
        if right - left - 1 >= 0.006 * w and abs((left + right) / (2 * w) - mid) <= 0.035
    ]
    return cuts[0] if len(cuts) == 1 else None


def _ocr_segment(predictor: VlmPredictor, image: Image, blocks: list[Record]) -> list[Record]:
    decisions = []
    for i in reversed(range(2, len(blocks))):
        a, b, c = blocks[i - 2 : i + 1]
        if c.get("type") != "caption" or any(v.get("type") not in {"image", "chart"} for v in (a, b)) or c.get("angle"):
            continue
        original = c.get("content") or ""
        labels = list(_LABEL.finditer(original))
        if len(labels) != 2 or original[: labels[0].start()].strip() or labels[0][1] == labels[1][1]:
            continue
        boxes = [v["bbox"] for v in (a, b, c)]
        cut = _gutter(image, boxes)
        decision = {"boxes": boxes, "cut": cut, "applied": False}
        decisions.append(decision)
        if cut is None:
            continue
        x, y, r, t = c["bbox"]
        targets = [[x, y, cut, t], [cut, y, r, t]]
        (parts,) = predictor.batch_extract_with_layout(
            [image], [[{"type": "caption", "bbox": box} for box in targets]], image_analysis=False
        )
        if len(parts) != 2 or any(p["type"] != "caption" or p["bbox"] != box for p, box in zip(parts, targets, strict=True)):
            continue
        texts = [(p.get("content") or "").strip() for p in parts]
        decision["crops"] = texts
        expected = [original[: labels[1].start()].strip(), original[labels[1].start() :].strip()]
        if all(
            _LABEL.match(text)
            and _LABEL.findall(text) == [label[1]]
            and SequenceMatcher(None, source, text, autojunk=False).ratio() >= 0.95
            for text, label, source in zip(texts, labels, expected, strict=True)
        ):
            # Keep the original transcription and use the second pass only to verify ownership.
            left, right = [{**c, "bbox": box, "content": text} for box, text in zip(targets, expected, strict=True)]
            blocks[i - 1 : i + 1] = [left, b, right]
            decision["applied"] = True
    return decisions


def _compact_panel_chart(image: Image, block: Record) -> bool:
    """Avoid decoding tiny side-by-side plots with several distinct vertical axes as one data series."""
    import numpy as np

    x0, y0, x1, y1 = block["bbox"]
    box = (x0 * image.width, y0 * image.height, x1 * image.width, y1 * image.height)
    width, height = box[2] - box[0], box[3] - box[1]
    if not (24 <= height <= 200 and width >= 3 * height):
        return False
    crop = np.asarray(image.crop(box).convert("L"))
    band = crop[len(crop) // 6 : 3 * len(crop) // 4]
    lines = np.flatnonzero((band < 215).mean(axis=0) >= 0.9)
    axes = [int(group[0]) for group in np.split(lines, np.flatnonzero(np.diff(lines) > 1) + 1) if 0 < len(group) <= 3]
    # Thin, evenly spaced spines distinguish a row of plots from isolated bars.
    for left, right in zip(axes, axes[1:]):
        step = right - left
        if step >= height * 0.5 and all(any(abs(x - left - n * step) <= step * 0.06 for x in axes) for n in (2, 3)):
            return True
    return False


def _dense_thumbnail(image: Image, block: Record) -> bool:
    """Keep a small text-heavy diagram as pixels when lettering is only a few pixels high."""
    import numpy as np

    x0, y0, x1, y1 = block["bbox"]
    box = (x0 * image.width, y0 * image.height, x1 * image.width, y1 * image.height)
    if not (96 <= box[2] - box[0] <= 320 and 96 <= box[3] - box[1] <= 240):
        return False
    crop = np.asarray(image.crop(box).convert("L"))
    transitions = np.diff(crop < 168, axis=1).mean(axis=1)
    return bool((crop > 235).mean() > 0.6 and (transitions > 0.09).mean() > 0.15)


def _candidate(
    state: _PDFAnalysis, data: bytes, window: _ProcessingWindow, trace: Record, *, image_analysis: bool = False
) -> list[list[Record]]:
    local, predictor = state.hybrid_model, state.predictor
    mode = state.parse_mode
    with local_model_stage(local.device):
        inputs = _prepare_pdf_window(
            data,
            state.document,
            window,
            page_count=state.document.page_count,
            effort="high",
            parse_mode=mode,
            hybrid_model=local,
        )
    try:
        rescue = _load_hybrid_layout_rescue()
        with local_model_stage(local.device):
            high_vlm_blocks, accepted_native_tables, rescued_records = rescue.rescue_borderline_text_blocks(
                document=state.document,
                page_idx=window.start,
                mode=mode,
                pil_image=inputs.images_pil_list[0],
                np_image_rgb=inputs.np_images[0],
                layout_model=local.layout_model,
                ocr_model=local.ocr_model,
                vl_blocks=inputs.vl_style_layout_blocks[0],
                high_vlm_blocks=inputs.high_vlm_blocks[0],
                accepted_native_tables=inputs.accepted_native_tables[0] if inputs.accepted_native_tables else [],
            )
        inputs.high_vlm_blocks[0] = high_vlm_blocks
        if inputs.accepted_native_tables:
            inputs.accepted_native_tables[0] = accepted_native_tables
        if rescued_records:
            trace["rescued_layout"] = rescued_records
            print(
                f"Rescued {len(rescued_records)} borderline text block(s) on page {window.start + 1} [{mode}]",
                flush=True,
            )
        options = _inference_options(inputs, "high", mode, image_analysis)
        options["image_analysis"] = image_analysis
        trace["layout"] = [{"type": b["type"], "bbox": b["bbox"]} for b in inputs.high_vlm_blocks[0]]
        # The extractor filters entire types. Never skip a larger sibling of the same type.
        for kind, guard in (("chart", _compact_panel_chart), ("image", _dense_thumbnail)):
            visuals = [b for b in trace["layout"] if b["type"] == kind]
            if image_analysis and visuals and all(guard(inputs.images_pil_list[0], b) for b in visuals):
                options["not_extract_list"] = [*options.get("not_extract_list", []), kind]
                trace.setdefault("preserved_visuals", []).extend(visuals)
                print(f"Preserving compact {kind} without generated data: {visuals}", flush=True)
        result = predictor.batch_extract_with_layout(**options)
        if mode == "ocr":
            trace["segmentation"] = _ocr_segment(predictor, inputs.images_pil_list[0], result[0])
        trace["visuals"] = [
            {k: b.get(k) for k in ("type", "bbox", "sub_type", "content")}
            for b in result[0]
            if b["type"] in {"image", "chart", "image_block"}
        ]
        result = _prepare_window_result(inputs, result, effort="high", parse_mode=mode)
        batch = inputs.inline_recognition
        if batch is not None and batch.crops:
            images = batch.images
            responses = predictor.batch_extract_with_layout(
                images, [[{"type": "equation", "bbox": [0.0, 0.0, 1.0, 1.0]}] for _ in images], image_analysis=False
            )
            inputs.inline_outputs = [_inline(page) for page in responses]
            trace["inline"] = inputs.inline_outputs
        with local_model_stage(local.device):
            pages = _finish_pdf_window(inputs, result, effort="high", parse_mode=mode, hybrid_model=local)
        if mode == "txt":
            trace["segmentation"] = _segment(state, window.start, trace["layout"], pages[0])
        return pages
    finally:
        inputs.close()


def _save(path: Path, value: Record) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8")


def _load_paragraph_resolvers() -> Any:
    """Load MinerU/tools/paragraph_resolvers.py explicitly without DocVortex/tools shadowing."""
    module_path = Path(__file__).resolve().parent / "paragraph_resolvers.py"
    spec = importlib.util.spec_from_file_location("_mineru_paragraph_resolvers", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load paragraph_resolvers from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_hybrid_layout_rescue() -> Any:
    """Load MinerU/tools/hybrid_layout_rescue.py explicitly without DocVortex/tools shadowing."""
    module_path = Path(__file__).resolve().parent / "hybrid_layout_rescue.py"
    spec = importlib.util.spec_from_file_location("_mineru_hybrid_layout_rescue", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load hybrid_layout_rescue from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("method", choices=["standard", "advanced", "candidate"])
    parser.add_argument("mode", choices=["txt", "ocr", "auto"])
    parser.add_argument("pages", nargs="*", type=int)
    parser.add_argument("--enable-image-analysis", action="store_true", help="Generate descriptions and chart data")
    parser.add_argument("--webui-range", help="Run the local WebUI candidate and emit only its self-contained MiddleJson")
    parser.add_argument(
        "--paragraph-resolver",
        choices=["hybrid", "baseline", "sat-onnx", "sat-onnx-only", "encoder-onnx", "encoder-onnx-only"],
        default="hybrid",
        help="Paragraph continuation policy for candidate (Hybrid) mode",
    )
    parser.add_argument(
        "--paragraph-model-dir",
        type=Path,
        default=None,
        help="Optional local ONNX model directory for sat-onnx / encoder-onnx resolvers",
    )
    args = parser.parse_args()
    webui = args.webui_range is not None
    indices = [p - 1 for p in args.pages]
    if webui and (indices or args.method != "candidate"):
        parser.error("--webui-range requires candidate without positional pages")
    if not webui and (not indices or indices != sorted(set(indices)) or min(indices) < 0):
        parser.error("Expected increasing one-based page numbers")
    config = get_config().model.vlm
    if config.server_url:
        raise ValueError("Local VLM required")
    out = args.output
    out.mkdir(parents=True)
    started = perf_counter()
    data = args.pdf.read_bytes()
    effort = "xhigh" if args.method == "advanced" else "high"
    trace = {
        "sha256": hashlib.sha256(data).hexdigest(),
        "pages": args.pages,
        "method": args.method,
        "image_analysis": args.enable_image_analysis and args.method != "standard",
        "mode": args.mode,
        "engine": config.engine,
        "versions": {name: version(name) for name in ("mineru", "docvortex", "mineru-vl-utils")},
        "windows": [],
    }
    pages = []
    page_containers: dict[int, list[list[float]]] | None = None
    try:
        with runtime_document_scope():
            state = _PDFAnalysis()
            try:
                _prepare_analysis(state, data, effort, args.mode, config)
                if webui:
                    indices = parse_page_range(args.webui_range, state.document.page_count)
                trace["mode"] = state.parse_mode
                if max(indices) >= state.document.page_count:
                    raise ValueError("Page outside document")
                for i, idx in enumerate(indices):
                    window = _ProcessingWindow(i, len(indices), idx, idx)
                    row = {"page": idx + 1}
                    print("Starting", idx + 1, flush=True)
                    start = perf_counter()
                    if args.method == "candidate":
                        result = _candidate(state, data, window, row, image_analysis=args.enable_image_analysis)
                    else:
                        result = _process_pdf_window(
                            data,
                            state.document,
                            window,
                            page_count=state.document.page_count,
                            effort=effort,
                            parse_mode=state.parse_mode,
                            image_analysis=args.enable_image_analysis,
                            hybrid_model=state.hybrid_model,
                            vlm_predictor=state.predictor,
                        )
                    (page,) = result
                    pages.append(page)
                    row["seconds"] = perf_counter() - start
                    if not webui:
                        trace["windows"].append(row)
                        _save(out / "trace.json", trace)
                _normalize_pdf_model_list(pages)
                model = ModelJson(
                    pages=pages,
                    page_index_map=[] if webui and len(indices) == state.document.page_count else indices,
                    metadata={"file_suffix": "pdf", "producer": {"name": "mineru", "version": version("mineru")}},
                )
                if args.method == "candidate" and args.paragraph_resolver != "baseline" and state.parse_mode == "txt":
                    from tools.replay_pdf_stage1b import extract_shaded_container_rects

                    page_containers = extract_shaded_container_rects(state.document, model.resolved_page_indices)
            finally:
                _close_analysis(state)
        if not webui:
            _save(out / "model.json", model.to_dict())
        if args.method == "candidate":
            from tools.replay_pdf_integrated import project

            resolvers = _load_paragraph_resolvers()
            resolver_mode, continuation_resolver = resolvers.build_resolver(
                args.paragraph_resolver,
                model_dir=args.paragraph_model_dir,
            )
            middle, trace["projection"] = project(
                model,
                continuation_resolver=continuation_resolver,
                resolver_mode=resolver_mode,
                page_containers=page_containers,
            )
            para_report = trace["projection"].get("paragraph_links", {})
            print(
                f"Paragraph linking [{args.paragraph_resolver}]: "
                f"candidates={len(para_report.get('candidates', []))} "
                f"rescued={len(para_report.get('rescued', []))} "
                f"decisions={len(para_report.get('decisions', []))}",
                flush=True,
            )
        else:
            middle = model_json_to_middle_json(model)
        if webui:
            from mineru.integrations.docvortex import build_metadata

            middle.extensions.update(build_metadata(effort=effort, parse_mode=trace["mode"]))
            middle.extensions["mineru_experiment"] = {"pipeline": "hybrid-f"}
            _save(out / "middle.json", middle.to_dict())
            return
        markdown = ParseResult(middle).markdown()
        trace["seconds"] = perf_counter() - started
        _save(out / "middle.json", middle.to_dict())
        (out / "markdown.md").write_text(markdown, encoding="utf8")
        trace["peak_working_set_bytes"] = _peak_bytes()
        _save(out / "trace.json", trace)
    finally:
        shutdown_cached_models()


if __name__ == "__main__":
    main()
