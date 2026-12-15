"""Offline recognition replay on fixed page rectangles. Keep annotations and outputs private."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import uuid4

import numpy as np
from docvortex.document.pdf import PDFDocument
from PIL.Image import Image

from mineru.backend.analysis.pdf.text.content import _fill_native_pdf_text_spans
from mineru.backend.analysis.pdf.text.models import _AnalyzeSpan
from mineru.config import get_config
from mineru.model.runtime.execution import acquire_document, local_model_stage, release_document
from mineru.model.runtime.hybrid import HybridLocalModelContextSingleton
from mineru.model.runtime.memory import clean_memory
from mineru.model.runtime.ownership import runtime_document_scope
from mineru.model.vlm.client import get_vlm_predictor
from mineru.model.vlm.runtime import shutdown_cached_models

Record = dict[str, Any]


def _prepare(spec: Record, scale: float, stack: ExitStack, output: Path) -> tuple[list[Record], list[Image]]:
    entries = []
    crops = []
    for source in spec["documents"]:
        (pdf,) = Path.cwd().glob(source["pattern"])
        data = pdf.read_bytes()
        if hashlib.sha256(data).hexdigest() != source["sha256"]:
            raise ValueError(f"Source digest mismatch for {pdf.name}")
        with PDFDocument(data) as doc:
            idx = source["page"] - 1
            if not 0 <= idx < doc.page_count:
                raise ValueError("Page outside document")
            page = doc[idx]
            geometry = page.get_chars_with_geometry()
            with doc.render_page(idx, scale=scale).pil_image as image:
                for name, kind, box, reference in source["regions"]:
                    if kind not in {"text", "display", "inline"} or not reference or not name.replace("-", "").isalnum():
                        raise ValueError(f"Invalid region {name}")
                    norm = [x / n for x, n in zip(box, source["size"] * 2, strict=True)]
                    if not (0 <= norm[0] < norm[2] <= 1 and 0 <= norm[1] < norm[3] <= 1):
                        raise ValueError(f"Invalid box for {name}")
                    pixels = tuple(round(x * n) for x, n in zip(norm, image.size * 2, strict=True))
                    crop = image.crop(pixels)
                    stack.callback(crop.close)
                    if min(crop.size) < 1:
                        raise ValueError(f"Empty crop for {name}")
                    crops.append(crop)
                    crop.save(output / f"{len(entries):03d}-{name}.png")
                    points = tuple(x * s / n for x, s, n in zip(pixels, page.size * 2, image.size * 2, strict=True))
                    start = perf_counter()
                    spans = _fill_native_pdf_text_spans(
                        page, [_AnalyzeSpan("text", points)], image, scale, page.size, page_text_geometry=geometry
                    )
                    if len(spans) > 1:
                        raise ValueError("Unexpected native span count")
                    entries.append(
                        {
                            "name": name,
                            "kind": kind,
                            "page": idx + 1,
                            "source": source["sha256"],
                            "pixels": pixels,
                            "page_size": image.size,
                            "reference": reference,
                            "native": spans[0].content if spans else "",
                            "native_needs_ocr": not spans or spans[0].image is not None,
                            "native_seconds": perf_counter() - start,
                        }
                    )
    if not entries or len({e["name"] for e in entries}) != len(entries):
        raise ValueError("Expected unique, nonempty regions")
    return entries, crops


def _infer(entries: list[Record], crops: list[Image]) -> Record:
    config = get_config().model.vlm
    if config.server_url:
        raise ValueError("A local VLM is required")
    math_ids = [i for i, e in enumerate(entries) if e["kind"] != "text"]
    timings = {}
    with runtime_document_scope(), ExitStack() as stack:
        local = HybridLocalModelContextSingleton().get_model()
        acquire_document(local.device)
        stack.callback(release_document, local.device, clean_memory)
        with local_model_stage(local.device):
            ocr = local.ocr_model
            arrays = [np.asarray(im.convert("RGB")) for im in crops]
            start = perf_counter()
            results = ocr.ocr([a[:, :, ::-1].copy() for a in arrays], det=False, tqdm_enable=True)[0]
            timings["ocr"] = perf_counter() - start
            for entry, (text, confidence) in zip(entries, results, strict=True):
                entry.update(ocr=text, ocr_confidence=float(confidence))
            if math_ids:
                model = local.mfr_model
                inputs = [
                    [{"label": entries[i]["kind"] + "_formula", "bbox": [0, 0, *crops[i].size], "score": 1.0}] for i in math_ids
                ]
                start = perf_counter()
                predictions = model.batch_predict(inputs, [arrays[i] for i in math_ids], interline_enable=True)
                timings["mfr"] = perf_counter() - start
                for i, source, prediction in zip(math_ids, inputs, predictions, strict=True):
                    (item,) = prediction
                    if item["bbox"] != source[0]["bbox"] or item["label"] != entries[i]["kind"] + "_formula":
                        raise ValueError("Formula response identity mismatch")
                    entries[i]["mfr"] = item["latex"]
        predictor, backend = get_vlm_predictor(config)
        start = perf_counter()
        texts = predictor.batch_recognize_text(crops)
        timings["vlm_text"] = perf_counter() - start
        for entry, value in zip(entries, texts, strict=True):
            if isinstance(value, Exception):
                raise value
            entry["vlm_text"] = value or ""
        if math_ids:
            start = perf_counter()
            formulas = predictor.batch_extract_with_layout(
                [crops[i] for i in math_ids],
                [[{"type": "equation", "bbox": [0.0, 0.0, 1.0, 1.0]}] for _ in math_ids],
                image_analysis=False,
            )
            timings["vlm_equation"] = perf_counter() - start
            for i, blocks in zip(math_ids, formulas, strict=True):
                (block,) = blocks
                if block["type"] != "equation":
                    raise ValueError(f"Unexpected equation response for {entries[i]['name']}")
                entries[i]["vlm_equation"] = block.get("content") or ""
    return {"batch_seconds": timings, "vlm_backend": backend}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("--scale", type=float, default=200 / 72)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.scale) or args.scale <= 0:
        parser.error("Expected a positive finite scale")
    output = Path("experiment") / f"recognition-{uuid4().hex}"
    output.mkdir(parents=True)
    print(output.resolve(), flush=True)
    spec = json.loads(args.annotations.read_bytes())
    with ExitStack() as stack:
        entries, crops = _prepare(spec, args.scale, stack, output)
        report = {
            "scale": args.scale,
            "regions": entries,
            "versions": {n: version(n) for n in ("mineru", "docvortex", "mineru-vl-utils")},
        }
        (output / "preview.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        if args.preview:
            return
        try:
            report.update(_infer(entries, crops))
        finally:
            shutdown_cached_models()
        (output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
        print(len(entries), "regions", report["batch_seconds"])


if __name__ == "__main__":
    main()
