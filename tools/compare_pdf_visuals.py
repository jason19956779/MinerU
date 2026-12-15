"""Offline visual layout x extraction replay. Run from the MinerU checkout as a module."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from copy import deepcopy
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from types import FrameType
from typing import Any
from uuid import uuid4

from PIL.Image import Image

from mineru.backend.analysis.pdf.constants import NOT_EXTRACT_TYPES
from mineru.backend.analysis.pdf.pipeline import _close_analysis, _PDFAnalysis, _prepare_analysis
from mineru.backend.analysis.pdf.window import _prepare_pdf_window, _ProcessingWindow
from mineru.config import get_config
from mineru.model.runtime.execution import local_model_stage
from mineru.model.runtime.ownership import runtime_document_scope
from mineru.model.vlm.contracts import VlmPredictor
from mineru.model.vlm.runtime import shutdown_cached_models

Record = dict[str, Any]
VISUAL = {"image", "chart", "image_block"}


def _regions(blocks: list[Record]) -> list[Record]:
    return [{"type": b["type"], "bbox": list(b["bbox"]), "angle": b.get("angle") or 0} for b in blocks if b["type"] in VISUAL]


def _extract(predictor: VlmPredictor, images: list[Image], regions: list[Record], enabled: bool) -> Record:
    """Observe the synchronous client boundary without changing engine behavior."""
    trace: Record = {}

    def capture(frame: FrameType, event: str, value: object) -> None:
        if event != "return" or frame.f_code.co_name != "batch_extract_with_layout" or value is None:
            return
        data = frame.f_locals
        if "all_indices" in data:
            trace["requests"] = [
                {"region": idx, "raw": out.text, "prompt": prompt}
                for (_, idx), out, prompt in zip(data["all_indices"], data.get("outputs", []), data["all_prompts"], strict=True)
            ]

    previous = sys.getprofile()
    start = perf_counter()
    sys.setprofile(capture)
    try:
        (result,) = predictor.batch_extract_with_layout(images, [deepcopy(regions)], image_analysis=enabled)
    finally:
        sys.setprofile(previous)
    if "requests" not in trace or (not enabled and trace["requests"]):
        raise RuntimeError("Unexpected visual inference trace. Check the installed client and engine.")
    trace.update(
        seconds=perf_counter() - start, blocks=[{k: b.get(k) for k in ("type", "bbox", "sub_type", "content")} for b in result]
    )
    return trace


def _page(state: _PDFAnalysis, data: bytes, number: int, output: Path, probe_groups: bool) -> None:
    if state.document is None or state.hybrid_model is None or state.predictor is None:
        raise RuntimeError("PDF analysis was not initialized")
    idx = number - 1
    if not 0 <= idx < state.document.page_count:
        raise ValueError(f"Invalid page {number}")
    start = perf_counter()
    with local_model_stage(state.hybrid_model.device):
        window = _prepare_pdf_window(
            data,
            state.document,
            _ProcessingWindow(0, 1, idx, idx),
            page_count=state.document.page_count,
            effort="high",
            parse_mode="txt",
            hybrid_model=state.hybrid_model,
        )
    try:
        images = window.images_pil_list
        local = _regions(window.high_vlm_blocks[0])
        prepared = perf_counter()
        skip = sorted(
            set(NOT_EXTRACT_TYPES) | {"table", "equation", "code", "algorithm", "formula_number", "index", "list_item"}
        )
        (detected,) = state.predictor.batch_two_step_extract(images, not_extract_list=skip, image_analysis=False)
        vlm = _regions(detected)
        record = {
            "page": number,
            "size": images[0].size,
            "backend": getattr(state.predictor, "backend", type(state.predictor).__name__),
            "prepare_seconds": prepared - start,
            "vlm_layout_seconds": perf_counter() - prepared,
            "layouts": {"local": local, "vlm": vlm},
            "runs": {},
        }
        if probe_groups and any(b["type"] == "image_block" for b in vlm):
            record["layouts"]["children"] = [b for b in vlm if b["type"] != "image_block"]
            record["layouts"]["whole"] = [{**b, "type": "image"} for b in vlm if b["type"] == "image_block"]
        print(number, record["layouts"], flush=True)
        for enabled in (False, True):
            for name, regions in record["layouts"].items():
                key = f"{name}-{'on' if enabled else 'off'}"
                run = _extract(state.predictor, images, regions, enabled)
                record["runs"][key] = run
                print(number, key, len(run["requests"]), [len(b["content"] or "") for b in run["blocks"]], flush=True)
        with (output / f"page-{number}.json").open("x", encoding="utf8") as stream:
            json.dump(record, stream, indent=2, allow_nan=False)
    finally:
        window.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--pages", nargs="+", type=int, required=True)
    parser.add_argument("--probe-groups", action="store_true", help="Also extract standalone VLM children and whole groups")
    args = parser.parse_args()
    if len(set(args.pages)) != len(args.pages) or min(args.pages) < 1:
        parser.error("Use unique one-based page numbers")
    config = get_config().model.vlm
    if config.server_url:
        raise ValueError("This experiment requires a local VLM")
    data = args.pdf.read_bytes()
    output = Path("experiment") / f"visuals-{uuid4().hex}"
    output.mkdir(parents=True)
    print(output.resolve(), flush=True)
    manifest = {
        "source": hashlib.sha256(data).hexdigest(),
        "pages": args.pages,
        "engine": config.engine,
        "probe_groups": args.probe_groups,
        "versions": {name: version(name) for name in ("mineru", "docvortex", "mineru-vl-utils")},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    try:
        with runtime_document_scope():
            state = _PDFAnalysis()
            try:
                _prepare_analysis(state, data, "high", "txt", config)
                for number in args.pages:
                    _page(state, data, number, output, args.probe_groups)
            finally:
                _close_analysis(state)
    finally:
        shutdown_cached_models()


if __name__ == "__main__":
    main()
