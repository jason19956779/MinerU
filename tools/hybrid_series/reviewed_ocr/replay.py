"""Replay the production fast OCR router on frozen development block geometry."""

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from docvortex.content.text import merge_text_line_contents
from docvortex.document.pdf import PDFDocument


from mineru.backend.analysis.pdf.dual_tier_ocr import _FAST_OCR_ELIGIBLE_TYPES, apply_fast_ocr_priority
from mineru.backend.analysis.pdf.ocr import _normalize_batch_ocr_det_boxes
from mineru.model.ocr.pp_ocr_v6_onnx import PPOCRv6ONNX
from mineru.model.registry import MINERU_4_MODELS_ONNX
from tools.hybrid_series.common import (
    collect_provenance,
    create_run_dir,
    find_existing_captures,
    load_corpus_splits,
    read_json,
    select_split_records,
    sha256_file,
    write_json,
)


class ObservedOCR:
    """Retain recognition results for rejected crops as well as accepted ones."""

    def __init__(self, engine: PPOCRv6ONNX):
        self.engine = engine
        self.text_detector = self
        self.sizes: list[int] = []
        self.lines: list[tuple[str, float]] = []

    def batch_predict(self, crops: list[np.ndarray], *, max_batch_size: int, tqdm_enable: bool) -> list:
        detections = self.engine.text_detector.batch_predict(crops, max_batch_size=max_batch_size, tqdm_enable=tqdm_enable)
        self.sizes = [len(_normalize_batch_ocr_det_boxes(boxes, [])) for boxes, _ in detections]
        return detections

    def ocr(self, crops: list[np.ndarray], *, det: bool, tqdm_enable: bool) -> list:
        output = self.engine.ocr(crops, det=det, tqdm_enable=tqdm_enable)
        self.lines = output[0] or []
        return output


def plain(content: Any) -> str:
    if isinstance(content, list):
        content = "".join(span.get("content") or "" for span in content)
    return " ".join((content or "").split())


def main() -> None:
    os.environ["MINERU_DUAL_TIER_OCR"] = "1"
    os.environ["MINERU_DUAL_TIER_OCR_MIN_CONF"] = "0.95"
    out = create_run_dir(Path("benchmark/work/N07_reviewed_ocr"), tag="dev_ocr")
    print(out, flush=True)
    det = MINERU_4_MODELS_ONNX.ocr_det.local_path()
    rec = MINERU_4_MODELS_ONNX.ocr_rec.local_path()
    engine = PPOCRv6ONNX(str(det), str(rec))
    provenance = collect_provenance()
    provenance.update(
        det=sha256_file(det),
        rec=sha256_file(rec),
        dpi=200,
        detector_providers=engine.text_detector.session.get_providers(),
        recognizer_providers=engine.text_recognizer.session.get_providers(),
        router=sha256_file(Path("mineru/backend/analysis/pdf/dual_tier_ocr.py")),
    )
    write_json(out / "provenance.json", provenance)
    captures = find_existing_captures()
    documents, rows = [], []
    for source in select_split_records(load_corpus_splits(), "dev"):
        digest = source["sha256"]
        capture = captures[digest]
        if capture["error"] or capture["resolved_mode"] not in ("ocr", "txt"):
            raise ValueError(f"Invalid capture for {digest}")
        if capture["resolved_mode"] != "ocr":
            continue
        path = Path(source["path"])
        model_path = Path(capture["model_json_path"])
        model = read_json(model_path)
        indices = model["page_index_map"] or [p - 1 for p in capture["pages"]]
        if sha256_file(path) != digest or not indices:
            raise ValueError(f"Missing pages or changed source {digest}")
        documents.append(
            {
                "sha256": digest,
                "slug": source["slug"],
                "source": str(path),
                "pages": indices,
                "capture_sha256": sha256_file(model_path),
            }
        )
        doc = PDFDocument(path.read_bytes())
        try:
            for page, blocks in zip(indices, model["pages"], strict=True):
                inputs = [
                    {"type": b["type"], "bbox": b["bbox"], "index": i}
                    for i, b in enumerate(blocks)
                    if b["type"] in _FAST_OCR_ELIGIBLE_TYPES and not b.get("angle")
                ]
                observed = ObservedOCR(engine)
                with doc.render_page(page, scale=200 / 72).pil_image as image:
                    _, accepted, _, _ = apply_fast_ocr_priority(
                        [inputs], [[]], [np.asarray(image)], SimpleNamespace(ocr_model=observed)
                    )
                if sum(observed.sizes) != len(observed.lines):
                    raise ValueError(f"Unaligned recognition on {digest} page {page + 1}")
                chosen = {b["index"]: b["content"] for b in accepted[0]}
                start = 0
                for item, size in zip(inputs, observed.sizes, strict=True):
                    lines = observed.lines[start : start + size]
                    start += size
                    texts = [t.strip() for t, _ in lines]
                    fast = merge_text_line_contents(texts) if texts and all(texts) else ""
                    index = item["index"]
                    if index in chosen and fast != chosen[index]:
                        raise ValueError("Recognition and accepted block disagree")
                    rows.append(
                        {
                            "sha256": digest,
                            "page": page + 1,
                            "index": index,
                            "bbox": item["bbox"],
                            "type": item["type"],
                            "vlm": plain(blocks[index].get("content")),
                            "fast": fast,
                            "accepted": index in chosen,
                            "lines": texts,
                            "confidence": [float(c) for _, c in lines],
                        }
                    )
        finally:
            doc.close()
        print(source["slug"], len(indices), len(rows), flush=True)
    if not rows:
        raise ValueError("Empty development replay")
    write_json(out / "replay.json", {"documents": documents, "rows": rows})


if __name__ == "__main__":
    main()
