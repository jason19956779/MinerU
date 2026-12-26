"""Check whether OCR reads small first-line footnote markers on shorter crops."""

import math
import sys
from pathlib import Path

import numpy as np
from docvortex.document.pdf import PDFDocument
from PIL import Image

from mineru.backend.analysis.pdf.dual_tier_ocr import (
    _normalize_batch_ocr_det_boxes,
    _sort_boxes_by_visual_rows,
    crop_img,
    get_rotate_crop_image_for_text_rec,
    rgb_to_bgr,
)
from mineru.config import get_config
from mineru.model.ocr.pp_ocr_v6_onnx import PPOCRv6ONNX
from mineru.model.registry import MINERU_4_MODELS_ONNX
from mineru.model.vlm.client import get_vlm_predictor
from tools.hybrid_series.common import BENCHPDF_DIR, read_json, sha256_file


def main() -> None:
    if get_config().model.vlm.server_url:
        raise ValueError("Requires local inference")
    reader, _ = get_vlm_predictor()
    replay = read_json(Path(sys.argv[1]))
    docs = {d["sha256"]: (BENCHPDF_DIR / Path((d["source"]).replace(chr(92), "/")).name) for d in replay["documents"]}
    engine = PPOCRv6ONNX(str(MINERU_4_MODELS_ONNX.ocr_det.local_path()), str(MINERU_4_MODELS_ONNX.ocr_rec.local_path()))
    for r in replay["rows"]:
        if r["type"] != "page_footnote" or not r["fast"].startswith("'"):
            continue
        path = docs[r["sha256"]]
        if sha256_file(path) != r["sha256"]:
            raise ValueError("Changed source")
        d = PDFDocument(path.read_bytes())
        try:
            with d.render_page(r["page"] - 1, scale=200 / 72).pil_image as im:
                w, h = im.size
                x, y, u, v = r["bbox"]
                crop, _ = crop_img(
                    {"bbox": [math.floor(x * w), math.floor(y * h), math.ceil(u * w), math.ceil(v * h)]},
                    np.asarray(im),
                    crop_paste_x=50,
                    crop_paste_y=50,
                )
                bgr = rgb_to_bgr(crop)
        finally:
            d.close()
        det, _ = engine.text_detector.batch_predict([bgr], max_batch_size=1, tqdm_enable=False)[0]
        box = _sort_boxes_by_visual_rows(_normalize_batch_ocr_det_boxes(det, []))[0]
        line = get_rotate_crop_image_for_text_rec(bgr, box)
        h, w = line.shape[:2]
        ink = line[:, :h].mean(axis=2) < 155
        start = np.flatnonzero(ink.any(axis=0))[0]
        clear = np.flatnonzero(~ink[:, start:].any(axis=0))
        stop = start + clear[0] if clear.size else h
        ys = np.flatnonzero(ink[:, start:stop].any(axis=1))
        glyph = line[ys[0] : ys[-1] + 1, start:stop]
        print(
            "bbox",
            start,
            stop,
            ys[0],
            ys[-1],
            "prefix",
            ["".join("#" if v else "." for v in row) for row in ink[:, start:stop]] if r["fast"].startswith("'") else "",
        )
        variants = [
            np.pad(glyph, ((i, i), (i, i), (0, 0)), constant_values=255) for i in (3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14)
        ]
        rec = engine.ocr(variants, det=False, tqdm_enable=False)[0]
        print(r["sha256"][:5], r["page"], r["index"], r["fast"][:10], h, w, [(t[:8], round(c, 3)) for t, c in rec], flush=True)
        crops = [
            Image.fromarray(np.pad(rgb_to_bgr(line[:, : n * h]), ((m, m), (m, m), (0, 0)), constant_values=255))
            for n in (5, 12, 50)
            for m in (h // 4, h // 2, h)
        ]
        print("VLM", reader.batch_recognize_text(crops), flush=True)
        for im in crops:
            im.close()


if __name__ == "__main__":
    main()
