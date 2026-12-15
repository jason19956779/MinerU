"""Compare native recovery and VLM table recognition on identical PDF regions."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from docvortex.analyzers.pdf import prepare_table_page, recover_table_region
from docvortex.document.pdf import PDFDocument

from mineru.config import get_config
from mineru.model.runtime.ownership import runtime_document_scope
from mineru.model.vlm.client import get_vlm_predictor
from mineru.model.vlm.runtime import shutdown_cached_models


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("--native-only", action="store_true")
    args = parser.parse_args()
    spec = json.loads(args.annotations.read_bytes())
    data = args.pdf.read_bytes()
    if hashlib.sha256(data).hexdigest() != spec["sha256"] or not spec["tables"]:
        raise ValueError("Incorrect source PDF or no annotated tables")
    output = Path("experiment") / f"table-recognition-{uuid4().hex}"
    output.mkdir(parents=True)
    print(output.resolve(), flush=True)
    config = get_config().model.vlm
    if config.server_url and not args.native_only:
        raise ValueError("Expected a local VLM")
    try:
        with runtime_document_scope(), PDFDocument(data) as doc:
            predictor = None
            if not args.native_only:
                predictor, backend = get_vlm_predictor(config)
            for pos, table in enumerate(spec["tables"]):
                idx = table["page"] - 1
                x, y, r, b = table["bbox"]
                if not (0 <= idx < doc.page_count and 0 <= x < r <= 1 and 0 <= y < b <= 1):
                    raise ValueError("Invalid table region")
                with doc.render_page(idx, scale=200 / 72).pil_image as image:
                    pixels = tuple(round(n * t) for n, t in zip(image.size * 2, table["bbox"], strict=True))
                    points = tuple(px * n / t for px, n, t in zip(pixels, doc.page_size(idx) * 2, image.size * 2, strict=True))
                    start = perf_counter()
                    native = recover_table_region(prepare_table_page(doc[idx]), points, angle=0)
                    result = {
                        **table,
                        "source": spec["sha256"],
                        "native": native.html if native else None,
                        "native_seconds": perf_counter() - start,
                        "pixels": pixels,
                    }
                    with image.crop(pixels) as crop:
                        crop.save(output / f"table-{pos}.png")
                        if predictor is not None:
                            start = perf_counter()
                            (blocks,) = predictor.batch_extract_with_layout(
                                [crop], [[{"type": "table", "bbox": [0.0, 0.0, 1.0, 1.0]}]], image_analysis=False
                            )
                            (block,) = blocks
                            if block["type"] != "table":
                                raise ValueError("Unexpected table response")
                            result.update(vlm=block.get("content"), vlm_seconds=perf_counter() - start, backend=backend)
                    (output / f"table-{pos}.json").write_text(json.dumps(result, indent=2), encoding="utf8")
                    print(table["page"], len(result["native"] or ""), len(result.get("vlm") or ""), flush=True)
    finally:
        if not args.native_only:
            shutdown_cached_models()


if __name__ == "__main__":
    main()
