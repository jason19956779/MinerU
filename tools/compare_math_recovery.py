"""Offline Hybrid math recovery experiment. No writes to the PDF or parser output."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import unicodedata
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path
from typing import Any

from docvortex.document.pdf import PDFDocument
from PIL.Image import Image

from mineru.backend.analysis.pdf.snapshots import get_page_unicode_map_errors
from tools.compare_pdf_recognition import _infer

Record = dict[str, Any]
Box = tuple[float, float, float, float]


def _suspect(char: str) -> bool:
    # U+0002 is PDFium's line-end hyphen marker. Normal whitespace is also legitimate.
    return char == "\ufffd" or (len(char) == 1 and ord(char) < 32 and char not in "\x02\t\n\r")


def _compact(text: str) -> str:
    return "".join(text.split())


def _unicode_symbol(latex: str) -> str | None:
    """Narrow test vocabulary. A raw PDF code never identifies a symbol."""
    if latex in (r"\ne", r"\neq"):
        return "≠"
    if re.fullmatch(r"\\[A-Za-z]+", latex):
        name = latex[1:]
        case = "CAPITAL" if name[0].isupper() else "SMALL"
        try:
            return unicodedata.lookup(f"GREEK {case} LETTER {name.upper().replace('LAMBDA', 'LAMDA')}")
        except KeyError:
            return None
    return None


def _support(latex: str, line: str, left: str, right: str) -> bool:
    """Require an independent reading at one unique, text-anchored location."""
    symbol = _unicode_symbol(latex)
    prefix = _compact(left)[-6:]
    suffix = _compact(right)[:6]
    if not symbol or len(prefix + suffix) < 5:
        return False
    return _compact(line).count(prefix + symbol + suffix) == 1


def _matches(chars: list[Record], i: int, text: str, offset: int) -> bool:
    """Use exact neighboring text to disambiguate repeated raw codes and already handled formulas."""
    left = _compact(text[:offset])[-8:]
    right = _compact(text[offset + 1 :])[:8]
    before = _compact("".join(c["char"] for c in chars[max(0, i - 32) : i]))
    after = _compact("".join(c["char"] for c in chars[i + 1 : i + 33]))
    return len(left + right) >= 4 and before.endswith(left) and after.startswith(right)


def _box(c: Record) -> Box | None:
    box = c.get("tight_bbox")
    if not box or len(box) != 4 or not all(math.isfinite(x) for x in box):
        return None
    if box[0] >= box[2] or box[1] >= box[3]:
        return None
    return tuple(box)


def _overlaid(a: Box, b: Box) -> bool:
    """Include a second ink layer of the same operator, e.g. a slash over an equals sign."""
    return all(min(a[k + 2], b[k + 2]) - max(a[k], b[k]) >= 0.6 * min(a[k + 2] - a[k], b[k + 2] - b[k]) for k in (0, 1))


def _union(boxes: list[Box]) -> Box:
    return tuple(op(b[i] for b in boxes) for i, op in enumerate((min, min, max, max)))


def locate(chars: list[Record], errors: frozenset[int], block: Box, text: str, offset: int) -> Record:
    """Return a diagnostic, never guess a location from a control code alone."""
    x0, y0, x1, y1 = block
    visible = []
    matches = []
    for i, c in enumerate(chars):
        box = _box(c)
        if not box or c.get("is_generated") or c.get("text_render_mode") in (3, 7):
            continue
        if not (x0 <= (box[0] + box[2]) / 2 <= x1 and y0 <= (box[1] + box[3]) / 2 <= y1):
            continue
        if c.get("rotation") or c.get("writing_angle"):
            continue
        if c["char"] == text[offset] and c["char_idx"] in errors and _matches(chars, i, text, offset):
            matches.append((i, box))
        if _suspect(c["char"]) or not c["char"].isspace():
            visible.append((i, box))
    if len(matches) != 1:
        return {"reason": "ambiguous" if matches else "unverified"}
    i, box = matches[0]
    group = [(j, b) for j, b in visible if _overlaid(box, b)]
    positions = [j for j, _ in group]
    if positions != list(range(positions[0], positions[-1] + 1)):
        return {"reason": "noncontiguous_overlay"}
    start = offset - (i - positions[0])
    raw = "".join(chars[j]["char"] for j in positions)
    if start < 0 or not text.startswith(raw, start):
        return {"reason": "overlay_mismatch"}
    glyph = _union([b for _, b in group])
    center = (glyph[1] + glyph[3]) / 2
    height = glyph[3] - glyph[1]
    line = _union([b for _, b in visible if abs((b[1] + b[3]) / 2 - center) <= 0.65 * height] + [glyph])
    return {
        "reason": "located",
        "range": [start, start + len(raw)],
        "original": raw,
        "left": _compact(text[:start])[-6:],
        "right": _compact(text[start + len(raw) :])[:6],
        "indices": [chars[j]["char_idx"] for j in positions],
        "font": chars[i].get("font", {}).get("name"),
        "glyph": glyph,
        "line": line,
    }


def _candidates(doc: PDFDocument, page: Record) -> list[Record]:
    idx = page["page_idx"]
    findings = []
    geometry = None
    for block in page["blocks"]:
        if block["type"] != "text" or not block.get("bbox"):
            continue
        for span, part in enumerate(block["content"]):
            if part["type"] != "text":
                continue
            text = part["content"]
            for offset, symbol in enumerate(text):
                if not _suspect(symbol):
                    continue
                if geometry is None:
                    geometry = doc.get_page_chars_with_geometry(idx)
                    errors = get_page_unicode_map_errors(doc[idx], geometry, None)
                bbox = tuple(v * n for v, n in zip(block["bbox"], doc.page_size(idx) * 2, strict=True))
                findings.append(
                    {
                        "id": f"p{idx + 1}-b{block['index']}-s{span}-c{offset}",
                        "page": idx + 1,
                        "code": f"U+{ord(symbol):04X}",
                        **locate(geometry.chars, errors, bbox, text, offset),
                    }
                )
    return findings


def _crops(
    doc: PDFDocument, findings: list[Record], scale: float, output: Path, stack: ExitStack
) -> tuple[list[Record], list[Image]]:
    entries, crops = [], []
    for page in sorted({item["page"] for item in findings if item["reason"] == "located"}):
        idx = page - 1
        with doc.render_page(idx, scale=scale).pil_image as image:
            w, h = doc.page_size(idx)
            for item in findings:
                if item["page"] != page or item["reason"] != "located":
                    continue
                for name, pad in (("glyph", 0.55), ("line", 1.0)):
                    a, b, c, d = item[name]
                    box = (max(0, a - pad), max(0, b - pad), min(w, c + pad), min(h, d + pad))
                    pixels = tuple(round(x * n / size) for x, n, size in zip(box, image.size * 2, (w, h, w, h), strict=True))
                    crop = image.crop(pixels)
                    stack.callback(crop.close)
                    filename = f"{item['id']}-{name}"
                    crop.save(output / f"{filename}.png")
                    entries.append(
                        {
                            "name": filename,
                            "kind": "inline" if name == "glyph" else "text",
                            "pixels": pixels,
                            "page_pixels": image.size,
                            "effective_dpi": round(72 * image.height / h, 2),
                        }
                    )
                    crops.append(crop)
    return entries, crops


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("middle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scale", type=float, default=4)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    if not 0 < args.scale <= 8:
        parser.error("Expected a render scale in (0, 8]")
    data = args.pdf.read_bytes()
    source = args.middle.read_bytes()
    middle = json.loads(source)
    if middle["extensions"]["mineru"] != {"tier": "hybrid", "parse_mode": "txt"}:
        parser.error("Expected production Hybrid native-text output")
    args.output.mkdir(parents=True)
    with ExitStack() as stack:
        with PDFDocument(data) as doc:
            findings = [item for page in middle["pages"] for item in _candidates(doc, page)]
            entries, crops = _crops(doc, findings, args.scale, args.output, stack)
        report = {
            "pdf_sha256": hashlib.sha256(data).hexdigest(),
            "middle_sha256": hashlib.sha256(source).hexdigest(),
            "versions": {name: version(name) for name in ("mineru", "docvortex", "mineru-vl-utils")},
            "scale": args.scale,
            "findings": findings,
            "regions": entries,
        }
        (args.output / "preview.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        if args.preview:
            return
        if entries:
            from mineru.model.vlm.runtime import shutdown_cached_models

            try:
                report.update(_infer(entries, crops))
            finally:
                shutdown_cached_models()
            predictions = {r["name"]: r for r in entries}
            for item in findings:
                if item["reason"] == "located":
                    formula = predictions[item["id"] + "-glyph"]["mfr"]
                    line = predictions[item["id"] + "-line"]["ocr"]
                    item["supported"] = _support(formula, line, item["left"], item["right"])
        (args.output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
