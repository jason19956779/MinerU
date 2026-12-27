# Copyright (c) Opendatalab. All rights reserved.
"""Reusable blind A/B diff-pack builder and unblinding Pareto scorer for Hybrid runs."""

from __future__ import annotations

import argparse
import difflib
import hashlib
import html
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

_HTML_TABLE_RE = re.compile(r"<table\b", re.IGNORECASE)
_MATH_TOKEN_RE = re.compile(r"\\\(.*?\\\)|\$[^$]+\$")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_MD_ESCAPE_RE = re.compile(r"\\([*_`~$|])")
_MD_EMPH_RE = re.compile(r"\*\*|\*")
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(1024 * 1024), b""):
            h.update(buf)
    return h.hexdigest()


def _flatten_content(val: Any) -> str:
    if isinstance(val, str):
        return val
    if isinstance(val, list):
        return "".join(_flatten_content(item) for item in val)
    if isinstance(val, dict):
        return _flatten_content(val.get("content", "")) if "content" in val else ""
    return ""


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _norm_for_match(text: str) -> str:
    """Normalize Markdown escapes, links, emphasis markers, HTML tags, and entities for localization."""
    cleaned = _MD_LINK_RE.sub(r"\1", text)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = html.unescape(cleaned)
    cleaned = _MD_ESCAPE_RE.sub(r"\1", cleaned)
    cleaned = _MD_EMPH_RE.sub("", cleaned)
    return _norm_ws(cleaned).lower()


def _classify_objective(before: str, after: str) -> str:
    combined = f"{before}\n{after}"
    if _HTML_TABLE_RE.search(combined) or ("|" in before and "|" in after and "---" in combined):
        return "O3_tables"
    if _MATH_TOKEN_RE.search(combined) or ("\\mathrm" in combined) or ("\\mid" in combined):
        return "O2_math"
    if re.search(r"[A-Za-z]-[a-z]", after) and re.sub(r"-", "", after) == re.sub(r"-", "", before):
        return "O1_prose"
    return "O1_prose"


def _localize_snippet_in_middle(
    middle_json: dict[str, Any],
    anchor_text: str,
) -> tuple[int, list[float], bool]:
    """Find the physical page (1-based) and normalized block bbox containing anchor_text."""
    needle = _norm_for_match(anchor_text)
    if not needle:
        return 1, [0.05, 0.05, 0.95, 0.95], False
    entries: list[tuple[int, list[float], str]] = []
    for arr_idx, page in enumerate(middle_json.get("pages") or []):
        raw_pidx = page.get("page_idx")
        p_1based = (raw_pidx if type(raw_pidx) is int else arr_idx) + 1
        for block in page.get("blocks") or []:
            bbox = block.get("bbox")
            if isinstance(bbox, list) and len(bbox) == 4:
                flat = _norm_for_match(_flatten_content(block.get("content")))
                if flat:
                    entries.append((p_1based, [float(v) for v in bbox], flat))
    for strip_pipes in (False, True):
        n = _norm_ws(needle.replace("|", " ")) if strip_pipes else needle
        for probe in (n, n[:48].strip(), n[-48:].strip()):
            if len(probe) < 6:
                continue
            for page_1based, bbox, flat in entries:
                hay = _norm_ws(flat.replace("|", " ")) if strip_pipes else flat
                if probe in hay:
                    return page_1based, bbox, True
    return 1, [0.05, 0.05, 0.95, 0.95], False


def _focused_excerpt(base_line: str, cand_line: str, radius: int = 120) -> tuple[str, str, str]:
    """Return (base_excerpt, cand_excerpt, anchor_substring) centered on the actual first delta."""
    if base_line == cand_line:
        return base_line[: 2 * radius], cand_line[: 2 * radius], base_line[:40]
    matcher = difflib.SequenceMatcher(None, base_line, cand_line)
    ops = [op for op in matcher.get_opcodes() if op[0] != "equal"]
    if not ops:
        return base_line[: 2 * radius], cand_line[: 2 * radius], base_line[:40]
    _tag, i1, i2, j1, j2 = ops[0]
    bs = max(0, i1 - radius)
    be = min(len(base_line), i2 + radius)
    cs = max(0, j1 - radius)
    ce = min(len(cand_line), j2 + radius)
    b_exc = ("..." if bs > 0 else "") + base_line[bs:be] + ("..." if be < len(base_line) else "")
    c_exc = ("..." if cs > 0 else "") + cand_line[cs:ce] + ("..." if ce < len(cand_line) else "")
    anchor = cand_line[max(0, j1 - 24) : min(len(cand_line), j2 + 24)]
    if len(_norm_ws(anchor)) < 8:
        anchor = base_line[max(0, i1 - 24) : min(len(base_line), i2 + 24)]
    return b_exc, c_exc, anchor


def extract_diff_items(
    base_dir: Path,
    cand_dir: Path,
    *,
    max_per_doc: int = 8,
) -> list[dict[str, Any]]:
    """Extract block-localized substantive diffs between two run directories."""
    items: list[dict[str, Any]] = []
    for doc_dir in sorted(cand_dir.iterdir()):
        if not doc_dir.is_dir():
            continue
        slug = doc_dir.name
        b_md_path = base_dir / slug / "default.md"
        c_md_path = doc_dir / "default.md"
        c_mid_path = doc_dir / "middle.json"
        if not (b_md_path.is_file() and c_md_path.is_file() and c_mid_path.is_file()):
            continue
        b_md = b_md_path.read_text(encoding="utf-8")
        c_md = c_md_path.read_text(encoding="utf-8")
        if b_md == c_md:
            continue
        c_mid = json.loads(c_mid_path.read_text(encoding="utf-8"))
        b_mid_path = base_dir / slug / "middle.json"
        b_mid = json.loads(b_mid_path.read_text(encoding="utf-8")) if b_mid_path.is_file() else c_mid

        diff_lines = list(difflib.unified_diff(b_md.splitlines(), c_md.splitlines(), n=0))
        doc_items: list[dict[str, Any]] = []
        i = 0
        while i < len(diff_lines) and len(doc_items) < max_per_doc:
            line = diff_lines[i]
            if line.startswith("-") and not line.startswith("---"):
                minus_lines: list[str] = []
                while i < len(diff_lines) and diff_lines[i].startswith("-") and not diff_lines[i].startswith("---"):
                    minus_lines.append(diff_lines[i][1:])
                    i += 1
                plus_lines: list[str] = []
                while i < len(diff_lines) and diff_lines[i].startswith("+") and not diff_lines[i].startswith("+++"):
                    plus_lines.append(diff_lines[i][1:])
                    i += 1
                for b_raw, c_raw in zip(minus_lines, plus_lines):
                    if len(doc_items) >= max_per_doc:
                        break
                    b_exc, c_exc, anchor = _focused_excerpt(b_raw, c_raw)
                    pnum, bbox, verified = _localize_snippet_in_middle(c_mid, anchor)
                    if not verified:
                        pnum, bbox, verified = _localize_snippet_in_middle(b_mid, anchor)
                    doc_items.append(
                        {
                            "slug": slug,
                            "page_1based": pnum,
                            "bbox": bbox,
                            "snippet_verified": verified,
                            "anchor": anchor,
                            "objective": _classify_objective(b_raw, c_raw),
                            "base_text": b_exc,
                            "cand_text": c_exc,
                            "change_kind": "replace",
                        }
                    )
                for b_raw in minus_lines[len(plus_lines) :]:
                    if len(doc_items) >= max_per_doc:
                        break
                    if _norm_ws(b_raw):
                        pnum, bbox, verified = _localize_snippet_in_middle(b_mid, b_raw[:64])
                        doc_items.append(
                            {
                                "slug": slug,
                                "page_1based": pnum,
                                "bbox": bbox,
                                "snippet_verified": verified,
                                "anchor": b_raw[:64],
                                "objective": "O5_chrome_separation",
                                "base_text": b_raw[:280],
                                "cand_text": "(absent)",
                                "change_kind": "delete",
                            }
                        )
                for c_raw in plus_lines[len(minus_lines) :]:
                    if len(doc_items) >= max_per_doc:
                        break
                    if _norm_ws(c_raw):
                        pnum, bbox, verified = _localize_snippet_in_middle(c_mid, c_raw[:64])
                        doc_items.append(
                            {
                                "slug": slug,
                                "page_1based": pnum,
                                "bbox": bbox,
                                "snippet_verified": verified,
                                "anchor": c_raw[:64],
                                "objective": "O5_chrome_separation",
                                "base_text": "(absent)",
                                "cand_text": c_raw[:280],
                                "change_kind": "insert",
                            }
                        )
                continue
            if line.startswith("+") and not line.startswith("+++"):
                c_raw = line[1:]
                if _norm_ws(c_raw):
                    pnum, bbox, verified = _localize_snippet_in_middle(c_mid, c_raw[:64])
                    doc_items.append(
                        {
                            "slug": slug,
                            "page_1based": pnum,
                            "bbox": bbox,
                            "snippet_verified": verified,
                            "anchor": c_raw[:64],
                            "objective": "O5_chrome_separation",
                            "base_text": "(absent)",
                            "cand_text": c_raw[:280],
                            "change_kind": "insert",
                        }
                    )
            i += 1
        items.extend(doc_items)
    return items


def build_blind_pack(
    base_dir: Path,
    cand_dir: Path,
    pdf_map: dict[str, Path],
    out_dir: Path,
    *,
    pack_id: str,
    seed: int = 20261227,
    max_per_doc: int = 8,
    render_dpi: int = 200,
) -> dict[str, Any]:
    """Build a blind A/B review pack compatible with review_gold_gui.py and LLM visual judges."""
    from docvortex.document.pdf import PDFDocument

    raw_items = extract_diff_items(base_dir, cand_dir, max_per_doc=max_per_doc)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    doc_cache: dict[str, Any] = {}
    sha_cache: dict[str, str] = {}

    tasks: list[dict[str, Any]] = []
    key: dict[str, dict[str, Any]] = {}
    try:
        for idx, it in enumerate(raw_items, start=1):
            item_id = f"{pack_id}_item_{idx:03d}"
            slug = it["slug"]
            pdf_path = pdf_map.get(slug)
            full_png = ""
            crop_png = ""
            sha256 = ""
            if pdf_path is not None and pdf_path.is_file():
                if slug not in doc_cache:
                    doc_cache[slug] = PDFDocument(str(pdf_path))
                    sha_cache[slug] = _sha256_file(pdf_path)
                doc = doc_cache[slug]
                sha256 = sha_cache[slug]
                p_idx = max(0, min(doc.page_count - 1, it["page_1based"] - 1))
                rendered = doc.render_page(p_idx, scale=render_dpi / 72.0)
                img = rendered.pil_image
                try:
                    full_path = img_dir / f"{item_id}_full.png"
                    img.save(full_path)
                    w, h = img.size
                    bb = it["bbox"]
                    x0 = max(0, int((bb[0] - 0.03) * w))
                    y0 = max(0, int((bb[1] - 0.03) * h))
                    x1 = min(w, int((bb[2] + 0.03) * w))
                    y1 = min(h, int((bb[3] + 0.03) * h))
                    if x1 <= x0 + 20 or y1 <= y0 + 20:
                        x0, y0, x1, y1 = 0, 0, w, h
                    crop_path = img_dir / f"{item_id}_crop.png"
                    img.crop((x0, y0, x1, y1)).save(crop_path)
                    full_png = str(full_path)
                    crop_png = str(crop_path)
                finally:
                    img.close()

            if rng.random() < 0.5:
                opt_a, opt_b = it["cand_text"], it["base_text"]
                a_role, b_role = "cand", "base"
            else:
                opt_a, opt_b = it["base_text"], it["cand_text"]
                a_role, b_role = "base", "cand"

            tasks.append(
                {
                    "case_index": idx - 1,
                    "stable_id": item_id,
                    "pack_id": pack_id,
                    "split": "blind_ab",
                    "sha256": sha256,
                    "slug": slug,
                    "page_1based": it["page_1based"],
                    "item_key": f"{it['page_1based']}/{idx}",
                    "review_tier": 1,
                    "subtask": it["objective"],
                    "proposal_label": -1,
                    "proposal_rationale": "",
                    "allowed_labels": [1, 2, 3, 0],
                    "full_page_image_path": full_png,
                    "crop_image_path": crop_png,
                    "candidate_a_markdown": opt_a,
                    "candidate_b_markdown": opt_b,
                }
            )
            key[item_id] = {
                "A": a_role,
                "B": b_role,
                "objective": it["objective"],
                "slug": slug,
                "page_1based": it["page_1based"],
                "change_kind": it["change_kind"],
                "snippet_verified": it["snippet_verified"],
                "anchor": it["anchor"],
            }
    finally:
        for doc in doc_cache.values():
            doc.close()

    out_dir.mkdir(parents=True, exist_ok=True)
    schema = {
        "pack_id": pack_id,
        "experiment_id": pack_id,
        "title": f"Blind A/B Pareto Review ({pack_id})",
        "question": "Compare Candidate A and Candidate B against the printed PDF page/crop. Which is more accurate?",
        "default_view": "crop",
        "default_show_text": True,
        "sidebar_ratio": 0.52,
        "requires_note": [],
        "labels": {
            "1": {"name": "Candidate A better", "badge": "A (1)", "color": "#34D399"},
            "2": {"name": "Candidate B better", "badge": "B (2)", "color": "#60A5FA"},
            "3": {"name": "Tie", "badge": "TIE (3)", "color": "#A3E635"},
            "0": {"name": "Uncertain", "badge": "UNCERTAIN (0)", "color": "#FBBF24"},
        },
    }
    (out_dir / "schema.json").write_text(json.dumps(schema, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "tasks.jsonl").write_text(
        "\n".join(json.dumps(t, ensure_ascii=False) for t in tasks) + ("\n" if tasks else ""),
        encoding="utf-8",
    )
    (out_dir / "blind_key.json").write_text(json.dumps(key, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "pack_id": pack_id,
        "items": len(tasks),
        "unverified_snippets": sum(1 for v in key.values() if not v["snippet_verified"]),
        "out_dir": str(out_dir),
    }


def unblind_verdicts(key_path: Path, verdicts: dict[str, str]) -> dict[str, Any]:
    """Decode {stable_id: 'A'|'B'|'tie'|'uncertain'} into per-objective Pareto win/loss/tie/uncertain counts."""
    key = json.loads(key_path.read_text(encoding="utf-8"))
    totals: Counter[str] = Counter()
    by_obj: dict[str, Counter[str]] = {}
    decoded: dict[str, str] = {}
    for item_id, raw in sorted(verdicts.items()):
        meta = key[item_id]
        choice = raw.strip().lower()
        if choice in {"a", "1"}:
            outcome = meta["A"]
        elif choice in {"b", "2"}:
            outcome = meta["B"]
        elif choice in {"tie", "3"}:
            outcome = "tie"
        else:
            outcome = "uncertain"
        decoded[item_id] = outcome
        totals[outcome] += 1
        by_obj.setdefault(meta["objective"], Counter())[outcome] += 1
    return {
        "totals": dict(totals),
        "by_objective": {k: dict(v) for k, v in sorted(by_obj.items())},
        "decoded": decoded,
    }


def _main() -> int:
    parser = argparse.ArgumentParser(description="Build or unblind a blind A/B Pareto diff pack.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--base-dir", type=Path, required=True)
    b.add_argument("--cand-dir", type=Path, required=True)
    b.add_argument("--pdf-map", type=Path, required=True)
    b.add_argument("--out-dir", type=Path, required=True)
    b.add_argument("--pack-id", required=True)
    b.add_argument("--seed", type=int, default=20261227)
    b.add_argument("--max-per-doc", type=int, default=8)
    u = sub.add_parser("unblind")
    u.add_argument("--key", type=Path, required=True)
    u.add_argument("--verdicts", type=Path, required=True)
    args = parser.parse_args()
    if args.cmd == "build":
        raw_map = json.loads(args.pdf_map.read_text(encoding="utf-8"))
        pdf_map = {str(k): Path(v) for k, v in raw_map.items()}
        summary = build_blind_pack(
            args.base_dir,
            args.cand_dir,
            pdf_map,
            args.out_dir,
            pack_id=args.pack_id,
            seed=args.seed,
            max_per_doc=args.max_per_doc,
        )
        print(json.dumps(summary, indent=2))
        return 0
    verdicts_raw = json.loads(args.verdicts.read_text(encoding="utf-8"))
    if isinstance(verdicts_raw, list):
        verdicts = {str(r["id"]): str(r["verdict"]) for r in verdicts_raw}
    else:
        verdicts = {str(k): str(v) for k, v in verdicts_raw.items()}
    print(json.dumps(unblind_verdicts(args.key, verdicts), indent=2))
    return 0


__all__ = ["build_blind_pack", "extract_diff_items", "unblind_verdicts"]

if __name__ == "__main__":
    raise SystemExit(_main())
