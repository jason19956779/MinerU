# Copyright (c) Opendatalab. All rights reserved.
"""Deterministic deduplication, profiling, and stratified splitting for benchpdf."""

from __future__ import annotations

import logging
import random
from collections import Counter, defaultdict
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from typing import Any, Iterator

from .common import BENCHPDF_DIR, sha256_file, slug_for_pdf

PINNED_DEV_MARKERS: tuple[str, ...] = (
    "paperorchestrator",
    "paperorchestra",
    "scifig",
    "reimagining",
    "doc-25",
    "doc-04",
    "doc-05",
    "doc-06",
    "doc-07",
    "doc-11",
    "doc-16",
    "doc-19",
    "beyond-imitation",
    "beyond imitation",
    "ai-scientist-v2",
    "ai_scientist_v2",
    "ai-for-auto-research-roadmap",
    "ai_for_auto_research_roadmap",
    "from-fluent-to-verifiable",
    "from_fluent_to_verifiable",
    "megastudies",
    "comparative-efficacy",
    "comparative efficacy",
    "parness",
    "bibagent",
    "stop-automating-peer-review",
    "stop_automating_peer_review",
)

_ALLOWED_CONTROL_CODES: frozenset[int] = frozenset({9, 10, 13})
_PUA_START = 0xE000
_PUA_END = 0xF8FF


@contextmanager
def _quiet_pypdf_logger() -> Iterator[None]:
    """Temporarily silence noisy pypdf repair warnings while scanning corpus metadata."""
    pypdf_logger = logging.getLogger("pypdf")
    previous_level = pypdf_logger.level
    pypdf_logger.setLevel(logging.ERROR)
    try:
        yield
    finally:
        pypdf_logger.setLevel(previous_level)


def _page_bucket(page_count: int) -> str:
    """Bucket a PDF page count into coarse strata."""
    if page_count <= 2:
        return "1-2p"
    if page_count <= 10:
        return "3-10p"
    if page_count <= 25:
        return "11-25p"
    return "26+p"


def _sample_indices(page_count: int, limit: int) -> list[int]:
    """Select up to limit evenly spaced 0-based page indices, always including page 0."""
    if page_count <= 0 or limit <= 0:
        return []
    if page_count <= limit:
        return list(range(page_count))
    if limit == 1:
        return [0]
    indices: list[int] = []
    seen: set[int] = set()
    for i in range(limit):
        idx = round(i * (page_count - 1) / (limit - 1))
        idx = max(0, min(page_count - 1, idx))
        if idx not in seen:
            indices.append(idx)
            seen.add(idx)
    if 0 not in seen:
        indices.insert(0, 0)
    return sorted(indices)


def _parse_classify_reason(mode: str, debug_messages: list[str]) -> str:
    """Map docvortex classify debug logs to a compact deterministic reason token."""
    if mode == "txt":
        return "txt_clean"
    joined = " | ".join(debug_messages).lower()
    if "unicode map errors" in joined:
        return "unicode_map_errors"
    if "ascii punctuation" in joined:
        return "ascii_punct"
    if "cid font usage" in joined:
        return "cid_font"
    if "latin charset font decoding as cjk" in joined:
        return "latin_cjk_mismatch"
    if "u+7280" in joined:
        return "suspicious_u72xx"
    if "cross-script" in joined:
        return "cross_script"
    if "extreme sampled-page aspect ratio" in joined:
        return "extreme_aspect_ratio"
    if "failed to classify pdf" in joined:
        return "classify_exception"
    return "low_chars_or_image_backed"


def deduplicate_benchpdf(
    benchpdf_dir: Path = BENCHPDF_DIR,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deduplicate all PDFs in benchpdf_dir by SHA-256 and pick canonical filenames."""
    by_hash: dict[str, list[Path]] = defaultdict(list)
    for pdf_path in sorted(benchpdf_dir.glob("*.pdf")):
        if not pdf_path.is_file():
            continue
        digest = sha256_file(pdf_path)
        by_hash[digest].append(pdf_path)

    unique_records: list[dict[str, Any]] = []
    duplicate_groups: list[dict[str, Any]] = []
    for digest, paths in sorted(by_hash.items(), key=lambda kv: kv[1][0].name.lower()):
        names = [p.name for p in paths]
        ordered = sorted(names, key=lambda n: (n.startswith("WORK-"), len(n), n))
        canonical_name = ordered[0]
        aliases = ordered[1:]
        canonical_path = benchpdf_dir / canonical_name
        unique_records.append(
            {
                "sha256": digest,
                "canonical_filename": canonical_name,
                "slug": slug_for_pdf(canonical_path, digest),
                "size_bytes": canonical_path.stat().st_size,
                "aliases": aliases,
                "duplicate_count": len(aliases),
            }
        )
        if aliases:
            duplicate_groups.append(
                {
                    "sha256": digest,
                    "canonical_filename": canonical_name,
                    "aliases": aliases,
                    "total_copies": len(ordered),
                }
            )
    unique_records.sort(key=lambda r: (r["canonical_filename"].lower(), r["sha256"]))
    duplicate_groups.sort(key=lambda g: g["canonical_filename"].lower())
    return unique_records, duplicate_groups


def infer_template_family(
    filename: str,
    producer: str,
    creator: str,
    page_size: tuple[float, float],
) -> str:
    """Cluster PDFs deterministically into coarse publisher/producer template families."""
    fn = filename.lower()
    prod = producer.lower()
    creat = creator.lower()
    combined = f"{prod} {creat}"

    if "plos" in fn or "doc-04" in fn or "doc-11" in fn or "doc-19" in fn:
        return "plos_journal"
    if "administrative science" in fn or "doc-07" in fn or "doc-08" in fn or "doc-10" in fn or "doc-26" in fn or "doc-28" in fn:
        return "sage_asq"
    if "lancet" in fn or "dexamethasone" in fn or "comparative efficacy" in fn or "doc-12" in fn:
        return "lancet_nejm"
    if "dissecting racial bias" in fn or "doc-05" in fn or "reproducibility of psychological" in fn or "megastudies" in fn:
        return "science_nature"
    if "pdftex" in combined or "luatex" in combined or "xetex" in combined or "tex" in creat:
        return "pdftex_arxiv"
    if "pikepdf" in combined:
        return "pikepdf_modern"
    if "indesign" in combined or "acrobat" in combined or "distiller" in combined or "pdf library" in combined:
        return "acrobat_indesign"
    if "word" in combined or "microsoft" in combined or "libreoffice" in combined or "writer" in combined:
        return "word_office"
    if page_size[0] > 0 and page_size[1] > 0 and round(page_size[0]) == 612 and round(page_size[1]) == 792:
        if "2026_" in fn or "work-2026-" in fn:
            return "pikepdf_modern"
    return "legacy_scan_or_unknown"


def _scan_char_defects(chars: list[dict[str, Any]]) -> tuple[int, int]:
    """Count disallowed control/replacement characters and PUA characters in native PDF chars."""
    ctrl_count = 0
    pua_count = 0
    for ch_info in chars:
        if ch_info.get("text_render_mode") in (3, 7) or ch_info.get("text_is_visible") is False:
            continue
        raw_char = str(ch_info.get("char") or "")
        for ch in raw_char:
            code = ord(ch)
            if code == 0xFFFD or ((0 <= code < 32 or 127 <= code <= 159) and code not in _ALLOWED_CONTROL_CODES):
                ctrl_count += 1
            elif _PUA_START <= code <= _PUA_END:
                pua_count += 1
    return ctrl_count, pua_count


def profile_unique_pdfs(
    unique_records: list[dict[str, Any]],
    benchpdf_dir: Path,
    existing_captures: dict[str, dict[str, Any]],
    *,
    sample_pages_limit: int = 5,
) -> list[dict[str, Any]]:
    """Profile each unique PDF using DocVortex PDFDocument, pypdf metadata, outline, and shaded fills."""
    from docvortex.document.pdf import PDFDocument
    from docvortex.document.pdf.hidden_text import extract_pdf_outline
    from docvortex.postprocess.hybrid import extract_shaded_container_rects
    from loguru import logger
    from pypdf import PdfReader

    inventory: list[dict[str, Any]] = []
    with _quiet_pypdf_logger():
        for rec in unique_records:
            digest = rec["sha256"]
            filename = rec["canonical_filename"]
            pdf_path = benchpdf_dir / filename
            entry: dict[str, Any] = {
                **rec,
                "path": str(pdf_path),
                "page_count": 0,
                "page_bucket": "0p",
                "width_pt": 0.0,
                "height_pt": 0.0,
                "orientation": "unknown",
                "producer": "",
                "creator": "",
                "template_family": "legacy_scan_or_unknown",
                "classify_mode": "ocr",
                "classify_reason": "unreadable",
                "outline_count": 0,
                "outline_max_depth": -1,
                "sampled_pages": [],
                "sampled_char_count": 0,
                "sampled_ctrl_chars": 0,
                "sampled_pua_chars": 0,
                "sampled_shaded_pages": 0,
                "sampled_shaded_rects": 0,
                "has_outline": False,
                "has_shaded_rects": False,
                "has_existing_capture": False,
                "existing_capture_slug": None,
                "existing_capture_pages": [],
                "existing_capture_mode": None,
                "existing_capture_seconds": None,
                "profile_error": None,
            }

            cap = existing_captures.get(digest)
            if cap is not None and cap.get("error") is None:
                entry["has_existing_capture"] = True
                entry["existing_capture_slug"] = cap["slug"]
                entry["existing_capture_pages"] = cap["pages"]
                entry["existing_capture_mode"] = cap["resolved_mode"]
                entry["existing_capture_seconds"] = cap["seconds"]

            try:
                raw = pdf_path.read_bytes()
                try:
                    reader = PdfReader(BytesIO(raw))
                    meta = reader.metadata or {}
                    entry["producer"] = str(meta.get("/Producer") or "")[:200]
                    entry["creator"] = str(meta.get("/Creator") or "")[:200]
                except Exception:
                    pass

                outline = extract_pdf_outline(raw)
                entry["outline_count"] = len(outline)
                entry["has_outline"] = len(outline) > 0
                entry["outline_max_depth"] = max((item.level for item in outline), default=-1)

                doc = PDFDocument(raw)
                try:
                    page_count = int(doc.page_count)
                    entry["page_count"] = page_count
                    entry["page_bucket"] = _page_bucket(page_count)
                    if page_count > 0:
                        pw, ph = doc.page_size(0)
                        entry["width_pt"] = round(float(pw), 2)
                        entry["height_pt"] = round(float(ph), 2)
                        entry["orientation"] = "landscape" if pw > ph else "portrait"
                    entry["template_family"] = infer_template_family(
                        filename,
                        entry["producer"],
                        entry["creator"],
                        (entry["width_pt"], entry["height_pt"]),
                    )

                    debug_msgs: list[str] = []
                    sink_id = logger.add(
                        lambda msg: debug_msgs.append(str(msg)),
                        level="DEBUG",
                        filter=lambda record: "docvortex.document.pdf.classify" in record["name"],
                    )
                    try:
                        mode = str(doc.classify())
                    finally:
                        logger.remove(sink_id)
                    entry["classify_mode"] = mode
                    entry["classify_reason"] = _parse_classify_reason(mode, debug_msgs)

                    sampled = _sample_indices(page_count, sample_pages_limit)
                    entry["sampled_pages"] = sampled
                    total_chars = 0
                    ctrl_chars = 0
                    pua_chars = 0
                    for pidx in sampled:
                        try:
                            total_chars += int(doc[pidx].get_char_count())
                            page_chars = doc[pidx].get_chars()
                            c_cnt, p_cnt = _scan_char_defects(page_chars)
                            ctrl_chars += c_cnt
                            pua_chars += p_cnt
                        except Exception:
                            continue
                    entry["sampled_char_count"] = total_chars
                    entry["sampled_ctrl_chars"] = ctrl_chars
                    entry["sampled_pua_chars"] = pua_chars

                    try:
                        shaded = extract_shaded_container_rects(doc, sampled)
                        entry["sampled_shaded_pages"] = len(shaded)
                        entry["sampled_shaded_rects"] = sum(len(rects) for rects in shaded.values())
                        entry["has_shaded_rects"] = entry["sampled_shaded_rects"] > 0
                    except Exception:
                        pass
                finally:
                    doc.close()
            except Exception as exc:
                entry["profile_error"] = f"{type(exc).__name__}: {exc}"

            inventory.append(entry)
    return inventory


def _is_pinned_dev(record: dict[str, Any]) -> bool:
    """Return True if a record matches a previously inspected dev/regression fixture."""
    haystack = f"{record.get('canonical_filename', '')} {record.get('slug', '')}".lower()
    return any(marker in haystack for marker in PINNED_DEV_MARKERS)


def _select_smoke_subset(dev_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Choose 6 diverse dev PDFs spanning clean, defect, shaded, outline, and OCR regimes."""
    picked: list[dict[str, Any]] = []
    used: set[str] = set()

    def _pick(predicate: Any, label: str) -> None:
        for rec in dev_records:
            digest = rec["sha256"]
            if digest not in used and rec.get("has_existing_capture") and predicate(rec):
                picked.append({**rec, "smoke_role": label})
                used.add(digest)
                return
        for rec in dev_records:
            digest = rec["sha256"]
            if digest not in used and predicate(rec):
                picked.append({**rec, "smoke_role": label})
                used.add(digest)
                return

    _pick(lambda r: r["classify_mode"] == "txt" and not r["has_shaded_rects"] and r["sampled_ctrl_chars"] == 0, "txt_clean")
    _pick(lambda r: r["classify_mode"] == "txt" and r["sampled_ctrl_chars"] > 0, "txt_ctrl_defect")
    _pick(lambda r: r["classify_mode"] == "txt" and r["has_shaded_rects"], "txt_shaded_container")
    _pick(lambda r: r["classify_mode"] == "txt" and r["has_outline"], "txt_outline_headings")
    _pick(lambda r: r["classify_mode"] == "ocr" and r["sampled_char_count"] >= 1000, "ocr_misrouted_digital")
    _pick(lambda r: r["classify_mode"] == "ocr" and r["sampled_char_count"] < 1000, "ocr_true_scan")

    if len(picked) < 6:
        for rec in dev_records:
            if len(picked) >= 6:
                break
            if rec["sha256"] not in used:
                picked.append({**rec, "smoke_role": "extra_dev"})
                used.add(rec["sha256"])
    return picked


def _build_short_slice_suite(
    dev_records: list[dict[str, Any]],
    locked_records: list[dict[str, Any]],
    *,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Build 20 deterministic 1-page and 2-page slices (12 dev, 8 locked_test) for E08."""
    suite: list[dict[str, Any]] = []

    def _add_slices(pool: list[dict[str, Any]], split: str, target_count: int) -> None:
        candidates = [r for r in pool if r.get("page_count", 0) >= 3]
        shuffled = list(candidates)
        rng.shuffle(shuffled)
        for idx, rec in enumerate(shuffled[:target_count]):
            pc = int(rec["page_count"])
            width = 1 if idx % 2 == 0 else 2
            start_page = min(max(2, pc // 2), pc - width + 1)
            pages = list(range(start_page, start_page + width))
            suite.append(
                {
                    "sha256": rec["sha256"],
                    "slug": rec["slug"],
                    "canonical_filename": rec["canonical_filename"],
                    "split": split,
                    "classify_mode": rec["classify_mode"],
                    "pages_1based": pages,
                    "page_count": len(pages),
                }
            )

    _add_slices(dev_records, "dev", 12)
    _add_slices(locked_records, "locked_test", 8)
    return suite


def build_stratified_splits(
    inventory: list[dict[str, Any]],
    *,
    seed: int = 20261220,
    locked_test_ratio: float = 0.32,
) -> dict[str, Any]:
    """Build deterministic dev / locked_test / smoke splits with pinned dev fixtures and zero SHA leakage."""
    rng = random.Random(seed)
    pinned_dev: list[dict[str, Any]] = []
    remaining: list[dict[str, Any]] = []

    for rec in sorted(inventory, key=lambda r: r["sha256"]):
        if _is_pinned_dev(rec):
            pinned_dev.append({**rec, "split_reason": "pinned_dev_fixture"})
        else:
            remaining.append(rec)

    total = len(inventory)
    target_locked = max(1, round(total * locked_test_ratio))
    target_locked = min(target_locked, len(remaining))

    strata: dict[tuple[str, bool, bool, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in remaining:
        key = (
            str(rec.get("classify_mode", "ocr")),
            bool(rec.get("has_outline", False)),
            bool(rec.get("has_shaded_rects", False)),
            str(rec.get("page_bucket", "0p")),
        )
        strata[key].append(rec)

    dev_records: list[dict[str, Any]] = list(pinned_dev)
    locked_records: list[dict[str, Any]] = []
    leftovers: list[dict[str, Any]] = []
    rem_ratio = target_locked / max(1, len(remaining))

    for key in sorted(strata.keys()):
        group = list(strata[key])
        rng.shuffle(group)
        if len(group) == 1:
            leftovers.extend(group)
            continue
        k = round(len(group) * rem_ratio)
        k = max(0, min(len(group) - 1, k))
        for rec in group[:k]:
            locked_records.append({**rec, "split_reason": "stratified"})
        for rec in group[k:]:
            dev_records.append({**rec, "split_reason": "stratified"})

    rng.shuffle(leftovers)
    for rec in leftovers:
        if len(locked_records) < target_locked:
            locked_records.append({**rec, "split_reason": "stratified_remainder"})
        else:
            dev_records.append({**rec, "split_reason": "stratified_remainder"})

    # Balance exact locked count if rounding drifted by a few docs.
    if len(locked_records) < target_locked:
        movable = [r for r in dev_records if r.get("split_reason") != "pinned_dev_fixture"]
        rng.shuffle(movable)
        move_ids = {r["sha256"] for r in movable[: target_locked - len(locked_records)]}
        new_dev: list[dict[str, Any]] = []
        for rec in dev_records:
            if rec["sha256"] in move_ids:
                locked_records.append({**rec, "split_reason": "rebalanced"})
            else:
                new_dev.append(rec)
        dev_records = new_dev
    elif len(locked_records) > target_locked:
        rng.shuffle(locked_records)
        excess = locked_records[target_locked:]
        locked_records = locked_records[:target_locked]
        for rec in excess:
            dev_records.append({**rec, "split_reason": "rebalanced"})

    dev_records.sort(key=lambda r: r["canonical_filename"].lower())
    locked_records.sort(key=lambda r: r["canonical_filename"].lower())

    dev_hashes = {r["sha256"] for r in dev_records}
    locked_hashes = {r["sha256"] for r in locked_records}
    if dev_hashes & locked_hashes:
        raise RuntimeError(f"SHA-256 leakage detected between dev and locked_test: {dev_hashes & locked_hashes}")
    if len(dev_hashes) + len(locked_hashes) != len(inventory):
        raise RuntimeError("Split cardinality mismatch against inventory")

    smoke_subset = _select_smoke_subset(dev_records)
    short_slice_suite = _build_short_slice_suite(dev_records, locked_records, rng=rng)

    def _summarize(recs: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "count": len(recs),
            "classify_mode": dict(Counter(r["classify_mode"] for r in recs)),
            "has_outline": sum(1 for r in recs if r["has_outline"]),
            "has_shaded_rects": sum(1 for r in recs if r["has_shaded_rects"]),
            "has_existing_capture": sum(1 for r in recs if r["has_existing_capture"]),
            "page_bucket": dict(Counter(r["page_bucket"] for r in recs)),
            "template_family": dict(Counter(r["template_family"] for r in recs)),
        }

    return {
        "seed": seed,
        "locked_test_ratio": locked_test_ratio,
        "total_unique": len(inventory),
        "sha256_overlap": 0,
        "summary": {
            "dev": _summarize(dev_records),
            "locked_test": _summarize(locked_records),
            "smoke": _summarize(smoke_subset),
            "short_slice_suite": {
                "count": len(short_slice_suite),
                "dev": sum(1 for s in short_slice_suite if s["split"] == "dev"),
                "locked_test": sum(1 for s in short_slice_suite if s["split"] == "locked_test"),
            },
        },
        "dev": dev_records,
        "locked_test": locked_records,
        "smoke": smoke_subset,
        "short_slice_suite": short_slice_suite,
    }


def build_capture_manifest(
    inventory: list[dict[str, Any]],
    existing_manifest_path: Path | None = None,
) -> dict[str, list[int]]:
    """Build a canonical 110-PDF capture manifest compatible with tools/capture_hybrid_corpus.py."""
    import json

    existing: dict[str, list[int]] = {}
    if existing_manifest_path is not None and existing_manifest_path.is_file():
        loaded = json.loads(existing_manifest_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            existing = {
                str(k): [int(p) for p in v]
                for k, v in loaded.items()
                if isinstance(v, list) and v and all(isinstance(p, int) and p >= 1 for p in v)
            }

    manifest: dict[str, list[int]] = {}
    for rec in sorted(inventory, key=lambda r: r["canonical_filename"].lower()):
        filename = rec["canonical_filename"]
        page_count = max(1, int(rec.get("page_count") or 1))
        if filename in existing:
            pages = [p for p in existing[filename] if 1 <= p <= page_count]
            manifest[filename] = pages or list(range(1, min(6, page_count) + 1))
        else:
            manifest[filename] = list(range(1, min(6, page_count) + 1))
    return manifest


__all__ = [
    "PINNED_DEV_MARKERS",
    "build_capture_manifest",
    "build_stratified_splits",
    "deduplicate_benchpdf",
    "infer_template_family",
    "profile_unique_pdfs",
]
