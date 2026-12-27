# Copyright (c) Opendatalab. All rights reserved.
"""Deterministic, zero-human, zero-AI correctness oracles for the Hybrid experiment series."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ufffd]")
_PUA_RE = re.compile(r"[\ue000-\uf8ff]")
_CID_RE = re.compile(r"\(cid:\d+\)")
_SPACED_DEC_RE = re.compile(r"\d\s+\.\s+\d")
_SPACED_DIGIT_RE = re.compile(r"\d\s+\d|\d\s*\.\s+\d|\d\s+\.\s*\d")
_HYPHEN_SPACE_RE = re.compile(r"[A-Za-z]{2,}-\s+(?!(?:and|or|to|vs|versus)\b)[a-z]{2,}")
_SHATTERED_SMALLCAPS_RE = re.compile(r"\b(?:[A-Za-z]\s+){3,}[A-Za-z]\b")
_MATRIX_OR_TEXT_ENV_RE = re.compile(
    r"\\begin\{(?:matrix|pmatrix|bmatrix|Bmatrix|vmatrix|Vmatrix|smallmatrix|array|cases)\}.*?\\end\{(?:matrix|pmatrix|bmatrix|Bmatrix|vmatrix|Vmatrix|smallmatrix|array|cases)\}"
    r"|\\text\{[^{}]*\}",
    re.DOTALL,
)
_NUM_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])[-\u2212](?=\d|\.\d)(?:\d+(?:[.,]\d+)?|\.\d+)%?(?![A-Za-z0-9_])"
    r"|(?<![A-Za-z0-9_.])(?:\d+(?:[.,]\d+)?|\.\d+)%?(?![A-Za-z0-9_])"
)


def _strip_matrix_and_text_envs(expr: str) -> str:
    return _MATRIX_OR_TEXT_ENV_RE.sub(" ", expr)
_WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9]{2,}")
_ALNUM_RE = re.compile(r"[^\W_]", re.UNICODE)
_LEFT_CMD_RE = re.compile(r"(?<!\\)(?:\\\\)*\\left\b")
_RIGHT_CMD_RE = re.compile(r"(?<!\\)(?:\\\\)*\\right\b")
_UNESCAPED_DOLLAR_RE = re.compile(r"(?<!\\)(?:\\\\)*\$")
_DETAILS_RE = re.compile(r"<details\b[^>]*>(.*?)</details>", re.IGNORECASE | re.DOTALL)
_TAG_STRIP_RE = re.compile(r"<[^>]+>")
_NUM_HEADING_RE = re.compile(r"^(\d+(?:\.\d+)*|[A-Z](?:\.\d+)+)(?:[.)]\s+|\s+)(?=\S)")
_ROMAN_PREFIX_RE = re.compile(r"^(I|II|III|IV|V|VI|VII|VIII|IX|X|XI|XII)\.\s+(?=\S)")
_ALPHA_PREFIX_RE = re.compile(r"^([A-Z])\.\s+(?=\S)")
_UNBALANCED_OPEN_CLOSE = (
    (r"\(", r"\)"),
    (r"\[", r"\]"),
)
_AUX_TYPES: frozenset[str] = frozenset({"aside_text", "footer", "header", "page_number"})


def _normalize_title_key(text: str) -> str:
    """Normalize a heading or bookmark title for deterministic matching."""
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def _plain_segments_from_spans(content: Any) -> tuple[list[str], list[str]]:
    """Split block content into non-math text segments (separated at inline math) and inline LaTeX strings."""
    if isinstance(content, str):
        return ([content] if content else []), []
    if not isinstance(content, list):
        return [], []
    segments: list[str] = []
    current: list[str] = []
    inline_math: list[str] = []

    def _flush() -> None:
        if current:
            segments.append("".join(current))
            current.clear()

    def _walk(items: list[Any]) -> None:
        for span in items:
            if isinstance(span, dict):
                stype = span.get("type")
                val = span.get("content")
            else:
                stype = getattr(span, "type", None)
                val = getattr(span, "content", None)
            stype_str = str(getattr(stype, "value", stype) or "")
            if stype_str == "equation_inline":
                _flush()
                if isinstance(val, str):
                    inline_math.append(val)
            elif stype_str == "hyperlink" and isinstance(val, list):
                _walk(val)
            elif isinstance(val, str):
                current.append(val)

    _walk(content)
    _flush()
    return segments, inline_math


def _plain_from_spans(content: Any) -> tuple[str, list[str]]:
    """Split block content into plain non-math text and inline equation LaTeX strings."""
    segments, inline_math = _plain_segments_from_spans(content)
    return "".join(segments), inline_math


def _iter_visible_text_units_with_segments(
    middle_json: Any,
) -> list[tuple[int, int, str, list[str], list[str]]]:
    """Yield (page_idx, block_index, block_type, plain_text_segments, inline_math_list) for content blocks."""
    units: list[tuple[int, int, str, list[str], list[str]]] = []
    for page in middle_json.pages:
        page_idx = int(page.page_idx)
        for block in page.blocks:
            btype = str(getattr(block.type, "value", block.type))
            bidx = int(block.index)
            if btype in {"header", "footer", "page_number"}:
                continue
            if btype == "equation":
                latex = str(getattr(block, "content", "") or "")
                units.append((page_idx, bidx, btype, [], [latex] if latex else []))
                continue
            if btype == "code":
                for child in getattr(block, "content", []) or []:
                    ctype = str(getattr(child.type, "value", child.type))
                    if ctype == "code_body":
                        body = str(getattr(child, "content", "") or "")
                        units.append((page_idx, bidx, ctype, [body] if body else [], []))
                    else:
                        segs, math_list = _plain_segments_from_spans(getattr(child, "content", []))
                        units.append((page_idx, bidx, ctype, segs, math_list))
                continue
            if btype in {"image", "chart", "table"}:
                for child in getattr(block, "content", []) or []:
                    ctype = str(getattr(child.type, "value", child.type))
                    if ctype.endswith(("_caption", "_footnote")):
                        segs, math_list = _plain_segments_from_spans(getattr(child, "content", []))
                        units.append((page_idx, bidx, ctype, segs, math_list))
                    elif ctype == "table_body":
                        raw_html = str(getattr(child, "content", "") or "")
                        stripped = _TAG_STRIP_RE.sub(" ", raw_html)
                        units.append((page_idx, bidx, ctype, [stripped] if stripped.strip() else [], []))
                continue
            if btype == "list":
                for child in getattr(block, "content", []) or []:
                    ctype = str(getattr(child.type, "value", child.type))
                    if ctype == "list":
                        for nested in getattr(child, "content", []) or []:
                            segs, math_list = _plain_segments_from_spans(getattr(nested, "content", []))
                            units.append((page_idx, bidx, "list_item", segs, math_list))
                    else:
                        segs, math_list = _plain_segments_from_spans(getattr(child, "content", []))
                        units.append((page_idx, bidx, "list_item", segs, math_list))
                continue
            if btype == "index":
                for child in getattr(block, "content", []) or []:
                    segs, math_list = _plain_segments_from_spans(getattr(child, "content", []))
                    units.append((page_idx, bidx, "index_item", segs, math_list))
                continue
            segs, math_list = _plain_segments_from_spans(getattr(block, "content", []))
            units.append((page_idx, bidx, btype, segs, math_list))
    return units


def _iter_visible_text_units(middle_json: Any) -> list[tuple[int, int, str, str, list[str]]]:
    """Yield (page_idx, block_index, block_type, plain_text, inline_math_list) for content blocks."""
    return [
        (page_idx, bidx, btype, "".join(segs), math_list)
        for page_idx, bidx, btype, segs, math_list in _iter_visible_text_units_with_segments(middle_json)
    ]


def _has_unbalanced_latex(expr: str) -> bool:
    """Detect unbalanced braces or unescaped inline/display delimiters in a LaTeX string."""
    depth = 0
    escaped = False
    for ch in expr:
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return True
    if depth != 0:
        return True
    for opener, closer in _UNBALANCED_OPEN_CLOSE:
        if expr.count(opener) != expr.count(closer):
            return True
    if len(_LEFT_CMD_RE.findall(expr)) != len(_RIGHT_CMD_RE.findall(expr)):
        return True
    if _UNESCAPED_DOLLAR_RE.search(expr) is not None:
        return True
    return False


def audit_text_defects(middle_json: Any, markdown_text: str) -> dict[str, Any]:
    """Audit control chars, PUA, CID tags, spaced decimals, small-caps splits, and LaTeX balance."""
    total_chars = 0
    total_blocks = 0
    defect_blocks = 0
    ctrl_char_count = 0
    ctrl_blocks = 0
    replacement_char_count = 0
    pua_char_count = 0
    cid_pattern_count = 0
    inline_math_total = 0
    inline_spaced_decimal_count = 0
    inline_spaced_digit_count = 0
    display_math_total = 0
    display_empty_count = 0
    hyphen_space_artifact_count = 0
    shattered_smallcaps_count = 0
    unbalanced_latex_delimiter_count = 0
    samples: dict[str, list[dict[str, Any]]] = {
        "ctrl": [],
        "pua": [],
        "cid": [],
        "spaced_decimal": [],
        "spaced_digit": [],
        "shattered_smallcaps": [],
        "unbalanced_latex": [],
        "hyphen_space": [],
    }

    def _record(kind: str, page_idx: int, block_index: int, snippet: str) -> None:
        if len(samples[kind]) < 15:
            samples[kind].append({"page_idx": page_idx, "block_index": block_index, "snippet": snippet[:140]})

    for page_idx, bidx, btype, segments, math_list in _iter_visible_text_units_with_segments(middle_json):
        text = "".join(segments)
        total_blocks += 1
        block_has_defect = False

        if btype == "equation":
            display_math_total += 1
            if not math_list or not math_list[0].strip():
                display_empty_count += 1
                block_has_defect = True
            else:
                expr = math_list[0]
                if _SPACED_DEC_RE.search(expr):
                    inline_spaced_decimal_count += 1
                    block_has_defect = True
                    _record("spaced_decimal", page_idx, bidx, expr)
                if _SPACED_DIGIT_RE.search(_strip_matrix_and_text_envs(expr)):
                    inline_spaced_digit_count += 1
                    block_has_defect = True
                    _record("spaced_digit", page_idx, bidx, expr)
                if _has_unbalanced_latex(expr):
                    unbalanced_latex_delimiter_count += 1
                    block_has_defect = True
                    _record("unbalanced_latex", page_idx, bidx, expr)
        else:
            for expr in math_list:
                inline_math_total += 1
                if _SPACED_DEC_RE.search(expr):
                    inline_spaced_decimal_count += 1
                    block_has_defect = True
                    _record("spaced_decimal", page_idx, bidx, expr)
                if _SPACED_DIGIT_RE.search(_strip_matrix_and_text_envs(expr)):
                    inline_spaced_digit_count += 1
                    block_has_defect = True
                    _record("spaced_digit", page_idx, bidx, expr)
                if _has_unbalanced_latex(expr):
                    unbalanced_latex_delimiter_count += 1
                    block_has_defect = True
                    _record("unbalanced_latex", page_idx, bidx, expr)

        if text:
            total_chars += len(text)
            ctrl_hits = _CTRL_RE.findall(text)
            if ctrl_hits:
                ctrl_char_count += len(ctrl_hits)
                replacement_char_count += sum(1 for c in ctrl_hits if c == "\ufffd")
                ctrl_blocks += 1
                block_has_defect = True
                m = _CTRL_RE.search(text)
                if m is not None:
                    start = max(0, m.start() - 25)
                    _record("ctrl", page_idx, bidx, repr(text[start : m.end() + 25]))
            pua_hits = _PUA_RE.findall(text)
            if pua_hits:
                pua_char_count += len(pua_hits)
                block_has_defect = True
                m = _PUA_RE.search(text)
                if m is not None:
                    start = max(0, m.start() - 25)
                    _record("pua", page_idx, bidx, repr(text[start : m.end() + 25]))
            cid_hits = _CID_RE.findall(text)
            if cid_hits:
                cid_pattern_count += len(cid_hits)
                block_has_defect = True
                _record("cid", page_idx, bidx, text)
            if btype == "table_body":
                if _SPACED_DEC_RE.search(text):
                    inline_spaced_decimal_count += 1
                    block_has_defect = True
                    _record("spaced_decimal", page_idx, bidx, text)
            elif btype != "code_body":
                hyphen_hits: list[str] = []
                shattered_hits: list[str] = []
                for seg in segments:
                    hyphen_hits.extend(_HYPHEN_SPACE_RE.findall(seg))
                    shattered_hits.extend(_SHATTERED_SMALLCAPS_RE.findall(seg))
                if hyphen_hits:
                    hyphen_space_artifact_count += len(hyphen_hits)
                    block_has_defect = True
                    _record("hyphen_space", page_idx, bidx, ", ".join(hyphen_hits[:3]))
                if shattered_hits:
                    shattered_smallcaps_count += len(shattered_hits)
                    block_has_defect = True
                    _record("shattered_smallcaps", page_idx, bidx, ", ".join(shattered_hits[:3]))

        if block_has_defect:
            defect_blocks += 1

    bad_chars = ctrl_char_count + pua_char_count
    clean_char_rate = 1.0 - (bad_chars / max(1, total_chars))
    defect_free_block_rate = 1.0 - (defect_blocks / max(1, total_blocks))
    return {
        "total_chars": total_chars,
        "total_blocks": total_blocks,
        "defect_blocks": defect_blocks,
        "ctrl_char_count": ctrl_char_count,
        "ctrl_blocks": ctrl_blocks,
        "replacement_char_count": replacement_char_count,
        "pua_char_count": pua_char_count,
        "cid_pattern_count": cid_pattern_count,
        "inline_math_total": inline_math_total,
        "inline_spaced_decimal_count": inline_spaced_decimal_count,
        "inline_spaced_digit_count": inline_spaced_digit_count,
        "display_math_total": display_math_total,
        "display_empty_count": display_empty_count,
        "hyphen_space_artifact_count": hyphen_space_artifact_count,
        "shattered_smallcaps_count": shattered_smallcaps_count,
        "unbalanced_latex_delimiter_count": unbalanced_latex_delimiter_count,
        "markdown_length_chars": len(markdown_text),
        "clean_char_rate": round(clean_char_rate, 6),
        "defect_free_block_rate": round(defect_free_block_rate, 6),
        "samples": samples,
    }


def _collect_native_visible_alnum(pdf_doc: Any, page_indices: list[int]) -> tuple[int, str]:
    """Collect visible non-margin (0.08 <= cy <= 0.92) native PDF alphanumeric text."""
    parts: list[str] = []
    for pidx in page_indices:
        if pidx < 0 or pidx >= pdf_doc.page_count:
            continue
        _, ph = pdf_doc.page_size(pidx)
        if ph <= 0:
            continue
        for ch_info in pdf_doc[pidx].get_chars():
            if ch_info.get("text_render_mode") in (3, 7) or ch_info.get("text_is_visible") is False:
                continue
            raw_box = ch_info.get("bbox")
            if hasattr(raw_box, "bbox"):
                raw_box = raw_box.bbox
            if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
                continue
            cy = ((float(raw_box[1]) + float(raw_box[3])) / 2.0) / float(ph)
            if not (0.08 <= cy <= 0.92):
                continue
            ch = str(ch_info.get("char") or "")
            for c in ch:
                if _ALNUM_RE.match(c):
                    parts.append(c.lower())
    joined = "".join(parts)
    return len(joined), joined


def audit_markdown_conservation(
    model_json: Any,
    middle_json: Any,
    markdown_text: str,
    projection_report: dict[str, Any],
    *,
    full_markdown_text: str | None = None,
    pdf_doc: Any | None = None,
) -> dict[str, Any]:
    """Quantify content reclassified to aside_text or dropped from Default Markdown."""
    model_non_aux_blocks = 0
    model_non_aux_chars = 0
    for page in model_json.pages:
        for blk in page:
            btype = str(blk.get("type") or "")
            if btype in _AUX_TYPES:
                continue
            model_non_aux_blocks += 1
            txt, _ = _plain_from_spans(blk.get("content"))
            model_non_aux_chars += len(txt)

    stage1b = projection_report.get("stage1b_roles") or {}
    reclassified = list(stage1b.get("reclassified") or [])
    isolated = list(stage1b.get("isolated") or [])
    by_reason = dict(Counter(str(item.get("reason") or "unknown") for item in reclassified))
    by_new_type = dict(Counter(str(item.get("new_type") or "unknown") for item in reclassified))
    isolated_by_reason = dict(Counter(str(item.get("reason") or "unknown") for item in isolated))
    swallowed_footers = list(stage1b.get("swallowed_footers") or [])
    visual_labels = list(stage1b.get("visual_labels") or [])

    reclass_ids = {str(item.get("id")) for item in reclassified if item.get("new_type") == "aside_text"}
    dropped_aside_chars = 0
    dropped_aside_blocks = 0
    aside_samples: list[dict[str, Any]] = []
    for page in middle_json.pages:
        pidx = int(page.page_idx)
        for blk in page.blocks:
            btype = str(getattr(blk.type, "value", blk.type))
            if btype != "aside_text":
                continue
            bid = f"{pidx}/{blk.index}"
            if bid in reclass_ids:
                dropped_aside_blocks += 1
                txt, _ = _plain_from_spans(getattr(blk, "content", []))
                dropped_aside_chars += len(txt)
                if len(aside_samples) < 10:
                    aside_samples.append({"id": bid, "snippet": txt[:120]})

    native_alnum_count: int | None = None
    default_md_alnum_count = len(_ALNUM_RE.findall(markdown_text))
    native_char_conservation_ratio: float | None = None
    if pdf_doc is not None:
        native_alnum_count, _ = _collect_native_visible_alnum(pdf_doc, list(model_json.resolved_page_indices))
        if native_alnum_count > 0:
            native_char_conservation_ratio = round(min(1.5, default_md_alnum_count / native_alnum_count), 6)

    full_len = len(full_markdown_text) if full_markdown_text is not None else len(markdown_text)
    return {
        "model_non_aux_blocks": model_non_aux_blocks,
        "model_non_aux_chars": model_non_aux_chars,
        "default_md_chars": len(markdown_text),
        "full_md_chars": full_len,
        "default_vs_full_char_gap": max(0, full_len - len(markdown_text)),
        "stage1b_reclassified_total": len(reclassified),
        "stage1b_reclassified_by_reason": by_reason,
        "stage1b_reclassified_by_type": by_new_type,
        "stage1b_isolated_count": len(isolated),
        "stage1b_isolated_by_reason": isolated_by_reason,
        "stage1b_dropped_aside_blocks": dropped_aside_blocks,
        "stage1b_dropped_aside_chars": dropped_aside_chars,
        "stage1b_swallowed_footers": len(swallowed_footers),
        "stage1b_visual_labels_isolated": len(visual_labels),
        "native_visible_alnum_chars": native_alnum_count,
        "default_md_alnum_chars": default_md_alnum_count,
        "native_char_conservation_ratio": native_char_conservation_ratio,
        "dropped_aside_samples": aside_samples,
    }


def _expected_numbering_level(text: str) -> int | None:
    """Infer expected Markdown heading level (2..6) from an explicit section number prefix."""
    match = _NUM_HEADING_RE.match(text.strip())
    if match is None:
        return None
    token = match.group(1)
    parts = [p for p in token.split(".") if p]
    return min(6, 1 + len(parts))


def _strip_heading_prefix_for_match(text: str) -> str:
    """Strip a leading numeric, Roman, or uppercase letter section prefix for outline matching."""
    stripped = text.strip()
    for pat in (_NUM_HEADING_RE, _ROMAN_PREFIX_RE, _ALPHA_PREFIX_RE):
        match = pat.match(stripped)
        if match is not None:
            return stripped[match.end() :].strip()
    return stripped


def audit_heading_hierarchy(pdf_bytes: bytes | None, middle_json: Any) -> dict[str, Any]:
    """Audit heading nesting depth, flat-H2 collapse, level skips, and PDF /Outlines match."""
    headings: list[dict[str, Any]] = []
    numbered_subheadings = 0
    flat_h2_collapsed = 0
    level_skip_violations = 0
    prev_level: int | None = None

    for page in middle_json.pages:
        pidx = int(page.page_idx)
        for blk in page.blocks:
            btype = str(getattr(blk.type, "value", blk.type))
            if btype not in {"doc_title", "paragraph_title"}:
                continue
            txt, _ = _plain_from_spans(getattr(blk, "content", []))
            level = int(getattr(blk, "level", 1 if btype == "doc_title" else 2))
            if prev_level is not None and level > prev_level + 1:
                level_skip_violations += 1
            prev_level = level
            expected = _expected_numbering_level(txt) if btype == "paragraph_title" else 1
            if btype == "paragraph_title" and expected is not None and expected >= 3:
                numbered_subheadings += 1
                if level == 2:
                    flat_h2_collapsed += 1
            headings.append(
                {
                    "page_idx": pidx,
                    "type": btype,
                    "level": level,
                    "expected_num_level": expected,
                    "norm_title": _normalize_title_key(txt),
                    "strip_title": _normalize_title_key(_strip_heading_prefix_for_match(txt)),
                    "title": txt[:100],
                }
            )

    outline_count = 0
    outline_matched = 0
    outline_depth_matched = 0
    outline_mismatches: list[dict[str, Any]] = []
    if pdf_bytes is not None:
        from docvortex.document.pdf.hidden_text import extract_pdf_outline
        from docvortex.postprocess.hybrid import compute_outline_base_level

        from .corpus import _quiet_pypdf_logger

        page_set = {int(p.page_idx) for p in middle_json.pages}
        with _quiet_pypdf_logger():
            raw_outline = extract_pdf_outline(pdf_bytes)
        cleaned_outline = list(raw_outline)
        for idx in range(len(cleaned_outline) - 1):
            curr = cleaned_outline[idx]
            nxt = cleaned_outline[idx + 1]
            if (
                curr.page_idx == nxt.page_idx
                and nxt.level > curr.level
                and nxt.title
                and curr.title.endswith(nxt.title)
            ):
                prefix = curr.title[: -len(nxt.title)].strip()
                if prefix:
                    cleaned_outline[idx] = curr.model_copy(update={"title": prefix})

        doc_title_keys = {h["norm_title"] for h in headings if h["type"] == "doc_title" and h["norm_title"]}
        base_lvl = compute_outline_base_level(cleaned_outline, doc_title_keys)
        outline_entries = [e for e in cleaned_outline if e.page_idx in page_set and e.level >= base_lvl]
        outline_count = len(outline_entries)
        lookup: dict[tuple[int, str], list[int]] = {}
        for h in headings:
            if h["norm_title"]:
                lookup.setdefault((h["page_idx"], h["norm_title"]), []).append(h["level"])
            if h["strip_title"] and h["strip_title"] != h["norm_title"]:
                lookup.setdefault((h["page_idx"], h["strip_title"]), []).append(h["level"])
        for entry in outline_entries:
            k_full = _normalize_title_key(entry.title)
            k_strip = _normalize_title_key(_strip_heading_prefix_for_match(entry.title))
            levels = lookup.get((int(entry.page_idx), k_full)) or lookup.get((int(entry.page_idx), k_strip))
            if levels:
                outline_matched += 1
                expected_outline_level = min(6, max(2, 2 + (int(entry.level) - base_lvl)))
                if any(lvl == expected_outline_level for lvl in levels):
                    outline_depth_matched += 1
                else:
                    outline_mismatches.append(
                        {
                            "page_idx": int(entry.page_idx),
                            "title": entry.title[:80],
                            "outline_level": int(entry.level),
                            "expected_level": expected_outline_level,
                            "actual_levels": levels,
                        }
                    )

    return {
        "heading_count": len(headings),
        "doc_title_count": sum(1 for h in headings if h["type"] == "doc_title"),
        "paragraph_title_count": sum(1 for h in headings if h["type"] == "paragraph_title"),
        "numbered_subheadings": numbered_subheadings,
        "flat_h2_collapsed_subheadings": flat_h2_collapsed,
        "level_skip_violations": level_skip_violations,
        "outline_entries_in_range": outline_count,
        "outline_matched": outline_matched,
        "outline_depth_matched": outline_depth_matched,
        "outline_depth_match_rate": round(outline_depth_matched / outline_matched, 6) if outline_matched else None,
        "flat_h2_collapse_rate": round(flat_h2_collapsed / numbered_subheadings, 6) if numbered_subheadings else 0.0,
        "outline_mismatches": outline_mismatches[:20],
    }


class _HtmlTableGridParser(HTMLParser):
    """Minimal HTML table parser tracking rectangular grid dimensions with rowspan/colspan."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.depth = 0
        self.in_row = False
        self.in_cell = False
        self.row_index = -1
        self.row_widths: list[int] = []
        self.occupied: set[tuple[int, int]] = set()
        self.cell_texts: list[str] = []
        self._current_cell_parts: list[str] = []
        self.unclosed_stack: list[str] = []
        self.malformed = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "br" and self.in_cell:
            self._current_cell_parts.append(" ")
            return
        if t == "table":
            self.depth += 1
            self.unclosed_stack.append(t)
        elif self.depth == 1 and t == "tr":
            self.in_row = True
            self.row_index += 1
            self.unclosed_stack.append(t)
        elif self.depth == 1 and t in {"td", "th"} and self.in_row:
            self.in_cell = True
            self.unclosed_stack.append(t)
            self._current_cell_parts = []
            attr_map = {k.lower(): (v or "") for k, v in attrs}
            try:
                colspan = max(1, int(attr_map.get("colspan") or "1"))
                rowspan = max(1, int(attr_map.get("rowspan") or "1"))
            except ValueError:
                self.malformed = True
                colspan, rowspan = 1, 1
            col = 0
            while (self.row_index, col) in self.occupied:
                col += 1
            end_col = col + colspan
            for dr in range(rowspan):
                row_idx = self.row_index + dr
                while len(self.row_widths) <= row_idx:
                    self.row_widths.append(0)
                for dc in range(colspan):
                    self.occupied.add((row_idx, col + dc))
                self.row_widths[row_idx] = max(self.row_widths[row_idx], end_col)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in {"td", "th"} and self.in_cell:
            self.in_cell = False
            self.cell_texts.append("".join(self._current_cell_parts).strip())
            if self.unclosed_stack and self.unclosed_stack[-1] == t:
                self.unclosed_stack.pop()
            else:
                self.malformed = True
        elif t == "tr" and self.in_row:
            self.in_row = False
            if self.unclosed_stack and self.unclosed_stack[-1] == t:
                self.unclosed_stack.pop()
            else:
                self.malformed = True
        elif t == "table" and self.depth > 0:
            self.depth -= 1
            if self.unclosed_stack and self.unclosed_stack[-1] == t:
                self.unclosed_stack.pop()
            else:
                self.malformed = True

    def handle_data(self, data: str) -> None:
        if self.in_cell:
            self._current_cell_parts.append(data)


def _extract_bbox_text(pdf_doc: Any, page_idx: int, bbox: list[float]) -> str:
    """Extract visible native PDF characters inside a normalized bbox in char_idx order."""
    if pdf_doc is None or page_idx < 0 or page_idx >= pdf_doc.page_count:
        return ""
    pw, ph = pdf_doc.page_size(page_idx)
    if pw <= 0 or ph <= 0:
        return ""
    x0, y0, x1, y1 = bbox
    kept: list[tuple[int, float, float, float, float, bool, str]] = []
    for ch_info in pdf_doc[page_idx].get_chars():
        if ch_info.get("text_render_mode") in (3, 7) or ch_info.get("text_is_visible") is False:
            continue
        raw_box = ch_info.get("bbox")
        if hasattr(raw_box, "bbox"):
            raw_box = raw_box.bbox
        if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
            continue
        bx0, by0, bx1, by1 = float(raw_box[0]), float(raw_box[1]), float(raw_box[2]), float(raw_box[3])
        cx = ((bx0 + bx1) / 2.0) / float(pw)
        cy = ((by0 + by1) / 2.0) / float(ph)
        if x0 <= cx <= x1 and y0 <= cy <= y1:
            if ch_info.get("writing_angle") is not None:
                ang_deg = abs(math.degrees(float(ch_info["writing_angle"]))) % 180.0
            elif ch_info.get("rotation") is not None:
                ang_deg = abs(math.degrees(float(ch_info["rotation"]))) % 180.0
            else:
                ang_deg = 0.0
            vertical = 45.0 <= ang_deg <= 135.0
            kept.append((int(ch_info.get("char_idx", 0)), bx0, by0, bx1, by1, vertical, str(ch_info.get("char") or "")))
    kept.sort(key=lambda t: t[0])

    out: list[str] = []
    prev: tuple[int, float, float, float, float, bool, str] | None = None
    for item in kept:
        cidx, bx0, by0, bx1, by1, vertical, ch = item
        if ch in ("\r", "\n"):
            out.append(" ")
            prev = None
            continue
        if prev is not None:
            pidx_c, pbx0, pby0, pbx1, pby1, pvert, _ = prev
            span_h = (bx1 - bx0) if vertical else (by1 - by0)
            prev_span_h = (pbx1 - pbx0) if pvert else (pby1 - pby0)
            ref_h = max(4.0, max(span_h, prev_span_h))
            line_axis = ((bx0 + bx1) / 2.0) if vertical else ((by0 + by1) / 2.0)
            prev_line_axis = ((pbx0 + pbx1) / 2.0) if pvert else ((pby0 + pby1) / 2.0)
            adv_start, adv_end = (by0, by1) if vertical else (bx0, bx1)
            prev_adv_start, prev_adv_end = (pby0, pby1) if pvert else (pbx0, pbx1)
            edge_gap = max(0.0, adv_start - prev_adv_end, prev_adv_start - adv_end)
            if (
                cidx > pidx_c + 1
                or vertical != pvert
                or abs(line_axis - prev_line_axis) > 0.55 * ref_h
                or edge_gap > 0.35 * ref_h
                or ((not vertical) and bx0 < pbx0 - 0.5 * ref_h)
            ):
                out.append(" ")
        out.append(ch)
        prev = item
    return "".join(out)


def audit_table_integrity(middle_json: Any, *, pdf_doc: Any | None = None) -> dict[str, Any]:
    """Audit HTML table syntax, rectangularity, collapsed grids, and native-PDF numeric conservation."""
    table_count = 0
    empty_tables = 0
    malformed_html_tables = 0
    non_rectangular_tables = 0
    collapsed_single_col_tables = 0
    native_num_total = 0
    native_num_matched = 0
    samples: list[dict[str, Any]] = []

    for page in middle_json.pages:
        pidx = int(page.page_idx)
        for blk in page.blocks:
            btype = str(getattr(blk.type, "value", blk.type))
            if btype != "table":
                continue
            table_count += 1
            html_body = ""
            for child in getattr(blk, "content", []) or []:
                if str(getattr(child.type, "value", child.type)) == "table_body":
                    html_body = str(getattr(child, "content", "") or "")
                    break
            if not html_body.strip():
                empty_tables += 1
                continue
            parser = _HtmlTableGridParser()
            try:
                parser.feed(html_body)
                parser.close()
            except Exception:
                malformed_html_tables += 1
                continue
            if parser.malformed or parser.unclosed_stack or parser.depth != 0:
                malformed_html_tables += 1
            widths = [w for w in parser.row_widths if w > 0]
            if len(set(widths)) > 1:
                non_rectangular_tables += 1
                if len(samples) < 10:
                    samples.append(
                        {"page_idx": pidx, "block_index": int(blk.index), "issue": "non_rectangular", "widths": widths}
                    )

            max_width = max(widths, default=0)
            max_cell_chars = max((len(c) for c in parser.cell_texts), default=0)
            html_nums = Counter(_NUM_TOKEN_RE.findall(" ".join(parser.cell_texts)))
            html_num_total = sum(html_nums.values())
            if max_width == 1 and (html_num_total >= 20 or max_cell_chars >= 600):
                collapsed_single_col_tables += 1
                if len(samples) < 10:
                    samples.append(
                        {
                            "page_idx": pidx,
                            "block_index": int(blk.index),
                            "issue": "collapsed_single_col",
                            "widths": widths,
                            "max_cell_chars": max_cell_chars,
                            "html_nums": html_num_total,
                        }
                    )

            bbox = getattr(blk, "bbox", None)
            if pdf_doc is not None and isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                native_text = _extract_bbox_text(pdf_doc, pidx, [float(v) for v in bbox])
                native_nums = Counter(_NUM_TOKEN_RE.findall(native_text))
                matched = sum((native_nums & html_nums).values())
                native_num_total += sum(native_nums.values())
                native_num_matched += matched

    return {
        "table_count": table_count,
        "empty_tables": empty_tables,
        "malformed_html_tables": malformed_html_tables,
        "non_rectangular_tables": non_rectangular_tables,
        "collapsed_single_col_tables": collapsed_single_col_tables,
        "native_numeric_tokens": native_num_total,
        "matched_numeric_tokens": native_num_matched,
        "numeric_conservation_recall": round(native_num_matched / native_num_total, 6) if native_num_total else None,
        "samples": samples,
    }


def audit_reading_order_invariants(middle_json: Any) -> dict[str, Any]:
    """Check same-column vertical monotonicity across consecutive body/heading blocks."""
    same_column_pairs = 0
    vertical_inversions = 0
    samples: list[dict[str, Any]] = []

    for page in middle_json.pages:
        pidx = int(page.page_idx)
        body_blocks = [
            blk
            for blk in page.blocks
            if str(getattr(blk.type, "value", blk.type)) in {"text", "paragraph_title"}
            and isinstance(getattr(blk, "bbox", None), (list, tuple))
            and len(blk.bbox) == 4
        ]
        for prev, curr in zip(body_blocks, body_blocks[1:]):
            px0, py0, px1, _ = [float(v) for v in prev.bbox]
            cx0, cy0, cx1, _ = [float(v) for v in curr.bbox]
            min_w = min(max(1e-9, px1 - px0), max(1e-9, cx1 - cx0))
            overlap_x = min(px1, cx1) - max(px0, cx0)
            if overlap_x / min_w < 0.50:
                continue
            same_column_pairs += 1
            if cy0 + 0.01 < py0:
                vertical_inversions += 1
                if len(samples) < 10:
                    samples.append(
                        {
                            "page_idx": pidx,
                            "prev_index": int(prev.index),
                            "curr_index": int(curr.index),
                            "prev_y0": round(py0, 4),
                            "curr_y0": round(cy0, 4),
                        }
                    )

    rate = 1.0 - (vertical_inversions / same_column_pairs) if same_column_pairs else 1.0
    return {
        "same_column_pairs": same_column_pairs,
        "vertical_inversions": vertical_inversions,
        "monotonicity_rate": round(rate, 6),
        "samples": samples,
    }


def audit_visual_grounding(middle_json: Any, *, pdf_doc: Any | None = None) -> dict[str, Any]:
    """Audit visual asset presence and native-text lexical grounding for <details> interpretations."""
    visual_count = 0
    image_count = 0
    chart_count = 0
    details_count = 0
    grounded_tokens_total = 0
    grounded_tokens_matched = 0

    for page in middle_json.pages:
        pidx = int(page.page_idx)
        for blk in page.blocks:
            btype = str(getattr(blk.type, "value", blk.type))
            if btype not in {"image", "chart"}:
                continue
            visual_count += 1
            if btype == "image":
                image_count += 1
            else:
                chart_count += 1
            body_text = ""
            for child in getattr(blk, "content", []) or []:
                ctype = str(getattr(child.type, "value", child.type))
                if ctype.endswith("_body"):
                    body_text = str(getattr(child, "content", "") or "")
                    break
            if not body_text.strip():
                continue
            details_count += 1
            stripped = _TAG_STRIP_RE.sub(" ", body_text)
            pred_tokens = {tok.lower() for tok in _WORD_TOKEN_RE.findall(stripped)}
            bbox = getattr(blk, "bbox", None)
            if pdf_doc is not None and pred_tokens and isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                native_txt = _extract_bbox_text(pdf_doc, pidx, [float(v) for v in bbox])
                native_tokens = {tok.lower() for tok in _WORD_TOKEN_RE.findall(native_txt)}
                if native_tokens:
                    grounded_tokens_total += len(pred_tokens)
                    grounded_tokens_matched += len(pred_tokens & native_tokens)

    return {
        "visual_count": visual_count,
        "image_count": image_count,
        "chart_count": chart_count,
        "body_text_count": details_count,
        "details_tag_count": sum(
            1
            for page in middle_json.pages
            for blk in page.blocks
            if str(getattr(blk.type, "value", blk.type)) in {"image", "chart"}
            for child in (getattr(blk, "content", []) or [])
            if _DETAILS_RE.search(str(getattr(child, "content", "") or ""))
        ),
        "grounded_tokens_total": grounded_tokens_total,
        "grounded_tokens_matched": grounded_tokens_matched,
        "lexical_grounding_precision": (
            round(grounded_tokens_matched / grounded_tokens_total, 6) if grounded_tokens_total else None
        ),
    }


def audit_paragraph_links(middle_json: Any, projection_report: dict[str, Any]) -> dict[str, Any]:
    """Audit continuation flags and confirm zero dangling explicit continues_from pointers."""
    addresses: set[tuple[int, int, int | None]] = set()
    continues_prev = 0
    explicit_targets: list[tuple[str, tuple[int, int, int | None]]] = []

    for page in middle_json.pages:
        pidx = int(page.page_idx)
        for blk in page.blocks:
            bidx = int(blk.index)
            addresses.add((pidx, bidx, None))
            if getattr(blk, "continues_prev", None) is True:
                continues_prev += 1
            cf = getattr(blk, "continues_from", None)
            if cf is not None:
                explicit_targets.append((f"{pidx}/{bidx}", (int(cf.page_idx), int(cf.block_index), cf.child_index)))
            children = getattr(blk, "content", None)
            if isinstance(children, list):
                for cidx, child in enumerate(children):
                    addresses.add((pidx, bidx, cidx))
                    ccf = getattr(child, "continues_from", None)
                    if ccf is not None:
                        explicit_targets.append(
                            (f"{pidx}/{bidx}/{cidx}", (int(ccf.page_idx), int(ccf.block_index), ccf.child_index))
                        )

    dangling = [
        {"source": src, "target": list(tgt)} for src, tgt in explicit_targets if tgt not in addresses
    ]
    links = projection_report.get("paragraph_links") or {}
    return {
        "continues_prev_count": continues_prev,
        "continues_from_count": len(explicit_targets),
        "dangling_continues_from": len(dangling),
        "dangling_samples": dangling[:10],
        "candidates": len(links.get("candidates") or []),
        "rescued": len(links.get("rescued") or []),
        "vetoes": len(projection_report.get("vetoes") or []),
    }


def _canonical_json_sha256(obj: Any) -> str:
    """Hash a JSON-serializable object canonically with sorted keys."""
    encoded = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def check_deterministic_parity(
    baseline_middle: Any,
    candidate_middle: Any,
    baseline_md: str,
    candidate_md: str,
) -> dict[str, Any]:
    """Check strict byte-level parity of canonical MiddleJson and Markdown outputs."""
    base_dict = baseline_middle.to_dict() if hasattr(baseline_middle, "to_dict") else baseline_middle
    cand_dict = candidate_middle.to_dict() if hasattr(candidate_middle, "to_dict") else candidate_middle
    base_mid_hash = _canonical_json_sha256(base_dict)
    cand_mid_hash = _canonical_json_sha256(cand_dict)
    base_md_hash = hashlib.sha256(baseline_md.encode("utf-8")).hexdigest()
    cand_md_hash = hashlib.sha256(candidate_md.encode("utf-8")).hexdigest()

    first_diff: dict[str, Any] | None = None
    if base_mid_hash != cand_mid_hash:
        base_pages = base_dict.get("pages", [])
        cand_pages = cand_dict.get("pages", [])
        if len(base_pages) != len(cand_pages):
            first_diff = {"kind": "page_count", "baseline": len(base_pages), "candidate": len(cand_pages)}
        else:
            for p_pos, (bp, cp) in enumerate(zip(base_pages, cand_pages)):
                if bp != cp:
                    bb = bp.get("blocks", [])
                    cb = cp.get("blocks", [])
                    if len(bb) != len(cb):
                        first_diff = {
                            "kind": "block_count",
                            "page_idx": bp.get("page_idx"),
                            "baseline": len(bb),
                            "candidate": len(cb),
                        }
                    else:
                        for b_pos, (b1, b2) in enumerate(zip(bb, cb)):
                            if b1 != b2:
                                first_diff = {
                                    "kind": "block_diff",
                                    "page_idx": bp.get("page_idx"),
                                    "block_pos": b_pos,
                                    "baseline_type": b1.get("type"),
                                    "candidate_type": b2.get("type"),
                                }
                                break
                    if first_diff is None:
                        first_diff = {"kind": "page_diff", "page_pos": p_pos}
                    break

    return {
        "middle_json_match": base_mid_hash == cand_mid_hash,
        "markdown_match": base_md_hash == cand_md_hash,
        "exact_parity": (base_mid_hash == cand_mid_hash) and (base_md_hash == cand_md_hash),
        "baseline_middle_sha256": base_mid_hash,
        "candidate_middle_sha256": cand_mid_hash,
        "baseline_markdown_sha256": base_md_hash,
        "candidate_markdown_sha256": cand_md_hash,
        "first_diff": first_diff,
    }


def evaluate_captured_model_json(
    model_json_path: Path,
    *,
    pdf_path: Path | None = None,
    resolved_mode: str = "txt",
    include_shaded_containers: bool = True,
    enable_stage1b_roles: bool = True,
    continuation_resolver: Any | None = None,
) -> dict[str, Any]:
    """Run all deterministic oracles against a captured ModelJson and optional source PDF."""
    from docvortex.document.pdf import PDFDocument
    from docvortex.postprocess.hybrid import extract_shaded_container_rects, project_hybrid_middle_json
    from docvortex.render.contracts import RenderMode
    from docvortex.render.markdown import render_markdown
    from docvortex.schema import ModelJson

    raw_model = json.loads(model_json_path.read_text(encoding="utf-8"))
    model = ModelJson.model_validate(raw_model)

    pdf_bytes: bytes | None = None
    pdf_doc: Any | None = None
    page_containers: dict[int, list[list[float]]] | None = None
    pdf_outline: list[dict[str, Any]] | None = None
    try:
        if pdf_path is not None and pdf_path.is_file():
            from docvortex.document.pdf.hidden_text import extract_pdf_outline

            from .corpus import _quiet_pypdf_logger

            pdf_bytes = pdf_path.read_bytes()
            pdf_doc = PDFDocument(pdf_bytes)
            if include_shaded_containers and resolved_mode == "txt":
                page_containers = extract_shaded_container_rects(pdf_doc, model.resolved_page_indices)
            with _quiet_pypdf_logger():
                pdf_outline = [entry.model_dump(mode="json") for entry in extract_pdf_outline(pdf_bytes)]

        middle, report = project_hybrid_middle_json(
            model,
            continuation_resolver=continuation_resolver,
            resolver_mode="hybrid",
            page_containers=page_containers,
            enable_stage1b_roles=enable_stage1b_roles,
            pdf_outline=pdf_outline,
            pdf_document=pdf_doc if resolved_mode == "txt" else None,
        )
        default_md = render_markdown(middle, mode=RenderMode.DEFAULT)
        full_md = render_markdown(middle, mode=RenderMode.FULL)

        doc_for_native = pdf_doc if resolved_mode == "txt" else None
        return {
            "model_json_path": str(model_json_path),
            "slug": model_json_path.parent.name,
            "resolved_mode": resolved_mode,
            "pages": len(middle.pages),
            "page_indices": list(model.resolved_page_indices),
            "shaded_container_pages": len(page_containers or {}),
            "shaded_container_rects": sum(len(v) for v in (page_containers or {}).values()),
            "body_pitch": (report.get("profile") or {}).get("body_pitch"),
            "text_defects": audit_text_defects(middle, default_md),
            "conservation": audit_markdown_conservation(
                model,
                middle,
                default_md,
                report,
                full_markdown_text=full_md,
                pdf_doc=doc_for_native,
            ),
            "headings": audit_heading_hierarchy(pdf_bytes, middle),
            "tables": audit_table_integrity(middle, pdf_doc=doc_for_native),
            "reading_order": audit_reading_order_invariants(middle),
            "visuals": audit_visual_grounding(middle, pdf_doc=doc_for_native),
            "paragraph_links": audit_paragraph_links(middle, report),
        }
    finally:
        if pdf_doc is not None:
            pdf_doc.close()


def compute_pareto_vector(eval_result: dict[str, Any], *, elapsed_s: float | None = None) -> dict[str, Any]:
    """Summarize an oracle evaluation result into explicit O1-O8 axes (None = unscored)."""
    td = eval_result.get("text_defects") or {}
    cons = eval_result.get("conservation") or {}
    tbl = eval_result.get("tables") or {}
    ro = eval_result.get("reading_order") or {}
    vis = eval_result.get("visuals") or {}
    return {
        "O1_prose": {
            "ctrl_chars": td.get("ctrl_char_count"),
            "pua_chars": td.get("pua_char_count"),
            "cid_patterns": td.get("cid_pattern_count"),
            "hyphen_space_artifacts": td.get("hyphen_space_artifact_count"),
            "shattered_smallcaps": td.get("shattered_smallcaps_count"),
        },
        "O2_math": {
            "display_empty": td.get("display_empty_count"),
            "spaced_decimals": td.get("inline_spaced_decimal_count"),
            "spaced_digits": td.get("inline_spaced_digit_count"),
            "unbalanced_latex": td.get("unbalanced_latex_delimiter_count"),
        },
        "O3_tables": {
            "total": tbl.get("tables_total"),
            "non_rectangular": tbl.get("non_rectangular_tables"),
            "malformed": tbl.get("malformed_tables"),
            "min_numeric_recall": tbl.get("min_numeric_recall"),
        },
        "O4_structure_order": {
            "order_violations": ro.get("order_violations"),
            "unowned_captions": vis.get("unowned_captions"),
            "headings": eval_result.get("headings"),
        },
        "O5_chrome_separation": {
            "default_missing_body_blocks": cons.get("default_missing_body_blocks"),
            "full_missing_blocks": cons.get("full_missing_blocks"),
        },
        "O6_generalization": None,
        "O7_latency_s": elapsed_s,
        "O8_determinism": None,
    }


__all__ = [
    "audit_heading_hierarchy",
    "audit_markdown_conservation",
    "audit_paragraph_links",
    "audit_reading_order_invariants",
    "audit_table_integrity",
    "audit_text_defects",
    "audit_visual_grounding",
    "check_deterministic_parity",
    "compute_pareto_vector",
    "evaluate_captured_model_json",
]
