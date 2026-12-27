# Copyright (c) Opendatalab. All rights reserved.
"""Pure-Python GitHub-style Markdown and HTML table renderer producing crisp comparison PNGs."""

from __future__ import annotations

import difflib
import html
import re
from pathlib import Path
from typing import Any

_GFM_SEP_RE = re.compile(r"^(?:\|\s*:?-{3,}:?\s*\||\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?)$")
_BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_SUP_RE = re.compile(r"<sup[^>]*>(.*?)</sup>", re.IGNORECASE | re.DOTALL)
_SUB_RE = re.compile(r"<sub[^>]*>(.*?)</sub>", re.IGNORECASE | re.DOTALL)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_INLINE_ESC_PIPE_PLACEHOLDER = "\x00PIPE\x00"
_SAFE_INLINE_TAGS: frozenset[str] = frozenset({"br", "sup", "sub", "b", "strong", "i", "em", "code", "span", "u"})
_BLOCKED_CONTENT_TAGS: frozenset[str] = frozenset({"script", "style", "iframe", "object", "embed", "noscript"})
_MD_CODE_RE = re.compile(r"`([^`]+)`")
_MD_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_MD_ITALIC_RE = re.compile(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)")
_INLINE_MATH_RE = re.compile(r"(?<!\\)\$(?!\s)((?:\\.|[^$\\])+?)(?<!\s)(?<!\\)\$")
_MD_ESCAPE_RE = re.compile(r"\\([*_\[\]#$])")
_LATEX_SYMBOLS: dict[str, str] = {
    "circ": "°",
    "degree": "°",
    "pm": "±",
    "mp": "∓",
    "times": "×",
    "div": "÷",
    "cdot": "·",
    "leq": "≤",
    "le": "≤",
    "geq": "≥",
    "ge": "≥",
    "neq": "≠",
    "ne": "≠",
    "approx": "≈",
    "sim": "∼",
    "infty": "∞",
    "alpha": "α",
    "beta": "β",
    "gamma": "γ",
    "delta": "δ",
    "epsilon": "ε",
    "varepsilon": "ε",
    "zeta": "ζ",
    "eta": "η",
    "theta": "θ",
    "lambda": "λ",
    "mu": "μ",
    "nu": "ν",
    "xi": "ξ",
    "pi": "π",
    "rho": "ρ",
    "sigma": "σ",
    "tau": "τ",
    "phi": "φ",
    "varphi": "φ",
    "chi": "χ",
    "psi": "ψ",
    "omega": "ω",
    "Gamma": "Γ",
    "Delta": "Δ",
    "Theta": "Θ",
    "Lambda": "Λ",
    "Sigma": "Σ",
    "Phi": "Φ",
    "Omega": "Ω",
    "%": "%",
    "_": "_",
    ",": " ",
    ";": " ",
    ":": " ",
    " ": " ",
}
_TABLE_HTML_RE = re.compile(r"<table\b[^>]*>.*?</table>", re.IGNORECASE | re.DOTALL)
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_IMAGE_LINE_RE = re.compile(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$")
_UL_ITEM_RE = re.compile(r"^\s*[-*+]\s+(.*)$")
_OL_ITEM_RE = re.compile(r"^\s*(\d+[.)])\s+(.*)$")
_TOKEN_SPLIT_RE = re.compile(r"(\s+|[^\w\s])")


def _load_fonts() -> tuple[Any, Any, Any, Any]:
    """Load crisp Windows TTF fonts with fallback to Pillow default bitmap font."""
    from PIL import ImageFont

    regular_candidates = (
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\msyh.ttc",
    )
    bold_candidates = (
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\msyhbd.ttc",
    )
    reg_path = next((p for p in regular_candidates if Path(p).is_file()), None)
    bold_path = next((p for p in bold_candidates if Path(p).is_file()), reg_path)

    if reg_path is not None and bold_path is not None:
        return (
            ImageFont.truetype(reg_path, 15),
            ImageFont.truetype(bold_path, 15),
            ImageFont.truetype(bold_path, 16),
            ImageFont.truetype(reg_path, 13),
        )
    default = ImageFont.load_default()
    return default, default, default, default


def _clean_cell_text(raw: str) -> str:
    """Normalize inline breaks, super/sub tags, and HTML entities for crisp display."""
    text = _BR_RE.sub("\n", raw)
    text = _SUP_RE.sub(lambda m: f"^{m.group(1)}", text)
    text = _SUB_RE.sub(lambda m: f"_{m.group(1)}", text)
    text = _HTML_TAG_RE.sub("", text)
    text = html.unescape(text)
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return "\n".join(lines).strip()


def _read_braced_group(text: str, start: int) -> tuple[str, int] | None:
    """Read a balanced {...} group starting at start (where text[start] == '{')."""
    if start >= len(text) or text[start] != "{":
        return None
    depth = 0
    idx = start
    while idx < len(text):
        ch = text[idx]
        if ch == "\\":
            idx += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1 : idx], idx + 1
        idx += 1
    return None


def _latex_inner_to_html(latex: str) -> str:
    """Deterministically convert common inline LaTeX expressions into offline semantic HTML."""
    out: list[str] = []
    idx = 0
    length = len(latex)
    while idx < length:
        ch = latex[idx]
        if ch == "\\":
            idx += 1
            if idx >= length:
                break
            if latex[idx] in _LATEX_SYMBOLS and not latex[idx].isalpha():
                out.append(html.escape(_LATEX_SYMBOLS[latex[idx]], quote=False))
                idx += 1
                continue
            cmd_start = idx
            while idx < length and latex[idx].isalpha():
                idx += 1
            cmd = latex[cmd_start:idx]
            if cmd == "underline":
                grp = _read_braced_group(latex, idx)
                if grp is not None:
                    out.append(f"<u>{_latex_inner_to_html(grp[0])}</u>")
                    idx = grp[1]
                    continue
            if cmd in {"textbf", "mathbf"}:
                grp = _read_braced_group(latex, idx)
                if grp is not None:
                    out.append(f"<strong>{_latex_inner_to_html(grp[0])}</strong>")
                    idx = grp[1]
                    continue
            if cmd in {"textit", "mathit"}:
                grp = _read_braced_group(latex, idx)
                if grp is not None:
                    out.append(f"<em>{_latex_inner_to_html(grp[0])}</em>")
                    idx = grp[1]
                    continue
            if cmd in {"mathrm", "text", "operatorname"}:
                grp = _read_braced_group(latex, idx)
                if grp is not None:
                    out.append(_latex_inner_to_html(grp[0]))
                    idx = grp[1]
                    continue
            if cmd == "frac":
                num_grp = _read_braced_group(latex, idx)
                if num_grp is not None:
                    den_grp = _read_braced_group(latex, num_grp[1])
                    if den_grp is not None:
                        out.append(
                            '<span class="md-frac">'
                            f'<span class="md-frac-num">{_latex_inner_to_html(num_grp[0])}</span>'
                            f'<span class="md-frac-den">{_latex_inner_to_html(den_grp[0])}</span>'
                            "</span>"
                        )
                        idx = den_grp[1]
                        continue
            if cmd in _LATEX_SYMBOLS:
                out.append(html.escape(_LATEX_SYMBOLS[cmd], quote=False))
                continue
            out.append(html.escape(f"\\{cmd}", quote=False))
        elif ch in {"^", "_"}:
            tag = "sup" if ch == "^" else "sub"
            idx += 1
            if idx >= length:
                break
            if latex[idx] == "{":
                grp = _read_braced_group(latex, idx)
                if grp is not None:
                    content = grp[0].strip()
                    if ch == "^" and content in {r"\circ", r"\degree", "°"}:
                        out.append("°")
                    else:
                        out.append(f"<{tag}>{_latex_inner_to_html(content)}</{tag}>")
                    idx = grp[1]
                    continue
            if latex[idx] == "\\":
                cmd_start = idx + 1
                end = cmd_start
                while end < length and latex[end].isalpha():
                    end += 1
                cmd = latex[cmd_start:end]
                if ch == "^" and cmd in {"circ", "degree"}:
                    out.append("°")
                    idx = end
                    continue
                if cmd in _LATEX_SYMBOLS:
                    out.append(f"<{tag}>{html.escape(_LATEX_SYMBOLS[cmd], quote=False)}</{tag}>")
                    idx = end
                    continue
            out.append(f"<{tag}>{html.escape(latex[idx], quote=False)}</{tag}>")
            idx += 1
        elif ch in {"{", "}"}:
            out.append(f'<span class="md-latex-err">{html.escape(ch, quote=False)}</span>')
            idx += 1
        else:
            out.append(html.escape(ch, quote=False))
            idx += 1
    return "".join(out)


def _render_inline_latex_to_html(latex: str) -> str:
    """Wrap rendered inline LaTeX in a .md-math span."""
    return f'<span class="md-math">{_latex_inner_to_html(latex.strip())}</span>'


def _apply_inline_md_to_escaped(escaped: str) -> str:
    """Convert inline code, LaTeX math, Markdown emphasis, and backslash escapes in escaped text."""
    tokens: list[str] = []

    def _stash(rendered: str) -> str:
        idx = len(tokens)
        tokens.append(rendered)
        return f"\x00TOK{idx}\x00"

    def _stash_code(match: re.Match[str]) -> str:
        return _stash(f"<code>{match.group(1)}</code>")

    def _stash_math(match: re.Match[str]) -> str:
        raw_latex = html.unescape(match.group(1))
        return _stash(_render_inline_latex_to_html(raw_latex))

    out = _MD_CODE_RE.sub(_stash_code, escaped)
    out = _INLINE_MATH_RE.sub(_stash_math, out)
    out = _MD_ESCAPE_RE.sub(lambda m: _stash(m.group(1)), out)
    out = _MD_BOLD_RE.sub(r"<strong>\1</strong>", out)
    out = _MD_ITALIC_RE.sub(r"<em>\1</em>", out)
    for idx, snippet in enumerate(tokens):
        out = out.replace(f"\x00TOK{idx}\x00", snippet)
    return out


def _sanitize_bs4_node(node: Any) -> str:
    """Recursively serialize a BeautifulSoup node allowing only attribute-free safe inline tags."""
    from bs4 import Comment, NavigableString, Tag

    if isinstance(node, Comment):
        return ""
    if isinstance(node, NavigableString):
        return _apply_inline_md_to_escaped(html.escape(str(node), quote=True))
    if isinstance(node, Tag):
        tag = node.name.lower()
        if tag in _BLOCKED_CONTENT_TAGS:
            return ""
        if tag == "br":
            return "<br>"
        inner = "".join(_sanitize_bs4_node(child) for child in node.children)
        if tag in _SAFE_INLINE_TAGS:
            return f"<{tag}>{inner}</{tag}>"
        return inner
    return ""


def _format_inline_markdown_html(raw: str, *, preserve_safe_html: bool = False) -> str:
    """Render cell/caption inline Markdown and safe inline HTML with strict tag/attribute sanitization."""
    if not raw:
        return ""
    if preserve_safe_html:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(raw, "lxml")
        container = soup.body if soup.body is not None else soup
        return "".join(_sanitize_bs4_node(child) for child in container.children).strip()

    safe_tokens: list[str] = []

    def _stash_tag(rendered: str) -> str:
        idx = len(safe_tokens)
        safe_tokens.append(rendered)
        return f"\x00HTML{idx}\x00"

    working = _BR_RE.sub(lambda _m: _stash_tag("<br>"), raw)
    working = _SUP_RE.sub(
        lambda m: _stash_tag(f"<sup>{_apply_inline_md_to_escaped(html.escape(html.unescape(m.group(1)), quote=True))}</sup>"),
        working,
    )
    working = _SUB_RE.sub(
        lambda m: _stash_tag(f"<sub>{_apply_inline_md_to_escaped(html.escape(html.unescape(m.group(1)), quote=True))}</sub>"),
        working,
    )
    escaped = html.escape(html.unescape(working), quote=True)
    rendered = _apply_inline_md_to_escaped(escaped).replace("\n", "<br>")
    for idx, snippet in enumerate(safe_tokens):
        rendered = rendered.replace(f"\x00HTML{idx}\x00", snippet)
    return rendered.strip()


def _split_gfm_row(line: str, *, clean: bool = True) -> list[str]:
    """Split a GFM pipe table row respecting backslash-escaped pipes."""
    protected = line.strip().replace(r"\|", _INLINE_ESC_PIPE_PLACEHOLDER)
    if protected.startswith("|"):
        protected = protected[1:]
    if protected.endswith("|"):
        protected = protected[:-1]
    parts = [cell.replace(_INLINE_ESC_PIPE_PLACEHOLDER, "|") for cell in protected.split("|")]
    return [_clean_cell_text(cell) for cell in parts] if clean else [cell.strip() for cell in parts]


def _parse_html_table_tag(table_tag: Any) -> tuple[list[dict[str, Any]], int, int]:
    """Parse a BeautifulSoup <table> tag into positioned cell dicts honoring rowspan/colspan."""
    rows = table_tag.find_all("tr")
    occupied: set[tuple[int, int]] = set()
    cells: list[dict[str, Any]] = []
    max_col = 0
    max_row = len(rows)

    for r_idx, tr in enumerate(rows):
        in_thead = tr.find_parent("thead") is not None
        col = 0
        for tag in tr.find_all(["th", "td"], recursive=False):
            while (r_idx, col) in occupied:
                col += 1
            try:
                colspan = max(1, int(tag.get("colspan") or 1))
            except (TypeError, ValueError):
                colspan = 1
            try:
                rowspan = max(1, int(tag.get("rowspan") or 1))
            except (TypeError, ValueError):
                rowspan = 1
            max_row = max(max_row, r_idx + rowspan)
            max_col = max(max_col, col + colspan)
            for dr in range(rowspan):
                for dc in range(colspan):
                    occupied.add((r_idx + dr, col + dc))
            raw_inner = tag.decode_contents()
            cells.append(
                {
                    "row": r_idx,
                    "col": col,
                    "rowspan": rowspan,
                    "colspan": colspan,
                    "text": _clean_cell_text(raw_inner),
                    "is_header": (tag.name == "th") or in_thead,
                }
            )
            col += colspan
    return cells, max_row, max_col


def parse_markdown_with_table(md_text: str) -> dict[str, Any]:
    """Parse Markdown containing either an HTML <table> or a GFM pipe table plus captions/footnotes."""
    text = (md_text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return {"kind": "none", "before_lines": [], "grid": [], "num_rows": 0, "num_cols": 0, "after_lines": []}

    # Branch 1: HTML <table>...</table> block
    table_match = _TABLE_HTML_RE.search(text)
    if table_match is not None:
        from bs4 import BeautifulSoup

        before = text[: table_match.start()].strip()
        table_html = table_match.group(0)
        after = text[table_match.end() :].strip()
        soup = BeautifulSoup(table_html, "lxml")
        table_tag = soup.find("table")
        if table_tag is not None:
            grid, n_rows, n_cols = _parse_html_table_tag(table_tag)
            if n_rows > 0 and n_cols > 0:
                return {
                    "kind": "html",
                    "before_lines": [ln.strip() for ln in before.split("\n\n") if ln.strip()],
                    "grid": grid,
                    "num_rows": n_rows,
                    "num_cols": n_cols,
                    "after_lines": [ln.strip() for ln in after.split("\n\n") if ln.strip()],
                }

    # Branch 2: GFM pipe table (header row + separator row + body rows)
    lines = text.split("\n")
    sep_idx: int | None = None
    for i in range(1, len(lines)):
        if _GFM_SEP_RE.match(lines[i].strip()) and "|" in lines[i - 1]:
            sep_idx = i
            break
    if sep_idx is not None:
        header_idx = sep_idx - 1
        end_idx = sep_idx + 1
        while end_idx < len(lines) and "|" in lines[end_idx] and lines[end_idx].strip():
            end_idx += 1

        before_raw = "\n".join(lines[:header_idx]).strip()
        after_raw = "\n".join(lines[end_idx:]).strip()
        headers = _split_gfm_row(lines[header_idx])
        body_rows = [_split_gfm_row(lines[j]) for j in range(sep_idx + 1, end_idx)]
        num_cols = max([len(headers), *(len(r) for r in body_rows)], default=0)
        if num_cols > 0:
            grid: list[dict[str, Any]] = []
            for c_idx in range(num_cols):
                grid.append(
                    {
                        "row": 0,
                        "col": c_idx,
                        "rowspan": 1,
                        "colspan": 1,
                        "text": headers[c_idx] if c_idx < len(headers) else "",
                        "is_header": True,
                    }
                )
            for r_offset, row_vals in enumerate(body_rows, start=1):
                for c_idx in range(num_cols):
                    grid.append(
                        {
                            "row": r_offset,
                            "col": c_idx,
                            "rowspan": 1,
                            "colspan": 1,
                            "text": row_vals[c_idx] if c_idx < len(row_vals) else "",
                            "is_header": False,
                        }
                    )
            return {
                "kind": "gfm",
                "before_lines": [ln.strip() for ln in before_raw.split("\n\n") if ln.strip()],
                "grid": grid,
                "num_rows": 1 + len(body_rows),
                "num_cols": num_cols,
                "after_lines": [ln.strip() for ln in after_raw.split("\n\n") if ln.strip()],
            }

    return {
        "kind": "none",
        "before_lines": [],
        "grid": [],
        "num_rows": 0,
        "num_cols": 0,
        "after_lines": [text],
    }


def _wrap_text(draw: Any, text: str, font: Any, max_width: int) -> list[str]:
    """Wrap text (honoring explicit newlines and breaking oversized tokens) to fit max_width."""
    if not text:
        return [""]
    out_lines: list[str] = []
    safe_max = max(24, max_width)
    for paragraph in text.split("\n"):
        if not paragraph.strip():
            out_lines.append("")
            continue
        words = paragraph.split(" ")
        cur = ""
        for word in words:
            candidate = word if not cur else f"{cur} {word}"
            if draw.textlength(candidate, font=font) <= safe_max:
                cur = candidate
                continue
            if cur:
                out_lines.append(cur)
                cur = ""
            if draw.textlength(word, font=font) <= safe_max:
                cur = word
            else:
                # Hard-break long unbroken strings (e.g., URLs or wide numbers)
                chunk = ""
                for ch in word:
                    test = chunk + ch
                    if chunk and draw.textlength(test, font=font) > safe_max:
                        out_lines.append(chunk)
                        chunk = ch
                    else:
                        chunk = test
                cur = chunk
        if cur:
            out_lines.append(cur)
    return out_lines or [""]


def _span_attrs(tag: Any) -> str:
    """Return sanitized rowspan/colspan attributes when greater than 1."""
    attrs: list[str] = []
    for name in ("rowspan", "colspan"):
        try:
            val = int(tag.get(name) or 1)
        except (TypeError, ValueError):
            val = 1
        if val > 1:
            attrs.append(f' {name}="{val}"')
    return "".join(attrs)


def _find_gfm_table_bounds(lines: list[str]) -> tuple[int, int, int] | None:
    """Locate (header_idx, sep_idx, end_idx) for the first GFM pipe table in lines."""
    for i in range(1, len(lines)):
        if _GFM_SEP_RE.match(lines[i].strip()) and "|" in lines[i - 1]:
            end_idx = i + 1
            while end_idx < len(lines) and "|" in lines[end_idx] and lines[end_idx].strip():
                end_idx += 1
            return i - 1, i, end_idx
    return None


def _render_single_html_table(raw_table: str) -> tuple[str, int, int] | None:
    """Render one HTML <table> element as a sanitized semantic HTML table wrapper."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(raw_table, "lxml")
    table_tag = soup.find("table")
    if table_tag is None:
        return None
    _, n_rows, n_cols = _parse_html_table_tag(table_tag)
    if n_rows <= 0 or n_cols <= 0:
        return None
    thead_rows: list[str] = []
    tbody_rows: list[str] = []
    has_th = False
    for tr in table_tag.find_all("tr"):
        if tr.find_parent("table") is not table_tag:
            continue
        cell_htmls: list[str] = []
        for cell in tr.find_all(["th", "td"], recursive=False):
            tag_name = "th" if cell.name.lower() == "th" else "td"
            if tag_name == "th":
                has_th = True
            inner = _format_inline_markdown_html(cell.decode_contents(), preserve_safe_html=True)
            cell_htmls.append(f"<{tag_name}{_span_attrs(cell)}>{inner}</{tag_name}>")
        if not cell_htmls:
            continue
        row_markup = f"<tr>{''.join(cell_htmls)}</tr>"
        if tr.find_parent("thead") is not None:
            thead_rows.append(row_markup)
        else:
            tbody_rows.append(row_markup)
    cls = "md-rendered-table" if (thead_rows or has_th) else "md-rendered-table no-thead"
    parts = [f'<table class="{cls}">']
    if thead_rows:
        parts.append(f"<thead>{''.join(thead_rows)}</thead>")
    if tbody_rows:
        parts.append(f"<tbody>{''.join(tbody_rows)}</tbody>")
    parts.append("</table>")
    return f'<div class="md-table-scroll">{"".join(parts)}</div>', n_rows, n_cols


def _render_gfm_table(lines: list[str], header_idx: int, sep_idx: int, end_idx: int) -> tuple[str, int, int] | None:
    """Render one GFM pipe table slice as a sanitized semantic HTML table wrapper."""
    headers = _split_gfm_row(lines[header_idx], clean=False)
    body_rows = [_split_gfm_row(lines[j], clean=False) for j in range(sep_idx + 1, end_idx)]
    n_cols = max([len(headers), *(len(r) for r in body_rows)], default=0)
    if n_cols <= 0:
        return None
    n_rows = 1 + len(body_rows)
    head_cells = [
        f"<th>{_format_inline_markdown_html(headers[c] if c < len(headers) else '')}</th>" for c in range(n_cols)
    ]
    body_tr_html: list[str] = []
    for r_vals in body_rows:
        tds = [f"<td>{_format_inline_markdown_html(r_vals[c] if c < len(r_vals) else '')}</td>" for c in range(n_cols)]
        body_tr_html.append(f"<tr>{''.join(tds)}</tr>")
    wrapper = (
        '<div class="md-table-scroll">'
        '<table class="md-rendered-table">'
        f"<thead><tr>{''.join(head_cells)}</tr></thead>"
        f"<tbody>{''.join(body_tr_html)}</tbody>"
        "</table></div>"
    )
    return wrapper, n_rows, n_cols


def render_markdown_table_html(md_text: str, *, header_banner: str = "") -> str:
    """Render Markdown/HTML table + caption/footnotes as a sanitized semantic HTML fragment."""
    text = (md_text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    banner_html = ""
    table_html_out = ""
    before_lines: list[str] = []
    after_lines: list[str] = []
    kind_label = ""
    has_table = False

    if text:
        table_match = _TABLE_HTML_RE.search(text)
        if table_match is not None:
            rendered_tbl = _render_single_html_table(table_match.group(0))
            if rendered_tbl is not None:
                table_html_out, n_rows, n_cols = rendered_tbl
                has_table = True
                kind_label = f"HTML {n_rows}×{n_cols}"
                before_raw = text[: table_match.start()].strip()
                after_raw = text[table_match.end() :].strip()
                before_lines = [ln.strip() for ln in before_raw.split("\n\n") if ln.strip()]
                after_lines = [ln.strip() for ln in after_raw.split("\n\n") if ln.strip()]

        if not has_table:
            lines = text.split("\n")
            bounds = _find_gfm_table_bounds(lines)
            if bounds is not None:
                header_idx, sep_idx, end_idx = bounds
                rendered_gfm = _render_gfm_table(lines, header_idx, sep_idx, end_idx)
                if rendered_gfm is not None:
                    table_html_out, n_rows, n_cols = rendered_gfm
                    has_table = True
                    kind_label = f"GFM {n_rows}×{n_cols}"
                    before_raw = "\n".join(lines[:header_idx]).strip()
                    after_raw = "\n".join(lines[end_idx:]).strip()
                    before_lines = [ln.strip() for ln in before_raw.split("\n\n") if ln.strip()]
                    after_lines = [ln.strip() for ln in after_raw.split("\n\n") if ln.strip()]

    if header_banner or kind_label:
        badge = f'<span class="md-kind-badge">{html.escape(kind_label or "NO TABLE")}</span>'
        text_part = f"<span>{html.escape(header_banner)}</span>" if header_banner else "<span>Markdown Table</span>"
        banner_html = f'<div class="md-meta-banner">{text_part}{badge}</div>'

    if not has_table:
        escaped_raw = html.escape(text or "<empty>", quote=True)
        return (
            '<div class="md-table-doc">'
            f"{banner_html}"
            '<div class="md-error-box">No parseable HTML or GFM table found in extracted Markdown.</div>'
            f'<pre class="md-raw-fallback">{escaped_raw}</pre>'
            "</div>"
        )

    before_html = "".join(f'<div class="md-caption">{_format_inline_markdown_html(p)}</div>' for p in before_lines)
    after_html = "".join(f'<div class="md-footnote">{_format_inline_markdown_html(p)}</div>' for p in after_lines)
    return f'<div class="md-table-doc">{banner_html}{before_html}{table_html_out}{after_html}</div>'


def _render_markdown_text_chunk(chunk: str) -> str:
    """Render a non-table Markdown segment (headings, display math, images, lists, paragraphs)."""
    lines = chunk.split("\n")
    out: list[str] = []
    idx = 0
    total = len(lines)
    while idx < total:
        raw_line = lines[idx]
        stripped = raw_line.strip()
        if not stripped:
            idx += 1
            continue

        # GFM pipe table
        if idx + 1 < total and "|" in raw_line and _GFM_SEP_RE.match(lines[idx + 1].strip()):
            end_idx = idx + 2
            while end_idx < total and "|" in lines[end_idx] and lines[end_idx].strip():
                end_idx += 1
            rendered_gfm = _render_gfm_table(lines, idx, idx + 1, end_idx)
            if rendered_gfm is not None:
                out.append(rendered_gfm[0])
                idx = end_idx
                continue

        # Display math $$...$$ (single-line or multi-line)
        if stripped.startswith("$$"):
            if len(stripped) >= 4 and stripped.endswith("$$"):
                latex = stripped[2:-2].strip()
                out.append(f'<div class="md-display-math">{_latex_inner_to_html(latex)}</div>')
                idx += 1
                continue
            math_lines = [stripped[2:]]
            idx += 1
            closed = False
            while idx < total:
                cur = lines[idx].strip()
                if cur.endswith("$$"):
                    math_lines.append(cur[:-2])
                    idx += 1
                    closed = True
                    break
                math_lines.append(lines[idx])
                idx += 1
            latex = "\n".join(math_lines).strip()
            if closed:
                out.append(f'<div class="md-display-math">{_latex_inner_to_html(latex)}</div>')
            else:
                out.append(f'<div class="md-display-math">{html.escape("$$" + latex, quote=True)}</div>')
            continue

        # Headings #..######
        hm = _HEADING_RE.match(stripped)
        if hm is not None:
            level = len(hm.group(1))
            out.append(f'<h{level} class="md-h md-h{level}">{_format_inline_markdown_html(hm.group(2))}</h{level}>')
            idx += 1
            continue

        # Image links ![alt](path)
        im = _IMAGE_LINE_RE.match(stripped)
        if im is not None:
            path_label = html.escape(im.group(2).strip(), quote=True)
            out.append(f'<div class="md-img-chip">[Figure: {path_label}]</div>')
            idx += 1
            continue

        # Unordered list
        if _UL_ITEM_RE.match(raw_line) is not None:
            items: list[str] = []
            while idx < total:
                um = _UL_ITEM_RE.match(lines[idx])
                if um is None:
                    break
                items.append(f"<li>{_format_inline_markdown_html(um.group(1))}</li>")
                idx += 1
            out.append(f'<ul class="md-list">{"".join(items)}</ul>')
            continue

        # Ordered list
        if _OL_ITEM_RE.match(raw_line) is not None:
            items = []
            while idx < total:
                om = _OL_ITEM_RE.match(lines[idx])
                if om is None:
                    break
                items.append(f"<li>{_format_inline_markdown_html(om.group(1))} {_format_inline_markdown_html(om.group(2))}</li>")
                idx += 1
            out.append(f'<ol class="md-ol-list">{"".join(items)}</ol>')
            continue

        # Paragraph lines until blank or next block starter
        para_lines = [stripped]
        idx += 1
        while idx < total:
            nxt = lines[idx]
            nxt_s = nxt.strip()
            if (
                not nxt_s
                or nxt_s.startswith("$$")
                or _HEADING_RE.match(nxt_s) is not None
                or _IMAGE_LINE_RE.match(nxt_s) is not None
                or _UL_ITEM_RE.match(nxt) is not None
                or _OL_ITEM_RE.match(nxt) is not None
                or (idx + 1 < total and "|" in nxt and _GFM_SEP_RE.match(lines[idx + 1].strip()))
            ):
                break
            para_lines.append(nxt_s)
            idx += 1
        joined = "\n".join(para_lines)
        out.append(f'<p class="md-p">{_format_inline_markdown_html(joined)}</p>')
    return "".join(out)


def render_markdown_page_html(md_text: str) -> str:
    """Render a full Markdown page (tables, headings, math, lists, images, paragraphs) offline as safe HTML."""
    text = (md_text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return '<div class="md-empty">(empty page)</div>'

    parts: list[str] = []
    pos = 0
    for match in _TABLE_HTML_RE.finditer(text):
        before = text[pos : match.start()]
        if before.strip():
            parts.append(_render_markdown_text_chunk(before))
        rendered_tbl = _render_single_html_table(match.group(0))
        if rendered_tbl is not None:
            parts.append(rendered_tbl[0])
        else:
            parts.append(f'<pre class="md-raw-fallback">{html.escape(match.group(0), quote=True)}</pre>')
        pos = match.end()
    tail = text[pos:]
    if tail.strip():
        parts.append(_render_markdown_text_chunk(tail))
    return "".join(parts) or '<div class="md-empty">(empty page)</div>'


def _inline_token_diff_html(line_a: str, line_b: str) -> tuple[str, str]:
    """Highlight differing spans between two lines with <mark class='ab-a'> and <mark class='ab-b'>."""
    toks_a = [t for t in _TOKEN_SPLIT_RE.split(line_a) if t] if line_a else []
    toks_b = [t for t in _TOKEN_SPLIT_RE.split(line_b) if t] if line_b else []
    sm = difflib.SequenceMatcher(None, toks_a, toks_b, autojunk=False)
    out_a: list[str] = []
    out_b: list[str] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        seg_a = html.escape("".join(toks_a[i1:i2]), quote=True)
        seg_b = html.escape("".join(toks_b[j1:j2]), quote=True)
        if tag == "equal":
            out_a.append(seg_a)
            out_b.append(seg_b)
        elif tag == "delete":
            if seg_a:
                out_a.append(f'<mark class="ab-a">{seg_a}</mark>')
        elif tag == "insert":
            if seg_b:
                out_b.append(f'<mark class="ab-b">{seg_b}</mark>')
        else:
            if seg_a:
                out_a.append(f'<mark class="ab-a">{seg_a}</mark>')
            if seg_b:
                out_b.append(f'<mark class="ab-b">{seg_b}</mark>')
    return "".join(out_a), "".join(out_b)


def render_blind_ab_html(
    cand_a: str,
    cand_b: str,
    *,
    header_banner: str = "",
    full_mode_diff_note: str = "",
) -> str:
    """Render blinded side-by-side page comparison with highlighted diff hunks and full rendered pages."""
    norm_a = (cand_a or "").replace("\r\n", "\n").replace("\r", "\n")
    norm_b = (cand_b or "").replace("\r\n", "\n").replace("\r", "\n")
    note_pill = (
        f'<span class="md-kind-badge ab-note-badge">{html.escape(full_mode_diff_note)}</span>'
        if full_mode_diff_note
        else ""
    )

    if norm_a == norm_b:
        banner_label = (
            f"{header_banner}  —  Transcribed Content — Identical across both systems"
            if header_banner
            else "Transcribed Content — Identical across both systems"
        )
        return (
            '<div class="md-page-doc">'
            f'<div class="md-meta-banner"><span>{html.escape(banner_label)}</span>'
            f'<span class="ab-badge-wrap">{note_pill}<span class="md-kind-badge">IDENTICAL</span></span></div>'
            f'<div class="md-page-body">{render_markdown_page_html(norm_a)}</div>'
            "</div>"
        )

    lines_a = norm_a.splitlines()
    lines_b = norm_b.splitlines()
    sm = difflib.SequenceMatcher(None, lines_a, lines_b, autojunk=False)
    groups = list(sm.get_grouped_opcodes(n=1))
    hunk_parts: list[str] = []
    for h_idx, group in enumerate(groups, 1):
        rows_html: list[str] = []
        for tag, i1, i2, j1, j2 in group:
            if tag == "equal":
                for ln in lines_a[i1:i2]:
                    esc = html.escape(ln, quote=True)
                    rows_html.append(
                        f'<div class="ab-diff-row ab-ctx"><div class="ab-cell">{esc or "&nbsp;"}</div>'
                        f'<div class="ab-cell">{esc or "&nbsp;"}</div></div>'
                    )
            else:
                slice_a = lines_a[i1:i2]
                slice_b = lines_b[j1:j2]
                max_len = max(len(slice_a), len(slice_b))
                for offset in range(max_len):
                    la = slice_a[offset] if offset < len(slice_a) else None
                    lb = slice_b[offset] if offset < len(slice_b) else None
                    if la is not None and lb is not None:
                        ha, hb = _inline_token_diff_html(la, lb)
                    elif la is not None:
                        ha = f'<mark class="ab-a">{html.escape(la, quote=True) or "(blank line)"}</mark>'
                        hb = '<span class="ab-empty-line">—</span>'
                    else:
                        ha = '<span class="ab-empty-line">—</span>'
                        hb = f'<mark class="ab-b">{html.escape(lb or "", quote=True) or "(blank line)"}</mark>'
                    rows_html.append(
                        f'<div class="ab-diff-row ab-changed">'
                        f'<div class="ab-cell ab-cell-a">{ha or "&nbsp;"}</div>'
                        f'<div class="ab-cell ab-cell-b">{hb or "&nbsp;"}</div></div>'
                    )
        a_start = group[0][1] + 1
        b_start = group[0][3] + 1
        hunk_parts.append(
            f'<div class="ab-hunk">'
            f'<div class="ab-hunk-head">Change {h_idx}/{len(groups)} · A line {a_start} vs B line {b_start}</div>'
            f'<div class="ab-diff-grid">{"".join(rows_html)}</div>'
            f"</div>"
        )

    banner_text = html.escape(header_banner or "Blinded Side-by-Side Comparison")
    diff_card = (
        '<div class="ab-diff-card">'
        f'<div class="md-meta-banner"><span>{banner_text}</span>'
        f'<span class="ab-badge-wrap">{note_pill}<span class="md-kind-badge">{len(groups)} DIFF HUNK(S)</span></span></div>'
        '<div class="ab-diff-grid ab-diff-heads">'
        '<div class="ab-col-head ab-head-a">Candidate A</div>'
        '<div class="ab-col-head ab-head-b">Candidate B</div>'
        "</div>"
        f"{''.join(hunk_parts)}"
        "</div>"
    )
    full_grid = (
        '<div class="ab-full-grid">'
        '<div class="md-page-doc ab-col-a">'
        '<div class="ab-col-head ab-head-a">Candidate A — Full Rendered Page</div>'
        f'<div class="md-page-body">{render_markdown_page_html(norm_a)}</div>'
        "</div>"
        '<div class="md-page-doc ab-col-b">'
        '<div class="ab-col-head ab-head-b">Candidate B — Full Rendered Page</div>'
        f'<div class="md-page-body">{render_markdown_page_html(norm_b)}</div>'
        "</div>"
        "</div>"
    )
    view_bar = (
        '<div class="ab-view-bar">'
        '<button type="button" class="ab-view-tab active" data-ab-view="both">Diff + A|B</button>'
        '<button type="button" class="ab-view-tab" data-ab-view="diff">Diff Only</button>'
        '<button type="button" class="ab-view-tab" data-ab-view="a">Candidate A</button>'
        '<button type="button" class="ab-view-tab" data-ab-view="b">Candidate B</button>'
        "</div>"
    )
    return f'<div class="ab-wrapper ab-mode-both">{view_bar}{diff_card}{full_grid}</div>'


def _strip_md_bold_markers(text: str) -> tuple[str, bool]:
    """Strip **...** Markdown bold markers for plain Pillow PNG rendering."""
    has_bold = bool(_MD_BOLD_RE.search(text))
    cleaned = _MD_BOLD_RE.sub(r"\1", text)
    return cleaned, has_bold


def render_markdown_table_png(
    md_text: str,
    out_path: Path,
    *,
    header_banner: str = "",
    target_width: int = 1280,
) -> Path:
    """Render parsed Markdown/HTML table + caption/footnotes into a crisp GitHub-style PNG."""
    from PIL import Image, ImageDraw

    parsed = parse_markdown_with_table(md_text)
    font_reg, font_bold, font_banner, font_small = _load_fonts()
    scratch = Image.new("RGB", (10, 10), (255, 255, 255))
    s_draw = ImageDraw.Draw(scratch)

    pad_outer = 24
    cell_pad_x = 10
    cell_pad_y = 7
    line_gap = 4
    banner_h = 40 if header_banner else 0
    num_rows = int(parsed["num_rows"])
    num_cols = int(parsed["num_cols"])

    # Measure natural column widths so narrow tables stay compact without dead empty space.
    display_grid: list[dict[str, Any]] = []
    for cell in parsed["grid"]:
        clean_text, md_bold = _strip_md_bold_markers(str(cell["text"]))
        display_grid.append({**cell, "text": clean_text, "is_bold": bool(cell["is_header"] or md_bold)})

    col_widths: list[int] = []
    if num_cols > 0:
        min_col_w = 56 if num_cols >= 10 else 72
        max_single_col_w = 520 if num_cols <= 4 else 380
        nat_col_widths = [min_col_w] * num_cols
        for cell in display_grid:
            if int(cell["colspan"]) == 1:
                c = int(cell["col"])
                font = font_bold if cell["is_bold"] else font_reg
                longest_px = max((s_draw.textlength(ln, font=font) for ln in cell["text"].split("\n")), default=0.0)
                needed = int(longest_px + cell_pad_x * 2 + 4)
                nat_col_widths[c] = max(nat_col_widths[c], min(max_single_col_w, needed))
        natural_table_w = sum(nat_col_widths)
        desired_w = natural_table_w + pad_outer * 2
        if desired_w <= target_width:
            canvas_w = max(560, min(target_width, desired_w))
        else:
            canvas_w = min(1840, max(target_width, desired_w))
        content_w = canvas_w - pad_outer * 2
        scale = content_w / max(1, natural_table_w)
        if desired_w <= target_width and scale > 1.0:
            # Cap expansion smoothly when hitting the 560px floor for tiny tables.
            col_widths = [max(44, int(w * scale)) for w in nat_col_widths]
        else:
            col_widths = [max(44, int(w * scale)) for w in nat_col_widths]
        diff = content_w - sum(col_widths)
        if col_widths:
            col_widths[-1] += diff
    else:
        canvas_w = max(560, target_width)
        content_w = canvas_w - pad_outer * 2

    col_x: list[int] = [pad_outer]
    for cw in col_widths:
        col_x.append(col_x[-1] + cw)

    # Pre-wrap before/after caption & footnote blocks.
    before_wrapped = [
        _wrap_text(s_draw, _strip_md_bold_markers(_clean_cell_text(p))[0], font_reg, content_w)
        for p in parsed["before_lines"]
    ]
    after_wrapped = [
        _wrap_text(s_draw, _strip_md_bold_markers(_clean_cell_text(p))[0], font_small, content_w)
        for p in parsed["after_lines"]
    ]

    def _text_block_h(blocks: list[list[str]], line_h: int) -> int:
        if not blocks:
            return 0
        return sum(len(b) * (line_h + line_gap) + 8 for b in blocks) + 6

    before_h = _text_block_h(before_wrapped, 17)
    after_h = _text_block_h(after_wrapped, 15)

    # Pre-wrap table cells and compute row heights accounting for rowspan.
    wrapped_cells: list[dict[str, Any]] = []
    row_heights = [30] * num_rows
    if num_rows > 0 and num_cols > 0:
        for cell in display_grid:
            c0 = int(cell["col"])
            c1 = min(num_cols, c0 + int(cell["colspan"]))
            cell_w = max(24, col_x[c1] - col_x[c0] - cell_pad_x * 2)
            font = font_bold if cell["is_bold"] else font_reg
            w_lines = _wrap_text(s_draw, cell["text"], font, cell_w)
            needed_h = len(w_lines) * (17 + line_gap) + cell_pad_y * 2
            wrapped_cells.append({**cell, "lines": w_lines, "font": font, "needed_h": needed_h})
            if int(cell["rowspan"]) == 1:
                r = int(cell["row"])
                row_heights[r] = max(row_heights[r], needed_h)
        # Distribute any remaining height required by rowspan>1 cells.
        for cell in wrapped_cells:
            rs = int(cell["rowspan"])
            if rs > 1:
                r0 = int(cell["row"])
                r1 = min(num_rows, r0 + rs)
                cur_h = sum(row_heights[r0:r1])
                if cell["needed_h"] > cur_h:
                    extra = cell["needed_h"] - cur_h
                    row_heights[r1 - 1] += extra

    row_y: list[int] = [banner_h + pad_outer + before_h]
    for rh in row_heights:
        row_y.append(row_y[-1] + rh)

    table_h = (row_y[-1] - row_y[0]) if num_rows > 0 else 120
    canvas_h = banner_h + pad_outer + before_h + table_h + (16 if after_h else 0) + after_h + pad_outer

    img = Image.new("RGB", (canvas_w, max(160, canvas_h)), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Top dark banner
    if header_banner:
        draw.rectangle([0, 0, canvas_w, banner_h], fill=(15, 23, 42))
        kind_tag = f"  [{parsed['kind'].upper()} {num_rows}x{num_cols}]" if num_rows else "  [NO TABLE DETECTED]"
        draw.text((pad_outer, 11), f"{header_banner}{kind_tag}", fill=(241, 245, 249), font=font_banner)

    # Caption/before text
    y_cur = banner_h + pad_outer
    for block in before_wrapped:
        for ln in block:
            draw.text((pad_outer, y_cur), ln, fill=(15, 23, 42), font=font_reg)
            y_cur += 17 + line_gap
        y_cur += 8

    # Table grid or red fallback box
    if num_rows > 0 and num_cols > 0:
        header_row_flags = {int(c["row"]) for c in wrapped_cells if c["is_header"]}
        for cell in wrapped_cells:
            r0 = int(cell["row"])
            r1 = min(num_rows, r0 + int(cell["rowspan"]))
            c0 = int(cell["col"])
            c1 = min(num_cols, c0 + int(cell["colspan"]))
            x0, y0, x1, y1 = col_x[c0], row_y[r0], col_x[c1], row_y[r1]
            if cell["is_header"]:
                fill = (226, 232, 240)
            else:
                fill = (248, 250, 252) if (r0 % 2 == 1) else (255, 255, 255)
            draw.rectangle([x0, y0, x1, y1], fill=fill, outline=(203, 213, 225), width=1)
            ty = y0 + cell_pad_y
            for ln in cell["lines"]:
                draw.text((x0 + cell_pad_x, ty), ln, fill=(17, 24, 39), font=cell["font"])
                ty += 17 + line_gap
            # Emphasized rule under header rows
            if r0 in header_row_flags and not any(
                c["row"] > r0 and c["is_header"] for c in wrapped_cells
            ):
                draw.line([(x0, y1), (x1, y1)], fill=(100, 116, 139), width=2)
        draw.rectangle([col_x[0], row_y[0], col_x[-1], row_y[-1]], outline=(100, 116, 139), width=2)
    else:
        bx0, by0, bx1, by1 = pad_outer, y_cur, canvas_w - pad_outer, y_cur + 100
        draw.rectangle([bx0, by0, bx1, by1], fill=(254, 242, 242), outline=(220, 38, 38), width=2)
        draw.text((bx0 + 14, by0 + 14), "No parseable HTML or GFM table found in extracted Markdown.", fill=(185, 28, 28), font=font_bold)
        preview = (md_text or "<empty>").strip()[:220].replace("\n", " ")
        draw.text((bx0 + 14, by0 + 46), preview, fill=(127, 29, 29), font=font_small)

    # Footnotes / trailing text
    y_after = (row_y[-1] if num_rows > 0 else y_cur + 110) + 16
    for block in after_wrapped:
        for ln in block:
            draw.text((pad_outer, y_after), ln, fill=(71, 85, 105), font=font_small)
            y_after += 15 + line_gap
        y_after += 8

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG", optimize=True)
    return out_path


__all__ = [
    "parse_markdown_with_table",
    "render_blind_ab_html",
    "render_markdown_page_html",
    "render_markdown_table_html",
    "render_markdown_table_png",
]
