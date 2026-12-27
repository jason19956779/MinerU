# Copyright (c) Opendatalab. All rights reserved.
"""Schema-driven full-screen GUI/TUI verifier and TP/TN/FP/FN scorer for PI gold packs."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from .common import GOLD_VERIFICATION_ROOT, REPO_ROOT, read_json, write_json

DEFAULT_PACK_IDS: tuple[str, ...] = (
    "G01_stage1b_roles",
    "G02_ocr_routing",
    "G03_glyph_and_spacing",
    "G04_layout_and_notes",
    "G05_table_quality",
)

_SILVER_REVIEWER_MODULE: Any = None
_TIER_NAMES: dict[int, str] = {
    1: "Tier 1 (Priority)",
    2: "Tier 2 (Control)",
    3: "Tier 3 (Routine)",
}
_ALT_SCREEN_ENTER = "\033[?1049h"
_ALT_SCREEN_EXIT = "\033[?1049l"
_CLEAR_AND_HOME = "\033[3J\033[2J\033[H"


def _load_silver_reviewer() -> Any:
    """Lazily load tools/review_silver_dataset.py to reuse proven GUI and I/O helpers."""
    global _SILVER_REVIEWER_MODULE
    if _SILVER_REVIEWER_MODULE is None:
        script_path = REPO_ROOT / "tools" / "review_silver_dataset.py"
        spec = importlib.util.spec_from_file_location("_mineru_review_silver_dataset", script_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to load review_silver_dataset from {script_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _SILVER_REVIEWER_MODULE = module
    return _SILVER_REVIEWER_MODULE


_ZOOM_PRESETS: tuple[float, ...] = (1.0, 1.4, 1.85, 2.4)
_MIN_ZOOM: float = 1.0
_MAX_ZOOM: float = 3.0
_DEFAULT_RIGHT_FONT_SIZE: int = 14
_MIN_RIGHT_FONT_SIZE: int = 10
_MAX_RIGHT_FONT_SIZE: int = 32
_RIGHT_FONT_STEP: int = 2


def _normalize_key(raw_key: str) -> str:
    """Normalize Tk keysyms and terminal inputs into canonical command strings."""
    norm = raw_key.strip().lower()
    aliases = {
        "": "enter",
        "return": "enter",
        "kp_enter": "enter",
        "escape": "esc",
        **{f"kp_{digit}": str(digit) for digit in range(10)},
        "plus": "+",
        "equal": "+",
        "kp_add": "+",
        "minus": "-",
        "underscore": "-",
        "kp_subtract": "-",
        "bracketleft": "[",
        "bracketright": "]",
    }
    return aliases.get(norm, norm)


def _resolve_pack_dir(pack_arg: str) -> Path:
    """Resolve a pack directory from either an explicit path or a pack ID."""
    candidate = Path(pack_arg)
    if candidate.is_dir():
        return candidate.resolve()
    under_root = GOLD_VERIFICATION_ROOT / pack_arg
    if under_root.is_dir():
        return under_root.resolve()
    raise FileNotFoundError(f"Verification pack not found: {pack_arg!r} (checked {candidate} and {under_root})")


def _resolve_image_path(raw_path: str | None) -> Path | None:
    """Resolve a task image path (absolute or repo-relative) if non-empty."""
    if not raw_path:
        return None
    p = Path(raw_path)
    return p if p.is_absolute() else (REPO_ROOT / p)


def _label_meta(schema: dict[str, Any], label: int) -> dict[str, Any]:
    """Fetch display metadata for a numeric label from schema['labels']."""
    labels = schema.get("labels") or {}
    meta = labels.get(str(label))
    if not isinstance(meta, dict):
        return {"name": str(label), "badge": f"LABEL ({label})", "color": "#F9FAFB"}
    return meta


def _configure_source_review(task: dict[str, Any]) -> None:
    """Present the existing G12 evidence with one-based numbering and explicit field guidance."""
    task["display_number"] = task["case_index"] + 1
    if task.get("subtask") == "value":
        task["required_fields"] = ["value", "row", "column path"]
        task["question"] = (
            "Copy the blue-boxed number, its row label on the left and the column headings above it. "
            "Press C to enter the three required fields."
        )
        task["evidence_detail"] = (
            "1. Value — copy the number inside the blue box, including its sign.\n\n"
            "2. Row label — follow the row left and copy the full treatment or category name. "
            "Include any printed identifier. Do not count rows.\n\n"
            "3. Column headings — read from the highest group heading down to the column. "
            "Separate levels with >.\n\n"
            "Example from a different table\n"
            "Value    12.5\nRow label    (2) Morning visits\nColumn headings    Week 2 > Mean\n\n"
            "Unit and uncertainty are optional. Leave them blank if absent. "
            "Include a unit such as % or a ± term only when it belongs to this value.\n\n"
            "Choose Uncertain if you cannot tell, or Wrong region if the box misses the target."
        )


def load_pack(pack_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load schema.json, tasks.jsonl, and any existing gold.jsonl keyed by stable_id."""
    reviewer = _load_silver_reviewer()
    schema_path = pack_dir / "schema.json"
    tasks_path = pack_dir / "tasks.jsonl"
    gold_path = pack_dir / "gold.jsonl"
    if not schema_path.is_file():
        raise FileNotFoundError(f"Missing schema.json in {pack_dir}")
    if not tasks_path.is_file():
        raise FileNotFoundError(f"Missing tasks.jsonl in {pack_dir}")

    schema = read_json(schema_path)
    tasks = reviewer._load_jsonl(tasks_path)
    # Historical packs contain repo-relative image paths. Rebase only that pack's own images in memory.
    original = Path("experiment/hybrid_series/gold_verification") / pack_dir.name / "images"
    for task in tasks:
        if schema.get("pack_id") == "G12_hybrid_source_checks":
            _configure_source_review(task)
        for field, value in task.items():
            if field.endswith("image_path") and value and Path(value).parent == original:
                task[field] = str((pack_dir / "images" / Path(value).name).resolve())
    gold_rows = reviewer._load_jsonl(gold_path)
    gold_by_id: dict[str, dict[str, Any]] = {}
    for row in gold_rows:
        sid = row.get("stable_id")
        if sid is not None:
            gold_by_id[str(sid)] = row
    return schema, tasks, gold_by_id


def _persist_gold(gold_path: Path, tasks: list[dict[str, Any]], gold_by_id: dict[str, dict[str, Any]]) -> None:
    """Persist gold decisions atomically ordered by task case_index."""
    reviewer = _load_silver_reviewer()
    idx_by_id = {str(t["stable_id"]): int(t["case_index"]) for t in tasks}
    ordered = [gold_by_id[sid] for sid in sorted(gold_by_id.keys(), key=lambda s: (idx_by_id.get(s, 10**9), s))]
    reviewer._atomic_write_jsonl(gold_path, ordered)


def _build_gold_record(
    item: dict[str, Any],
    schema: dict[str, Any],
    *,
    gold_label: int,
    note: str,
) -> dict[str, Any]:
    """Build a resumable gold JSONL record with proposal agreement metadata."""
    proposal_label = int(item["proposal_label"])
    meta = _label_meta(schema, gold_label)
    status: Literal["approved", "overridden"] = "approved" if gold_label == proposal_label else "overridden"
    return {
        "case_index": int(item["case_index"]),
        "stable_id": str(item["stable_id"]),
        "pack_id": str(item.get("pack_id") or schema.get("pack_id") or ""),
        "experiment_id": str(schema.get("experiment_id") or ""),
        "split": str(item.get("split") or "dev"),
        "sha256": str(item.get("sha256") or ""),
        "slug": str(item.get("slug") or ""),
        "page_1based": int(item.get("page_1based") or 1),
        "item_key": str(item.get("item_key") or ""),
        "review_tier": int(item.get("review_tier") or 1),
        "subtask": str(item.get("subtask") or ""),
        "proposal_label": proposal_label,
        "gold_label": gold_label,
        "gold_label_name": str(meta.get("name") or gold_label),
        "review_status": status,
        "review_note": note.strip(),
        "reviewed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def build_pack_queue(
    tasks: list[dict[str, Any]],
    gold_by_id: dict[str, dict[str, Any]],
    *,
    tier_filter: str = "all",
    split_filter: str = "all",
    re_review: bool = False,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Filter and order tasks prioritizing Tier 1 before Tier 2, then case_index."""
    selected: list[dict[str, Any]] = []
    for item in tasks:
        tier = int(item.get("review_tier") or 1)
        split = str(item.get("split") or "dev")
        sid = str(item["stable_id"])
        if tier_filter != "all" and tier != int(tier_filter):
            continue
        if split_filter != "all" and split != split_filter:
            continue
        if not re_review and sid in gold_by_id:
            continue
        selected.append(item)
    selected.sort(key=lambda r: (int(r.get("review_tier") or 1), int(r["case_index"])))
    if limit is not None and limit >= 0:
        selected = selected[:limit]
    return selected


class GoldGuiState:
    """Pure-Python state machine powering both GUI and TUI gold verification sessions."""

    def __init__(
        self,
        *,
        schema: dict[str, Any],
        tasks: list[dict[str, Any]],
        queue: list[dict[str, Any]],
        gold_by_id: dict[str, dict[str, Any]],
        gold_path: Path,
        blind: bool = False,
        pos: int = 0,
        right_font_size: int = _DEFAULT_RIGHT_FONT_SIZE,
    ) -> None:
        self.schema = schema
        self.tasks = tasks
        self.queue = queue
        self.gold_by_id = gold_by_id
        self.gold_path = gold_path
        self.blind = blind
        self.pos = pos
        self.valid_labels: dict[str, int] = {str(k): int(k) for k in (schema.get("labels") or {}).keys()}
        default_view = str(schema.get("default_view") or "full_page")
        self.view_mode: Literal["full_page", "crop", "context"] = "crop" if default_view == "crop" else "full_page"
        self.has_context = bool(queue) and all(t.get("context_image_path") for t in queue)
        if default_view == "context" and self.has_context:
            self.view_mode = "context"
        self.show_text = bool(schema.get("default_show_text", False))
        self.right_view_mode: Literal["rendered", "raw"] = "rendered"
        self.zoom_factor: float = 1.0
        self.right_zoom_factor: float = 1.0
        self.right_font_size: int = max(_MIN_RIGHT_FONT_SIZE, min(_MAX_RIGHT_FONT_SIZE, int(right_font_size)))
        self.note_buffer: dict[str, str] = {}
        self.drafts_path = gold_path.with_name("note_drafts.jsonl")
        if self.drafts_path.is_file():
            for draft in _load_silver_reviewer()._load_jsonl(self.drafts_path):
                sid = draft["stable_id"]
                if draft["base"] == gold_by_id.get(sid, {}).get("reviewed_at"):
                    self.note_buffer[sid] = draft["note"]
        self.counts: dict[str, int] = {"session_saved": 0, "approved": 0, "overridden": 0, "skipped": 0}
        self.status_message = ""
        self.finished = False

    def current_item(self) -> dict[str, Any] | None:
        """Return the active task item, or None when the queue is exhausted."""
        if 0 <= self.pos < len(self.queue):
            return self.queue[self.pos]
        return None

    def current_note(self) -> str:
        """Return the buffered or previously persisted note for the active task."""
        item = self.current_item()
        if item is None:
            return ""
        sid = str(item["stable_id"])
        if sid in self.note_buffer:
            return self.note_buffer[sid]
        existing = self.gold_by_id.get(sid)
        return str((existing or {}).get("review_note") or "")

    def set_note(self, text: str) -> None:
        """Keep unfinished notes separate from verified decisions across restarts."""
        item = self.current_item()
        if item is None:
            return
        sid = str(item["stable_id"])
        pending = {**self.note_buffer, sid: text.strip()}
        drafts = [
            {"stable_id": key, "note": note, "base": self.gold_by_id.get(key, {}).get("reviewed_at")}
            for key, note in pending.items()
        ]
        _load_silver_reviewer()._atomic_write_jsonl(self.drafts_path, drafts)
        self.note_buffer = pending
        number = item.get("display_number", item["case_index"])
        self.status_message = f"Draft saved for case #{number}. This case is still open."

    def set_right_font_size(self, size: int) -> int:
        """Clamp and store the right-panel text font size (persists across cases)."""
        clamped = max(_MIN_RIGHT_FONT_SIZE, min(_MAX_RIGHT_FONT_SIZE, int(size)))
        self.right_font_size = clamped
        self.status_message = f"Right panel font size: {clamped}pt"
        return clamped

    def _advance(self) -> Literal["redraw", "quit"]:
        self.pos += 1
        self.zoom_factor = 1.0
        self.right_zoom_factor = 1.0
        if self.pos >= len(self.queue):
            self.finished = True
            return "quit"
        return "redraw"

    def _commit_label(self, item: dict[str, Any], gold_label: int) -> Literal["redraw", "quit"]:
        if "allowed_labels" in item and gold_label not in item["allowed_labels"]:
            self.status_message = "Choose an answer listed for the current question."
            return "redraw"
        if gold_label == 1 and item.get("note_fields"):
            parts = self.current_note().split("|")
            fields = item["note_fields"]
            if len(parts) > len(fields):
                self.status_message = "Draft saved. Use > between column headings instead of |."
                return "redraw"
            filled = dict(zip(fields, (part.strip() for part in parts), strict=False))
            missing = [name for name in item.get("required_fields", fields) if not filled.get(name)]
            if missing:
                self.status_message = "Draft saved. Please complete " + ", ".join(missing) + "."
                return "redraw"
        if gold_label in self.schema.get("requires_note", []) and not self.current_note().strip():
            self.status_message = "Press C and enter the source text before saving this answer."
            return "redraw"
        sid = str(item["stable_id"])
        record = _build_gold_record(item, self.schema, gold_label=gold_label, note=self.current_note())
        _persist_gold(self.gold_path, self.tasks, {**self.gold_by_id, sid: record})
        self.gold_by_id[sid] = record
        self.note_buffer.pop(sid, None)
        self.counts["session_saved"] += 1
        self.counts[record["review_status"]] += 1
        if record["proposal_label"] not in self.valid_labels.values():
            number = item.get("display_number", item["case_index"])
            self.status_message = f"Answer saved for case #{number}."
        elif self.blind:
            number = item.get("display_number", item["case_index"])
            self.status_message = f"Answer saved for case #{number}."
        else:
            self.status_message = (
                f"Saved #{item['case_index']}: {record['gold_label_name']} ({gold_label}) [{record['review_status']}]"
            )
        return self._advance()

    def handle_key(self, raw_key: str) -> Literal["redraw", "edit_note", "quit"]:
        """Process one keyboard command and return the required UI transition."""
        item = self.current_item()
        if item is None:
            self.finished = True
            return "quit"
        key = _normalize_key(raw_key)
        if key in ("q", "esc"):
            self.finished = True
            return "quit"
        if key in ("f", "v") or (key == "x" and self.has_context):
            self.view_mode = "full_page" if key == "f" else "crop" if key == "v" else "context"
            self.zoom_factor = 1.0
            self.right_zoom_factor = 1.0
            self.status_message = ""
            return "redraw"
        if key == "+":
            self.zoom_factor = min(_MAX_ZOOM, round(self.zoom_factor * 1.25, 2))
            self.right_zoom_factor = min(_MAX_ZOOM, round(self.right_zoom_factor * 1.25, 2))
            self.status_message = f"Zoom: L={self.zoom_factor:.2f}x R={self.right_zoom_factor:.2f}x"
            return "redraw"
        if key == "-":
            self.zoom_factor = max(_MIN_ZOOM, round(self.zoom_factor / 1.25, 2))
            self.right_zoom_factor = max(_MIN_ZOOM, round(self.right_zoom_factor / 1.25, 2))
            self.status_message = f"Zoom: L={self.zoom_factor:.2f}x R={self.right_zoom_factor:.2f}x"
            return "redraw"
        if key == "z":
            next_preset = _ZOOM_PRESETS[0]
            for preset in _ZOOM_PRESETS:
                if preset > self.zoom_factor + 0.05:
                    next_preset = preset
                    break
            self.zoom_factor = next_preset
            self.right_zoom_factor = next_preset
            self.status_message = f"Zoom: {self.zoom_factor:.2f}x"
            return "redraw"
        if key == "[":
            self.set_right_font_size(self.right_font_size - _RIGHT_FONT_STEP)
            return "redraw"
        if key == "]":
            self.set_right_font_size(self.right_font_size + _RIGHT_FONT_STEP)
            return "redraw"
        if key == "t":
            if item.get("markdown_source") or item.get("rendered_md_image_path") or item.get("candidate_a_markdown") is not None:
                self.right_view_mode = "raw" if self.right_view_mode == "rendered" else "rendered"
                self.show_text = True
                self.status_message = f"Right panel: {'RENDERED MD' if self.right_view_mode == 'rendered' else 'RAW MD'}."
            else:
                self.show_text = not self.show_text
                self.status_message = f"Evidence sidebar: {'ON' if self.show_text else 'OFF'}."
            return "redraw"
        if key == "c":
            return "edit_note"
        if key == "s":
            self.counts["skipped"] += 1
            self.status_message = f"Skipped case #{item.get('display_number', item['case_index'])}."
            return self._advance()
        if key == "b":
            if self.pos > 0:
                self.pos -= 1
                self.zoom_factor = 1.0
                self.right_zoom_factor = 1.0
                previous = self.queue[self.pos]
                self.status_message = f"Stepped back to case #{previous.get('display_number', previous['case_index'])}."
            else:
                self.status_message = "Already at the first case in this session."
            return "redraw"
        if key in ("enter", "y", "a"):
            if self.blind:
                opts = ", ".join(f"[{k}]" for k in sorted(self.valid_labels.keys()))
                self.status_message = f"Blind mode active: blank Enter is disabled. Press {opts}."
                return "redraw"
            if str(item["proposal_label"]) not in self.valid_labels:
                self.status_message = "Choose a label to save your answer."
                return "redraw"
            return self._commit_label(item, int(item["proposal_label"]))
        if key in self.valid_labels:
            return self._commit_label(item, self.valid_labels[key])
        self.status_message = f"Unknown key: {key!r}"
        return "redraw"


def _sorted_label_keys(schema: dict[str, Any]) -> list[str]:
    """Return label keys ordered with positives first (1, 2, ..., 0) for fast keyboard muscle memory."""
    keys = [str(k) for k in (schema.get("labels") or {}).keys()]
    return sorted(keys, key=lambda k: (1 if k == "0" else 0, int(k) if k.isdigit() else 99, k))


def _format_controls_line(schema: dict[str, Any], *, blind: bool) -> str:
    """Build compact keyboard hint text from schema labels."""
    label_hints = "  ".join(f"[{k}]={_label_meta(schema, int(k))['name']}" for k in _sorted_label_keys(schema))
    prefix = "" if blind else "[Enter]=Approve  "
    return (
        f"{prefix}{label_hints}  [f]=Full  [v]=Close-up  [+/-]/[z]=Zoom  [[/]]=TextSize  "
        "[t]=Sidebar  [c]=Note  [s]=Skip  [b]=Back  [q/Esc]=Quit"
    )


def _format_panel(state: GoldGuiState) -> dict[str, Any]:
    """Build structured text fields for the full-screen GUI window."""
    item = state.current_item()
    if item is None:
        return {}
    sid = str(item["stable_id"])
    tier = int(item.get("review_tier") or 1)
    view_tag = state.view_mode.replace("_", " ").upper()
    header_primary = (
        f"[{state.schema.get('pack_id')}]  Queue [{state.pos + 1}/{len(state.queue)}]  "
        f"Reviewed [{len(state.gold_by_id)}/{len(state.tasks)}]  "
        f"{'' if state.blind else _TIER_NAMES.get(tier, f'Tier {tier}') + '  '}"
        f"case #{item.get('display_number', item['case_index'])}  |  VIEW: {view_tag} ({state.zoom_factor:.2f}x)"
    )
    if state.blind:
        header_meta = (
            f"PDF: {item.get('slug')}  |  p.{item.get('page_1based')}  |  key={item.get('item_key')}"
        )
    else:
        header_meta = (
            f"Split={item.get('split')}  |  PDF: {item.get('slug')}  |  p.{item.get('page_1based')}  |  "
            f"key={item.get('item_key')}  |  subtask={item.get('subtask')}  |  {item.get('evidence_summary')}"
        )
    question_line = f"Question: {item.get('question') or state.schema.get('question') or ''}"
    existing = state.gold_by_id.get(sid)
    if existing is None:
        prev_review = ""
    elif state.blind:
        prev_review = f"Previous answer: {existing.get('gold_label_name')} ({existing.get('gold_label')})"
    else:
        prev_review = (
            f"Previous gold ({existing.get('review_status')}): {existing.get('gold_label_name')} ({existing.get('gold_label')})"
        )
    prop_label = int(item["proposal_label"])
    prop_meta = _label_meta(state.schema, prop_label)
    if prop_label not in state.valid_labels.values():
        proposal_line = str(state.schema.get("instructions") or "Choose a label using the source page.")
        proposal_color = "#93C5FD"
        rationale_line = ""
    elif state.blind:
        proposal_line = "[BLIND MODE] System proposal hidden. Select a label below."
        proposal_color = "#FBBF24"
        rationale_line = ""
    else:
        proposal_line = f"System Proposal: {prop_meta['badge']}"
        proposal_color = str(prop_meta.get("color") or "#F9FAFB")
        rationale_line = f"Evidence Note:   {item.get('proposal_rationale') or ''}"

    note = state.current_note()
    return {
        "tier": tier,
        "header_primary": header_primary,
        "header_meta": header_meta,
        "question_line": question_line,
        "prev_review": prev_review,
        "proposal_line": proposal_line,
        "proposal_color": proposal_color,
        "rationale_line": rationale_line,
        "note_line": f"Note:            {note}" if note else "",
        "text_block": str(item.get("evidence_detail") or "") if state.show_text else "",
        "status_line": f"Status:          {state.status_message}" if state.status_message else "",
        "controls_line": ("[x]=Context  " if state.has_context else "")
        + _format_controls_line(state.schema, blind=state.blind or str(prop_label) not in state.valid_labels),
    }


def _default_raw_write(seq: str) -> None:
    sys.stdout.write(seq)
    sys.stdout.flush()


def run_gold_tui_session(
    pack_dir: Path,
    *,
    tier_filter: str = "all",
    split_filter: str = "all",
    blind: bool = False,
    re_review: bool = False,
    limit: int | None = None,
    no_clear: bool = False,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> dict[str, int]:
    """Terminal fallback reviewer reusing GoldGuiState and atomic gold.jsonl persistence."""
    reviewer = _load_silver_reviewer()
    schema, tasks, gold_by_id = load_pack(pack_dir)
    queue = build_pack_queue(
        tasks, gold_by_id, tier_filter=tier_filter, split_filter=split_filter, re_review=re_review, limit=limit
    )
    if not queue:
        output_fn("No cases match the selected filter (all requested items are already reviewed).")
        return {"session_saved": 0, "approved": 0, "overridden": 0, "skipped": 0}

    state = GoldGuiState(
        schema=schema,
        tasks=tasks,
        queue=queue,
        gold_by_id=gold_by_id,
        gold_path=pack_dir / "gold.jsonl",
        blind=blind,
    )
    use_alt = (not no_clear) and sys.stdout.isatty()
    entered = False
    try:
        if use_alt:
            reviewer._enable_windows_vt_mode()
            _default_raw_write(_ALT_SCREEN_ENTER)
            entered = True
        while not state.finished and state.current_item() is not None:
            if use_alt:
                _default_raw_write(_CLEAR_AND_HOME)
            panel = _format_panel(state)
            output_fn("=" * 100)
            output_fn(panel["header_primary"])
            output_fn(panel["header_meta"])
            output_fn(panel["question_line"])
            if panel["prev_review"]:
                output_fn(panel["prev_review"])
            if panel["text_block"]:
                output_fn("-" * 100)
                output_fn(panel["text_block"])
            output_fn("-" * 100)
            output_fn(panel["proposal_line"])
            if panel["rationale_line"]:
                output_fn(panel["rationale_line"])
            if panel["note_line"]:
                output_fn(panel["note_line"])
            if panel["status_line"]:
                output_fn(panel["status_line"])
            output_fn(panel["controls_line"])
            try:
                cmd = input_fn("Decision> ")
            except EOFError:
                break
            action = state.handle_key(cmd)
            if action == "edit_note":
                try:
                    state.set_note(input_fn("Note / exact replacement> "))
                except EOFError:
                    break
    finally:
        if entered:
            _default_raw_write(_ALT_SCREEN_EXIT)

    output_fn(
        f"\nSaved {state.counts['session_saved']} decision(s) "
        f"(approved={state.counts['approved']}, overridden={state.counts['overridden']}, skipped={state.counts['skipped']}) "
        f"-> {pack_dir / 'gold.jsonl'}"
    )
    return state.counts


def run_gold_gui_session(
    pack_dir: Path,
    *,
    tier_filter: str = "all",
    split_filter: str = "all",
    blind: bool = False,
    re_review: bool = False,
    limit: int | None = None,
    no_clear: bool = False,
    right_font_size: int = _DEFAULT_RIGHT_FONT_SIZE,
    output_fn: Callable[[str], None] = print,
) -> dict[str, int]:
    """Launch a persistent full-screen dark Tkinter verification window for a gold pack."""
    reviewer = _load_silver_reviewer()
    schema, tasks, gold_by_id = load_pack(pack_dir)
    queue = build_pack_queue(
        tasks, gold_by_id, tier_filter=tier_filter, split_filter=split_filter, re_review=re_review, limit=limit
    )
    if not queue:
        output_fn("No cases match the selected filter (all requested items are already reviewed).")
        return {"session_saved": 0, "approved": 0, "overridden": 0, "skipped": 0}

    try:
        import tkinter as tk

        from PIL import Image, ImageTk
    except ImportError:
        output_fn("Tkinter / PIL.ImageTk unavailable; falling back to terminal review.")
        return run_gold_tui_session(
            pack_dir,
            tier_filter=tier_filter,
            split_filter=split_filter,
            blind=blind,
            re_review=re_review,
            limit=limit,
            no_clear=no_clear,
            output_fn=output_fn,
        )

    reviewer._enable_windows_dpi_awareness()
    try:
        root = tk.Tk()
    except tk.TclError:
        output_fn("GUI display unavailable; falling back to terminal review.")
        return run_gold_tui_session(
            pack_dir,
            tier_filter=tier_filter,
            split_filter=split_filter,
            blind=blind,
            re_review=re_review,
            limit=limit,
            no_clear=no_clear,
            output_fn=output_fn,
        )

    state = GoldGuiState(
        schema=schema,
        tasks=tasks,
        queue=queue,
        gold_by_id=gold_by_id,
        gold_path=pack_dir / "gold.jsonl",
        blind=blind,
        right_font_size=right_font_size,
    )
    editing_note = False
    bg_canvas = "#111827"
    bg_panel = "#1F2937"
    fg_main = "#F9FAFB"
    fg_muted = "#9CA3AF"
    has_rendered_md_pack = any(bool(t.get("rendered_md_image_path")) for t in tasks)
    sidebar_ratio = max(0.22, min(0.70, float(schema.get("sidebar_ratio", 0.50 if has_rendered_md_pack else 0.32))))
    screen_w = max(640, int(root.winfo_screenwidth()))
    wrap_px = screen_w - 36

    root.configure(background=bg_canvas)
    root.title(f"Golden Reviewer — {schema.get('title') or schema.get('pack_id')}")
    root.attributes("-fullscreen", True)
    root.attributes("-topmost", True)

    top_frame = tk.Frame(root, background=bg_panel, padx=14, pady=5)
    top_frame.pack(side="top", fill="x")
    header_primary_lbl = tk.Label(
        top_frame, text="", fg=fg_main, bg=bg_panel, font=("Segoe UI", 10, "bold"), anchor="w", justify="left"
    )
    header_primary_lbl.pack(fill="x")
    header_meta_lbl = tk.Label(
        top_frame, text="", fg=fg_muted, bg=bg_panel, font=("Consolas", 9), anchor="w", justify="left", wraplength=wrap_px
    )
    header_meta_lbl.pack(fill="x")
    question_label = None
    if schema.get("question") or any(item.get("question") for item in tasks):
        question_label = tk.Label(
            top_frame,
            text=schema.get("question", ""),
            fg="#E0F2FE",
            bg="#172554",
            font=("Segoe UI", 12, "bold"),
            anchor="w",
            justify="left",
            wraplength=wrap_px,
            padx=6,
            pady=4,
        )
        question_label.pack(fill="x", pady=(4, 0))

    bottom_frame = tk.Frame(root, background=bg_panel, padx=14, pady=5)
    bottom_frame.pack(side="bottom", fill="x")

    status_row = tk.Frame(bottom_frame, background=bg_panel)
    status_row.pack(fill="x")
    proposal_lbl = tk.Label(
        status_row, text="", fg=fg_main, bg=bg_panel, font=("Segoe UI", 10, "bold"), anchor="w", justify="left"
    )
    proposal_lbl.pack(side="left")
    status_lbl = tk.Label(
        status_row, text="", fg="#22D3EE", bg=bg_panel, font=("Segoe UI", 9, "bold"), anchor="e", justify="right"
    )
    status_lbl.pack(side="right")

    note_var = tk.StringVar(value="")
    note_edit_frame = tk.Frame(bottom_frame, background=bg_panel)
    tk.Label(note_edit_frame, text="Note / Replacement:", fg="#FDE68A", bg=bg_panel, font=("Segoe UI", 9, "bold")).pack(
        side="left", padx=(0, 8)
    )
    note_entry = tk.Entry(
        note_edit_frame,
        textvariable=note_var,
        bg="#111827",
        fg=fg_main,
        insertbackground=fg_main,
        font=("Segoe UI", 10),
        width=80,
    )
    note_entry.pack(side="left", fill="x", expand=True)
    tk.Label(note_edit_frame, text="[Enter]=Save  [Esc]=Cancel", fg=fg_muted, bg=bg_panel, font=("Segoe UI", 9)).pack(
        side="left", padx=(8, 0)
    )

    buttons_frame = tk.Frame(bottom_frame, background=bg_panel, pady=4)
    buttons_frame.pack(fill="x")

    controls_lbl = tk.Label(
        bottom_frame, text="", fg=fg_muted, bg=bg_panel, font=("Consolas", 9), anchor="w", justify="left", pady=1
    )
    controls_lbl.pack(side="bottom", fill="x")

    main_body = tk.Frame(root, background=bg_canvas)
    main_body.pack(expand=True, fill="both")

    paned = tk.PanedWindow(
        main_body,
        orient="horizontal",
        sashwidth=8,
        sashrelief="raised",
        bg="#4B5563",
        borderwidth=0,
        opaqueresize=True,
    )
    paned.pack(expand=True, fill="both")

    # Left pane: scrollable & click-drag pannable PDF image canvas
    canvas_frame = tk.Frame(paned, background=bg_canvas)
    h_scroll = tk.Scrollbar(canvas_frame, orient="horizontal")
    v_scroll = tk.Scrollbar(canvas_frame, orient="vertical")
    img_canvas = tk.Canvas(
        canvas_frame,
        background=bg_canvas,
        borderwidth=0,
        highlightthickness=0,
        xscrollcommand=h_scroll.set,
        yscrollcommand=v_scroll.set,
    )
    h_scroll.config(command=img_canvas.xview)
    v_scroll.config(command=img_canvas.yview)
    img_canvas.grid(row=0, column=0, sticky="nsew")
    canvas_frame.rowconfigure(0, weight=1)
    canvas_frame.columnconfigure(0, weight=1)

    # Right pane: movable divider hosting Rendered Markdown PNG canvas OR raw text/MD sidebar
    right_pane = tk.Frame(paned, background="#0F172A")
    right_header_frame = tk.Frame(right_pane, background="#0F172A")
    right_header_frame.pack(fill="x")
    right_title_lbl = tk.Label(
        right_header_frame,
        text="Evidence & Context (drag divider to resize)",
        fg="#93C5FD",
        bg="#0F172A",
        font=("Segoe UI", 11, "bold"),
        anchor="w",
        padx=10,
        pady=5,
    )
    right_title_lbl.pack(side="left", fill="x", expand=True)

    font_ctrl_frame = tk.Frame(right_header_frame, background="#0F172A")
    tk.Label(font_ctrl_frame, text="Text:", fg=fg_muted, bg="#0F172A", font=("Segoe UI", 9)).pack(side="left", padx=(0, 4))
    font_minus_btn = tk.Button(
        font_ctrl_frame,
        text="A-",
        bg="#334155",
        fg=fg_main,
        font=("Segoe UI", 9, "bold"),
        padx=7,
        pady=1,
        relief="flat",
        cursor="hand2",
        takefocus=0,
    )
    font_minus_btn.pack(side="left", padx=(0, 2))
    font_size_btn = tk.Button(
        font_ctrl_frame,
        text=f"{state.right_font_size}pt",
        bg="#1E293B",
        fg="#93C5FD",
        font=("Consolas", 9, "bold"),
        padx=7,
        pady=1,
        relief="flat",
        cursor="hand2",
        takefocus=0,
    )
    font_size_btn.pack(side="left", padx=(0, 2))
    font_plus_btn = tk.Button(
        font_ctrl_frame,
        text="A+",
        bg="#334155",
        fg=fg_main,
        font=("Segoe UI", 9, "bold"),
        padx=7,
        pady=1,
        relief="flat",
        cursor="hand2",
        takefocus=0,
    )
    font_plus_btn.pack(side="left")

    right_canvas_frame = tk.Frame(right_pane, background="#1E293B")
    rh_scroll = tk.Scrollbar(right_canvas_frame, orient="horizontal")
    rv_scroll = tk.Scrollbar(right_canvas_frame, orient="vertical")
    right_canvas = tk.Canvas(
        right_canvas_frame,
        background="#1E293B",
        borderwidth=0,
        highlightthickness=0,
        xscrollcommand=rh_scroll.set,
        yscrollcommand=rv_scroll.set,
    )
    rh_scroll.config(command=right_canvas.xview)
    rv_scroll.config(command=right_canvas.yview)
    right_canvas.grid(row=0, column=0, sticky="nsew")
    right_canvas_frame.rowconfigure(0, weight=1)
    right_canvas_frame.columnconfigure(0, weight=1)

    sidebar_text_wrap = tk.Frame(right_pane, background="#0F172A", padx=8, pady=4)
    sidebar_scroll = tk.Scrollbar(sidebar_text_wrap, orient="vertical")
    sidebar_text = tk.Text(
        sidebar_text_wrap,
        bg="#0F172A",
        fg="#E5E7EB",
        font=("Consolas", state.right_font_size),
        wrap="word",
        borderwidth=0,
        highlightthickness=0,
        padx=8,
        pady=6,
        spacing1=2,
        spacing2=2,
        spacing3=4,
        yscrollcommand=sidebar_scroll.set,
    )
    sidebar_scroll.config(command=sidebar_text.yview)
    sidebar_scroll.pack(side="right", fill="y")
    sidebar_text.pack(side="left", expand=True, fill="both")
    sidebar_text.config(state="disabled")

    paned.add(canvas_frame, minsize=280, stretch="always")
    paned.add(right_pane, minsize=260, stretch="always")
    sash_state: dict[str, Any] = {"initialized": False, "right_attached": True}
    canvas_image_ref: dict[str, Any] = {"left_photo": None, "right_photo": None}

    def _toggle_pack(widget: Any, show: bool, **kwargs: Any) -> None:
        if show:
            if not widget.winfo_ismapped():
                widget.pack(**kwargs)
        elif widget.winfo_ismapped():
            widget.pack_forget()

    def _set_canvas_scrollbars(hs: Any, vs: Any, visible: bool) -> None:
        if visible:
            vs.grid(row=0, column=1, sticky="ns")
            hs.grid(row=1, column=0, sticky="ew")
        else:
            vs.grid_forget()
            hs.grid_forget()

    def _render_image_on_canvas(canvas: Any, hs: Any, vs: Any, img_path: Path | None, zoom: float, ref_key: str) -> None:
        zoomed = zoom > 1.01
        _set_canvas_scrollbars(hs, vs, zoomed)
        root.update_idletasks()
        avail_w = max(240, int(canvas.winfo_width()))
        avail_h = max(200, int(canvas.winfo_height()))
        canvas.delete("all")
        if img_path is not None and img_path.is_file():
            with Image.open(img_path) as pil_img:
                rgb_img = pil_img.convert("RGB")
                fit_w, fit_h = reviewer._fit_image_dimensions(rgb_img.width, rgb_img.height, avail_w - 8, avail_h - 8)
                target_w = max(1, round(fit_w * zoom))
                target_h = max(1, round(fit_h * zoom))
                if (target_w, target_h) != rgb_img.size:
                    rgb_img = rgb_img.resize((target_w, target_h), Image.Resampling.LANCZOS)
                photo = ImageTk.PhotoImage(rgb_img)
            canvas.create_image(
                max(target_w, avail_w) // 2,
                max(target_h, avail_h) // 2,
                image=photo,
                anchor="center",
            )
            canvas.config(scrollregion=(0, 0, max(target_w, avail_w), max(target_h, avail_h)))
            canvas.xview_moveto(0.0 if not zoomed else max(0.0, (target_w - avail_w) / (2 * max(1, target_w))))
            canvas.yview_moveto(0.0 if not zoomed else max(0.0, (target_h - avail_h) / (2 * max(1, target_h))))
            canvas.image = photo  # type: ignore[attr-defined]
            canvas_image_ref[ref_key] = photo
        else:
            canvas.create_text(
                avail_w // 2,
                avail_h // 2,
                text=f"Missing image: {img_path}",
                fill="#F87171",
                font=("Segoe UI", 11, "bold"),
            )
            canvas_image_ref[ref_key] = None

    def _dispatch_key(keysym: str) -> None:
        nonlocal editing_note
        if editing_note:
            return
        if keysym.lower() in reviewer._MODIFIER_KEYSYMS:
            return
        if keysym in ("Up", "Down", "Left", "Right") and (state.zoom_factor > 1.0 or state.right_zoom_factor > 1.0):
            if keysym == "Up":
                img_canvas.yview_scroll(-3, "units")
                right_canvas.yview_scroll(-3, "units")
            elif keysym == "Down":
                img_canvas.yview_scroll(3, "units")
                right_canvas.yview_scroll(3, "units")
            elif keysym == "Left":
                img_canvas.xview_scroll(-3, "units")
                right_canvas.xview_scroll(-3, "units")
            elif keysym == "Right":
                img_canvas.xview_scroll(3, "units")
                right_canvas.xview_scroll(3, "units")
            return
        action = state.handle_key(keysym)
        if action == "quit":
            root.destroy()
            return
        if action == "edit_note":
            editing_note = True
            note_var.set(state.current_note())
            _toggle_pack(note_edit_frame, True, fill="x", pady=(4, 0), before=buttons_frame)
            note_entry.focus_set()
            note_entry.icursor("end")
            return
        _redraw()

    for key_str in _sorted_label_keys(schema):
        meta = _label_meta(schema, int(key_str))
        btn = tk.Button(
            buttons_frame,
            text=f"[{key_str}] {meta['name']}",
            bg=str(meta.get("color") or "#374151"),
            fg="#111827",
            activebackground="#F9FAFB",
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=3,
            relief="flat",
            cursor="hand2",
            command=lambda k=key_str: _dispatch_key(k),
        )
        btn.pack(side="left", padx=(0, 6))

    t_label = "[t] Raw/MD" if has_rendered_md_pack else "[t] Sidebar"
    context_buttons = [("x", "[x] Context")] if state.has_context else []
    for aux_key, aux_text in (
        *context_buttons,
        ("q", "[q] Quit"),
        ("b", "[b] Back"),
        ("s", "[s] Skip"),
        ("c", "[c] Note"),
        ("t", t_label),
        ("z", "[z] Zoom"),
        ("-", "[-]"),
        ("+", "[+]"),
        ("v", "[v] Crop"),
        ("f", "[f] Full"),
    ):
        aux_btn = tk.Button(
            buttons_frame,
            text=aux_text,
            bg="#374151",
            fg=fg_main,
            font=("Segoe UI", 9),
            padx=7,
            pady=3,
            relief="flat",
            cursor="hand2",
            command=lambda k=aux_key: _dispatch_key(k),
        )
        aux_btn.pack(side="right", padx=(4, 0))

    def _on_left_wheel(event: Any) -> None:
        if editing_note:
            return
        delta = getattr(event, "delta", 0)
        if delta > 0:
            state.zoom_factor = min(_MAX_ZOOM, round(state.zoom_factor * 1.25, 2))
        elif delta < 0:
            state.zoom_factor = max(_MIN_ZOOM, round(state.zoom_factor / 1.25, 2))
        state.status_message = f"Left Zoom: {state.zoom_factor:.2f}x"
        _redraw()

    def _on_right_wheel(event: Any) -> None:
        if editing_note:
            return
        delta = getattr(event, "delta", 0)
        if delta > 0:
            state.right_zoom_factor = min(_MAX_ZOOM, round(state.right_zoom_factor * 1.25, 2))
        elif delta < 0:
            state.right_zoom_factor = max(_MIN_ZOOM, round(state.right_zoom_factor / 1.25, 2))
        state.status_message = f"Right Zoom: {state.right_zoom_factor:.2f}x"
        _redraw()

    def _adjust_right_font(delta: int) -> None:
        if editing_note:
            return
        state.set_right_font_size(state.right_font_size + delta)
        _redraw()
        root.focus_force()

    def _reset_right_font() -> None:
        if editing_note:
            return
        state.set_right_font_size(_DEFAULT_RIGHT_FONT_SIZE)
        _redraw()
        root.focus_force()

    def _on_sidebar_ctrl_wheel(event: Any) -> str:
        if editing_note:
            return "break"
        delta = getattr(event, "delta", 0)
        if delta > 0:
            state.set_right_font_size(state.right_font_size + _RIGHT_FONT_STEP)
            _redraw()
        elif delta < 0:
            state.set_right_font_size(state.right_font_size - _RIGHT_FONT_STEP)
            _redraw()
        return "break"

    font_minus_btn.config(command=lambda: _adjust_right_font(-_RIGHT_FONT_STEP))
    font_size_btn.config(command=_reset_right_font)
    font_plus_btn.config(command=lambda: _adjust_right_font(_RIGHT_FONT_STEP))
    sidebar_text.bind("<Control-MouseWheel>", _on_sidebar_ctrl_wheel)

    img_canvas.bind("<ButtonPress-1>", lambda e: img_canvas.scan_mark(e.x, e.y))
    img_canvas.bind("<B1-Motion>", lambda e: img_canvas.scan_dragto(e.x, e.y, gain=1))
    img_canvas.bind("<MouseWheel>", _on_left_wheel)

    right_canvas.bind("<ButtonPress-1>", lambda e: right_canvas.scan_mark(e.x, e.y))
    right_canvas.bind("<B1-Motion>", lambda e: right_canvas.scan_dragto(e.x, e.y, gain=1))
    right_canvas.bind("<MouseWheel>", _on_right_wheel)

    def _redraw() -> None:
        item = state.current_item()
        if item is None:
            return
        panel = _format_panel(state)
        tier_colors = {1: "#F87171", 2: "#FBBF24", 3: "#34D399"}
        header_primary_lbl.config(text=panel["header_primary"], fg=tier_colors.get(panel["tier"], fg_main))
        if question_label is not None:
            question_label.config(text=panel["question_line"])
        meta_joined = panel["header_meta"]
        if panel["prev_review"]:
            meta_joined = f"{meta_joined}   |   {panel['prev_review']}"
        header_meta_lbl.config(text=meta_joined)

        proposal_lbl.config(text=panel["proposal_line"], fg=panel["proposal_color"])
        status_lbl.config(text=panel["status_line"])
        controls_lbl.config(text=panel["controls_line"])

        # Attach/detach right pane inside PanedWindow (preserving user-dragged sash)
        if state.show_text and not sash_state["right_attached"]:
            paned.add(right_pane, minsize=260, stretch="always")
            sash_state["right_attached"] = True
            sash_state["initialized"] = False
        elif not state.show_text and sash_state["right_attached"]:
            paned.forget(right_pane)
            sash_state["right_attached"] = False

        if state.show_text and not sash_state["initialized"]:
            root.update_idletasks()
            total_w = int(paned.winfo_width())
            if total_w > 400:
                paned.sash_place(0, int(total_w * (1.0 - sidebar_ratio)), 0)
                sash_state["initialized"] = True

        rendered_path = _resolve_image_path(item.get("rendered_md_image_path"))
        show_rendered_img = (
            state.show_text and rendered_path is not None and rendered_path.is_file() and state.right_view_mode == "rendered"
        )
        if state.show_text:
            if show_rendered_img:
                right_title_lbl.config(text="Rendered Markdown Table (drag divider to resize · [t]=Raw MD)")
                _toggle_pack(font_ctrl_frame, False)
                _toggle_pack(sidebar_text_wrap, False)
                _toggle_pack(right_canvas_frame, True, expand=True, fill="both")
                _render_image_on_canvas(
                    right_canvas, rh_scroll, rv_scroll, rendered_path, state.right_zoom_factor, "right_photo"
                )
            else:
                mode_hint = " · [t]=Rendered Table" if (rendered_path is not None and rendered_path.is_file()) else ""
                right_title_lbl.config(text=f"Evidence & Context (drag divider to resize{mode_hint})")
                _toggle_pack(font_ctrl_frame, True, side="right", padx=(6, 8), pady=3)
                font_size_btn.config(text=f"{state.right_font_size}pt")
                sidebar_text.config(font=("Consolas", state.right_font_size))
                _toggle_pack(right_canvas_frame, False)
                _toggle_pack(sidebar_text_wrap, True, expand=True, fill="both")
                sections = []
                if panel["rationale_line"]:
                    sections.append(panel["rationale_line"])
                if panel["note_line"]:
                    sections.append(panel["note_line"])
                detail_text = str(item.get("evidence_detail") or "")
                if detail_text:
                    sections.append("─" * 34 + "\n" + detail_text)
                sidebar_text.config(state="normal")
                sidebar_text.delete("1.0", "end")
                sidebar_text.insert("1.0", "\n\n".join(sections))
                sidebar_text.config(state="disabled")

        raw_img = item.get(f"{state.view_mode}_image_path")
        img_path = _resolve_image_path(str(raw_img) if raw_img else None)
        if (img_path is None or not img_path.is_file()) and state.view_mode != "full_page":
            img_path = _resolve_image_path(str(item.get("full_page_image_path") or ""))
        _render_image_on_canvas(img_canvas, h_scroll, v_scroll, img_path, state.zoom_factor, "left_photo")

    paned.bind("<ButtonRelease-1>", lambda _e: _redraw())

    def _finish_note_edit(*, save: bool) -> str:
        nonlocal editing_note
        if not editing_note:
            return "break"
        if save:
            state.set_note(note_var.get())
        else:
            state.status_message = "Note edit cancelled."
        editing_note = False
        _toggle_pack(note_edit_frame, False)
        root.focus_force()
        _redraw()
        return "break"

    note_entry.bind("<Return>", lambda _e: _finish_note_edit(save=True))
    note_entry.bind("<KP_Enter>", lambda _e: _finish_note_edit(save=True))
    note_entry.bind("<Escape>", lambda _e: _finish_note_edit(save=False))
    root.bind("<KeyPress>", lambda e: _dispatch_key(str(getattr(e, "keysym", "") or "")))
    root.protocol("WM_DELETE_WINDOW", root.destroy)

    try:
        _redraw()
        root.lift()
        root.focus_force()
        root.after(20, root.focus_force)
        root.mainloop()
    except KeyboardInterrupt:
        pass

    output_fn(
        f"\nSession saved: {state.counts['session_saved']} "
        f"(approved={state.counts['approved']}, overridden={state.counts['overridden']}, skipped={state.counts['skipped']}) "
        f"-> {pack_dir / 'gold.jsonl'}"
    )
    return state.counts


def compute_pack_stats(
    schema: dict[str, Any],
    tasks: list[dict[str, Any]],
    gold_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute review progress, tier/split counts, and image-integrity checks for a pack."""
    tier_totals = Counter(int(t.get("review_tier") or 1) for t in tasks)
    tier_reviewed = Counter(int(t.get("review_tier") or 1) for t in tasks if str(t["stable_id"]) in gold_by_id)
    split_totals = Counter(str(t.get("split") or "dev") for t in tasks)
    split_reviewed = Counter(str(t.get("split") or "dev") for t in tasks if str(t["stable_id"]) in gold_by_id)
    subtask_totals = Counter(str(t.get("subtask") or "default") for t in tasks)

    missing_images = 0
    for item in tasks:
        fields = ["full_page_image_path", "crop_image_path"]
        if schema.get("default_view") == "context" or item.get("context_image_path"):
            fields.append("context_image_path")
        for field in fields:
            img_path = _resolve_image_path(item.get(field))
            if img_path is None or not img_path.is_file() or img_path.stat().st_size == 0:
                missing_images += 1
        if item.get("rendered_md_image_path"):
            rpath = _resolve_image_path(item.get("rendered_md_image_path"))
            if rpath is None or not rpath.is_file() or rpath.stat().st_size == 0:
                missing_images += 1

    approved = sum(1 for r in gold_by_id.values() if r.get("review_status") == "approved")
    overridden = sum(1 for r in gold_by_id.values() if r.get("review_status") == "overridden")
    return {
        "pack_id": str(schema.get("pack_id") or ""),
        "experiment_id": str(schema.get("experiment_id") or ""),
        "total": len(tasks),
        "reviewed": len(gold_by_id),
        "remaining": len(tasks) - len(gold_by_id),
        "approved": approved,
        "overridden": overridden,
        "missing_images": missing_images,
        "tiers": {str(k): {"total": tier_totals[k], "reviewed": tier_reviewed[k]} for k in sorted(tier_totals)},
        "splits": {str(k): {"total": split_totals[k], "reviewed": split_reviewed[k]} for k in sorted(split_totals)},
        "subtasks": dict(subtask_totals),
    }


def _binary_metrics(pairs: list[tuple[int, int]], positive_labels: set[int]) -> dict[str, Any]:
    """Compute binary TP, TN, FP, FN and derived classification metrics."""
    tp = tn = fp = fn = 0
    for actual, predicted in pairs:
        a_pos = actual in positive_labels
        p_pos = predicted in positive_labels
        if a_pos and p_pos:
            tp += 1
        elif (not a_pos) and p_pos:
            fp += 1
        elif a_pos and (not p_pos):
            fn += 1
        else:
            tn += 1
    total = tp + tn + fp + fn
    precision = tp / (tp + fp) if (tp + fp) > 0 else None
    recall = tp / (tp + fn) if (tp + fn) > 0 else None
    f1 = (2 * precision * recall / (precision + recall)) if (precision and recall and (precision + recall) > 0) else None
    accuracy = (tp + tn) / total if total > 0 else None
    fpr = fp / (fp + tn) if (fp + tn) > 0 else None
    fnr = fn / (fn + tp) if (fn + tp) > 0 else None
    return {
        "total": total,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 6) if precision is not None else None,
        "recall": round(recall, 6) if recall is not None else None,
        "f1": round(f1, 6) if f1 is not None else None,
        "accuracy": round(accuracy, 6) if accuracy is not None else None,
        "fpr": round(fpr, 6) if fpr is not None else None,
        "fnr": round(fnr, 6) if fnr is not None else None,
    }


def compute_pack_confusion_matrix(
    schema: dict[str, Any],
    tasks: list[dict[str, Any]],
    gold_by_id: dict[str, dict[str, Any]],
    *,
    predictions: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Compute binary TP/TN/FP/FN and multi-class confusion matrices against gold labels."""
    positive_labels = {int(v) for v in (schema.get("positive_labels") or [1])}
    labels_cfg = schema.get("labels") or {}
    unscored_names = {"uncertain", "wrong_region", "cannot_tell", "insufficient_evidence", "unreadable"}
    unscored_labels = {int(v) for v in (schema.get("unscored_labels") or [])}
    for k, meta in labels_cfg.items():
        if str(k).lstrip("-").isdigit() and isinstance(meta, dict):
            if str(meta.get("name") or "").strip().lower() in unscored_names:
                unscored_labels.add(int(k))
    task_by_id = {str(t["stable_id"]): t for t in tasks}

    overall_pairs: list[tuple[int, int]] = []
    by_split: dict[str, list[tuple[int, int]]] = {}
    by_tier: dict[str, list[tuple[int, int]]] = {}
    by_subtask: dict[str, list[tuple[int, int]]] = {}
    multiclass: dict[str, dict[str, int]] = {}
    missing_predictions: list[str] = []
    unscored_gold: list[str] = []

    for sid, gold in gold_by_id.items():
        task = task_by_id.get(sid)
        if task is None:
            continue
        actual = int(gold["gold_label"])
        if actual in unscored_labels:
            unscored_gold.append(sid)
            continue
        if predictions is not None:
            if sid not in predictions:
                missing_predictions.append(sid)
                row = multiclass.setdefault(str(actual), {})
                row["MISSING"] = row.get("MISSING", 0) + 1
                continue
            pred = int(predictions[sid])
        else:
            pred = int(task["proposal_label"])

        overall_pairs.append((actual, pred))
        by_split.setdefault(str(task.get("split") or "dev"), []).append((actual, pred))
        by_tier.setdefault(str(task.get("review_tier") or 1), []).append((actual, pred))
        by_subtask.setdefault(str(task.get("subtask") or "default"), []).append((actual, pred))
        row = multiclass.setdefault(str(actual), {})
        row[str(pred)] = row.get(str(pred), 0) + 1

    return {
        "pack_id": str(schema.get("pack_id") or ""),
        "experiment_id": str(schema.get("experiment_id") or ""),
        "positive_labels": sorted(positive_labels),
        "unscored_labels": sorted(unscored_labels),
        "prediction_source": "external" if predictions is not None else "baseline_proposal",
        "reviewed_scored": len(overall_pairs),
        "missing_predictions": sorted(missing_predictions),
        "missing_prediction_count": len(missing_predictions),
        "unscored_gold_count": len(unscored_gold),
        "total_tasks": len(tasks),
        "overall": _binary_metrics(overall_pairs, positive_labels),
        "by_split": {k: _binary_metrics(v, positive_labels) for k, v in sorted(by_split.items())},
        "by_tier": {k: _binary_metrics(v, positive_labels) for k, v in sorted(by_tier.items())},
        "by_subtask": {k: _binary_metrics(v, positive_labels) for k, v in sorted(by_subtask.items())},
        "multiclass_matrix": multiclass,
    }


def _print_stats(stats: dict[str, Any]) -> None:
    print(
        f"[{stats['pack_id']} ({stats['experiment_id']})] "
        f"{stats['reviewed']}/{stats['total']} reviewed "
        f"(remaining={stats['remaining']}, missing_images={stats['missing_images']})"
    )
    print(f"  tiers={stats['tiers']}  splits={stats['splits']}")
    print(f"  subtasks={stats['subtasks']}")


def _print_score(score: dict[str, Any]) -> None:
    ov = score["overall"]
    print(
        f"[{score['pack_id']} ({score['experiment_id']})] source={score['prediction_source']} "
        f"scored={score['reviewed_scored']}/{score['total_tasks']}"
    )
    print(
        f"  TP={ov['tp']} TN={ov['tn']} FP={ov['fp']} FN={ov['fn']} | "
        f"P={ov['precision']} R={ov['recall']} F1={ov['f1']} Acc={ov['accuracy']}"
    )
    print(f"  multiclass (actual->pred): {score['multiclass_matrix']}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Golden Reviewer for source verification and scoring.")
    parser.add_argument("--pack", type=str, default="", help="Pack ID or directory path (e.g. G01_stage1b_roles).")
    parser.add_argument("--all-packs", action="store_true", help="Inspect --stats or --score across all G01-G05 packs.")
    parser.add_argument(
        "--gui", action="store_true", help="Launch review GUI (HTML5 browser GUI by default; pass --tk for Tkinter)."
    )
    parser.add_argument("--tk", action="store_true", help="Use legacy Tkinter window instead of the default HTML5 browser GUI.")
    parser.add_argument(
        "--no-browser", action="store_true", help="Do not automatically open the browser tab in HTML5 GUI mode."
    )
    parser.add_argument("--port", type=int, default=0, help="Localhost port for HTML5 GUI server (0 = auto).")
    parser.add_argument("--blind", action="store_true", help="Hide system proposal and rationale until after deciding.")
    parser.add_argument("--tier", choices=("all", "1", "2"), default="all", help="Filter by review tier.")
    parser.add_argument("--split", choices=("all", "dev", "locked_test"), default="all", help="Filter by split.")
    parser.add_argument("--re-review", action="store_true", help="Include cases already present in gold.jsonl.")
    parser.add_argument("--limit", type=int, default=None, help="Optionally limit queue size.")
    parser.add_argument("--stats", action="store_true", help="Print progress and image integrity summary.")
    parser.add_argument("--score", action="store_true", help="Print TP/TN/FP/FN confusion matrix against gold.jsonl.")
    parser.add_argument("--score-out", type=Path, default=None, help="Optional JSON output path for --score.")
    parser.add_argument("--predictions", type=Path, default=None, help="Optional JSON mapping stable_id -> int label.")
    parser.add_argument(
        "--font-size",
        type=int,
        default=_DEFAULT_RIGHT_FONT_SIZE,
        help=f"Right panel font in pt ({_MIN_RIGHT_FONT_SIZE}-{_MAX_RIGHT_FONT_SIZE}, default {_DEFAULT_RIGHT_FONT_SIZE}).",
    )
    parser.add_argument("--no-clear", action="store_true", help="Disable terminal alternate-screen refresh in TUI mode.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for launching PI gold verification or scoring completed packs."""
    args = _build_parser().parse_args(argv)
    if not args.all_packs and not args.pack:
        raise SystemExit("Specify --pack <id_or_dir> or --all-packs.")

    if args.all_packs:
        if args.gui or not (args.stats or args.score):
            raise SystemExit("--all-packs supports --stats and/or --score only (launch one --pack with --gui).")
        pack_dirs = [_resolve_pack_dir(pid) for pid in DEFAULT_PACK_IDS]
        all_scores: list[dict[str, Any]] = []
        missing_total = 0
        for pdir in pack_dirs:
            schema, tasks, gold_by_id = load_pack(pdir)
            if args.stats:
                st = compute_pack_stats(schema, tasks, gold_by_id)
                missing_total += int(st["missing_images"])
                _print_stats(st)
            if args.score:
                sc = compute_pack_confusion_matrix(schema, tasks, gold_by_id)
                all_scores.append(sc)
                _print_score(sc)
        if args.score_out is not None:
            write_json(args.score_out, {"packs": all_scores})
        return 1 if missing_total > 0 else 0

    pack_dir = _resolve_pack_dir(args.pack)
    schema, tasks, gold_by_id = load_pack(pack_dir)
    if args.stats:
        st = compute_pack_stats(schema, tasks, gold_by_id)
        _print_stats(st)
        if not args.score:
            return 1 if st["missing_images"] > 0 else 0
    if args.score:
        ext_preds: dict[str, int] | None = None
        if args.predictions is not None:
            raw = read_json(args.predictions)
            ext_preds = {str(k): int(v) for k, v in raw.items()}
        sc = compute_pack_confusion_matrix(schema, tasks, gold_by_id, predictions=ext_preds)
        _print_score(sc)
        if args.score_out is not None:
            write_json(args.score_out, sc)
        return 0

    if pack_dir.is_relative_to(REPO_ROOT / "benchmark/archive"):
        raise SystemExit("Check out this pack to benchmark/work/review before editing decisions.")
    if args.gui:
        if args.tk:
            run_gold_gui_session(
                pack_dir,
                tier_filter=args.tier,
                split_filter=args.split,
                blind=args.blind,
                re_review=args.re_review,
                limit=args.limit,
                no_clear=args.no_clear,
                right_font_size=args.font_size,
            )
        else:
            from .web_review_gui import run_gold_web_session

            run_gold_web_session(
                pack_dir,
                tier_filter=args.tier,
                split_filter=args.split,
                blind=args.blind,
                re_review=args.re_review,
                limit=args.limit,
                right_font_size=args.font_size,
                port=args.port,
                open_browser=not args.no_browser,
            )
    else:
        run_gold_tui_session(
            pack_dir,
            tier_filter=args.tier,
            split_filter=args.split,
            blind=args.blind,
            re_review=args.re_review,
            limit=args.limit,
            no_clear=args.no_clear,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "DEFAULT_PACK_IDS",
    "GOLD_VERIFICATION_ROOT",
    "GoldGuiState",
    "build_pack_queue",
    "compute_pack_confusion_matrix",
    "compute_pack_stats",
    "load_pack",
    "run_gold_gui_session",
    "run_gold_tui_session",
]
