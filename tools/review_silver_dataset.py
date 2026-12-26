"""Interactive terminal CLI for auditing LLM silver paragraph-linking labels into gold ground truth."""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

TierFilter = Literal["all", "1", "2", "3", "1-2"]
OrderMode = Literal["priority", "index", "reviewed"]

_TIER_NAMES: dict[int, str] = {
    1: "Tier 1 (Disagreement)",
    2: "Tier 2 (Ambiguous)",
    3: "Tier 3 (Routine)",
}

_POLICY_ORDER: tuple[str, ...] = ("baseline", "hybrid", "sat-onnx", "sat-onnx-only")

_ALT_SCREEN_ENTER = "\033[?1049h"
_ALT_SCREEN_EXIT = "\033[?1049l"
_CLEAR_AND_HOME = "\033[3J\033[2J\033[H"

_PREPARER_MODULE: Any = None
_MODIFIER_KEYSYMS: frozenset[str] = frozenset(
    {
        "shift_l",
        "shift_r",
        "control_l",
        "control_r",
        "alt_l",
        "alt_r",
        "caps_lock",
        "num_lock",
        "meta_l",
        "meta_r",
        "super_l",
        "super_r",
    }
)


def _enable_windows_vt_mode() -> bool:
    """Enable ANSI/VT100 processing on Windows console stdout handles."""
    if os.name != "nt":
        return True
    try:
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.GetStdHandle(-11)
        mode = ctypes.c_uint32()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        enable_vt = 0x0004
        if mode.value & enable_vt:
            return True
        return bool(kernel32.SetConsoleMode(handle, mode.value | enable_vt))
    except Exception:
        return False


class _Ansi:
    """ANSI color helper that degrades cleanly when color is disabled."""

    def __init__(self, enabled: bool) -> None:
        self.reset = "\033[0m" if enabled else ""
        self.bold = "\033[1m" if enabled else ""
        self.dim = "\033[2m" if enabled else ""
        self.red = "\033[91m" if enabled else ""
        self.green = "\033[92m" if enabled else ""
        self.yellow = "\033[93m" if enabled else ""
        self.blue = "\033[94m" if enabled else ""
        self.cyan = "\033[96m" if enabled else ""


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file into a list of dicts."""
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Atomically write JSONL rows via a temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp_path, path)


def _join_key(row: dict[str, Any]) -> tuple[str, str, str]:
    """Return canonical (slug, key, candidate) tuple for candidate matching."""
    return (str(row["slug"]), str(row["key"]), str(row["candidate"]))


def join_silver_with_candidates(
    silver_rows: list[dict[str, Any]],
    candidate_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Attach full candidate text and layout cues to each silver row strictly 1-to-1."""
    by_pair: dict[tuple[str, str, str], tuple[int, dict[str, Any]]] = {
        _join_key(row): (idx, row) for idx, row in enumerate(candidate_rows)
    }

    joined: list[dict[str, Any]] = []
    for pos, silver in enumerate(silver_rows):
        idx_raw = silver.get("case_index")
        case_index = int(idx_raw) if idx_raw is not None else pos
        pair = _join_key(silver)

        cand_row: dict[str, Any] | None = None
        if 0 <= case_index < len(candidate_rows) and _join_key(candidate_rows[case_index]) == pair:
            cand_row = candidate_rows[case_index]
        elif pair in by_pair:
            matched_idx, cand_row = by_pair[pair]
            case_index = matched_idx
        else:
            raise ValueError(f"Unable to match silver row case_index={case_index} {pair} in candidates file")

        merged = {
            **silver,
            "case_index": case_index,
            "previous_text": str(cand_row["previous_text"]),
            "next_text": str(cand_row["next_text"]),
            "previous_tail": str(cand_row.get("previous_tail", cand_row["previous_text"])),
            "next_head": str(cand_row.get("next_head", cand_row["next_text"])),
            "previous_line_fill_ratio": float(cand_row.get("previous_line_fill_ratio", 0.0)),
            "next_line_indented": bool(cand_row.get("next_line_indented", False)),
            "page_has_indented_body_paragraph": bool(cand_row.get("page_has_indented_body_paragraph", False)),
            "previous_ends_sentence": bool(cand_row.get("previous_ends_sentence", False)),
            "previous_ends_stop": bool(cand_row.get("previous_ends_stop", False)),
            "geometry_ok": bool(cand_row.get("geometry_ok", False)),
            "baseline_joined": bool(cand_row.get("baseline_joined", False)),
        }
        joined.append(merged)
    return joined


def extract_policy_disagreements(
    eval_json_path: Path | None,
    silver_rows: list[dict[str, Any]],
) -> dict[int, dict[str, int]]:
    """Extract per-case policy disagreements from silver evaluation output."""
    if eval_json_path is None or not eval_json_path.is_file():
        return {}

    payload = json.loads(eval_json_path.read_text(encoding="utf-8"))
    policies = payload.get("policies", {})
    if not isinstance(policies, dict):
        return {}

    pair_to_idx: dict[tuple[str, str, str], int] = {
        _join_key(row): int(row["case_index"]) for row in silver_rows
    }
    disagreements: dict[int, dict[str, int]] = {}
    for policy_name, metrics in policies.items():
        if not isinstance(metrics, dict):
            continue
        for err in metrics.get("errors", []):
            if not isinstance(err, dict):
                continue
            idx = err.get("case_index")
            if idx is None and all(k in err for k in ("slug", "key", "candidate")):
                idx = pair_to_idx.get(_join_key(err))
            if idx is None:
                continue
            predicted = int(err.get("predicted", 0 if err.get("error") == "FN" else 1))
            disagreements.setdefault(int(idx), {})[str(policy_name)] = predicted
    return disagreements


def classify_tier(item: dict[str, Any], disagreements: dict[str, int]) -> int:
    """Assign Priority Tier 1 (disagreement), 2 (ambiguous), or 3 (routine)."""
    if disagreements:
        return 1
    if (
        int(item.get("label", 1)) == 0
        or item.get("regime") == "inter_sentence_same_para"
        or item.get("confidence") != "high"
        or item.get("mode") == "ocr"
        or item.get("boundary") == "cross_figure_page"
        or bool(item.get("previous_ends_sentence"))
        or bool(item.get("previous_ends_stop"))
        or not bool(item.get("geometry_ok", True))
        or float(item.get("previous_line_fill_ratio", 1.0)) < 0.90
    ):
        return 2
    return 3


def _tier_allowed(tier: int, tier_filter: TierFilter) -> bool:
    """Check whether a case tier passes the selected filter."""
    if tier_filter == "all":
        return True
    if tier_filter == "1-2":
        return tier in (1, 2)
    return tier == int(tier_filter)


def _parse_indices_arg(raw: str | None) -> list[int] | None:
    """Parse a comma-separated list of integer case indices, preserving order without duplicates."""
    if raw is None or not raw.strip():
        return None
    parsed: list[int] = []
    seen: set[int] = set()
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        try:
            idx = int(token)
        except ValueError as exc:
            raise ValueError(f"Invalid --indices token: {token!r}") from exc
        if idx not in seen:
            seen.add(idx)
            parsed.append(idx)
    if not parsed:
        raise ValueError("--indices must specify at least one integer index")
    return parsed


def build_review_queue(
    items: list[dict[str, Any]],
    *,
    reviewed_by_idx: dict[int, dict[str, Any]],
    tier_filter: TierFilter = "all",
    order: OrderMode = "priority",
    re_review: bool = False,
    limit: int | None = None,
    indices: list[int] | None = None,
) -> list[dict[str, Any]]:
    """Filter and order review queue items."""
    if indices is not None:
        by_idx = {int(item["case_index"]): item for item in items}
        missing = [idx for idx in indices if idx not in by_idx]
        if missing:
            raise ValueError(f"Requested case indices not found in dataset: {missing}")
        selected = [
            by_idx[idx]
            for idx in dict.fromkeys(indices)
            if _tier_allowed(int(by_idx[idx]["review_tier"]), tier_filter)
        ]
    else:
        selected = [
            item
            for item in items
            if _tier_allowed(int(item["review_tier"]), tier_filter)
            and (re_review or int(item["case_index"]) not in reviewed_by_idx)
        ]
    if order == "index":
        selected.sort(key=lambda r: int(r["case_index"]))
    elif order == "reviewed":
        selected.sort(
            key=lambda r: (
                0 if int(r["case_index"]) in reviewed_by_idx else 1,
                str((reviewed_by_idx.get(int(r["case_index"])) or {}).get("reviewed_at") or ""),
                int(r["case_index"]),
            )
        )
    elif indices is None:
        selected.sort(key=lambda r: (int(r["review_tier"]), int(r["case_index"])))
    if limit is not None and limit >= 0:
        selected = selected[:limit]
    return selected


def _truncate_prev(text: str, limit: int = 400) -> str:
    """Keep trailing `limit` characters of previous_text for fast seam reading."""
    if len(text) <= limit:
        return text
    return "..." + text[-limit:]


def _truncate_next(text: str, limit: int = 400) -> str:
    """Keep leading `limit` characters of next_text for fast seam reading."""
    if len(text) <= limit:
        return text
    return text[:limit] + "..."


def _format_disagreements(disagreements: dict[str, int]) -> str:
    """Format policy disagreement summary deterministically."""
    ordered = [p for p in _POLICY_ORDER if p in disagreements]
    extras = sorted(p for p in disagreements if p not in _POLICY_ORDER)
    return ", ".join(f"{name}={disagreements[name]}" for name in (*ordered, *extras))


def format_case_view(
    item: dict[str, Any],
    *,
    position: int,
    total_queue: int,
    reviewed_count: int,
    total_all: int,
    existing_review: dict[str, Any] | None = None,
    blind: bool = False,
    full_text: bool = False,
    pending_note: str | None = None,
    status_message: str = "",
    term_width: int | None = None,
    use_color: bool = True,
) -> str:
    """Render a clean terminal card for a single boundary review case."""
    c = _Ansi(use_color)
    tier = int(item["review_tier"])
    tier_color = c.red if tier == 1 else (c.yellow if tier == 2 else c.green)
    boundary_label = str(item["boundary"]).upper()
    cols = term_width if term_width is not None else shutil.get_terminal_size((100, 30)).columns
    width = max(72, min(cols - 1, 120))
    boundary_banner = f" [ {boundary_label} ] ".center(width, "-")

    prev_text = item["previous_text"] if full_text else _truncate_prev(item["previous_text"])
    next_text = item["next_text"] if full_text else _truncate_next(item["next_text"])

    lines: list[str] = [
        "=" * width,
        (
            f"{c.bold}Queue [{position}/{total_queue}]  Reviewed [{reviewed_count}/{total_all}]{c.reset}  "
            f"{tier_color}{c.bold}{_TIER_NAMES[tier]}{c.reset}  "
            f"{c.cyan}case #{item['case_index']}{c.reset}"
        ),
        (
            f"PDF: {c.bold}{item['slug']}{c.reset}  |  {item['candidate']} -> {item['key']}  |  "
            f"{boundary_label} (gap={item['page_gap']}, mode={item['mode']})"
        ),
        (
            f"{c.dim}Cues: fill={item['previous_line_fill_ratio']:.2f}  "
            f"next_indent={item['next_line_indented']}  "
            f"page_indent={item['page_has_indented_body_paragraph']}  "
            f"geom_ok={item['geometry_ok']}{c.reset}"
        ),
    ]

    disagreements = item.get("disagreements") or {}
    if disagreements and not blind:
        lines.append(f"{c.red}{c.bold}Disagrees with:{c.reset} {_format_disagreements(disagreements)}")

    if existing_review is not None:
        status = existing_review.get("review_status", "reviewed")
        lines.append(
            f"{c.yellow}Previous review ({status}): label={existing_review['label']} "
            f"({existing_review['regime']}){c.reset}"
        )

    lines.extend(
        [
            "",
            f"{c.blue}{c.bold}[PREV]{c.reset}",
            prev_text,
            f"{c.dim}{boundary_banner}{c.reset}",
            f"{c.red}{c.bold}[NEXT]{c.reset}",
            next_text,
            "",
        ]
    )

    if blind:
        lines.append(f"{c.yellow}{c.bold}[BLIND MODE]{c.reset} Silver decision hidden. Choose [1], [2], or [0].")
    else:
        silver_label = int(item["label"])
        badge_color = c.green if silver_label == 1 else c.red
        badge_text = "LINK (1)" if silver_label == 1 else "SEPARATE (0)"
        lines.append(
            f"LLM Silver: {badge_color}{c.bold}{badge_text} · {item['regime']}{c.reset}  "
            f"(confidence={item['confidence']})"
        )
        lines.append(f"Rationale:  {item['rationale']}")

    note_to_show = pending_note if pending_note is not None else (existing_review or {}).get("review_note", "")
    if note_to_show:
        lines.append(f"Note:       {note_to_show}")
    if status_message:
        lines.append(f"{c.cyan}{c.bold}Status:{c.reset}     {status_message}")

    if blind:
        controls = (
            "[1]=Link(mid)  [2]=Link(inter-sent)  [0]=Separate  "
            "[v]=Crop  [f]=Full page  [t]=Full text  [c]=Note  [s]=Skip  [b]=Back  [q]=Quit"
        )
    else:
        controls = (
            "[Enter]=Approve  [x]=Flip  [1]=Link(mid)  [2]=Link(inter-sent)  [0]=Separate  "
            "[v]=Crop  [f]=Full page  [t]=Full text  [c]=Note  [s]=Skip  [b]=Back  [q]=Quit"
        )
    lines.extend(["-" * width, controls])
    return "\n".join(lines)


def _fit_image_dimensions(img_w: int, img_h: int, max_w: int, max_h: int) -> tuple[int, int]:
    """Scale `(img_w, img_h)` proportionally into `(max_w, max_h)` while capping upscale at 2x."""
    avail_w = max(1, int(max_w))
    avail_h = max(1, int(max_h))
    src_w = max(1, int(img_w))
    src_h = max(1, int(img_h))
    scale = min(avail_w / src_w, avail_h / src_h, 2.0)
    return max(1, round(src_w * scale)), max(1, round(src_h * scale))


def _enable_windows_dpi_awareness() -> None:
    """Request DPI awareness on Windows so full-screen Tkinter renders sharply."""
    if os.name != "nt":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)  # type: ignore[attr-defined]
    except Exception:
        return


def _open_image_default(image_path: str) -> None:
    """Open an annotated PNG with the OS default viewer."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Annotated image not found: {path}")
    if hasattr(os, "startfile"):
        os.startfile(str(path))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


def _open_image_tk_fullscreen(image_path: str) -> None:
    """Open an annotated PNG in a built-in full-screen Tkinter popup closed by Enter/Esc/Click."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Annotated image not found: {path}")

    try:
        import tkinter as tk
        from PIL import Image, ImageTk
    except ImportError:
        _open_image_default(image_path)
        return

    _enable_windows_dpi_awareness()
    try:
        root = tk.Tk()
    except tk.TclError:
        _open_image_default(image_path)
        return

    bg = "#111827"
    root.configure(background=bg)
    root.title(path.name)
    root.attributes("-fullscreen", True)
    root.attributes("-topmost", True)

    screen_w = max(320, int(root.winfo_screenwidth()))
    screen_h = max(240, int(root.winfo_screenheight()))

    with Image.open(path) as pil_img:
        rgb_img = pil_img.convert("RGB")
        target_w, target_h = _fit_image_dimensions(rgb_img.width, rgb_img.height, screen_w - 24, screen_h - 56)
        if (target_w, target_h) != rgb_img.size:
            rgb_img = rgb_img.resize((target_w, target_h), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(rgb_img)

    hint = tk.Label(
        root,
        text=f"{path.name}   |   Press [f] to close",
        fg="#E5E7EB",
        bg="#1F2937",
        font=("Segoe UI", 11, "bold"),
        pady=8,
    )
    hint.pack(side="bottom", fill="x")

    img_label = tk.Label(root, image=photo, background=bg, borderwidth=0, highlightthickness=0)
    img_label.image = photo  # type: ignore[attr-defined]
    img_label.pack(expand=True, fill="both")

    def _close(_event: Any = None) -> None:
        root.destroy()

    for seq in ("f", "F"):
        root.bind(seq, _close)
    root.protocol("WM_DELETE_WINDOW", _close)
    root.lift()
    root.focus_force()
    root.after(20, root.focus_force)
    root.mainloop()


def _load_prepare_silver_crops() -> Any:
    """Lazily load and cache tools/prepare_silver_crops.py."""
    global _PREPARER_MODULE
    if _PREPARER_MODULE is None:
        script_path = Path(__file__).resolve().parent / "prepare_silver_crops.py"
        spec = importlib.util.spec_from_file_location("_mineru_prepare_silver_crops", script_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to load prepare_silver_crops from {script_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _PREPARER_MODULE = module
    return _PREPARER_MODULE


def _render_full_page_on_demand(
    case_index: int,
    *,
    candidates_path: Path,
    capture_summary_path: Path,
    pdf_dir: Path,
    full_page_dir: Path,
) -> str:
    """Lazily render a full_page PNG for `case_index` using prepare_silver_crops.py."""
    cached = (full_page_dir / f"case_{case_index:04d}_full_page.png").resolve()
    if cached.is_file():
        return str(cached)

    module = _load_prepare_silver_crops()

    temp_jsonl = full_page_dir / f"_case_{case_index:04d}_tmp.jsonl"
    try:
        rows = module.prepare_inputs(
            candidates_path=candidates_path,
            capture_summary_path=capture_summary_path,
            pdf_dir=pdf_dir,
            output_jsonl_path=temp_jsonl,
            output_image_dir=full_page_dir,
            indices=[case_index],
            default_render_mode="full_page",
        )
    finally:
        if temp_jsonl.exists():
            temp_jsonl.unlink()
    if not rows or not rows[0].get("image_path"):
        raise RuntimeError(f"Failed to render full_page PNG for case #{case_index}")
    return str(rows[0]["image_path"])


def _build_reviewed_record(
    item: dict[str, Any],
    *,
    gold_label: int,
    gold_regime: str,
    review_status: Literal["approved", "overridden"],
    note: str,
) -> dict[str, Any]:
    """Construct a gold JSONL record preserving all original silver provenance fields."""
    if (gold_label == 0) != (gold_regime == "hard_negative"):
        raise ValueError(f"Inconsistent decision: label={gold_label}, regime={gold_regime}")

    clean_base = {
        key: val
        for key, val in item.items()
        if key
        not in {
            "previous_text",
            "next_text",
            "previous_tail",
            "next_head",
            "previous_line_fill_ratio",
            "next_line_indented",
            "page_has_indented_body_paragraph",
            "previous_ends_sentence",
            "previous_ends_stop",
            "geometry_ok",
            "baseline_joined",
            "disagreements",
            "review_tier",
        }
    }
    return {
        **clean_base,
        "label": gold_label,
        "regime": gold_regime,
        "silver_label": int(item["label"]),
        "silver_regime": str(item["regime"]),
        "silver_rationale": str(item["rationale"]),
        "review_status": review_status,
        "review_tier": int(item["review_tier"]),
        "review_note": note,
        "reviewed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def _persist_reviewed_map(output_path: Path, reviewed_by_idx: dict[int, dict[str, Any]]) -> None:
    """Write reviewed gold records sorted deterministically by case_index."""
    ordered = [reviewed_by_idx[idx] for idx in sorted(reviewed_by_idx)]
    _atomic_write_jsonl(output_path, ordered)


def export_merged_gold(
    items: list[dict[str, Any]],
    reviewed_by_idx: dict[int, dict[str, Any]],
    export_path: Path,
) -> int:
    """Write a full dataset combining manually reviewed records with unreviewed silver rows."""
    merged: list[dict[str, Any]] = []
    for item in sorted(items, key=lambda r: int(r["case_index"])):
        idx = int(item["case_index"])
        if idx in reviewed_by_idx:
            merged.append(reviewed_by_idx[idx])
        else:
            rec = _build_reviewed_record(
                item,
                gold_label=int(item["label"]),
                gold_regime=str(item["regime"]),
                review_status="approved",
                note="",
            )
            rec["review_status"] = "silver_unreviewed"
            rec["reviewed_at"] = None
            merged.append(rec)
    _atomic_write_jsonl(export_path, merged)
    return len(merged)


def compute_stats(items: list[dict[str, Any]], reviewed_by_idx: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """Compute progress, tier breakdown, and human-vs-silver agreement statistics."""
    tier_totals = Counter(int(item["review_tier"]) for item in items)
    tier_reviewed = Counter(
        int(item["review_tier"]) for item in items if int(item["case_index"]) in reviewed_by_idx
    )

    approved = 0
    overridden = 0
    agreed = 0
    flips = Counter()
    for row in reviewed_by_idx.values():
        status = row.get("review_status")
        if status == "approved":
            approved += 1
        elif status == "overridden":
            overridden += 1
        s_label = int(row.get("silver_label", row["label"]))
        g_label = int(row["label"])
        if s_label == g_label:
            agreed += 1
        else:
            flips[f"{s_label}->{g_label}"] += 1

    reviewed_total = len(reviewed_by_idx)
    agreement_rate = (agreed / reviewed_total) if reviewed_total else None
    return {
        "total_cases": len(items),
        "reviewed_total": reviewed_total,
        "remaining_total": len(items) - reviewed_total,
        "approved_count": approved,
        "overridden_count": overridden,
        "label_agreement_rate": round(agreement_rate, 4) if agreement_rate is not None else None,
        "label_flips": dict(flips),
        "tiers": {
            tier: {
                "name": _TIER_NAMES[tier],
                "total": tier_totals[tier],
                "reviewed": tier_reviewed[tier],
                "remaining": tier_totals[tier] - tier_reviewed[tier],
            }
            for tier in (1, 2, 3)
        },
    }


def format_stats(stats: dict[str, Any]) -> str:
    """Format progress & agreement stats for terminal output."""
    lines = [
        f"Silver/Gold Review Status: {stats['reviewed_total']}/{stats['total_cases']} reviewed "
        f"({stats['remaining_total']} remaining)",
    ]
    for tier in (1, 2, 3):
        t = stats["tiers"][tier]
        lines.append(f"  - {t['name']}: {t['reviewed']}/{t['total']} reviewed ({t['remaining']} remaining)")
    if stats["reviewed_total"] > 0:
        agree_pct = stats["label_agreement_rate"] * 100.0
        lines.append(
            f"Human decisions: approved={stats['approved_count']}, overridden={stats['overridden_count']}, "
            f"label agreement={agree_pct:.1f}%, flips={stats['label_flips']}"
        )
    return "\n".join(lines)


def _apply_decision(
    item: dict[str, Any],
    *,
    gold_label: int,
    gold_regime: str,
    review_status: Literal["approved", "overridden"],
    note: str,
    blind: bool,
    output_path: Path,
    reviewed_by_idx: dict[int, dict[str, Any]],
    counts: dict[str, int],
) -> str:
    """Persist one review decision atomically and return a formatted confirmation string."""
    idx = int(item["case_index"])
    silver_label = int(item["label"])
    silver_regime = str(item["regime"])
    record = _build_reviewed_record(
        item,
        gold_label=gold_label,
        gold_regime=gold_regime,
        review_status=review_status,
        note=note,
    )
    reviewed_by_idx[idx] = record
    _persist_reviewed_map(output_path, reviewed_by_idx)
    counts["session_saved"] += 1
    counts[review_status] += 1

    if blind:
        match_str = "AGREED" if gold_label == silver_label else "FLIPPED"
        return (
            f"Saved #{idx}: label={gold_label} ({gold_regime}) | "
            f"Silver was {silver_label} ({silver_regime}) -> {match_str}"
        )
    return f"Saved #{idx}: label={gold_label} ({gold_regime}) [{review_status}]"


def _print_session_summary(
    counts: dict[str, int],
    output_path: Path,
    output_fn: Callable[[str], None],
) -> None:
    """Print saved counts and follow-up benchmark commands after a session exits."""
    output_fn(
        f"\nSession saved: {counts['session_saved']} "
        f"(approved={counts['approved']}, overridden={counts['overridden']}, skipped={counts['skipped']}) -> {output_path}"
    )
    merged_out = output_path.with_name("gold_merged_54.jsonl")
    output_fn(
        "Re-benchmark anytime with:\n"
        f"  .venv\\Scripts\\python.exe tools\\review_silver_dataset.py --export-merged {merged_out}\n"
        "  .venv\\Scripts\\python.exe tools\\benchmark_paragraph_linking.py evaluate "
        f"--gold {merged_out} "
        "--policies baseline hybrid sat-onnx sat-onnx-only --local-files-only"
    )


def _normalize_gui_key(key: str) -> str:
    """Normalize Tk keysyms and key strings to canonical review commands."""
    norm = key.strip().lower()
    aliases = {
        "": "enter",
        "return": "enter",
        "kp_enter": "enter",
        "escape": "esc",
        "kp_0": "0",
        "kp_1": "1",
        "kp_2": "2",
    }
    return aliases.get(norm, norm)


class GuiReviewState:
    """Pure-Python state machine powering the full-screen GUI review window."""

    def __init__(
        self,
        *,
        items: list[dict[str, Any]],
        queue: list[dict[str, Any]],
        reviewed_by_idx: dict[int, dict[str, Any]],
        output_path: Path,
        blind: bool = False,
        pos: int = 0,
    ) -> None:
        self.items = items
        self.queue = queue
        self.reviewed_by_idx = reviewed_by_idx
        self.output_path = output_path
        self.blind = blind
        self.pos = pos
        self.counts: dict[str, int] = {"session_saved": 0, "approved": 0, "overridden": 0, "skipped": 0}
        self.view_mode: Literal["full_page", "seam_crop"] = "full_page"
        self.show_text = False
        self.awaiting_flip_regime = False
        self.note_buffer: dict[int, str] = {}
        self.status_message = ""
        self.finished = False

    def current_item(self) -> dict[str, Any] | None:
        """Return the active item in the queue, or None once finished."""
        if 0 <= self.pos < len(self.queue):
            return self.queue[self.pos]
        return None

    def current_note(self) -> str:
        """Return any buffered or persisted note for the active case."""
        item = self.current_item()
        if item is None:
            return ""
        idx = int(item["case_index"])
        if idx in self.note_buffer:
            return self.note_buffer[idx]
        existing = self.reviewed_by_idx.get(idx)
        return str((existing or {}).get("review_note", ""))

    def set_note(self, text: str) -> None:
        """Save an updated note for the active case."""
        item = self.current_item()
        if item is None:
            return
        idx = int(item["case_index"])
        self.note_buffer[idx] = text.strip()
        self.status_message = f"Updated note for case #{idx}."

    def _advance_after_save(self) -> Literal["redraw", "quit"]:
        self.pos += 1
        if self.pos >= len(self.queue):
            self.finished = True
            return "quit"
        return "redraw"

    def handle_key(self, raw_key: str) -> Literal["redraw", "edit_note", "quit"]:
        """Process one normalized keypress and return the UI action to perform."""
        item = self.current_item()
        if item is None:
            self.finished = True
            return "quit"

        key = _normalize_gui_key(raw_key)
        idx = int(item["case_index"])
        silver_label = int(item["label"])
        silver_regime = str(item["regime"])

        if self.awaiting_flip_regime:
            if key == "esc":
                self.awaiting_flip_regime = False
                self.status_message = "Flip cancelled."
                return "redraw"
            if key in ("enter", "1"):
                self.awaiting_flip_regime = False
                self.status_message = _apply_decision(
                    item,
                    gold_label=1,
                    gold_regime="mid_sentence",
                    review_status="overridden",
                    note=self.current_note(),
                    blind=self.blind,
                    output_path=self.output_path,
                    reviewed_by_idx=self.reviewed_by_idx,
                    counts=self.counts,
                )
                return self._advance_after_save()
            if key == "2":
                self.awaiting_flip_regime = False
                self.status_message = _apply_decision(
                    item,
                    gold_label=1,
                    gold_regime="inter_sentence_same_para",
                    review_status="overridden",
                    note=self.current_note(),
                    blind=self.blind,
                    output_path=self.output_path,
                    reviewed_by_idx=self.reviewed_by_idx,
                    counts=self.counts,
                )
                return self._advance_after_save()
            self.status_message = "Flip 0->1: press [1]/[Enter]=mid_sentence, [2]=inter_sentence_same_para, or [Esc]=cancel."
            return "redraw"

        if key in ("q", "esc"):
            self.finished = True
            return "quit"
        if key == "v":
            self.view_mode = "seam_crop"
            self.status_message = "View: seam_crop."
            return "redraw"
        if key == "f":
            self.view_mode = "full_page"
            self.status_message = "View: full_page."
            return "redraw"
        if key == "t":
            self.show_text = not self.show_text
            self.status_message = f"Text panel: {'ON' if self.show_text else 'OFF'}."
            return "redraw"
        if key == "c":
            return "edit_note"
        if key == "s":
            self.counts["skipped"] += 1
            self.status_message = f"Skipped case #{idx}."
            return self._advance_after_save()
        if key == "b":
            if self.pos > 0:
                self.pos -= 1
                self.status_message = f"Stepped back to case #{self.queue[self.pos]['case_index']}."
            else:
                self.status_message = "Already at the first case in this session."
            return "redraw"

        gold_label: int
        gold_regime: str
        review_status: Literal["approved", "overridden"]

        if key in ("enter", "y", "a"):
            if self.blind:
                self.status_message = "Blind mode active: blank Enter is disabled. Press [1], [2], or [0]."
                return "redraw"
            gold_label = silver_label
            gold_regime = silver_regime
            review_status = "approved"
        elif key in ("x", "n"):
            if self.blind:
                self.status_message = "Blind mode active: press [1], [2], or [0]."
                return "redraw"
            if silver_label == 1:
                gold_label = 0
                gold_regime = "hard_negative"
                review_status = "overridden"
            else:
                self.awaiting_flip_regime = True
                self.status_message = (
                    "Flip 0->1: press [1] or [Enter] for mid_sentence, [2] for inter_sentence_same_para, [Esc] to cancel."
                )
                return "redraw"
        elif key == "1":
            gold_label = 1
            gold_regime = "mid_sentence"
            review_status = "approved" if (silver_label == 1 and silver_regime == gold_regime) else "overridden"
        elif key == "2":
            gold_label = 1
            gold_regime = "inter_sentence_same_para"
            review_status = "approved" if (silver_label == 1 and silver_regime == gold_regime) else "overridden"
        elif key == "0":
            gold_label = 0
            gold_regime = "hard_negative"
            review_status = "approved" if (silver_label == 0 and silver_regime == gold_regime) else "overridden"
        else:
            self.status_message = f"Unknown key: {key!r}"
            return "redraw"

        self.status_message = _apply_decision(
            item,
            gold_label=gold_label,
            gold_regime=gold_regime,
            review_status=review_status,
            note=self.current_note(),
            blind=self.blind,
            output_path=self.output_path,
            reviewed_by_idx=self.reviewed_by_idx,
            counts=self.counts,
        )
        return self._advance_after_save()


def format_gui_panel_lines(state: GuiReviewState) -> dict[str, Any]:
    """Build structured header and bottom-bar text matching the TUI card."""
    item = state.current_item()
    if item is None:
        return {
            "tier": 3,
            "header_primary": "",
            "header_meta": "",
            "disagreements": "",
            "prev_review": "",
            "silver_line": "",
            "silver_label": None,
            "rationale_line": "",
            "note_line": "",
            "text_block": "",
            "status_line": f"Status:     {state.status_message}" if state.status_message else "",
            "controls_line": "",
        }

    idx = int(item["case_index"])
    tier = int(item["review_tier"])
    boundary_label = str(item["boundary"]).upper()
    view_tag = "FULL PAGE" if state.view_mode == "full_page" else "SEAM CROP"
    header_primary = (
        f"Queue [{state.pos + 1}/{len(state.queue)}]  "
        f"Reviewed [{len(state.reviewed_by_idx)}/{len(state.items)}]  "
        f"{_TIER_NAMES[tier]}  case #{idx}  |  VIEW: {view_tag}"
    )
    header_meta = (
        f"PDF: {item['slug']}  |  {item['candidate']} -> {item['key']}  |  "
        f"{boundary_label} (gap={item['page_gap']}, mode={item['mode']})  |  "
        f"fill={item['previous_line_fill_ratio']:.2f}  next_indent={item['next_line_indented']}  "
        f"page_indent={item['page_has_indented_body_paragraph']}  geom_ok={item['geometry_ok']}"
    )

    disagreements = item.get("disagreements") or {}
    disagree_str = f"Disagrees with: {_format_disagreements(disagreements)}" if (disagreements and not state.blind) else ""

    existing = state.reviewed_by_idx.get(idx)
    prev_review = (
        f"Previous review ({existing.get('review_status', 'reviewed')}): label={existing['label']} ({existing['regime']})"
        if existing is not None
        else ""
    )

    silver_label = int(item["label"])
    if state.blind:
        silver_line = "[BLIND MODE] Silver decision hidden. Choose [1], [2], or [0]."
        display_silver_label: int | None = None
        rationale_line = ""
    else:
        badge_text = "LINK (1)" if silver_label == 1 else "SEPARATE (0)"
        silver_line = f"LLM Silver: {badge_text} · {item['regime']}  (confidence={item['confidence']})"
        display_silver_label = silver_label
        rationale_line = f"Rationale:  {item['rationale']}"

    note = state.current_note()
    note_line = f"Note:       {note}" if note else ""
    text_block = (
        f"[PREV] {_truncate_prev(item['previous_text'])}\n"
        f"--- {boundary_label} ---\n"
        f"[NEXT] {_truncate_next(item['next_text'])}"
        if state.show_text
        else ""
    )
    status_line = f"Status:     {state.status_message}" if state.status_message else ""

    if state.blind:
        controls_line = (
            "[1]=Link(mid)  [2]=Link(inter-sent)  [0]=Separate  "
            "[f]=Full page  [v]=Crop  [t]=Text  [c]=Note  [s]=Skip  [b]=Back  [q/Esc]=Quit"
        )
    else:
        controls_line = (
            "[Enter]=Approve  [x]=Flip  [1]=Link(mid)  [2]=Link(inter-sent)  [0]=Separate  "
            "[f]=Full page  [v]=Crop  [t]=Text  [c]=Note  [s]=Skip  [b]=Back  [q/Esc]=Quit"
        )

    return {
        "tier": tier,
        "header_primary": header_primary,
        "header_meta": header_meta,
        "disagreements": disagree_str,
        "prev_review": prev_review,
        "silver_line": silver_line,
        "silver_label": display_silver_label,
        "rationale_line": rationale_line,
        "note_line": note_line,
        "text_block": text_block,
        "status_line": status_line,
        "controls_line": controls_line,
    }


def _default_raw_write(seq: str) -> None:
    """Write a raw VT100 control sequence to stdout and flush immediately."""
    sys.stdout.write(seq)
    sys.stdout.flush()


def _sync_tui_card(
    item: dict[str, Any],
    *,
    position: int,
    total_queue: int,
    reviewed_count: int,
    total_all: int,
    existing: dict[str, Any] | None,
    blind: bool,
    full_text: bool,
    pending_note: str | None,
    status_message: str,
    use_color: bool,
    fullscreen: bool,
    write_raw: Callable[[str], None],
    output_fn: Callable[[str], None],
) -> None:
    """Render one TUI card cleanly (clearing screen first when fullscreen=True)."""
    if fullscreen:
        write_raw(_CLEAR_AND_HOME)
    output_fn(
        format_case_view(
            item,
            position=position,
            total_queue=total_queue,
            reviewed_count=reviewed_count,
            total_all=total_all,
            existing_review=existing,
            blind=blind,
            full_text=full_text,
            pending_note=pending_note,
            status_message=status_message,
            use_color=use_color,
        )
    )


def run_gui_review_session(
    items: list[dict[str, Any]],
    *,
    output_path: Path,
    reviewed_by_idx: dict[int, dict[str, Any]],
    tier_filter: TierFilter = "all",
    order: OrderMode = "priority",
    blind: bool = False,
    re_review: bool = False,
    limit: int | None = None,
    indices: list[int] | None = None,
    use_color: bool = True,
    fullscreen: bool = False,
    candidates_path: Path = Path("benchmark/work/review/benchpdf-hybrid/candidates_54.jsonl"),
    capture_summary_path: Path = Path("benchmark/work/review/benchpdf-hybrid/capture_summary.json"),
    pdf_dir: Path = Path("benchmark/work/review/benchpdf"),
    full_page_dir: Path = Path("benchmark/work/review/benchpdf-hybrid/review_full_pages"),
    output_fn: Callable[[str], None] = print,
    render_full_page_fn: Callable[[int], str] | None = None,
    raw_write_fn: Callable[[str], None] | None = None,
) -> dict[str, int]:
    """Open TUI and launch a persistent full-screen Tkinter review window."""
    queue = build_review_queue(
        items,
        reviewed_by_idx=reviewed_by_idx,
        tier_filter=tier_filter,
        order=order,
        re_review=re_review,
        limit=limit,
        indices=indices,
    )
    if not queue:
        output_fn("No cases match the selected tier/filter (everything requested is already reviewed).")
        return {"session_saved": 0, "approved": 0, "overridden": 0, "skipped": 0}

    if render_full_page_fn is None:
        def render_full_page_fn(case_index: int) -> str:
            return _render_full_page_on_demand(
                case_index,
                candidates_path=candidates_path,
                capture_summary_path=capture_summary_path,
                pdf_dir=pdf_dir,
                full_page_dir=full_page_dir,
            )

    try:
        import tkinter as tk
        from PIL import Image, ImageTk
    except ImportError:
        output_fn("Tkinter / PIL.ImageTk unavailable; falling back to text-based review.")
        return run_review_session(
            items,
            output_path=output_path,
            reviewed_by_idx=reviewed_by_idx,
            tier_filter=tier_filter,
            order=order,
            blind=blind,
            re_review=re_review,
            limit=limit,
            indices=indices,
            use_color=use_color,
            fullscreen=fullscreen,
            candidates_path=candidates_path,
            capture_summary_path=capture_summary_path,
            pdf_dir=pdf_dir,
            full_page_dir=full_page_dir,
            output_fn=output_fn,
            render_full_page_fn=render_full_page_fn,
            raw_write_fn=raw_write_fn,
        )

    _enable_windows_dpi_awareness()
    try:
        root = tk.Tk()
    except tk.TclError:
        output_fn("GUI display unavailable; falling back to text-based review.")
        return run_review_session(
            items,
            output_path=output_path,
            reviewed_by_idx=reviewed_by_idx,
            tier_filter=tier_filter,
            order=order,
            blind=blind,
            re_review=re_review,
            limit=limit,
            indices=indices,
            use_color=use_color,
            fullscreen=fullscreen,
            candidates_path=candidates_path,
            capture_summary_path=capture_summary_path,
            pdf_dir=pdf_dir,
            full_page_dir=full_page_dir,
            output_fn=output_fn,
            render_full_page_fn=render_full_page_fn,
            raw_write_fn=raw_write_fn,
        )

    write_raw = raw_write_fn if raw_write_fn is not None else _default_raw_write
    state = GuiReviewState(
        items=items,
        queue=queue,
        reviewed_by_idx=reviewed_by_idx,
        output_path=output_path,
        blind=blind,
    )
    entered_alt_screen = False
    editing_note = False

    bg_canvas = "#111827"
    bg_panel = "#1F2937"
    fg_main = "#F9FAFB"
    fg_muted = "#9CA3AF"
    wrap_px = max(640, int(root.winfo_screenwidth()) - 48)

    root.configure(background=bg_canvas)
    root.title("Silver/Gold Paragraph Linking Review")
    root.attributes("-fullscreen", True)
    root.attributes("-topmost", True)

    top_frame = tk.Frame(root, background=bg_panel, padx=16, pady=8)
    top_frame.pack(side="top", fill="x")

    header_primary_lbl = tk.Label(
        top_frame, text="", fg=fg_main, bg=bg_panel, font=("Segoe UI", 11, "bold"), anchor="w", justify="left"
    )
    header_primary_lbl.pack(fill="x")
    header_meta_lbl = tk.Label(
        top_frame,
        text="",
        fg=fg_muted,
        bg=bg_panel,
        font=("Consolas", 10),
        anchor="w",
        justify="left",
        wraplength=wrap_px,
    )
    header_meta_lbl.pack(fill="x")
    disagree_lbl = tk.Label(
        top_frame, text="", fg="#F87171", bg=bg_panel, font=("Segoe UI", 10, "bold"), anchor="w", wraplength=wrap_px
    )
    prev_review_lbl = tk.Label(
        top_frame, text="", fg="#FBBF24", bg=bg_panel, font=("Segoe UI", 10), anchor="w", wraplength=wrap_px
    )

    bottom_frame = tk.Frame(root, background=bg_panel, padx=16, pady=10)
    bottom_frame.pack(side="bottom", fill="x")

    text_panel_lbl = tk.Label(
        bottom_frame,
        text="",
        fg="#E5E7EB",
        bg="#111827",
        font=("Consolas", 9),
        anchor="w",
        justify="left",
        padx=10,
        pady=6,
        wraplength=wrap_px,
    )
    silver_lbl = tk.Label(
        bottom_frame, text="", fg=fg_main, bg=bg_panel, font=("Segoe UI", 12, "bold"), anchor="w", justify="left"
    )
    silver_lbl.pack(fill="x")
    rationale_lbl = tk.Label(
        bottom_frame,
        text="",
        fg="#E5E7EB",
        bg=bg_panel,
        font=("Segoe UI", 11),
        anchor="w",
        justify="left",
        wraplength=wrap_px,
    )
    note_lbl = tk.Label(
        bottom_frame,
        text="",
        fg="#FDE68A",
        bg=bg_panel,
        font=("Segoe UI", 10),
        anchor="w",
        justify="left",
        wraplength=wrap_px,
    )
    status_lbl = tk.Label(
        bottom_frame,
        text="",
        fg="#22D3EE",
        bg=bg_panel,
        font=("Segoe UI", 10, "bold"),
        anchor="w",
        justify="left",
        wraplength=wrap_px,
    )

    note_var = tk.StringVar(value="")
    note_edit_frame = tk.Frame(bottom_frame, background=bg_panel)
    tk.Label(note_edit_frame, text="Note:", fg="#FDE68A", bg=bg_panel, font=("Segoe UI", 10, "bold")).pack(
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
    tk.Label(
        note_edit_frame, text="[Enter]=Save  [Esc]=Cancel", fg=fg_muted, bg=bg_panel, font=("Segoe UI", 9)
    ).pack(side="left", padx=(8, 0))

    controls_lbl = tk.Label(
        bottom_frame,
        text="",
        fg=fg_muted,
        bg=bg_panel,
        font=("Consolas", 10),
        anchor="w",
        justify="left",
        pady=4,
    )
    controls_lbl.pack(side="bottom", fill="x")

    center_frame = tk.Frame(root, background=bg_canvas)
    center_frame.pack(expand=True, fill="both")
    img_label = tk.Label(center_frame, background=bg_canvas, borderwidth=0, highlightthickness=0)
    img_label.pack(expand=True, fill="both")

    def _toggle_pack(widget: Any, show: bool, **pack_kwargs: Any) -> None:
        if show:
            if not widget.winfo_ismapped():
                widget.pack(**pack_kwargs)
        elif widget.winfo_ismapped():
            widget.pack_forget()

    def _redraw() -> None:
        item = state.current_item()
        if item is None:
            return
        idx = int(item["case_index"])
        existing = state.reviewed_by_idx.get(idx)
        _sync_tui_card(
            item,
            position=state.pos + 1,
            total_queue=len(state.queue),
            reviewed_count=len(state.reviewed_by_idx),
            total_all=len(state.items),
            existing=existing,
            blind=state.blind,
            full_text=state.show_text,
            pending_note=state.note_buffer.get(idx),
            status_message=state.status_message,
            use_color=use_color,
            fullscreen=fullscreen,
            write_raw=write_raw,
            output_fn=output_fn,
        )

        panel = format_gui_panel_lines(state)
        tier_colors = {1: "#F87171", 2: "#FBBF24", 3: "#34D399"}
        header_primary_lbl.config(text=panel["header_primary"], fg=tier_colors.get(panel["tier"], fg_main))
        header_meta_lbl.config(text=panel["header_meta"])
        disagree_lbl.config(text=panel["disagreements"])
        _toggle_pack(disagree_lbl, bool(panel["disagreements"]), fill="x")
        prev_review_lbl.config(text=panel["prev_review"])
        _toggle_pack(prev_review_lbl, bool(panel["prev_review"]), fill="x")

        text_panel_lbl.config(text=panel["text_block"])
        _toggle_pack(text_panel_lbl, bool(panel["text_block"]), fill="x", pady=(0, 6), before=silver_lbl)

        silver_fg = fg_main
        if panel["silver_label"] == 1:
            silver_fg = "#34D399"
        elif panel["silver_label"] == 0:
            silver_fg = "#F87171"
        elif state.blind:
            silver_fg = "#FBBF24"
        silver_lbl.config(text=panel["silver_line"], fg=silver_fg)

        rationale_lbl.config(text=panel["rationale_line"])
        _toggle_pack(rationale_lbl, bool(panel["rationale_line"]), fill="x", pady=(2, 0))
        note_lbl.config(text=panel["note_line"])
        _toggle_pack(note_lbl, bool(panel["note_line"]), fill="x", pady=(2, 0))
        status_lbl.config(text=panel["status_line"])
        _toggle_pack(status_lbl, bool(panel["status_line"]), fill="x", pady=(4, 0))
        controls_lbl.config(text=panel["controls_line"])

        # Resolve image path cleanly, showing temporary rendering feedback for uncached full_page
        image_path = str(item.get("image_path") or "")
        if state.view_mode == "full_page":
            cached_full = (full_page_dir / f"case_{idx:04d}_full_page.png").resolve()
            if not cached_full.is_file() and not status_lbl.winfo_ismapped():
                status_lbl.config(text=f"Status:     Rendering full_page PNG for case #{idx}...")
                status_lbl.pack(fill="x", pady=(4, 0))
            root.update_idletasks()
            try:
                image_path = render_full_page_fn(idx)
            except Exception as exc:
                state.status_message = f"Full-page render failed ({exc}); showing seam_crop."
                status_lbl.config(text=f"Status:     {state.status_message}")
                _toggle_pack(status_lbl, True, fill="x", pady=(4, 0))

        root.update_idletasks()
        screen_w = max(320, int(root.winfo_screenwidth()))
        screen_h = max(240, int(root.winfo_screenheight()))
        avail_h = max(160, screen_h - top_frame.winfo_reqheight() - bottom_frame.winfo_reqheight() - 16)

        if image_path and Path(image_path).is_file():
            with Image.open(image_path) as pil_img:
                rgb_img = pil_img.convert("RGB")
                target_w, target_h = _fit_image_dimensions(rgb_img.width, rgb_img.height, screen_w - 16, avail_h)
                if (target_w, target_h) != rgb_img.size:
                    rgb_img = rgb_img.resize((target_w, target_h), Image.Resampling.LANCZOS)
                photo = ImageTk.PhotoImage(rgb_img)
            img_label.config(image=photo, text="")
            img_label.image = photo  # type: ignore[attr-defined]
        else:
            img_label.config(image="", text=f"Missing image: {image_path}", fg="#F87171", font=("Segoe UI", 12, "bold"))
            img_label.image = None  # type: ignore[attr-defined]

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

    def _on_key(event: Any) -> None:
        nonlocal editing_note
        if editing_note:
            return
        keysym = str(getattr(event, "keysym", "") or "")
        if keysym.lower() in _MODIFIER_KEYSYMS:
            return
        action = state.handle_key(keysym)
        if action == "quit":
            root.destroy()
            return
        if action == "edit_note":
            editing_note = True
            note_var.set(state.current_note())
            _toggle_pack(note_edit_frame, True, fill="x", pady=(4, 0), before=controls_lbl)
            note_entry.focus_set()
            note_entry.icursor("end")
            return
        _redraw()

    root.bind("<KeyPress>", _on_key)
    root.protocol("WM_DELETE_WINDOW", root.destroy)

    try:
        if fullscreen:
            _enable_windows_vt_mode()
            write_raw(_ALT_SCREEN_ENTER)
            entered_alt_screen = True

        _redraw()
        root.lift()
        root.focus_force()
        root.after(20, root.focus_force)
        root.mainloop()
    except KeyboardInterrupt:
        pass
    finally:
        if entered_alt_screen:
            write_raw(_ALT_SCREEN_EXIT)

    _print_session_summary(state.counts, output_path, output_fn)
    return state.counts


def run_review_session(
    items: list[dict[str, Any]],
    *,
    output_path: Path,
    reviewed_by_idx: dict[int, dict[str, Any]],
    tier_filter: TierFilter = "all",
    order: OrderMode = "priority",
    blind: bool = False,
    re_review: bool = False,
    limit: int | None = None,
    indices: list[int] | None = None,
    use_color: bool = True,
    fullscreen: bool = False,
    candidates_path: Path = Path("benchmark/work/review/benchpdf-hybrid/candidates_54.jsonl"),
    capture_summary_path: Path = Path("benchmark/work/review/benchpdf-hybrid/capture_summary.json"),
    pdf_dir: Path = Path("benchmark/work/review/benchpdf"),
    full_page_dir: Path = Path("benchmark/work/review/benchpdf-hybrid/review_full_pages"),
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
    open_image_fn: Callable[[str], None] = _open_image_tk_fullscreen,
    render_full_page_fn: Callable[[int], str] | None = None,
    raw_write_fn: Callable[[str], None] | None = None,
) -> dict[str, int]:
    """Run an interactive keyboard-driven review session over queued cases."""
    queue = build_review_queue(
        items,
        reviewed_by_idx=reviewed_by_idx,
        tier_filter=tier_filter,
        order=order,
        re_review=re_review,
        limit=limit,
        indices=indices,
    )
    if not queue:
        output_fn("No cases match the selected tier/filter (everything requested is already reviewed).")
        return {"session_saved": 0, "approved": 0, "overridden": 0, "skipped": 0}

    if render_full_page_fn is None:
        def render_full_page_fn(case_index: int) -> str:
            return _render_full_page_on_demand(
                case_index,
                candidates_path=candidates_path,
                capture_summary_path=capture_summary_path,
                pdf_dir=pdf_dir,
                full_page_dir=full_page_dir,
            )

    write_raw = raw_write_fn if raw_write_fn is not None else _default_raw_write
    counts = {"session_saved": 0, "approved": 0, "overridden": 0, "skipped": 0}
    full_text = False
    pos = 0
    note_buffer: dict[int, str] = {}
    status_message = ""
    entered_alt_screen = False

    try:
        if fullscreen:
            _enable_windows_vt_mode()
            write_raw(_ALT_SCREEN_ENTER)
            entered_alt_screen = True

        while pos < len(queue):
            item = queue[pos]
            idx = int(item["case_index"])
            existing = reviewed_by_idx.get(idx)
            if fullscreen:
                write_raw(_CLEAR_AND_HOME)
            output_fn(
                format_case_view(
                    item,
                    position=pos + 1,
                    total_queue=len(queue),
                    reviewed_count=len(reviewed_by_idx),
                    total_all=len(items),
                    existing_review=existing,
                    blind=blind,
                    full_text=full_text,
                    pending_note=note_buffer.get(idx),
                    status_message=status_message,
                    use_color=use_color,
                )
            )
            status_message = ""

            try:
                raw_cmd = input_fn("Decision> ")
            except EOFError:
                break
            cmd = raw_cmd.strip().lower()

            if cmd == "q":
                break
            if cmd == "t":
                full_text = not full_text
                status_message = f"Text view: {'FULL' if full_text else 'COMPACT'}."
                continue
            if cmd == "b":
                if pos > 0:
                    pos -= 1
                    status_message = f"Stepped back to case #{queue[pos]['case_index']}."
                else:
                    status_message = "Already at the first case in this session."
                continue
            if cmd == "s":
                counts["skipped"] += 1
                pos += 1
                status_message = f"Skipped case #{idx}."
                continue
            if cmd == "c":
                try:
                    note_buffer[idx] = input_fn("Note> ").strip()
                    status_message = f"Updated note for case #{idx}."
                except EOFError:
                    break
                continue
            if cmd == "v":
                img_path = item.get("image_path")
                if not img_path:
                    status_message = "No seam_crop image recorded for this case."
                else:
                    try:
                        open_image_fn(str(img_path))
                        status_message = f"Opened seam_crop PNG: {Path(str(img_path)).name}"
                    except Exception as exc:
                        status_message = f"Unable to open image: {exc}"
                continue
            if cmd == "f":
                try:
                    full_path = render_full_page_fn(idx)
                    open_image_fn(full_path)
                    status_message = f"Opened full_page render: {Path(full_path).name}"
                except Exception as exc:
                    status_message = f"Unable to render/open full_page PNG: {exc}"
                continue

            silver_label = int(item["label"])
            silver_regime = str(item["regime"])
            gold_label: int | None = None
            gold_regime: str | None = None
            review_status: Literal["approved", "overridden"] = "approved"

            if cmd in ("", "y", "a"):
                if blind:
                    status_message = "Blind mode active: blank Enter is disabled. Press [1], [2], or [0]."
                    continue
                gold_label = silver_label
                gold_regime = silver_regime
                review_status = "approved"
            elif cmd in ("x", "n"):
                if blind:
                    status_message = "Blind mode active: press [1], [2], or [0]."
                    continue
                review_status = "overridden"
                if silver_label == 1:
                    gold_label = 0
                    gold_regime = "hard_negative"
                else:
                    gold_label = 1
                    try:
                        reg_cmd = input_fn(
                            "Flip 0->1 regime ([1]=mid_sentence [Enter], [2]=inter_sentence_same_para): "
                        ).strip()
                    except EOFError:
                        break
                    if reg_cmd == "2":
                        gold_regime = "inter_sentence_same_para"
                    elif reg_cmd in ("", "1"):
                        gold_regime = "mid_sentence"
                    else:
                        status_message = "Invalid regime selection; decision cancelled."
                        continue
            elif cmd == "1":
                gold_label = 1
                gold_regime = "mid_sentence"
                review_status = "approved" if (silver_label == 1 and silver_regime == gold_regime) else "overridden"
            elif cmd == "2":
                gold_label = 1
                gold_regime = "inter_sentence_same_para"
                review_status = "approved" if (silver_label == 1 and silver_regime == gold_regime) else "overridden"
            elif cmd == "0":
                gold_label = 0
                gold_regime = "hard_negative"
                review_status = "approved" if (silver_label == 0 and silver_regime == gold_regime) else "overridden"
            else:
                status_message = f"Unknown command: {cmd!r}"
                continue

            assert gold_label is not None and gold_regime is not None
            note = note_buffer.get(idx, str((existing or {}).get("review_note", "")))
            status_message = _apply_decision(
                item,
                gold_label=gold_label,
                gold_regime=gold_regime,
                review_status=review_status,
                note=note,
                blind=blind,
                output_path=output_path,
                reviewed_by_idx=reviewed_by_idx,
                counts=counts,
            )
            pos += 1
    except KeyboardInterrupt:
        pass
    finally:
        if entered_alt_screen:
            write_raw(_ALT_SCREEN_EXIT)

    _print_session_summary(counts, output_path, output_fn)
    return counts


def prepare_review_items(
    *,
    silver_path: Path,
    candidates_path: Path,
    eval_json_path: Path | None,
) -> list[dict[str, Any]]:
    """Load silver + candidates + policy errors into review-ready items."""
    silver_rows = _load_jsonl(silver_path)
    if not silver_rows:
        raise FileNotFoundError(f"Silver dataset missing or empty: {silver_path}")
    candidate_rows = _load_jsonl(candidates_path)
    if not candidate_rows:
        raise FileNotFoundError(f"Candidates dataset missing or empty: {candidates_path}")

    items = join_silver_with_candidates(silver_rows, candidate_rows)
    for item in items:
        original = Path(str(item.get("image_path") or "").replace(chr(92), "/"))
        if original.parent.name == "silver_54_crops":
            item["image_path"] = str(silver_path.parent / "silver_54_crops" / original.name)
    disagreements_by_idx = extract_policy_disagreements(eval_json_path, items)
    for item in items:
        disagreements = disagreements_by_idx.get(int(item["case_index"]), {})
        item["disagreements"] = disagreements
        item["review_tier"] = classify_tier(item, disagreements)
    return items


def _build_parser() -> argparse.ArgumentParser:
    """Construct CLI parser."""
    parser = argparse.ArgumentParser(description="Interactive terminal tool for manual review of silver_54.jsonl.")
    parser.add_argument(
        "--silver",
        type=Path,
        default=Path("benchmark/work/review/benchpdf-hybrid/silver_54.jsonl"),
        help="Input LLM silver JSONL file.",
    )
    parser.add_argument(
        "--candidates",
        type=Path,
        default=Path("benchmark/work/review/benchpdf-hybrid/candidates_54.jsonl"),
        help="Full candidates JSONL file providing complete text and layout cues.",
    )
    parser.add_argument(
        "--eval-json",
        type=Path,
        default=Path("benchmark/work/review/benchpdf-hybrid/silver_54_eval.json"),
        help="Optional policy evaluation JSON used to prioritize Tier 1 disagreements.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmark/work/review/benchpdf-hybrid/gold_54.jsonl"),
        help="Output gold JSONL file (resumable; never overwrites silver).",
    )
    parser.add_argument(
        "--capture-summary",
        type=Path,
        default=Path("benchmark/work/review/benchpdf-hybrid/capture_summary.json"),
        help="Capture summary JSON for on-demand full_page rendering.",
    )
    parser.add_argument(
        "--pdf-dir",
        type=Path,
        default=Path("benchmark/work/review/benchpdf"),
        help="Source PDF directory for on-demand full_page rendering.",
    )
    parser.add_argument(
        "--full-page-dir",
        type=Path,
        default=Path("benchmark/work/review/benchpdf-hybrid/review_full_pages"),
        help="Directory for on-demand full_page PNGs.",
    )
    parser.add_argument(
        "--tier",
        choices=("all", "1", "2", "3", "1-2"),
        default="all",
        help="Review only selected tier(s). Default: all.",
    )
    parser.add_argument(
        "--order",
        choices=("priority", "index", "reviewed"),
        default="priority",
        help="Queue ordering: priority (Tier 1 -> 2 -> 3), sequential case_index, or reviewed timestamp.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optionally cap the queue to the first N cases.",
    )
    parser.add_argument(
        "--indices",
        type=str,
        default="",
        help="Optional comma-separated case_index list (preserves order and includes already-reviewed cases).",
    )
    parser.add_argument(
        "--blind",
        action="store_true",
        help="Hide silver label, rationale, and policy disagreements until after deciding.",
    )
    parser.add_argument(
        "--re-review",
        action="store_true",
        help="Include cases already saved in --output.",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Print tier breakdown and review progress, then exit.",
    )
    parser.add_argument(
        "--export-merged",
        type=Path,
        default=None,
        help="Export a complete dataset merging --output reviews with unreviewed --silver rows, then exit.",
    )
    parser.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI colors in terminal output.",
    )
    parser.add_argument(
        "--no-clear",
        action="store_true",
        help="Disable alternate-screen full-screen refresh mode.",
    )
    parser.add_argument(
        "--external-viewer",
        action="store_true",
        help="Open images with the OS default viewer instead of the built-in full-screen Python popup.",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Open TUI and launch a persistent full-screen GUI window with image + descriptions.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = _build_parser().parse_args(argv)
    items = prepare_review_items(
        silver_path=args.silver,
        candidates_path=args.candidates,
        eval_json_path=args.eval_json,
    )
    reviewed_rows = _load_jsonl(args.output)
    reviewed_by_idx: dict[int, dict[str, Any]] = {int(row["case_index"]): row for row in reviewed_rows}

    if args.stats:
        print(format_stats(compute_stats(items, reviewed_by_idx)))
        return 0

    if args.export_merged is not None:
        total = export_merged_gold(items, reviewed_by_idx, args.export_merged)
        print(f"Exported {total} merged rows ({len(reviewed_by_idx)} human-reviewed) -> {args.export_merged}")
        return 0

    is_tty = sys.stdout.isatty()
    use_color = (not args.no_color) and is_tty
    fullscreen = (not args.no_clear) and is_tty
    indices = _parse_indices_arg(args.indices)

    if args.gui:
        run_gui_review_session(
            items,
            output_path=args.output,
            reviewed_by_idx=reviewed_by_idx,
            tier_filter=args.tier,
            order=args.order,
            blind=args.blind,
            re_review=args.re_review,
            limit=args.limit,
            indices=indices,
            use_color=use_color,
            fullscreen=fullscreen,
            candidates_path=args.candidates,
            capture_summary_path=args.capture_summary,
            pdf_dir=args.pdf_dir,
            full_page_dir=args.full_page_dir,
        )
        return 0

    viewer_fn = _open_image_default if args.external_viewer else _open_image_tk_fullscreen
    run_review_session(
        items,
        output_path=args.output,
        reviewed_by_idx=reviewed_by_idx,
        tier_filter=args.tier,
        order=args.order,
        blind=args.blind,
        re_review=args.re_review,
        limit=args.limit,
        indices=indices,
        use_color=use_color,
        fullscreen=fullscreen,
        candidates_path=args.candidates,
        capture_summary_path=args.capture_summary,
        pdf_dir=args.pdf_dir,
        full_page_dir=args.full_page_dir,
        open_image_fn=viewer_fn,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
