"""Unit tests for tools/review_silver_dataset.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

_TOOL_PATH = Path(__file__).resolve().parents[2] / "tools" / "review_silver_dataset.py"


def _load_tool() -> Any:
    spec = importlib.util.spec_from_file_location("_test_review_silver_dataset", _TOOL_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _sample_dataset(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    img = tmp_path / "crop.png"
    img.write_bytes(b"png")

    candidates = [
        {
            "source_file": "doc1/model.json",
            "slug": "doc1",
            "mode": "txt",
            "key": "1/1",
            "candidate": "0/9",
            "boundary": "next_page",
            "page_gap": 1,
            "previous_text": "routine prefix that wraps mid-",
            "next_text": "word on next page.",
            "previous_tail": "mid-",
            "next_head": "word",
            "previous_line_fill_ratio": 1.0,
            "next_line_indented": False,
            "page_has_indented_body_paragraph": False,
            "previous_ends_sentence": False,
            "previous_ends_stop": False,
            "geometry_ok": True,
            "baseline_joined": True,
        },
        {
            "source_file": "doc1/model.json",
            "slug": "doc1",
            "mode": "txt",
            "key": "2/1",
            "candidate": "1/9",
            "boundary": "next_page",
            "page_gap": 1,
            "previous_text": "Complete paragraph ending on a short line.",
            "next_text": "New paragraph starting cleanly.",
            "previous_tail": "short line.",
            "next_head": "New paragraph",
            "previous_line_fill_ratio": 0.42,
            "next_line_indented": True,
            "page_has_indented_body_paragraph": True,
            "previous_ends_sentence": True,
            "previous_ends_stop": True,
            "geometry_ok": False,
            "baseline_joined": False,
        },
        {
            "source_file": "doc2/model.json",
            "slug": "doc2",
            "mode": "ocr",
            "key": "3/1",
            "candidate": "2/9",
            "boundary": "next_page",
            "page_gap": 1,
            "previous_text": "We expect an improvement of approximately",
            "next_text": "1.5x over the baseline model.",
            "previous_tail": "approximately",
            "next_head": "1.5x over",
            "previous_line_fill_ratio": 0.99,
            "next_line_indented": False,
            "page_has_indented_body_paragraph": False,
            "previous_ends_sentence": False,
            "previous_ends_stop": False,
            "geometry_ok": True,
            "baseline_joined": False,
        },
        {
            "source_file": "doc3/model.json",
            "slug": "doc3",
            "mode": "txt",
            "key": "4/1",
            "candidate": "3/9",
            "boundary": "same_page_column",
            "page_gap": 0,
            "previous_text": "Full justified sentence ending at margin.",
            "next_text": "Continuation sentence in same paragraph.",
            "previous_tail": "margin.",
            "next_head": "Continuation",
            "previous_line_fill_ratio": 1.0,
            "next_line_indented": False,
            "page_has_indented_body_paragraph": True,
            "previous_ends_sentence": True,
            "previous_ends_stop": True,
            "geometry_ok": True,
            "baseline_joined": True,
        },
    ]

    silver = [
        {
            "case_index": idx,
            "source_file": c["source_file"],
            "slug": c["slug"],
            "mode": c["mode"],
            "key": c["key"],
            "candidate": c["candidate"],
            "boundary": c["boundary"],
            "page_gap": c["page_gap"],
            "render_mode": "seam_crop",
            "image_path": str(img),
            "image_width": 500,
            "image_height": 800,
            "image_bytes": 3,
            "label": label,
            "regime": regime,
            "confidence": "high",
            "rationale": f"Silver rationale for {idx}",
            "pass_name": "batched_k8",
            "batch_id": 1,
            "conversation_id": "cid-1",
            "rechecked_full_page": False,
        }
        for idx, (c, label, regime) in enumerate(
            [
                (candidates[0], 1, "mid_sentence"),
                (candidates[1], 0, "hard_negative"),
                (candidates[2], 1, "mid_sentence"),
                (candidates[3], 1, "inter_sentence_same_para"),
            ]
        )
    ]

    eval_payload = {
        "policies": {
            "baseline": {
                "errors": [
                    {
                        "case_index": 2,
                        "error": "FN",
                        "slug": "doc2",
                        "key": "3/1",
                        "candidate": "2/9",
                        "predicted": 0,
                    }
                ]
            },
            "hybrid": {"errors": []},
        }
    }

    cand_path = tmp_path / "candidates.jsonl"
    silver_path = tmp_path / "silver.jsonl"
    eval_path = tmp_path / "eval.json"
    out_path = tmp_path / "gold.jsonl"
    _write_jsonl(cand_path, candidates)
    _write_jsonl(silver_path, silver)
    eval_path.write_text(json.dumps(eval_payload), encoding="utf-8")
    return silver_path, cand_path, eval_path, out_path


def test_tier_classification_and_priority_ordering(tmp_path: Path) -> None:
    tool = _load_tool()
    silver_path, cand_path, eval_path, _ = _sample_dataset(tmp_path)
    items = tool.prepare_review_items(
        silver_path=silver_path,
        candidates_path=cand_path,
        eval_json_path=eval_path,
    )
    tiers = {r["case_index"]: r["review_tier"] for r in items}
    # Case 2 has baseline disagreement -> Tier 1
    # Case 1 (hard_negative) & Case 3 (inter_sentence_same_para) -> Tier 2
    # Case 0 (clean txt mid_sentence, no disagreement) -> Tier 3
    assert tiers == {0: 3, 1: 2, 2: 1, 3: 2}

    queue = tool.build_review_queue(items, reviewed_by_idx={}, tier_filter="all", order="priority")
    assert [r["case_index"] for r in queue] == [2, 1, 3, 0]


def test_interactive_session_approve_flip_controls_and_resume(tmp_path: Path) -> None:
    tool = _load_tool()
    silver_path, cand_path, eval_path, out_path = _sample_dataset(tmp_path)
    items = tool.prepare_review_items(
        silver_path=silver_path,
        candidates_path=cand_path,
        eval_json_path=eval_path,
    )

    opened_images: list[str] = []
    rendered_full: list[int] = []
    outputs: list[str] = []

    # Queue in priority order: [2, 1, 3, 0]
    # On case 2: v (view crop), f (full page), t (toggle full text), c (add note), "" (approve -> 1/mid_sentence)
    # On case 1 (label=0): x then "2" (flip 0 -> 1 inter_sentence_same_para)
    # On case 3: s (skip), b (back to case 3), "0" (override 1 -> 0 hard_negative)
    # On case 0: q (quit before reviewing case 0)
    commands = iter(["v", "f", "t", "c", "looks clear", "", "x", "2", "s", "b", "0", "q"])
    reviewed: dict[int, dict[str, Any]] = {}
    counts = tool.run_review_session(
        items,
        output_path=out_path,
        reviewed_by_idx=reviewed,
        order="priority",
        use_color=False,
        input_fn=lambda _: next(commands),
        output_fn=outputs.append,
        open_image_fn=opened_images.append,
        render_full_page_fn=lambda idx: (rendered_full.append(idx) or str(tmp_path / f"full_{idx}.png")),
    )

    assert counts == {"session_saved": 3, "approved": 1, "overridden": 2, "skipped": 1}
    assert rendered_full == [2]
    assert len(opened_images) == 2

    saved = {r["case_index"]: r for r in tool._load_jsonl(out_path)}
    assert set(saved) == {1, 2, 3}
    assert saved[2]["review_status"] == "approved"
    assert saved[2]["label"] == 1 and saved[2]["regime"] == "mid_sentence"
    assert saved[2]["review_note"] == "looks clear"
    assert saved[1]["review_status"] == "overridden"
    assert saved[1]["label"] == 1 and saved[1]["regime"] == "inter_sentence_same_para"
    assert saved[1]["silver_label"] == 0 and saved[1]["silver_regime"] == "hard_negative"
    assert saved[3]["review_status"] == "overridden"
    assert saved[3]["label"] == 0 and saved[3]["regime"] == "hard_negative"

    # Resume session: only unreviewed case 0 remains
    resumed_cmds = iter([""])
    counts2 = tool.run_review_session(
        items,
        output_path=out_path,
        reviewed_by_idx=saved,
        order="priority",
        use_color=False,
        input_fn=lambda _: next(resumed_cmds),
        output_fn=outputs.append,
        open_image_fn=opened_images.append,
    )
    assert counts2["session_saved"] == 1
    assert set(saved) == {0, 1, 2, 3}


def test_blind_mode_and_export_merged(tmp_path: Path) -> None:
    tool = _load_tool()
    silver_path, cand_path, eval_path, out_path = _sample_dataset(tmp_path)
    items = tool.prepare_review_items(
        silver_path=silver_path,
        candidates_path=cand_path,
        eval_json_path=eval_path,
    )

    outputs: list[str] = []
    # Try blank Enter in blind mode (must reject), then pick 0 for case 2, then quit
    cmds = iter(["", "0", "q"])
    reviewed: dict[int, dict[str, Any]] = {}
    counts = tool.run_review_session(
        items,
        output_path=out_path,
        reviewed_by_idx=reviewed,
        tier_filter="1",
        blind=True,
        use_color=False,
        input_fn=lambda _: next(cmds),
        output_fn=outputs.append,
        open_image_fn=lambda _: None,
    )
    assert counts["session_saved"] == 1
    assert counts["overridden"] == 1
    assert any("Blind mode active: blank Enter is disabled" in line for line in outputs)
    # Before deciding, silver rationale and Disagrees line must not appear in card view
    card_output = outputs[0]
    assert "Silver rationale" not in card_output
    assert "Disagrees with:" not in card_output

    merged_path = tmp_path / "merged.jsonl"
    total = tool.export_merged_gold(items, reviewed, merged_path)
    assert total == 4
    merged_rows = tool._load_jsonl(merged_path)
    assert [r["case_index"] for r in merged_rows] == [0, 1, 2, 3]
    for row in merged_rows:
        assert (row["label"] == 0) == (row["regime"] == "hard_negative")
    assert merged_rows[2]["review_status"] == "overridden"
    assert merged_rows[2]["label"] == 0
    assert merged_rows[0]["review_status"] == "silver_unreviewed"
    assert merged_rows[0]["label"] == 1


def test_fullscreen_alternate_buffer_and_inplace_refresh(tmp_path: Path) -> None:
    tool = _load_tool()
    silver_path, cand_path, eval_path, out_path = _sample_dataset(tmp_path)
    items = tool.prepare_review_items(
        silver_path=silver_path,
        candidates_path=cand_path,
        eval_json_path=eval_path,
    )

    screen_ops: list[str] = []
    outputs: list[str] = []
    cmds = iter(["v", "t", "bogus", "", "q"])
    reviewed: dict[int, dict[str, Any]] = {}
    counts = tool.run_review_session(
        items,
        output_path=out_path,
        reviewed_by_idx=reviewed,
        order="priority",
        use_color=False,
        fullscreen=True,
        input_fn=lambda _: next(cmds),
        output_fn=outputs.append,
        open_image_fn=lambda _: None,
        raw_write_fn=screen_ops.append,
    )

    assert counts["session_saved"] == 1
    assert screen_ops[0] == "\033[?1049h"
    assert screen_ops[-1] == "\033[?1049l"
    assert screen_ops.count("\033[3J\033[2J\033[H") == 5

    rendered_cards = [chunk for chunk in outputs if "Queue [" in chunk]
    assert len(rendered_cards) == 5
    assert "Opened seam_crop PNG" in rendered_cards[1]
    assert "Text view: FULL." in rendered_cards[2]
    assert "Unknown command: 'bogus'" in rendered_cards[3]
    assert "Saved #2:" in rendered_cards[4]

    # Verify KeyboardInterrupt still exits alternate buffer cleanly
    interrupt_ops: list[str] = []

    def _raise_interrupt(_prompt: str) -> str:
        raise KeyboardInterrupt

    tool.run_review_session(
        items,
        output_path=out_path,
        reviewed_by_idx=reviewed,
        use_color=False,
        fullscreen=True,
        input_fn=_raise_interrupt,
        output_fn=lambda _: None,
        raw_write_fn=interrupt_ops.append,
    )
    assert interrupt_ops[0] == "\033[?1049h"
    assert interrupt_ops[-1] == "\033[?1049l"


def test_fit_image_dimensions_preserves_aspect_and_caps_upscale() -> None:
    tool = _load_tool()
    # Wide full-page stitched PNG downscaled to fit 1896x1024 display box
    w, h = tool._fit_image_dimensions(1914, 1345, 1896, 1024)
    assert w <= 1896 and h == 1024
    assert abs((w / h) - (1914 / 1345)) < 0.01

    # Tall seam-crop PNG constrained by screen height
    w2, h2 = tool._fit_image_dimensions(568, 1162, 1896, 1024)
    assert w2 <= 1896 and h2 == 1024
    assert abs((w2 / h2) - (568 / 1162)) < 0.01

    # Small image upscaled by at most 2.0x
    assert tool._fit_image_dimensions(100, 100, 1000, 1000) == (200, 200)


def test_external_viewer_flag_parsing() -> None:
    tool = _load_tool()
    parser = tool._build_parser()
    default_args = parser.parse_args([])
    assert default_args.external_viewer is False
    assert default_args.gui is False
    ext_args = parser.parse_args(["--external-viewer", "--gui"])
    assert ext_args.external_viewer is True
    assert ext_args.gui is True


def test_gui_state_all_function_keys_and_descriptions(tmp_path: Path) -> None:
    tool = _load_tool()
    silver_path, cand_path, eval_path, out_path = _sample_dataset(tmp_path)
    items = tool.prepare_review_items(
        silver_path=silver_path,
        candidates_path=cand_path,
        eval_json_path=eval_path,
    )
    queue = tool.build_review_queue(items, reviewed_by_idx={}, tier_filter="all", order="priority")
    # Priority queue order: [2 (label=1), 1 (label=0), 3 (label=1), 0 (label=1)]
    reviewed: dict[int, dict[str, Any]] = {}
    state = tool.GuiReviewState(
        items=items,
        queue=queue,
        reviewed_by_idx=reviewed,
        output_path=out_path,
        blind=False,
    )

    # Initial state: full_page view, TUI descriptions present
    panel0 = tool.format_gui_panel_lines(state)
    assert "VIEW: FULL PAGE" in panel0["header_primary"]
    assert "LLM Silver: LINK (1) · mid_sentence  (confidence=high)" == panel0["silver_line"]
    assert "Rationale:  Silver rationale for 2" == panel0["rationale_line"]
    assert "Disagrees with: baseline=0" == panel0["disagreements"]
    assert panel0["text_block"] == ""

    # View switches (v -> seam_crop, f -> full_page), text toggle (t), note edit (c + set_note)
    assert state.handle_key("v") == "redraw"
    assert state.view_mode == "seam_crop"
    assert state.handle_key("f") == "redraw"
    assert state.view_mode == "full_page"
    assert state.handle_key("t") == "redraw"
    assert "[PREV]" in tool.format_gui_panel_lines(state)["text_block"]
    assert state.handle_key("t") == "redraw"
    assert state.show_text is False
    assert state.handle_key("c") == "edit_note"
    state.set_note("verified seam")
    assert "Note:       verified seam" == tool.format_gui_panel_lines(state)["note_line"]

    # Approve case 2 via Return -> advances to case 1, status line reflects Saved #2
    assert state.handle_key("Return") == "redraw"
    assert state.current_item()["case_index"] == 1
    assert "Status:     Saved #2: label=1 (mid_sentence) [approved]" == tool.format_gui_panel_lines(state)["status_line"]

    # Case 1 has silver label=0: test x -> Escape cancel -> x -> 2 (inter_sentence_same_para)
    assert state.handle_key("x") == "redraw"
    assert state.awaiting_flip_regime is True
    assert state.handle_key("Escape") == "redraw"
    assert state.awaiting_flip_regime is False
    assert state.current_item()["case_index"] == 1
    assert state.handle_key("x") == "redraw"
    assert state.handle_key("2") == "redraw"
    assert state.current_item()["case_index"] == 3

    # Skip case 3, step back to case 3, override directly with '0' -> advances to case 0
    assert state.handle_key("s") == "redraw"
    assert state.current_item()["case_index"] == 0
    assert state.handle_key("b") == "redraw"
    assert state.current_item()["case_index"] == 3
    assert state.handle_key("0") == "redraw"
    assert state.current_item()["case_index"] == 0

    # Quit on case 0
    assert state.handle_key("q") == "quit"
    assert state.finished is True

    saved = {r["case_index"]: r for r in tool._load_jsonl(out_path)}
    assert set(saved) == {1, 2, 3}
    assert saved[2]["review_status"] == "approved"
    assert saved[2]["review_note"] == "verified seam"
    assert saved[1]["review_status"] == "overridden"
    assert saved[1]["label"] == 1 and saved[1]["regime"] == "inter_sentence_same_para"
    assert saved[3]["review_status"] == "overridden"
    assert saved[3]["label"] == 0 and saved[3]["regime"] == "hard_negative"

    # Blind mode hides silver/disagreements and blocks Return/x
    blind_state = tool.GuiReviewState(
        items=items,
        queue=[queue[0]],
        reviewed_by_idx={},
        output_path=out_path,
        blind=True,
    )
    blind_panel = tool.format_gui_panel_lines(blind_state)
    assert "[BLIND MODE]" in blind_panel["silver_line"]
    assert blind_panel["rationale_line"] == ""
    assert blind_panel["disagreements"] == ""
    assert blind_state.handle_key("Return") == "redraw"
    assert "blank Enter is disabled" in blind_state.status_message
    assert blind_state.handle_key("1") == "quit"
    assert "AGREED" in blind_state.status_message


def test_reviewed_order_and_limit(tmp_path: Path) -> None:
    tool = _load_tool()
    silver_path, cand_path, eval_path, _ = _sample_dataset(tmp_path)
    items = tool.prepare_review_items(
        silver_path=silver_path,
        candidates_path=cand_path,
        eval_json_path=eval_path,
    )
    reviewed_by_idx = {
        3: {"case_index": 3, "reviewed_at": "2026-12-15T10:00:01+00:00"},
        0: {"case_index": 0, "reviewed_at": "2026-12-15T10:00:02+00:00"},
        1: {"case_index": 1, "reviewed_at": "2026-12-15T10:00:03+00:00"},
    }
    q = tool.build_review_queue(
        items,
        reviewed_by_idx=reviewed_by_idx,
        order="reviewed",
        re_review=True,
        limit=2,
    )
    assert [r["case_index"] for r in q] == [3, 0]

    parsed = tool._build_parser().parse_args(["--re-review", "--order", "reviewed", "--limit", "20", "--gui"])
    assert parsed.re_review is True
    assert parsed.order == "reviewed"
    assert parsed.limit == 20
    assert parsed.gui is True


def test_indices_filter_preserves_order_and_includes_reviewed(tmp_path: Path) -> None:
    tool = _load_tool()
    silver_path, cand_path, eval_path, _ = _sample_dataset(tmp_path)
    items = tool.prepare_review_items(
        silver_path=silver_path,
        candidates_path=cand_path,
        eval_json_path=eval_path,
    )
    reviewed_by_idx = {
        0: {"case_index": 0, "reviewed_at": "2026-04-12T00:00:00Z"},
        3: {"case_index": 3, "reviewed_at": "2026-04-11T00:00:00Z"},
    }

    parsed_indices = tool._parse_indices_arg("3, 0, 2, 0")
    assert parsed_indices == [3, 0, 2]

    queue = tool.build_review_queue(
        items,
        reviewed_by_idx=reviewed_by_idx,
        tier_filter="all",
        order="priority",
        re_review=False,
        indices=parsed_indices,
    )
    assert [r["case_index"] for r in queue] == [3, 0, 2]

    parsed = tool._build_parser().parse_args(["--indices", "16,58,147,217,257", "--gui"])
    assert parsed.indices == "16,58,147,217,257"
    assert parsed.gui is True
    assert tool._parse_indices_arg(parsed.indices) == [16, 58, 147, 217, 257]

    with pytest.raises(ValueError):
        tool._parse_indices_arg("16,abc")
    with pytest.raises(ValueError):
        tool.build_review_queue(items, reviewed_by_idx={}, indices=[999])
