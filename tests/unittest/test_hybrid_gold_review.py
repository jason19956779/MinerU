# Copyright (c) Opendatalab. All rights reserved.
"""Unit tests for tools/hybrid_series/review_gold_gui.py."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tools.hybrid_series.md_table_render import (
    parse_markdown_with_table,
    render_blind_ab_html,
    render_markdown_page_html,
    render_markdown_table_html,
    render_markdown_table_png,
)
from tools.hybrid_series.pdf_layer_audit import classify_layer_counts
from tools.hybrid_series.review_gold_gui import (
    GoldGuiState,
    build_pack_queue,
    compute_pack_confusion_matrix,
    compute_pack_stats,
    load_pack,
)
from tools.hybrid_series.web_review_gui import _serialize_state, create_gold_web_server


def test_mixed_questions_restrict_choices_and_validate_fields(tmp_path: Path) -> None:
    tasks = _sample_tasks(tmp_path)
    tasks[0].update(question="Which cell?", allowed_labels=[1], note_fields=["row", "column"], proposal_label=-1)
    tasks[1].update(question="Keep it?", allowed_labels=[0, 2])
    path = tmp_path / "gold.jsonl"
    state = GoldGuiState(schema=_sample_schema(), tasks=tasks, queue=tasks, gold_by_id={}, gold_path=path, blind=True)
    first = _serialize_state(state)
    assert first["schema"]["question"] == "Which cell?"
    assert set(first["schema"]["labels"]) == {"1"}
    state.handle_key("2")
    state.set_note("row | ")
    state.handle_key("1")
    assert state.pos == 0 and not path.exists()
    state.set_note("row | column")
    state.handle_key("1")
    second = _serialize_state(state)
    assert second["schema"]["question"] == "Keep it?"
    assert set(second["schema"]["labels"]) == {"0", "2"}
    assert not second["current_note"]
    state.handle_key("b")
    assert state.current_note() == "row | column"


def test_source_table_optional_fields_and_visible_numbering(tmp_path: Path) -> None:
    tasks = _sample_tasks(tmp_path)
    for i, task in enumerate(tasks):
        task.update(
            subtask="value",
            case_index=i,
            note_fields=["value", "row", "column path", "unit", "uncertainty"],
            allowed_labels=[1, 2],
            proposal_label=-1,
        )
    schema = {**_sample_schema(), "pack_id": "G12_hybrid_source_checks", "requires_note": [1]}
    (tmp_path / "schema.json").write_text(json.dumps(schema))
    (tmp_path / "tasks.jsonl").write_text("\n".join(json.dumps(t) for t in tasks))
    schema, tasks, gold = load_pack(tmp_path)
    state = GoldGuiState(schema=schema, tasks=tasks, queue=tasks, gold_by_id=gold, gold_path=tmp_path / "gold.jsonl")
    first = _serialize_state(state)
    assert first["item"]["display_number"] == 1
    assert first["item"]["required_fields"] == ["value", "row", "column path"]
    state.set_note("12.5 | | Week 2 > Mean | |")
    state.handle_key("1")
    assert state.pos == 0 and "row" in state.status_message
    state.set_note("12.5 | Morning visits | Week 2 > Mean | |")
    state.handle_key("1")
    assert _serialize_state(state)["item"]["display_number"] == 2
    assert load_pack(tmp_path)[2]["id0"]["review_note"].split("|")[-1] == ""


def _sample_schema() -> dict[str, Any]:
    return {
        "pack_id": "G01_test",
        "experiment_id": "E01",
        "title": "Test Pack",
        "question": "Preserve or suppress?",
        "default_view": "full_page",
        "default_show_text": False,
        "positive_labels": [1, 2],
        "labels": {
            "1": {"name": "preserve_content", "badge": "PRESERVE (1)", "color": "#34D399"},
            "2": {"name": "preserve_caption", "badge": "CAPTION (2)", "color": "#60A5FA"},
            "0": {"name": "suppress_auxiliary", "badge": "SUPPRESS (0)", "color": "#F87171"},
        },
    }


def _sample_tasks(tmp_path: Path) -> list[dict[str, Any]]:
    fp = tmp_path / "full.png"
    cr = tmp_path / "crop.png"
    fp.write_bytes(b"png")
    cr.write_bytes(b"png")
    return [
        {
            "case_index": 0,
            "stable_id": "id0",
            "pack_id": "G01_test",
            "split": "dev",
            "sha256": "aaa",
            "slug": "doc-a",
            "page_1based": 1,
            "item_key": "0/1",
            "review_tier": 2,
            "subtask": "ctrl",
            "proposal_label": 0,
            "proposal_rationale": "r0",
            "evidence_summary": "s0",
            "evidence_detail": "d0",
            "full_page_image_path": str(fp),
            "crop_image_path": str(cr),
        },
        {
            "case_index": 1,
            "stable_id": "id1",
            "pack_id": "G01_test",
            "split": "dev",
            "sha256": "aaa",
            "slug": "doc-a",
            "page_1based": 2,
            "item_key": "1/2",
            "review_tier": 1,
            "subtask": "shaded",
            "proposal_label": 0,
            "proposal_rationale": "r1",
            "evidence_summary": "s1",
            "evidence_detail": "d1",
            "full_page_image_path": str(fp),
            "crop_image_path": str(cr),
        },
        {
            "case_index": 2,
            "stable_id": "id2",
            "pack_id": "G01_test",
            "split": "locked_test",
            "sha256": "bbb",
            "slug": "doc-b",
            "page_1based": 3,
            "item_key": "2/3",
            "review_tier": 1,
            "subtask": "caption",
            "proposal_label": 2,
            "proposal_rationale": "r2",
            "evidence_summary": "s2",
            "evidence_detail": "d2",
            "full_page_image_path": str(fp),
            "crop_image_path": str(cr),
        },
    ]


def _write_pack(tmp_path: Path, schema: dict[str, Any], tasks: list[dict[str, Any]]) -> Path:
    pack_dir = tmp_path / "pack"
    pack_dir.mkdir()
    (pack_dir / "schema.json").write_text(json.dumps(schema), encoding="utf-8")
    (pack_dir / "tasks.jsonl").write_text("\n".join(json.dumps(t) for t in tasks) + "\n", encoding="utf-8")
    return pack_dir


def test_source_only_context_review(tmp_path: Path) -> None:
    schema = _sample_schema()
    schema.update(default_view="context", instructions="Choose the marker or body text.")
    schema["labels"].update({"5": {"name": "Dagger"}, "6": {"name": "Other"}, "7": {"name": "Body text"}})
    tasks = _sample_tasks(tmp_path)
    for t in tasks:
        t.update(proposal_label=-1, context_image_path=str(tmp_path / "context.png"))
    path = tmp_path / "gold.jsonl"
    state = GoldGuiState(schema=schema, tasks=tasks, queue=tasks, gold_by_id={}, gold_path=path, blind=True)
    data = _serialize_state(state)
    assert not data["show_text"] and data["view_mode"] == "context"
    assert data["schema"]["question"] == schema["question"]
    assert data["panel"]["proposal_line"] == schema["instructions"]
    assert data["item"]["context_image_url"] == "/api/image/context?case=0"
    assert compute_pack_stats(schema, tasks, {})["missing_images"] == len(tasks)
    for key, mode in (("v", "crop"), ("f", "full_page"), ("x", "context")):
        state.handle_key("+")
        state.handle_key(key)
        assert state.view_mode == mode and state.zoom_factor == 1.0
    state.blind = False
    state.handle_key("enter")
    assert not path.exists()
    state.handle_key("KP_5")
    state.set_note("Double dagger")
    state.handle_key("6")
    state.handle_key("7")
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [r["gold_label"] for r in records] == [5, 6, 7]
    assert records[1]["review_note"] == "Double dagger"


def test_gui_state_keybindings_and_persistence(tmp_path: Path) -> None:
    schema = _sample_schema()
    tasks = _sample_tasks(tmp_path)
    pack_dir = _write_pack(tmp_path, schema, tasks)
    gold_path = pack_dir / "gold.jsonl"
    queue = build_pack_queue(tasks, {})
    assert [t["stable_id"] for t in queue] == ["id1", "id2", "id0"]

    state = GoldGuiState(
        schema=schema,
        tasks=tasks,
        queue=queue,
        gold_by_id={},
        gold_path=gold_path,
        blind=False,
    )
    assert state.handle_key("v") == "redraw"
    assert state.view_mode == "crop"
    assert state.handle_key("f") == "redraw"
    assert state.view_mode == "full_page"
    assert state.handle_key("t") == "redraw"
    assert state.show_text is True
    assert state.handle_key("c") == "edit_note"
    state.set_note("Keep this callout box")
    assert state.handle_key("1") == "redraw"
    assert state.counts["overridden"] == 1
    assert state.current_item()["stable_id"] == "id2"

    # Back, skip, forward, approve with Enter, and quit
    assert state.handle_key("b") == "redraw"
    assert state.current_item()["stable_id"] == "id1"
    assert state.handle_key("s") == "redraw"
    assert state.counts["skipped"] == 1
    assert state.current_item()["stable_id"] == "id2"
    assert state.handle_key("enter") == "redraw"
    assert state.counts["approved"] == 1
    assert state.current_item()["stable_id"] == "id0"
    assert state.handle_key("q") == "quit"
    assert state.finished is True

    # Verify atomic resume skips already-saved items
    _, loaded_tasks, loaded_gold = load_pack(pack_dir)
    assert set(loaded_gold.keys()) == {"id1", "id2"}
    assert loaded_gold["id1"]["gold_label"] == 1
    assert loaded_gold["id1"]["review_note"] == "Keep this callout box"
    assert loaded_gold["id2"]["gold_label"] == 2
    assert loaded_gold["id2"]["review_status"] == "approved"
    remaining = build_pack_queue(loaded_tasks, loaded_gold)
    assert [t["stable_id"] for t in remaining] == ["id0"]


def test_gui_state_blind_mode_disables_enter(tmp_path: Path) -> None:
    schema = _sample_schema()
    tasks = _sample_tasks(tmp_path)
    pack_dir = _write_pack(tmp_path, schema, tasks)
    queue = build_pack_queue(tasks, {})
    state = GoldGuiState(
        schema=schema,
        tasks=tasks,
        queue=queue,
        gold_by_id={},
        gold_path=pack_dir / "gold.jsonl",
        blind=True,
    )
    assert state.handle_key("enter") == "redraw"
    assert state.counts["session_saved"] == 0
    assert "Blind mode" in state.status_message
    assert state.handle_key("0") == "redraw"
    assert state.counts["session_saved"] == 1
    assert "AGREED" not in state.status_message and "OVERRIDDEN" not in state.status_message
    assert "Proposal was" not in state.status_message
    assert state.handle_key("esc") == "quit"


def test_blind_panel_hides_metadata_and_confusion_tracks_missing_and_unscored(tmp_path: Path) -> None:
    from tools.hybrid_series.md_table_render import _latex_inner_to_html
    from tools.hybrid_series.review_gold_gui import _format_panel

    schema = _sample_schema()
    schema["labels"]["3"] = {"name": "uncertain", "badge": "UNC", "color": "#9CA3AF"}
    tasks = _sample_tasks(tmp_path)
    pack_dir = _write_pack(tmp_path, schema, tasks)
    queue = build_pack_queue(tasks, {})
    state = GoldGuiState(
        schema=schema,
        tasks=tasks,
        queue=queue,
        gold_by_id={
            "id1": {"stable_id": "id1", "gold_label": 1, "gold_label_name": "yes", "review_status": "overridden"},
        },
        gold_path=pack_dir / "gold.jsonl",
        blind=True,
    )
    panel = _format_panel(state)
    assert "Tier 1" not in panel["header_primary"]
    assert "subtask=" not in panel["header_meta"]
    assert "overridden" not in panel["prev_review"]

    gold_by_id = {
        "id0": {"stable_id": "id0", "gold_label": 3, "review_status": "approved"},  # uncertain -> unscored
        "id1": {"stable_id": "id1", "gold_label": 1, "review_status": "overridden"},  # missing prediction
        "id2": {"stable_id": "id2", "gold_label": 2, "review_status": "approved"},  # TP
    }
    ext = compute_pack_confusion_matrix(schema, tasks, gold_by_id, predictions={"id0": 0, "id2": 2})
    assert ext["missing_predictions"] == ["id1"]
    assert ext["missing_prediction_count"] == 1
    assert ext["unscored_gold_count"] == 1
    assert ext["multiclass_matrix"]["1"]["MISSING"] == 1
    assert (ext["overall"]["tp"], ext["overall"]["tn"], ext["overall"]["fp"], ext["overall"]["fn"]) == (1, 0, 0, 0)

    rendered_err = _latex_inner_to_html(r"\unknowncmd{a")
    assert r"\unknowncmd" in rendered_err
    assert "md-latex-err" in rendered_err


def test_confusion_matrix_and_stats(tmp_path: Path) -> None:
    schema = _sample_schema()
    tasks = _sample_tasks(tmp_path)
    pack_dir = _write_pack(tmp_path, schema, tasks)
    gold_by_id = {
        "id0": {"stable_id": "id0", "gold_label": 0, "review_status": "approved"},  # TN (pred 0)
        "id1": {"stable_id": "id1", "gold_label": 1, "review_status": "overridden"},  # FN (pred 0)
        "id2": {"stable_id": "id2", "gold_label": 2, "review_status": "approved"},  # TP (pred 2 in {1,2})
    }
    stats = compute_pack_stats(schema, tasks, gold_by_id)
    assert stats["total"] == 3
    assert stats["reviewed"] == 3
    assert stats["missing_images"] == 0

    score = compute_pack_confusion_matrix(schema, tasks, gold_by_id)
    ov = score["overall"]
    assert (ov["tp"], ov["tn"], ov["fp"], ov["fn"]) == (1, 1, 0, 1)
    assert ov["precision"] == 1.0
    assert ov["recall"] == 0.5
    assert ov["f1"] == 0.666667
    assert ov["accuracy"] == 0.666667
    assert score["by_split"]["dev"]["fn"] == 1
    assert score["by_split"]["locked_test"]["tp"] == 1
    assert score["multiclass_matrix"]["1"]["0"] == 1

    # Verify external predictions override baseline proposal_label
    ext = compute_pack_confusion_matrix(
        schema,
        tasks,
        gold_by_id,
        predictions={"id0": 1, "id1": 1, "id2": 2},
    )
    assert (ext["overall"]["tp"], ext["overall"]["tn"], ext["overall"]["fp"], ext["overall"]["fn"]) == (2, 0, 1, 0)
    assert ext["prediction_source"] == "external"
    assert pack_dir.is_dir()


def test_gui_state_zoom_and_reset(tmp_path: Path) -> None:
    schema = _sample_schema()
    tasks = _sample_tasks(tmp_path)
    pack_dir = _write_pack(tmp_path, schema, tasks)
    queue = build_pack_queue(tasks, {})
    state = GoldGuiState(
        schema=schema,
        tasks=tasks,
        queue=queue,
        gold_by_id={},
        gold_path=pack_dir / "gold.jsonl",
        blind=False,
    )
    assert state.zoom_factor == 1.0
    assert state.handle_key("plus") == "redraw"
    assert state.zoom_factor == 1.25
    assert state.handle_key("equal") == "redraw"
    assert state.zoom_factor > 1.25
    assert state.handle_key("minus") == "redraw"
    assert state.zoom_factor == 1.25
    assert state.handle_key("z") == "redraw"
    assert state.zoom_factor == 1.4
    assert state.handle_key("z") == "redraw"
    assert state.zoom_factor == 1.85
    assert state.handle_key("z") == "redraw"
    assert state.zoom_factor == 2.4
    assert state.handle_key("z") == "redraw"
    assert state.zoom_factor == 1.0

    # Zoom resets when switching views or advancing / going back
    state.handle_key("+")
    assert state.zoom_factor > 1.0
    state.handle_key("v")
    assert state.zoom_factor == 1.0
    state.handle_key("+")
    state.handle_key("s")
    assert state.zoom_factor == 1.0
    state.handle_key("+")
    state.handle_key("b")
    assert state.zoom_factor == 1.0


def test_pdf_layer_classification() -> None:
    assert classify_layer_counts(0, 0) == "scan_no_text"
    assert classify_layer_counts(54, 0) == "scan_no_text"
    assert classify_layer_counts(0, 14855) == "scan_with_invisible_ocr_layer"
    assert classify_layer_counts(1452, 11014) == "scan_with_invisible_ocr_layer"
    assert classify_layer_counts(25178, 0) == "digital_visible_text"
    assert classify_layer_counts(950, 50) == "digital_visible_text"
    assert classify_layer_counts(500, 500) == "mixed_layers"


def test_parse_and_render_gfm_and_html_tables(tmp_path: Path) -> None:
    gfm_md = (
        "Table 1: Summary of scores.\n\n"
        "| Method | Score | Delta |\n"
        "| --- | ---: | ---: |\n"
        "| Base | 0.90 | +0.00 |\n"
        "| Hybrid | 0.99 | +0.09 |\n\n"
        "Footnote: higher is better."
    )
    parsed_gfm = parse_markdown_with_table(gfm_md)
    assert parsed_gfm["kind"] == "gfm"
    assert (parsed_gfm["num_rows"], parsed_gfm["num_cols"]) == (3, 3)
    assert parsed_gfm["before_lines"] == ["Table 1: Summary of scores."]
    assert parsed_gfm["after_lines"] == ["Footnote: higher is better."]
    out_gfm = render_markdown_table_png(gfm_md, tmp_path / "gfm.png", header_banner="GFM TEST")
    assert out_gfm.is_file() and out_gfm.stat().st_size > 1000

    html_md = (
        "Table 2: Complex span grid.\n\n"
        "<table><thead><tr><th rowspan='2'>Model</th><th colspan='2'>Metrics</th></tr>"
        "<tr><th>P</th><th>R</th></tr></thead>"
        "<tbody><tr><td>Hybrid</td><td>1.00</td><td>0.98</td></tr></tbody></table>"
    )
    parsed_html = parse_markdown_with_table(html_md)
    assert parsed_html["kind"] == "html"
    assert (parsed_html["num_rows"], parsed_html["num_cols"]) == (3, 3)
    assert any(c["rowspan"] == 2 and c["text"] == "Model" for c in parsed_html["grid"])
    assert any(c["colspan"] == 2 and c["text"] == "Metrics" for c in parsed_html["grid"])
    out_html = render_markdown_table_png(html_md, tmp_path / "html.png", header_banner="HTML TEST")
    assert out_html.is_file() and out_html.stat().st_size > 1000

    single_col_md = "| Requirements |\n| --- |\n| Item A |\n| Item B |"
    parsed_single = parse_markdown_with_table(single_col_md)
    assert parsed_single["kind"] == "gfm"
    assert (parsed_single["num_rows"], parsed_single["num_cols"]) == (3, 1)

    hr_md = "Text | with pipe\n---\nMore text"
    assert parse_markdown_with_table(hr_md)["kind"] == "none"


def test_gui_state_label3_and_rendered_md_toggle(tmp_path: Path) -> None:
    schema = _sample_schema()
    schema["labels"]["3"] = {"name": "ignore_noise", "badge": "WATERMARK (3)", "color": "#FBBF24"}
    schema["positive_labels"] = [1, 2, 3]
    tasks = _sample_tasks(tmp_path)
    md_png = tmp_path / "table_md.png"
    md_png.write_bytes(b"png")
    tasks[1]["rendered_md_image_path"] = str(md_png)
    pack_dir = _write_pack(tmp_path, schema, tasks)
    queue = build_pack_queue(tasks, {})
    state = GoldGuiState(
        schema=schema,
        tasks=tasks,
        queue=queue,
        gold_by_id={},
        gold_path=pack_dir / "gold.jsonl",
        blind=False,
    )
    assert state.right_view_mode == "rendered"
    assert state.handle_key("t") == "redraw"
    assert state.right_view_mode == "raw"
    assert state.show_text is True
    assert state.handle_key("t") == "redraw"
    assert state.right_view_mode == "rendered"
    assert state.handle_key("3") == "redraw"
    _, _, saved = load_pack(pack_dir)
    assert saved["id1"]["gold_label"] == 3
    assert saved["id1"]["gold_label_name"] == "ignore_noise"


def test_gui_state_right_font_size_controls(tmp_path: Path) -> None:
    schema = _sample_schema()
    tasks = _sample_tasks(tmp_path)
    pack_dir = _write_pack(tmp_path, schema, tasks)
    queue = build_pack_queue(tasks, {})

    state = GoldGuiState(
        schema=schema,
        tasks=tasks,
        queue=queue,
        gold_by_id={},
        gold_path=pack_dir / "gold.jsonl",
        blind=False,
    )
    assert state.right_font_size == 14
    assert state.handle_key("bracketright") == "redraw"
    assert state.right_font_size == 16
    assert state.handle_key("]") == "redraw"
    assert state.right_font_size == 18
    assert state.handle_key("bracketleft") == "redraw"
    assert state.right_font_size == 16
    assert state.handle_key("[") == "redraw"
    assert state.right_font_size == 14

    assert state.set_right_font_size(99) == 32
    assert state.handle_key("]") == "redraw"
    assert state.right_font_size == 32
    assert state.set_right_font_size(2) == 10
    assert state.handle_key("[") == "redraw"
    assert state.right_font_size == 10

    custom = GoldGuiState(
        schema=schema,
        tasks=tasks,
        queue=queue,
        gold_by_id={},
        gold_path=pack_dir / "gold.jsonl",
        blind=False,
        right_font_size=18,
    )
    assert custom.right_font_size == 18
    for key in ("v", "f", "s", "b", "1"):
        assert custom.handle_key(key) == "redraw"
        assert custom.right_font_size == 18


def test_render_markdown_table_html_gfm_html_and_sanitization() -> None:
    gfm_md = (
        "Table 1: Overview.\n\n| Subset | Count |\n| --- | --- |\n| **Overall** 6,475 | 2,967 |\n\nNote: *italics* and `code`."
    )
    html_gfm = render_markdown_table_html(gfm_md, header_banner="GFM BANNER")
    assert "GFM BANNER" in html_gfm
    assert "GFM 2×2" in html_gfm
    assert "<thead>" in html_gfm and "<tbody>" in html_gfm
    assert "<strong>Overall</strong>" in html_gfm
    assert "<em>italics</em>" in html_gfm and "<code>code</code>" in html_gfm

    single_html = render_markdown_table_html("| Only |\n| --- |\n| Row 1 |")
    assert "GFM 2×1" in single_html and "<table" in single_html

    dirty_html_md = (
        "Caption here.\n\n"
        "<table><thead><tr><th rowspan='2' onclick='alert(1)'>Model</th>"
        "<th colspan='2'>Metrics</th></tr><tr><th>P<sup>1</sup></th><th>R<sub>a</sub></th></tr></thead>"
        "<tbody><tr><td>A<br>B<script>evil()</script></td><td>0.9</td><td>0.8</td></tr></tbody></table>"
    )
    html_clean = render_markdown_table_html(dirty_html_md, header_banner="HTML BANNER")
    assert "HTML 3×3" in html_clean
    assert 'rowspan="2"' in html_clean and 'colspan="2"' in html_clean
    assert "<sup>1</sup>" in html_clean and "<sub>a</sub>" in html_clean and "<br>" in html_clean
    assert "<script" not in html_clean.lower() and "evil()" not in html_clean
    assert "onclick" not in html_clean.lower()

    fallback = render_markdown_table_html("Just plain text with no table.")
    assert "md-error-box" in fallback and "Just plain text" in fallback


def test_render_markdown_table_html_inline_latex_and_md_escapes() -> None:
    md_text = (
        "Table 3: Kinematics.\n\n"
        "<table><tr><td>Metric</td><td>Value</td></tr>"
        "<tr><td>Speed</td><td>$22.7^{\\circ}/s$</td></tr>"
        "<tr><td>Peak</td><td>$\\underline{26.8^{\\circ}}/s$</td></tr>"
        "<tr><td>Accel</td><td>$182.6^{\\circ}/s^{2}$</td></tr>"
        "<tr><td>Items</td><td>A<br>B</td></tr>"
        "<tr><td>Ratio</td><td>$\\frac{1}{2}$</td></tr></table>\n\n"
        "\\* Plus–minus values are means ±SD.\n\n"
        "\\*\\* Severe kidney impairment."
    )
    rendered = render_markdown_table_html(md_text, header_banner="MATH TEST")
    assert "22.7°/s" in rendered
    assert "<u>26.8°</u>/s" in rendered
    assert "182.6°/s<sup>2</sup>" in rendered
    assert "A<br>B" in rendered
    assert "md-frac" in rendered
    assert "\\underline" not in rendered and "$22.7" not in rendered
    assert "* Plus–minus values are means ±SD." in rendered
    assert "** Severe kidney impairment." in rendered
    assert "\\*" not in rendered

    gfm_br = "| Col |\n| --- |\n| First<br>Second |"
    rendered_gfm = render_markdown_table_html(gfm_br)
    assert "First<br>Second" in rendered_gfm


def test_web_review_server_endpoints_and_persistence(tmp_path: Path) -> None:
    import threading
    import urllib.error
    import urllib.request

    schema = _sample_schema()
    pack_dir = tmp_path / "pack"
    pack_dir.mkdir()
    fp = pack_dir / "full.png"
    cr = pack_dir / "crop.png"
    fp.write_bytes(b"png-full")
    cr.write_bytes(b"png-crop")
    outside = tmp_path / "secret.png"
    outside.write_bytes(b"nope")

    tasks = _sample_tasks(pack_dir)
    fp.write_bytes(b"png-full")
    cr.write_bytes(b"png-crop")
    tasks[0]["full_page_image_path"] = str(outside)
    tasks[0]["crop_image_path"] = str(outside)
    tasks[0]["context_image_path"] = str(outside)
    context = pack_dir / "context.png"
    context.write_bytes(b"png-context")
    for t in tasks[1:]:
        t["full_page_image_path"] = str(fp)
        t["crop_image_path"] = str(cr)
        t["context_image_path"] = str(context)
    tasks[1]["markdown_source"] = "| A | B |\n| --- | --- |\n| **Total** | 42 |"
    tasks[1].update(allowed_labels=[1, 2], note_fields=["row", "value"])
    schema["requires_note"] = [1]
    (pack_dir / "schema.json").write_text(json.dumps(schema), encoding="utf-8")
    (pack_dir / "tasks.jsonl").write_text("\n".join(json.dumps(t) for t in tasks) + "\n", encoding="utf-8")

    loaded_schema, loaded_tasks, loaded_gold = load_pack(pack_dir)
    queue = build_pack_queue(loaded_tasks, loaded_gold)
    state = GoldGuiState(
        schema=loaded_schema,
        tasks=loaded_tasks,
        queue=queue,
        gold_by_id=loaded_gold,
        gold_path=pack_dir / "gold.jsonl",
        blind=False,
    )
    server, shutdown_event = create_gold_web_server(pack_dir, state=state, host="127.0.0.1", port=0)
    port = int(server.server_address[1])
    base = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def _post(payload: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{base}/api/action",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8"))

    try:
        with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
            html_body = resp.read().decode("utf-8")
            assert 'id="font-slider"' in html_body and 'id="btn-fit-compact"' in html_body
            assert html_body.index('id="question-strip"') < html_body.index('id="split-container"')

        with urllib.request.urlopen(f"{base}/api/state", timeout=5) as resp:
            st = json.loads(resp.read().decode("utf-8"))
            assert st["item"]["stable_id"] == "id1"
            assert st["item"]["has_rendered_html"] is True
            assert "<strong>Total</strong>" in st["item"]["rendered_html"]

        with urllib.request.urlopen(f"{base}/api/image/crop?case=1", timeout=5) as resp:
            assert resp.read() == b"png-crop"
        assert _post({"key": "x"})["view_mode"] == "context"
        with urllib.request.urlopen(f"{base}/api/image/context?case=1", timeout=5) as resp:
            assert resp.read() == b"png-context"

        try:
            urllib.request.urlopen(f"{base}/api/image/crop?case=0", timeout=5)
            raise AssertionError("Expected HTTP 403 for image outside pack_dir")
        except urllib.error.HTTPError as err:
            assert err.code == 403

        try:
            urllib.request.urlopen(f"{base}/api/image/crop?case=999", timeout=5)
            raise AssertionError("Expected HTTP 404 for unknown case")
        except urllib.error.HTTPError as err:
            assert err.code == 404

        assert _post({"key": "]"})["right_font_size"] == 16
        assert _post({"font_size": 20})["right_font_size"] == 20
        assert _post({"key": "t"})["right_view_mode"] == "raw"
        assert _post({"note": "Checked HTML"})["current_note"] == "Checked HTML"
        incomplete = _post({"stable_id": "id1", "note": "A | ", "submit": True})
        assert incomplete["item"]["stable_id"] == "id1"
        assert not (pack_dir / "gold.jsonl").exists()
        resumed = GoldGuiState(schema=schema, tasks=tasks, queue=queue, gold_by_id={}, gold_path=pack_dir / "gold.jsonl")
        assert resumed.current_note() == "A |"
        after_save = _post({"stable_id": "id1", "note": "A | 42", "submit": True})
        assert after_save["item"]["stable_id"] == "id2"
        assert after_save["right_font_size"] == 20

        _, _, saved = load_pack(pack_dir)
        assert saved["id1"]["gold_label"] == 1
        assert saved["id1"]["review_note"] == "A | 42"
        try:
            _post({"stable_id": "id1", "note": "duplicate", "submit": True})
            raise AssertionError("Stale answer should be rejected")
        except urllib.error.HTTPError as err:
            assert err.code == 409
        assert state.current_note() == ""

        after_quit = _post({"key": "q"})
        assert after_quit["finished"] is True
        assert shutdown_event.wait(timeout=2.0)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_calibrated_hyphen_space_excludes_suspended_hyphens() -> None:
    from tools.hybrid_series.oracles import _HYPHEN_SPACE_RE

    for valid_suspended in (
        "paper- and field-specific terminology",
        "2.2 LLM- and Agent-Based Support",
        "LMIC, low- and middle-income country",
        "country level policy- and decision-makers",
        "short- or long-term effects",
        "pre- to post-treatment delta",
    ):
        assert _HYPHEN_SPACE_RE.findall(valid_suspended) == [], valid_suspended

    assert _HYPHEN_SPACE_RE.findall("we select the top-  most similar") == ["top-  most"]
    assert _HYPHEN_SPACE_RE.findall("towards multi- agent collaboration") == ["multi- agent"]


def test_calibrated_table_oracle_collapsed_single_col_and_bbox_text() -> None:
    from types import SimpleNamespace

    from tools.hybrid_series.oracles import _extract_bbox_text, audit_table_integrity

    def _mk_mj(html_body: str) -> Any:
        child = SimpleNamespace(type="table_body", content=html_body)
        blk = SimpleNamespace(type="table", index=1, bbox=(0.0, 0.0, 1.0, 1.0), content=[child])
        return SimpleNamespace(pages=[SimpleNamespace(page_idx=0, blocks=[blk])])

    # Collapsed 2x1 table with 20+ numeric tokens is flagged
    collapsed_nums = " ".join(str(i) for i in range(1, 25))
    res_collapsed = audit_table_integrity(_mk_mj(f"<table><tr><td>Header</td></tr><tr><td>{collapsed_nums}</td></tr></table>"))
    assert res_collapsed["collapsed_single_col_tables"] == 1
    assert res_collapsed["samples"][0]["issue"] == "collapsed_single_col"

    # Collapsed 2x1 table with >= 600 chars in one cell is flagged
    res_long = audit_table_integrity(_mk_mj(f"<table><tr><td>H</td></tr><tr><td>{'x' * 650}</td></tr></table>"))
    assert res_long["collapsed_single_col_tables"] == 1

    # Ordinary small 2x1 list table is NOT flagged
    res_ok = audit_table_integrity(_mk_mj("<table><tr><td>Requirements</td></tr><tr><td>1. Item A</td></tr></table>"))
    assert res_ok["collapsed_single_col_tables"] == 0

    # Fake PDFDocument checking horizontal adjacent-column separation and 90-degree rotated runs
    chars = [
        {"char_idx": 0, "char": "5", "bbox": (10, 10, 16, 20), "writing_angle": 0.0},
        {"char_idx": 1, "char": "5", "bbox": (16, 10, 22, 20), "writing_angle": 0.0},
        {"char_idx": 2, "char": "5", "bbox": (40, 10, 46, 20), "writing_angle": 0.0},
        {"char_idx": 3, "char": "4", "bbox": (46, 10, 52, 20), "writing_angle": 0.0},
        # 90-degree rotated vertical number "123" advancing along y
        {"char_idx": 10, "char": "1", "bbox": (80, 50, 90, 56), "writing_angle": 90.0},
        {"char_idx": 11, "char": "2", "bbox": (80, 56, 90, 62), "writing_angle": 90.0},
        {"char_idx": 12, "char": "3", "bbox": (80, 62, 90, 68), "writing_angle": 90.0},
    ]

    class _FakePage:
        def get_chars(self) -> list[dict[str, Any]]:
            return chars

    class _FakePdfDoc:
        page_count = 1

        def page_size(self, _idx: int) -> tuple[float, float]:
            return (200.0, 200.0)

        def __getitem__(self, _idx: int) -> _FakePage:
            return _FakePage()

    extracted = _extract_bbox_text(_FakePdfDoc(), 0, [0.0, 0.0, 1.0, 1.0])
    assert extracted == "55 54 123", repr(extracted)


def test_render_markdown_page_html_and_xss_stripping() -> None:
    md = (
        "# Section 1\n\n"
        "Paragraph with $x^2$ and <script>alert(1)</script>.\n\n"
        "$$\n\\frac{a}{b}\n$$\n\n"
        "![fig](images/fig1.png)\n\n"
        "- Item one\n- Item two\n\n"
        "<table><tr><th>K</th><th>V</th></tr><tr><td><img src=x onerror=alert(2)>A</td><td>1</td></tr></table>\n\n"
        "| C1 | C2 |\n| --- | --- |\n| p | q |"
    )
    rendered = render_markdown_page_html(md)
    assert "<h1 class=\"md-h md-h1\">Section 1</h1>" in rendered
    assert "md-display-math" in rendered and "md-frac" in rendered
    assert "[Figure: images/fig1.png]" in rendered
    assert "<ul class=\"md-list\">" in rendered
    assert rendered.count("md-rendered-table") == 2
    assert "<script" not in rendered.lower()
    assert "onerror" not in rendered.lower()


def test_render_blind_ab_html_identical_and_diff() -> None:
    ident = render_blind_ab_html(
        "# Title\n\nSame text.",
        "# Title\n\nSame text.",
        header_banner="abc p.1",
        full_mode_diff_note="Full mode adds: 41",
    )
    assert "Identical across both systems" in ident
    assert "Full mode adds: 41" in ident
    assert "ab-diff-card" not in ident

    diff = render_blind_ab_html("# Title\n\nValue is 1.2.", "# Title\n\nValue is 1.3.", header_banner="abc p.2")
    assert "ab-view-bar" in diff
    assert "ab-diff-card" in diff
    assert "ab-full-grid" in diff
    assert '<mark class="ab-a">2</mark>' in diff
    assert '<mark class="ab-b">3</mark>' in diff


def test_web_review_gui_ab_zero_typing_and_tier_restriction(tmp_path: Path) -> None:
    import threading
    import urllib.request

    fp = tmp_path / "p1.png"
    fp.write_bytes(b"png-bytes")
    schema = {
        "pack_id": "G19_test",
        "experiment_id": "exp",
        "title": "Side-by-side test",
        "question": "Compare PDF and text.",
        "default_show_text": True,
        "default_view": "full_page",
        "sidebar_ratio": 0.52,
        "requires_note": [],
        "labels": {
            "1": {"name": "Candidate A better", "badge": "A", "color": "#34D399"},
            "2": {"name": "Candidate B better", "badge": "B", "color": "#60A5FA"},
            "3": {"name": "Both accurate", "badge": "BOTH OK", "color": "#A3E635"},
            "4": {"name": "Both have errors", "badge": "BOTH ERR", "color": "#F87171"},
            "5": {"name": "Cannot tell", "badge": "CANT TELL", "color": "#FBBF24"},
        },
    }
    tasks = [
        {
            "case_index": 0,
            "stable_id": "t0",
            "pack_id": "G19_test",
            "split": "independent_holdout",
            "sha256": "aaa",
            "slug": "doc0",
            "page_1based": 1,
            "item_key": "page-1",
            "review_tier": 1,
            "subtask": "txt_article",
            "proposal_label": -1,
            "proposal_rationale": "",
            "allowed_labels": [1, 2, 3, 4, 5],
            "question": "Tier 1 Q",
            "evidence_summary": "Diff",
            "evidence_detail": "",
            "full_page_image_path": str(fp),
            "crop_image_path": str(fp),
            "candidate_a_markdown": "# A\n\nfoo",
            "candidate_b_markdown": "# A\n\nbar",
        },
        {
            "case_index": 1,
            "stable_id": "t1",
            "pack_id": "G19_test",
            "split": "independent_holdout",
            "sha256": "bbb",
            "slug": "doc1",
            "page_1based": 2,
            "item_key": "page-2",
            "review_tier": 2,
            "subtask": "txt_article",
            "proposal_label": -1,
            "proposal_rationale": "",
            "allowed_labels": [3, 4, 5],
            "question": "Tier 2 Q",
            "evidence_summary": "Same",
            "evidence_detail": "",
            "full_page_image_path": str(fp),
            "crop_image_path": str(fp),
            "candidate_a_markdown": "# Same\n\nbaz",
            "candidate_b_markdown": "# Same\n\nbaz",
        },
    ]
    pack_dir = _write_pack(tmp_path, schema, tasks)
    loaded_schema, loaded_tasks, loaded_gold = load_pack(pack_dir)
    queue = build_pack_queue(loaded_tasks, loaded_gold)
    state = GoldGuiState(
        schema=loaded_schema,
        tasks=loaded_tasks,
        queue=queue,
        gold_by_id=loaded_gold,
        gold_path=pack_dir / "gold.jsonl",
        blind=True,
    )
    server, shutdown_event = create_gold_web_server(pack_dir, state=state, host="127.0.0.1", port=0)
    port = int(server.server_address[1])
    base = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def _post(payload: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{base}/api/action",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8"))

    try:
        with urllib.request.urlopen(f"{base}/api/state", timeout=5) as resp:
            st0 = json.loads(resp.read().decode("utf-8"))
        assert st0["item"]["has_rendered_html"] is True
        assert st0["item"]["is_ab_comparison"] is True
        assert st0["item"]["note_answer"] is False
        assert "ab-diff-card" in st0["item"]["rendered_html"]
        assert set(st0["schema"]["labels"]) == {"1", "2", "3", "4", "5"}

        # Toggle raw MD view with [t] and back
        st_raw = _post({"key": "t"})
        assert st_raw["right_view_mode"] == "raw"
        assert "=== CANDIDATE A ===" in st_raw["raw_text"]
        assert _post({"key": "t"})["right_view_mode"] == "rendered"

        # Save Tier 1 decision with zero typing
        st1 = _post({"stable_id": "t0", "key": "2"})
        assert st1["item"]["stable_id"] == "t1"
        assert set(st1["schema"]["labels"]) == {"3", "4", "5"}
        assert "Identical across both systems" in st1["item"]["rendered_html"]

        # Disallowed label 1 on Tier 2 does NOT advance
        still_t1 = _post({"stable_id": "t1", "key": "1"})
        assert still_t1["item"]["stable_id"] == "t1"

        # Resume check: only t1 remains
        _, _, gold_after_t0 = load_pack(pack_dir)
        assert list(gold_after_t0) == ["t0"]
        assert gold_after_t0["t0"]["gold_label"] == 2
        assert gold_after_t0["t0"]["review_note"] == ""

        # Save Tier 2 decision and finish
        st_done = _post({"stable_id": "t1", "key": "3"})
        assert st_done["finished"] is True
        assert shutdown_event.wait(timeout=2.0)

        _, _, gold_final = load_pack(pack_dir)
        assert gold_final["t0"]["gold_label"] == 2
        assert gold_final["t1"]["gold_label"] == 3
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_q7_blind_suppression_in_web_review_gui_and_prepare_gold_tasks(tmp_path: Path) -> None:
    """Blind mode strips subtask/evidence_summary/tier/rationale/STATUS headers and uses neutral TARGET boxes."""
    from tools.hybrid_series import prepare_gold_tasks

    fp = tmp_path / "full.png"
    fp.write_bytes(b"png")
    schema = _sample_schema()
    schema["source_review"] = True
    tasks = [
        {
            "case_index": 0,
            "stable_id": "tbl0",
            "pack_id": "G05_test",
            "split": "dev",
            "sha256": "abc",
            "slug": "doc-x",
            "page_1based": 3,
            "item_key": "2/0",
            "review_tier": 1,
            "subtask": "low_numeric_recall",
            "proposal_label": 0,
            "proposal_rationale": "Auto-check flagged this table",
            "evidence_summary": "low_numeric_recall, recall=0.5",
            "evidence_detail": "STATUS: empty=False\nNUMERIC RECALL: 0.5\n\nEXTRACTED MARKDOWN:\n| A |\n| - |\n| 1 |",
            "markdown_source": "| A |\n| - |\n| 1 |",
            "full_page_image_path": str(fp),
            "crop_image_path": str(fp),
        }
    ]
    state = GoldGuiState(schema=schema, tasks=tasks, queue=tasks, gold_by_id={}, gold_path=tmp_path / "g.jsonl", blind=True)
    payload = _serialize_state(state)
    assert payload["item"]["source_review"] is True
    assert payload["item"]["review_tier"] is None
    assert payload["item"]["subtask"] == ""
    assert "low_numeric_recall" not in payload["item"]["rendered_html"]
    assert "recall=0.5" not in payload["item"]["rendered_html"]
    assert "STATUS:" not in payload["raw_text"]
    assert "NUMERIC RECALL:" not in payload["raw_text"]
    assert "Auto-check flagged" not in payload["raw_text"]
    assert payload["raw_text"] == "| A |\n| - |\n| 1 |"

    import inspect

    for fn_name in (
        "_build_g01_stage1b_roles",
        "_build_g02_ocr_routing",
        "_build_g03_glyph_and_spacing",
        "_build_g04_layout_and_notes",
        "_build_g05_table_quality",
        "compile_all_packs",
    ):
        sig = inspect.signature(getattr(prepare_gold_tasks, fn_name))
        assert "blind" in sig.parameters and sig.parameters["blind"].default is False

