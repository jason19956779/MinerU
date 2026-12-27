# Copyright (c) Opendatalab. All rights reserved.
"""Unit tests for committed Hybrid review, scoring, and oracle tools (zero experiment/ imports)."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tools.hybrid_series import oracles
from tools.hybrid_series.prepare_repair_review import task as repair_task
from tools.hybrid_series.prepare_script_review import question as script_question
from tools.hybrid_series.review_gold_gui import GoldGuiState
from tools.hybrid_series.reviewed_ocr.score import _bbox_close
from tools.hybrid_series.reviewed_ocr.score_transcription import (
    distance,
    normalized as ocr_normalized,
    page_loss,
    transcription,
)
from tools.hybrid_series.score_assignment_review import canonical_assignment, extract_distance
from tools.hybrid_series.score_repair_review import extract as repair_extract
from tools.hybrid_series.score_script_review import (
    extract as script_extract,
    position as script_position,
    reviewed as script_reviewed,
)


def test_exact_formula_marks_and_superscript() -> None:
    """Ported from test_hybrid_formula_trial.py without experiment imports."""
    assert repair_extract("14.27$, $p", "comma") == ","
    assert repair_extract("14.27.$", "comma") == "."
    assert repair_extract("14.27$ $p", "comma") == ""
    equation = r"F _ {E} = \mathrm{ABC} (P, \{H \} _ {s = 1} ^ {= 1}),\tag{15}"
    assert repair_extract(equation, "upper") == "= 1"
    assert repair_extract(equation.replace("{= 1}", "{4}"), "upper") == "4"
    with pytest.raises(ValueError):
        repair_extract("14.27$, 14.27$.", "comma")


def test_repair_review_identity_and_answer_modes() -> None:
    row = {"sha256": "a" * 64, "page": 1, "box": [0, 0, 0.5, 0.5], "slug": "demo", "task": "reference"}
    ref = repair_task(row, 0, {}, {"crop": "a"})
    assert ref["allowed_labels"] == [4, 5, 2, 3] and not ref["note_fields"]
    assert repair_task(row, 2, {}, {"crop": "a"})["stable_id"] == ref["stable_id"]
    assert repair_task(row, 0, {}, {"crop": "b"})["stable_id"] != ref["stable_id"]
    for kind in ("upper", "comma", "close", "operator", "panels"):
        other = repair_task({**row, "task": kind}, 1, {}, {"crop": "a"})
        assert other["stable_id"] != ref["stable_id"]
        assert other["allowed_labels"] == [1, 2, 3] and len(other["note_fields"]) == 1


def test_script_review_prompts_and_extraction() -> None:
    assert "upper right" in script_question("upper", "closing brace")
    assert "lower right" in script_question("lower", "x")
    assert script_reviewed("}_{k=3}^{S_j}", "upper", "closing brace") == "S_j"
    assert script_reviewed("}_{k=3}^{S_j}", "lower", "closing brace") == "k=3"
    assert script_reviewed("B_{j}^ABC", "upper", "B") == "ABC"
    assert script_reviewed("B_{j}^ABC", "lower", "B") == "j"
    assert script_reviewed("P_{text},", "lower", "first P in parentheses") == "text"
    assert script_position(r"_{k=3}^{S_{j}}", "upper") == "S_j"
    assert script_position(r"_{k=3}^{S_{j}}", "lower") == "k=3"
    assert script_position(r"_{k}", "upper") is None
    assert script_position(r"^AB", "upper") == "A"
    with pytest.raises(ValueError):
        script_reviewed("X_{b}", "upper", "X")
    with pytest.raises(ValueError):
        script_position(r"^{q}^{r}", "upper")
    with pytest.raises(ValueError):
        script_position(r"_{q", "lower")
    assert script_extract(8, "lower", [r"Q_{3}"]) == (None, None)
    with pytest.raises(ValueError):
        script_extract(8, "lower", [r"L_{3}", r"L_{4}"])


def test_assignment_scoring_requires_both_scripts() -> None:
    assert canonical_assignment(r"$B^{3}_{L} = 42.$") == ("B", "L", "3", "42")
    assert canonical_assignment("B_L^3=42") == ("B", "L", "3", "42")
    for invalid in ("B3L=42", "B_L=42", "B^3=42", "B_3^L=42", "B_L^3=42.3"):
        assert canonical_assignment(invalid) is None
    assert extract_distance(r"averaged scaling for $D_{sim} = 2$ .6m", 0) is None


def test_transcription_helpers_and_q7_normalization(tmp_path: Path) -> None:
    assert page_loss({"blocks": [{"type": "page_number", "content": [{"content": "6"}]}]}) is False
    assert page_loss({"blocks": [{"type": "header", "content": [{"content": "References and notes. " * 12}]}]}) is True
    assert page_loss({"blocks": [{"type": "ref_text", "content": [{"content": "References and notes. " * 12}]}]}) is False

    assert transcription("a[newline]b[end]") == "a b"
    assert ocr_normalized(r"$\alpha$ $\Theta$ $\lambda$ \footnotemark[3]") == r"\alpha \Theta \lambda ^{3}"
    # Escaped currency \$ must stay distinct from unescaped math delimiter $
    assert ocr_normalized(r"\$10") != ocr_normalized("$10")
    assert ocr_normalized(r"\$10") == r"\$10"
    assert distance("a\u2013b", "a-b") == 1
    assert distance("abc", "") == 3
    assert distance("(a)", "(a") == 1

    # Float-tolerant bbox matching
    assert _bbox_close([0.1, 0.2, 0.3, 0.4], [0.10005, 0.19995, 0.30001, 0.40001]) is True
    assert _bbox_close([0.1, 0.2, 0.3, 0.4], [0.101, 0.2, 0.3, 0.4]) is False
    assert _bbox_close([0.1, 0.2, 0.3], [0.1, 0.2, 0.3, 0.4]) is False

    item = {"stable_id": "test", "case_index": 0}
    state = GoldGuiState(
        schema={"requires_note": [1], "labels": {"1": {}}},
        tasks=[item],
        queue=[item],
        gold_by_id={},
        gold_path=tmp_path / "gold.jsonl",
        blind=True,
    )
    assert state.handle_key("1") == "redraw"
    assert not state.gold_path.exists() and not state.gold_by_id


def test_oracles_q7_fixes_numbers_unicode_latex_table_body_and_angle() -> None:
    """Verify all Q7 oracle hardening checks."""
    # 1. Negative and leading-dot decimals preserved; hyphenated ranges split cleanly
    assert oracles._NUM_TOKEN_RE.findall("b = -0.45, p < .008, range 2020-2021, 12.5%, item1") == [
        "-0.45",
        ".008",
        "2020",
        "2021",
        "12.5%",
    ]

    # 2. Unicode alphanumeric regex counts Greek/CJK/accented letters, not punctuation
    assert oracles._ALNUM_RE.findall("αβγ中文café_1!") == ["α", "β", "γ", "中", "文", "c", "a", "f", "é", "1"]

    # 3. Unbalanced LaTeX catches \left/\right mismatches and unescaped bare $
    assert oracles._has_unbalanced_latex(r"\left( x + 1 )") is True
    assert oracles._has_unbalanced_latex(r"\left( x + 1 \right)") is False
    assert oracles._has_unbalanced_latex(r"x \leftarrow y") is False
    assert oracles._has_unbalanced_latex(r"x + $ y") is True
    assert oracles._has_unbalanced_latex(r"\text{\$5}") is False

    # 4. table_body is audited for ctrl/PUA/CID/spaced decimals instead of skipped
    fake_middle = SimpleNamespace(
        pages=[
            SimpleNamespace(
                page_idx=0,
                blocks=[
                    SimpleNamespace(
                        type="table",
                        index=0,
                        content=[
                            SimpleNamespace(
                                type="table_body",
                                content="<table><tr><td>(cid:42) 1 . 6 7 \ue001</td></tr></table>",
                            )
                        ],
                    )
                ],
            )
        ]
    )
    report = oracles.audit_text_defects(fake_middle, "")
    assert report["cid_pattern_count"] == 1
    assert report["pua_char_count"] == 1
    assert report["inline_spaced_decimal_count"] == 1

    # 5. Small radian writing_angle (e.g. 0.05 rad ~= 2.86 deg) stays horizontal; pi/2 rad is vertical
    chars = [
        {"char": "A", "char_idx": 0, "bbox": (10.0, 10.0, 18.0, 20.0), "writing_angle": 0.05},
        {"char": "B", "char_idx": 1, "bbox": (18.0, 10.0, 26.0, 20.0), "writing_angle": 0.05},
        {"char": "C", "char_idx": 2, "bbox": (10.0, 40.0, 18.0, 50.0), "writing_angle": math.radians(3.0)},
        {"char": "D", "char_idx": 3, "bbox": (18.0, 40.0, 26.0, 50.0), "writing_angle": math.radians(3.0)},
    ]

    class _FakeDoc:
        page_count = 1

        def page_size(self, _idx: int) -> tuple[float, float]:
            return (100.0, 100.0)

        def __getitem__(self, _idx: int) -> Any:
            return SimpleNamespace(get_chars=lambda: chars)

    assert oracles._extract_bbox_text(_FakeDoc(), 0, [0.0, 0.0, 1.0, 1.0]) == "AB CD"


def test_evaluate_captured_model_json_forwards_continuation_resolver(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """evaluate_captured_model_json forwards continuation_resolver into project_hybrid_middle_json."""
    import json

    from docvortex.postprocess import hybrid as dv_hybrid
    from docvortex.schema import MiddleJson

    captured: list[Any] = []
    real_project = dv_hybrid.project_hybrid_middle_json

    def _spy(model: Any, **kwargs: Any) -> tuple[MiddleJson, dict[str, Any]]:
        captured.append(kwargs.get("continuation_resolver"))
        return real_project(model, **kwargs)

    monkeypatch.setattr(dv_hybrid, "project_hybrid_middle_json", _spy)
    model_path = tmp_path / "model.json"
    model_path.write_text(
        json.dumps(
            {
                "schema": "docvortex.model",
                "metadata": {"file_suffix": "pdf", "producer": {"name": "mineru", "version": "test"}},
                "page_index_map": [0],
                "pages": [[]],
            }
        ),
        encoding="utf-8",
    )
    sentinel = SimpleNamespace(resolve=lambda _cands: [])
    oracles.evaluate_captured_model_json(model_path, pdf_path=None, continuation_resolver=sentinel)
    assert captured == [sentinel]


def test_w5_5_oracles_matrix_minus_pareto_and_blind_pack_unblind(tmp_path: Path) -> None:
    from tools.hybrid_series.build_blind_ab_pack import build_blind_pack, unblind_verdicts

    # 1. Unicode minus preserved in _NUM_TOKEN_RE; matrix spacing ignored by _SPACED_DIGIT_RE.
    assert "−0.45" in oracles._NUM_TOKEN_RE.findall("delta = −0.45")
    matrix_clean = oracles._strip_matrix_and_text_envs(r"\begin{pmatrix} 1 0 \\ 0 1 \end{pmatrix}")
    assert oracles._SPACED_DIGIT_RE.search(matrix_clean) is None

    # 2. compute_pareto_vector marks unscored axes as None.
    pv = oracles.compute_pareto_vector({"text_defects": {"pua_char_count": 0}, "tables": {"tables_total": 1}}, elapsed_s=2.5)
    assert pv["O1_prose"]["pua_chars"] == 0
    assert pv["O6_generalization"] is None
    assert pv["O7_latency_s"] == 2.5

    # 3. build_blind_pack + unblind_verdicts round-trip with verified snippet localization.
    import json

    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    (base_dir / "doc1").mkdir(parents=True)
    (cand_dir / "doc1").mkdir(parents=True)
    (base_dir / "doc1" / "default.md").write_text("We study mixedmethods designs.\n", encoding="utf-8")
    (cand_dir / "doc1" / "default.md").write_text("We study mixed-methods designs.\n", encoding="utf-8")
    mid = {
        "pages": [
            {
                "page_idx": 0,
                "blocks": [
                    {
                        "type": "text",
                        "bbox": [0.1, 0.2, 0.8, 0.3],
                        "content": [{"type": "text", "content": "We study mixed-methods designs."}],
                    }
                ],
            }
        ]
    }
    (base_dir / "doc1" / "middle.json").write_text(json.dumps(mid), encoding="utf-8")
    (cand_dir / "doc1" / "middle.json").write_text(json.dumps(mid), encoding="utf-8")
    pack_dir = tmp_path / "pack"
    summary = build_blind_pack(base_dir, cand_dir, {}, pack_dir, pack_id="t5", seed=123)
    assert summary["items"] == 1 and summary["unverified_snippets"] == 0
    key = json.loads((pack_dir / "blind_key.json").read_text(encoding="utf-8"))
    item_id = next(iter(key))
    cand_side = "A" if key[item_id]["A"] == "cand" else "B"
    decoded = unblind_verdicts(pack_dir / "blind_key.json", {item_id: cand_side})
    assert decoded["totals"] == {"cand": 1}

    # 4. Escaped GFM table diff (Recall_Target -> Recall\_Target) localizes to HTML table_body block.
    base_dir2 = tmp_path / "base2"
    cand_dir2 = tmp_path / "cand2"
    (base_dir2 / "doc2").mkdir(parents=True)
    (cand_dir2 / "doc2").mkdir(parents=True)
    (base_dir2 / "doc2" / "default.md").write_text(
        "| Metric | Score |\n| --- | --- |\n| Recall_Target | 0.91 |\n", encoding="utf-8"
    )
    (cand_dir2 / "doc2" / "default.md").write_text(
        "| Metric | Score |\n| --- | --- |\n| Recall\\_Target | 0.91 |\n", encoding="utf-8"
    )
    mid2 = {
        "pages": [
            {
                "page_idx": 2,
                "blocks": [
                    {
                        "type": "table",
                        "bbox": [0.1, 0.2, 0.9, 0.5],
                        "content": [
                            {
                                "type": "table_body",
                                "content": (
                                    "<table><tr><th>Metric</th><th>Score</th></tr>"
                                    "<tr><td>Recall_Target</td><td>0.91</td></tr></table>"
                                ),
                            }
                        ],
                    }
                ],
            }
        ]
    }
    (base_dir2 / "doc2" / "middle.json").write_text(json.dumps(mid2), encoding="utf-8")
    (cand_dir2 / "doc2" / "middle.json").write_text(json.dumps(mid2), encoding="utf-8")
    pack_dir2 = tmp_path / "pack2"
    summary2 = build_blind_pack(base_dir2, cand_dir2, {}, pack_dir2, pack_id="t5b", seed=123)
    assert summary2["items"] == 1 and summary2["unverified_snippets"] == 0
    key2 = json.loads((pack_dir2 / "blind_key.json").read_text(encoding="utf-8"))
    assert next(iter(key2.values()))["page_1based"] == 3

    # 5. Multi-line GFM table hunk pairs contiguous '-' and '+' runs as 'replace' (no '(absent)').
    base_dir3 = tmp_path / "base3"
    cand_dir3 = tmp_path / "cand3"
    (base_dir3 / "doc3").mkdir(parents=True)
    (cand_dir3 / "doc3").mkdir(parents=True)
    (base_dir3 / "doc3" / "default.md").write_text(
        "| Metric | Score |\n| --- | --- |\n| Row_A | 1* |\n| Row_B | 2* |\n", encoding="utf-8"
    )
    (cand_dir3 / "doc3" / "default.md").write_text(
        "| Metric | Score |\n| --- | --- |\n| Row\\_A | 1\\* |\n| Row\\_B | 2\\* |\n", encoding="utf-8"
    )
    mid3 = {
        "pages": [
            {
                "page_idx": 0,
                "blocks": [
                    {
                        "type": "table",
                        "bbox": [0.1, 0.2, 0.9, 0.5],
                        "content": [
                            {
                                "type": "table_body",
                                "content": (
                                    "<table><tr><th>Metric</th><th>Score</th></tr>"
                                    "<tr><td>Row_A</td><td>1*</td></tr><tr><td>Row_B</td><td>2*</td></tr></table>"
                                ),
                            }
                        ],
                    }
                ],
            }
        ]
    }
    (base_dir3 / "doc3" / "middle.json").write_text(json.dumps(mid3), encoding="utf-8")
    (cand_dir3 / "doc3" / "middle.json").write_text(json.dumps(mid3), encoding="utf-8")
    pack_dir3 = tmp_path / "pack3"
    summary3 = build_blind_pack(base_dir3, cand_dir3, {}, pack_dir3, pack_id="t5c", seed=123)
    assert summary3["items"] == 2 and summary3["unverified_snippets"] == 0
    key3 = json.loads((pack_dir3 / "blind_key.json").read_text(encoding="utf-8"))
    assert all(v["change_kind"] == "replace" for v in key3.values())
