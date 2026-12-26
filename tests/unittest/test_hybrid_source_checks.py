"""G12 nulls, reviewed properties and adjudication must stay distinct."""

import json
from pathlib import Path

import pytest

from tools.hybrid_series.score_source_checks import citation_boundary, index, property_answer, verify_parent


def test_source_review_outcomes_are_not_transcripts() -> None:
    task = {"case_index": 17, "subtask": "punctuation"}
    answer = {"gold_label": 1, "review_note": "%"}
    assert property_answer(task, answer, None) == ("adjacent_symbol", "%")
    assert property_answer(task, {**answer, "gold_label": 2}, None) == ("uncertain", None)
    assert property_answer(task, {**answer, "gold_label": 3}, None) == ("wrong_region", None)
    assert property_answer({"case_index": 0}, answer, None) == ("user_excluded", None)
    task = {"case_index": 37, "subtask": "join"}
    choice = {"gold_label": 4, "review_note": ""}
    assert property_answer(task, choice, None) == ("awaiting_adjudication", None)
    assert property_answer(task, choice, {"gold_label": 2}) == ("same_entry", False)
    assert property_answer(task, choice, {"gold_label": 3}) == ("uncertain", None)
    assert property_answer({"case_index": 33, "subtask": "join"}, choice, None) == ("same_entry", True)


def test_reject_duplicate_decisions(tmp_path: Path) -> None:
    source = tmp_path / "gold.jsonl"
    source.write_text('{"stable_id":"x"}\n' * 2)
    with pytest.raises(ValueError, match="Duplicate"):
        index(source)


def test_parent_requires_region_and_page() -> None:
    parent = {
        "stable_id": "a",
        "case_index": 1,
        "page_1based": 5,
        "sha256": "paper",
        "subtask": "join",
        "normalized_bbox": [0, 0, 1, 1],
        "split": "dev",
    }
    follow = {**parent, "parent_id": "a", "parent_answers_sha256": "old", "item_key": "G12 case 2"}
    verify_parent(follow, parent, "old")
    for change in ({"page_1based": 6}, {"normalized_bbox": [0, 0, 0.5, 1]}, {"parent_answers_sha256": "other"}):
        with pytest.raises(ValueError):
            verify_parent({**follow, **change}, parent, "old")


@pytest.mark.parametrize("joined", [True, False])
def test_citation_boundary_requires_structure_and_render(tmp_path: Path, joined: bool) -> None:
    block = {"content": [{"content": "Research example"}], "continues_prev": joined}
    doc = {"pages": [{"page_idx": 2}, {"page_idx": 3, "blocks": [block]}]}
    (tmp_path / "middle.json").write_text(json.dumps(doc))
    (tmp_path / "full.md").write_text("Earlier\n\nResearch example")
    path = tmp_path / "default.md"
    path.write_text("Earlier" + (" " if joined else "\n\n") + "Research example")
    assert citation_boundary(tmp_path, "Research", 4) is joined
    path.write_text("Earlier" + ("\n\n" if joined else " ") + "Research example")
    with pytest.raises(ValueError, match="disagree"):
        citation_boundary(tmp_path, "Research", 4)
    path.write_text("Earlier Research Research")
    with pytest.raises(ValueError, match="ambiguous"):
        citation_boundary(tmp_path, "Research", 4)
