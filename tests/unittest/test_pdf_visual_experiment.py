import json
from pathlib import Path

import pytest

from tools.score_pdf_visuals import _chart, _diagram, score


def test_numeric_rows_require_the_correct_label_and_reject_duplicate_credit() -> None:
    result = _chart("| A | 2s |\n| B | 1s |\n| B | 1s |", [["A", "1s"], ["B", "2s"]])
    assert result["values"]["hits"] == 2
    assert result["pairs"]["hits"] == 0
    assert result["values"]["extra"] == [("1s",)]


def test_diagram_checks_direction_and_loops() -> None:
    result = _diagram(
        'Stage1["Start"] --> Stage2\nStage2 -.->|feedback| Stage2',
        {"labels": ["Start", "End"], "edges": [["Stage1", "Stage2"], ["Stage2", "Stage1"]]},
    )
    assert result["missing_labels"] == ["End"]
    assert result["missing_edges"] == [("Stage2", "Stage1")]
    assert result["self_loops"] == ["Stage2"]


def test_group_skip_and_empty_response_are_distinct(tmp_path: Path) -> None:
    (tmp_path / "manifest.json").write_text(json.dumps({"source": "abc", "pages": [1]}))
    annotations = {"source": "abc", "pages": {"1": {"rows": [["A", "1s"]]}}}
    blank = {"requests": [], "seconds": 0, "blocks": [{"content": None}, {"content": None}]}
    page = {
        "page": 1,
        "layouts": {"local": [{}, {}], "vlm": [{}, {}]},
        "runs": {"vlm-off": blank, "vlm-on": blank, "local-off": blank, "local-on": {**blank, "requests": [{"region": 0}]}},
    }
    (tmp_path / "page-1.json").write_text(json.dumps(page))
    result = score(tmp_path, annotations)["1"]
    assert result["vlm"]["status"] == "skipped"
    assert result["local"]["status"] == "empty"
    assert result["local"]["unrequested"] == [1]
    with pytest.raises(ValueError, match="different PDF"):
        score(tmp_path, {**annotations, "source": "xyz"})
    blank["blocks"][0]["content"] = "unexpected"
    (tmp_path / "page-1.json").write_text(json.dumps(page))
    with pytest.raises(ValueError, match="Disabled control"):
        score(tmp_path, annotations)
