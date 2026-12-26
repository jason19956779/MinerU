"""Synthetic checks for the release review lock."""

import pytest

from tools.hybrid_series.release_review import validate


def test_release_review_decisions() -> None:
    task = {
        "pack_id": "pack",
        "case_index": 0,
        "split": "holdout",
        "sha256": "abc",
        "page_1based": 1,
        "slug": "test",
        "subtask": "math",
        "item_key": "source-0",
        "stable_id": "test-0",
        "allowed_labels": [1, 2, 3],
    }
    vote = dict(task, gold_label=1, review_note="0.01")
    for label in (1, 2, 3):
        assert validate([task], [dict(vote, gold_label=label)]) == {("math", label): 1}
    for votes in ([], [vote, vote], [dict(vote, review_note="  ")], [dict(vote, page_1based=2)], [dict(vote, gold_label=4)]):
        with pytest.raises(ValueError):
            validate([task], votes)
    with pytest.raises(ValueError):
        validate([task, task], [vote])
