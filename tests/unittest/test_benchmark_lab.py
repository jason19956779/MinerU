"""Private benchmark storage contracts using synthetic data."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from tools.benchmark_lab import checkout, freeze, register
from tools.hybrid_series.reviewed_ocr.score_g09 import split_marker


def test_snapshot_round_trip(tmp_path: Path) -> None:
    root = tmp_path / "benchmark"
    src = tmp_path / "work"
    src.mkdir()
    (src / "proof.md").write_bytes(b"one")
    freeze(root, "one", src)
    (src / "proof.md").write_bytes(b"two")
    freeze(root, "two", src)
    checkout(root, "one", ["proof.md"])
    assert (tmp_path / "experiment/proof.md").read_bytes() == b"one"
    with pytest.raises(ValueError):
        checkout(root, "two", ["proof.md"])
    with pytest.raises(ValueError):
        checkout(root, "two", ["../work/proof.md"])
    with pytest.raises(ValueError):
        freeze(root, "one", src)
    (root / "archive/one/proof.md").write_bytes(b"bad")
    with pytest.raises(ValueError, match="changed"):
        register(root, root / "manifests/one.json", root / "archive/one")


def test_measurements(tmp_path: Path) -> None:
    root = tmp_path / "benchmark"
    source = tmp_path / "sample"
    source.mkdir()
    path = source / "measurements.jsonl"
    entry = {
        "protocol": "text1",
        "reference_sha256": "1" * 64,
        "split": "dev",
        "metric": "exact",
        "unit": "matches",
        "run": "run1",
        "arm": "candidate",
        "value": 0,
        "denominator": 0,
        "evidence": "score.json",
    }
    path.write_text(json.dumps(entry))
    with pytest.raises(ValueError):
        freeze(root, "trial", source)
    entry["denominator"] = 1
    path.write_text(json.dumps(entry))
    with pytest.raises(sqlite3.IntegrityError):
        freeze(root, "trial", source)
    (source / "score.json").write_text("{}")
    freeze(root, "trial", source)
    register(root, root / "manifests/trial.json", root / "archive/trial")
    with closing(sqlite3.connect(root / "catalog.sqlite3")) as db:
        assert db.execute("SELECT value,denominator FROM measurements").fetchall() == [(0, 1)]


def test_automated_pack_and_invalid_answer(tmp_path: Path) -> None:
    root = tmp_path / "benchmark"
    src = tmp_path / "sample"
    pack = src / "hybrid_series/gold_verification/G02_ocr_routing"
    pack.mkdir(parents=True)
    task = {
        "stable_id": "a",
        "pack_id": pack.name,
        "sha256": "a" * 64,
        "case_index": 0,
        "item_key": "x",
        "page_1based": 1,
        "split": "dev",
        "proposal_label": 0,
    }
    (pack / "tasks.jsonl").write_text(json.dumps(task))
    answers = pack / "gold.jsonl"
    answers.write_text(json.dumps({**task, "page_1based": 2}))
    with pytest.raises(ValueError, match="Mismatched"):
        freeze(root, "trial", src)
    answers.write_text(json.dumps({**task, "review_status": "approved", "gold_label": 0}))
    freeze(root, "trial", src)
    with closing(sqlite3.connect(root / "catalog.sqlite3")) as db:
        assert db.execute("SELECT origin,decision FROM reviews").fetchall() == [("automated", "0")]


def test_marker_identity() -> None:
    assert split_marker("¹ Text") == ("1", "Text")
    assert split_marker("† Source") == ("†", "Source")
    assert split_marker("Body") == ("", "Body")
