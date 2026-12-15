"""Unit tests for MinerU Hybrid-mode paragraph resolvers and offline benchmark harness."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from tools.compare_pdf_pipeline import _load_paragraph_resolvers


def _load_benchmark_module() -> Any:
    path = Path(__file__).resolve().parents[2] / "tools" / "benchmark_paragraph_linking.py"
    spec = importlib.util.spec_from_file_location("_mineru_benchmark_paragraph_linking", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@dataclass
class _FakeInput:
    name: str
    type: str = "tensor(int64)"


class _FakeEncoding:
    def __init__(self, ids: list[int], offsets: list[tuple[int, int]]) -> None:
        self.ids = ids
        self.offsets = offsets
        self.attention_mask = [1] * len(ids)


class _FakeTokenizer:
    """Character-chunk fake tokenizer with exact offsets for offline seam tests."""

    def encode(self, text: str, pair: str | None = None) -> _FakeEncoding:
        full = text if pair is None else f"{text} {pair}"
        ids = list(range(1, len(full) + 1))
        offsets = [(i, i + 1) for i in range(len(full))]
        return _FakeEncoding(ids, offsets)


class _FakeSaTSession:
    def __init__(self, seam_logit: float) -> None:
        self.seam_logit = seam_logit
        self.last_feed: dict[str, np.ndarray] | None = None

    def get_inputs(self) -> list[_FakeInput]:
        return [_FakeInput("input_ids"), _FakeInput("attention_mask")]

    def run(self, _outputs: Any, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.last_feed = feed
        seq_len = int(feed["input_ids"].shape[1])
        logits = np.full((1, seq_len, 1), -5.0, dtype=np.float32)
        logits[0, :, 0] = self.seam_logit
        return [logits]


class _FakeEncoderSession:
    def __init__(self, logits: list[float]) -> None:
        self.logits = logits

    def get_inputs(self) -> list[_FakeInput]:
        return [_FakeInput("input_ids"), _FakeInput("attention_mask")]

    def run(self, _outputs: Any, _feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        return [np.asarray([self.logits], dtype=np.float32)]


@pytest.mark.parametrize(
    ("seam_logit", "expected_decision"),
    [
        (-3.0, "continue"),
        (0.0, "uncertain"),
        (3.0, "separate"),
    ],
)
def test_sat_onnx_resolver_two_threshold_mapping(seam_logit: float, expected_decision: str) -> None:
    resolvers = _load_paragraph_resolvers()
    resolver = resolvers.SaTOnnxResolver(
        session=_FakeSaTSession(seam_logit),
        tokenizer=_FakeTokenizer(),
        continue_threshold=0.25,
        separate_threshold=0.75,
    )
    cand = SimpleNamespace(
        previous_tail="scaling factor of approximately",
        next_head="1.5× relative to English",
    )
    res = resolver(cand)
    assert res["decision"] == expected_decision
    assert 0.0 <= res["p_boundary"] <= 1.0
    assert res["score"] == pytest.approx(1.0 - res["p_boundary"], abs=1e-5)


def test_sat_onnx_resolver_normalizes_hyphenation_at_seam() -> None:
    resolvers = _load_paragraph_resolvers()
    left_norm, joined = resolvers._join_seam_text("work-", "flow of writing")
    assert left_norm == "work"
    assert joined == "workflow of writing"


def test_resolve_tokenizer_path_falls_back_to_base_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import huggingface_hub

    resolvers = _load_paragraph_resolvers()
    model_dir = tmp_path / "sat-3l-sm"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"base_model": "xlm-roberta-base"}', encoding="utf-8")
    expected_tok = tmp_path / "xlmr_tokenizer.json"
    expected_tok.write_text("{}", encoding="utf-8")

    calls: list[tuple[str, str, bool]] = []

    def fake_download(*, repo_id: str, filename: str, local_files_only: bool = False) -> str:
        calls.append((repo_id, filename, local_files_only))
        return str(expected_tok)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    resolved = resolvers._resolve_tokenizer_path(model_dir, local_files_only=True)
    assert resolved == expected_tok
    assert calls == [("xlm-roberta-base", "tokenizer.json", True)]


def test_sat_onnx_resolver_handles_float16_attention_mask() -> None:
    resolvers = _load_paragraph_resolvers()
    session = _FakeSaTSession(-3.0)
    session.get_inputs = lambda: [  # type: ignore[method-assign]
        _FakeInput("input_ids", "tensor(int64)"),
        _FakeInput("attention_mask", "tensor(float16)"),
    ]
    resolver = resolvers.SaTOnnxResolver(session=session, tokenizer=_FakeTokenizer())
    res = resolver({"previous_tail": "a factor of", "next_head": "1.5× the baseline"})
    assert res["decision"] == "continue"
    assert session.last_feed is not None
    assert session.last_feed["attention_mask"].dtype == np.float16


@pytest.mark.parametrize(
    ("logits", "expected_decision"),
    [
        ([-2.0, 2.0], "continue"),
        ([0.1, 0.0], "uncertain"),
        ([2.0, -2.0], "separate"),
    ],
)
def test_encoder_onnx_resolver_decisions_and_calibration(logits: list[float], expected_decision: str, tmp_path: Path) -> None:
    resolvers = _load_paragraph_resolvers()
    resolver = resolvers.EncoderOnnxResolver(
        session=_FakeEncoderSession(logits),
        tokenizer=_FakeTokenizer(),
        continue_threshold=0.65,
        separate_threshold=0.35,
    )
    cand = SimpleNamespace(
        previous_tail="GPT-2 (Radford et al.",
        next_head="2019) first demonstrated",
    )
    res = resolver(cand)
    assert res["decision"] == expected_decision
    assert 0.0 <= res["p_continue"] <= 1.0

    cal_path = tmp_path / "calibration.json"
    cal_path.write_text(
        '{"intercept": -2.0, "weights": {"p_text": 4.0, "next_starts_bold": -3.0}}',
        encoding="utf-8",
    )
    calibrated = resolvers.EncoderOnnxResolver(
        session=_FakeEncoderSession([-2.0, 2.0]),
        tokenizer=_FakeTokenizer(),
        calibration_path=cal_path,
    )
    bold_neg = SimpleNamespace(
        previous_tail="four components:",
        next_head="Completeness.",
        next_starts_bold=True,
    )
    assert calibrated(bold_neg)["decision"] == "separate"


def test_build_resolver_policies_and_validation() -> None:
    resolvers = _load_paragraph_resolvers()
    assert resolvers.build_resolver("baseline") == ("disabled", None)
    assert resolvers.build_resolver("hybrid") == ("hybrid", None)
    mode, sat = resolvers.build_resolver("sat-onnx", local_files_only=True)
    assert mode == "hybrid" and isinstance(sat, resolvers.SaTOnnxResolver)
    mode_only, sat_only = resolvers.build_resolver("sat-onnx-only", local_files_only=True)
    assert mode_only == "resolver_only" and isinstance(sat_only, resolvers.SaTOnnxResolver)
    with pytest.raises(ValueError, match="paragraph-model-dir"):
        resolvers.build_resolver("encoder-onnx")


def test_benchmark_compute_metrics_and_jsonl_roundtrip(tmp_path: Path) -> None:
    resolvers = _load_paragraph_resolvers()
    bench = _load_benchmark_module()

    jsonl_path = tmp_path / "candidates.jsonl"
    records = [{"source_file": "a.json", "key": "1/0", "candidate": "0/1"}]
    assert resolvers.write_candidates_jsonl(jsonl_path, records) == 1
    assert resolvers.read_candidates_jsonl(jsonl_path) == records

    gold = [
        {"source_file": "a", "key": "1/0", "candidate": "0/1", "label": 1, "regime": "mid_sentence"},
        {"source_file": "a", "key": "2/0", "candidate": "1/2", "label": 1, "regime": "inter_sentence_same_para"},
        {"source_file": "a", "key": "3/0", "candidate": "2/3", "label": 0, "regime": "hard_negative"},
        {"source_file": "a", "key": "4/0", "candidate": "3/4", "label": 0, "regime": "hard_negative"},
    ]
    preds = {("a", "1/0", "0/1"): True, ("a", "3/0", "2/3"): True}
    metrics = bench.compute_metrics(gold, preds, [1.0, 3.0, 2.0])
    assert (metrics["tp"], metrics["fp"], metrics["fn"], metrics["tn"]) == (1, 1, 1, 1)
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["false_merge_rate"] == 0.5
    assert metrics["per_regime"]["mid_sentence"]["recall"] == 1.0
    assert metrics["per_regime"]["inter_sentence_same_para"]["recall"] == 0.0
    assert metrics["per_regime"]["hard_negative"]["fmr"] == 0.5
    assert metrics["latency_ms_p50"] == 2.0


def test_load_page_containers_extracts_shaded_pdf_rects_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import docvortex.document.pdf as dpdf

    bench = _load_benchmark_module()
    pdf_file = tmp_path / "sample.pdf"
    pdf_file.write_bytes(b"%PDF-1.4")
    summary_path = tmp_path / "summary.json"
    summary_path.write_text('[{"slug": "s1", "source_pdf": "sample.pdf"}]', encoding="utf-8")

    fake_paths = [
        SimpleNamespace(bbox=(50.0, 100.0, 450.0, 250.0), fill_visible=True, fill_rgba=(200, 230, 250, 255)),
        SimpleNamespace(bbox=(50.0, 300.0, 450.0, 450.0), fill_visible=True, fill_rgba=(255, 255, 255, 255)),
    ]

    class _FakeDoc:
        def __init__(self, _path: str) -> None:
            self.closed = False

        def page_size(self, _idx: int) -> tuple[float, float]:
            return (500.0, 1000.0)

        def get_page_path_infos(self, _idx: int) -> list[Any]:
            return fake_paths

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(dpdf, "PDFDocument", _FakeDoc)
    gold = [{"source_file": "s1.json", "slug": "s1", "mode": "txt", "key": "1/0", "candidate": "0/1", "label": 0}]
    models = {"s1.json": SimpleNamespace(resolved_page_indices=[0, 1])}
    containers = bench._load_page_containers(gold, models, pdf_dir=tmp_path, capture_summary_path=summary_path)
    assert containers["s1.json"][0] == [[0.1, 0.1, 0.9, 0.25]]


def test_resolve_hf_model_dir_prefers_local_cache_before_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import huggingface_hub

    resolvers = _load_paragraph_resolvers()
    calls: list[bool] = []
    cached_dir = tmp_path / "cached_model"
    cached_dir.mkdir()

    def _cache_hit(**kwargs: Any) -> str:
        calls.append(bool(kwargs.get("local_files_only")))
        return str(cached_dir)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _cache_hit)
    assert resolvers._resolve_hf_model_dir("segment-any-text/sat-3l-sm", local_files_only=False) == cached_dir
    assert calls == [True]

    calls.clear()

    def _cache_miss_then_download(**kwargs: Any) -> str:
        local_only = bool(kwargs.get("local_files_only"))
        calls.append(local_only)
        if local_only:
            raise FileNotFoundError("not in local cache")
        return str(cached_dir)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _cache_miss_then_download)
    assert resolvers._resolve_hf_model_dir("segment-any-text/sat-3l-sm", local_files_only=False) == cached_dir
    assert calls == [True, False]

    calls.clear()
    with pytest.raises(FileNotFoundError):
        resolvers._resolve_hf_model_dir("segment-any-text/sat-3l-sm", local_files_only=True)
    assert calls == [True]
