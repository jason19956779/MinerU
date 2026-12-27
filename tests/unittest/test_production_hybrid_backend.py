"""Unit tests for Stage 4A/4B production Hybrid backend and DocVortex projection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from docvortex.postprocess.hybrid import project_hybrid_middle_json

from mineru.backend.analyze import _remap_page_containers, _validate_analyze
from mineru.backend.postprocess import document as postprocess_document
from mineru.backend.postprocess import paragraph_continuation as pc
from mineru.config import LLMAidedConfig
from mineru.integrations.docvortex import build_metadata
from mineru.types import BlockType, ModelJson, Producer


def _raw_text_block(index: int, text: str, x0: float = 0.1, y0: float = 0.1) -> dict[str, Any]:
    return {
        "type": BlockType.TEXT,
        "index": index,
        "bbox": [x0, y0, x0 + 0.35, y0 + 0.12],
        "content": [{"type": "text", "content": text}],
        "lines": [
            {"bbox": [x0, y0, x0 + 0.35, y0 + 0.015]},
            {"bbox": [x0, y0 + 0.02, x0 + 0.35, y0 + 0.035]},
        ],
    }


def test_build_metadata_supports_hybrid_tier() -> None:
    meta = build_metadata(effort="hybrid", parse_mode="txt")
    assert meta == {"mineru": {"tier": "hybrid", "parse_mode": "txt"}}


def test_validate_analyze_rejects_hybrid_non_pdf_and_remaps_containers() -> None:
    _validate_analyze("hybrid", "pdf", None)
    with pytest.raises(ValueError, match="PDF"):
        _validate_analyze("hybrid", "html", None)

    remapped = _remap_page_containers({0: [[0.1, 0.2, 0.5, 0.6]]}, [18])
    assert remapped == {18: [[0.1, 0.2, 0.5, 0.6]]}
    assert _remap_page_containers({0: [[0.1, 0.2, 0.5, 0.6]]}, None) == {0: [[0.1, 0.2, 0.5, 0.6]]}


def test_project_hybrid_middle_json_preserves_extensions_and_model() -> None:
    extensions = build_metadata(effort="hybrid", parse_mode="txt")
    model = ModelJson(
        pages=[
            [_raw_text_block(0, "GPT-2 (Radford et al.")],
            [_raw_text_block(0, "2019) first demonstrated zero-shot transfer.")],
        ],
        page_index_map=[2, 3],
        metadata={"file_suffix": "pdf", "producer": Producer(name="mineru", version="test")},
        extensions=extensions,
    )
    snapshot = model.to_dict()
    middle, report = project_hybrid_middle_json(model, continuation_resolver=lambda _c: "continue")

    assert model.to_dict() == snapshot
    assert middle.extensions == extensions
    assert [page.page_idx for page in middle.pages] == [2, 3]
    assert middle.pages[1].blocks[0].continues_prev is True
    assert report["paragraph_links"]["rescued"] == ["3/0"]


def test_postprocess_document_routes_hybrid_vs_standard(monkeypatch: pytest.MonkeyPatch) -> None:
    extensions = build_metadata(effort="hybrid", parse_mode="txt")
    model = ModelJson(
        pages=[[_raw_text_block(0, "Hello world.")]],
        page_index_map=[0],
        metadata={"file_suffix": "pdf", "producer": Producer(name="mineru", version="test")},
        extensions=extensions,
    )
    calls: list[str] = []
    fake_resolver = object()

    def _fake_hybrid(
        m: ModelJson,
        *,
        continuation_resolver: Any = None,
        resolver_mode: str = "hybrid",
        page_containers: Any = None,
        pdf_document: Any = None,
        ocr_page_indices: Any = None,
    ) -> tuple[Any, dict[str, Any]]:
        assert continuation_resolver is fake_resolver
        assert resolver_mode == "hybrid"
        assert page_containers == {0: [[0.1, 0.1, 0.5, 0.5]]}
        assert pdf_document is None
        calls.append("hybrid")
        return orig_build(m), {}

    def _fake_standard(m: ModelJson) -> Any:
        calls.append("standard")
        return orig_build(m)

    orig_build = postprocess_document.build_middle_json
    monkeypatch.setattr("docvortex.postprocess.hybrid.project_hybrid_middle_json", _fake_hybrid)
    monkeypatch.setattr(pc, "get_sat_onnx_resolver", lambda: fake_resolver)
    monkeypatch.setattr(postprocess_document, "build_middle_json", _fake_standard)

    cfg = LLMAidedConfig()
    postprocess_document.model_json_to_middle_json(
        model, llm_aided_config=cfg, effort="hybrid", page_containers={0: [[0.1, 0.1, 0.5, 0.5]]}
    )
    postprocess_document.model_json_to_middle_json(model, llm_aided_config=cfg, effort="high")
    assert calls == ["hybrid", "standard"]


def test_sat_onnx_resolver_singleton_lifecycle() -> None:
    pc.shutdown_sat_onnx_resolver()
    first = pc.get_sat_onnx_resolver()
    second = pc.get_sat_onnx_resolver()
    assert first is second
    pc.shutdown_sat_onnx_resolver()
    third = pc.get_sat_onnx_resolver()
    assert third is not first
    pc.shutdown_sat_onnx_resolver()


def test_hybrid_first_class_tier_wiring() -> None:
    from mineru.parser import api_server
    from mineru.parser.mineru_parser import MinerUParser
    from mineru.parser.server_tiers import model_tier_for_server_tiers, parse_server_tier
    from mineru.parser.tier import effort_for_tier
    from mineru.types import TIERS, TIERS_BY_SERVER_TIER, validate_tier

    assert "hybrid" in TIERS
    assert TIERS == ("flash", "basic", "standard", "advanced", "hybrid")
    assert validate_tier("hybrid") == "hybrid"
    assert effort_for_tier("hybrid") == "hybrid"
    assert model_tier_for_server_tiers(("hybrid",)) == "standard"
    assert "hybrid" in TIERS_BY_SERVER_TIER["standard"]
    assert "hybrid" in TIERS_BY_SERVER_TIER["advanced"]
    assert parse_server_tier("hybrid") == ("flash", "basic", "standard", "hybrid")
    tier_infos = api_server._tiers_for_server_tier("hybrid")
    assert len(tier_infos) == 1 and tier_infos[0]["id"] == "hybrid"
    parser = MinerUParser(tier="hybrid", parse_mode="txt")
    assert parser.tier == "hybrid" and parser.effort == "hybrid"


def test_unprepared_sat_keeps_standard_and_rejects_explicit_hybrid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mineru.config import get_config
    from mineru.model.registry import require_sat_files
    from mineru.parser import api_server
    from mineru.parser.server_tiers import parse_server_tier

    monkeypatch.setattr(get_config().model, "base_dir", str(tmp_path))
    assert parse_server_tier("standard") == ("flash", "basic", "standard")
    with pytest.raises(FileNotFoundError, match="models download --tier hybrid"):
        require_sat_files()
    with pytest.raises(api_server.ParseServerStartupError, match="sat-3l-sm"):
        api_server.create_app(tiers=("hybrid",))


def test_pinned_download_verifies_content_before_replacement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import hashlib

    from mineru.config import get_config
    from mineru.model.download import ModelRepo, download_model_repo, verify_model_repo

    monkeypatch.setattr(get_config().model, "base_dir", str(tmp_path))
    source = tmp_path / "cached"
    source.write_bytes(b"good")
    repo = ModelRepo(
        name="sample",
        repos={"huggingface": "org/sample"},
        revision="a" * 40,
        paths={"weights": "model.onnx"},
        download_mode="required_paths",
        sha256={"model.onnx": hashlib.sha256(b"good").hexdigest()},
    )

    def download(*, repo_id: str, filename: str, revision: str) -> str:
        assert (repo_id, filename, revision) == ("org/sample", "model.onnx", "a" * 40)
        return str(source)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    root = download_model_repo(repo, source="huggingface")
    assert verify_model_repo(repo).ready
    source.write_bytes(b"oops")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        download_model_repo(repo, source="huggingface")
    assert (root / "model.onnx").read_bytes() == b"good"
    (root / "model.onnx").write_bytes(b"bad")
    assert not verify_model_repo(repo).ready


def test_hybrid_pipeline_metadata_survives_zip_outside_middle_json(tmp_path: Path) -> None:
    from mineru.parser.api_client import _parse_result_from_zip_bytes
    from mineru.parser.base import ParseResult
    from mineru.parser.task_outputs import build_task_output

    model = ModelJson(
        pages=[[_raw_text_block(0, "Complete sentence.")]],
        page_index_map=[0],
        metadata={"file_suffix": "pdf", "producer": Producer(name="mineru", version="test")},
        extensions=build_metadata(effort="hybrid", parse_mode="txt"),
    )
    info: dict[str, Any] = {}
    middle = postprocess_document._build_middle_json(model, effort="hybrid", pipeline_metadata=info)
    assert info["paragraph_linking"]["rescued"] == 0
    assert len(info["paragraph_linking"]["models"]) == 2
    result = ParseResult(middle, pipeline_metadata=info)
    bundle = build_task_output(result, ["default"], tmp_path)
    restored = _parse_result_from_zip_bytes(bundle, include_images=True)
    assert restored.pipeline_metadata == info
    assert restored.middle_json.extensions == {"mineru": {"tier": "hybrid", "parse_mode": "txt"}}
