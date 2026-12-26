"""Step 5 promotion tests: default-off flags, sync/async equation retry, analyze parity, and import isolation."""

from __future__ import annotations

import ast
import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from mineru.backend.analysis.pdf.dual_tier_ocr import _dual_tier_ocr_enabled
from mineru.backend.analysis.pdf.equation_retry import (
    aio_retry_suspicious_equation_limits,
    apply_corrected_equation_limit,
    extract_native_upper_digit,
    is_suspicious_equation_limit,
    retry_suspicious_equation_limits,
)
from mineru.backend.analysis.pdf.tables import _slanet_native_tables_enabled, _vector_banded_tables_enabled


def test_rc23_inference_flags_default_off_and_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    for env_name, fn in (
        ("MINERU_SLANET_NATIVE_TABLES", _slanet_native_tables_enabled),
        ("MINERU_VECTOR_BANDED_TABLES", _vector_banded_tables_enabled),
        ("MINERU_DUAL_TIER_OCR", _dual_tier_ocr_enabled),
    ):
        monkeypatch.delenv(env_name, raising=False)
        assert fn() is False, f"{env_name} must default to False"
        monkeypatch.setenv(env_name, "0")
        assert fn() is False
        monkeypatch.setenv(env_name, "1")
        assert fn() is True
        monkeypatch.setenv(env_name, "true")
        assert fn() is True


def test_equation_retry_logic_and_sync_async_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    bad = r"\sum_{i=1}^{n} \left. f \right\}_{k=4}^{=4} = 0"
    good = r"\sum_{i=1}^{n} \left. f \right\}_{k=4}^{4} = 0"
    assert is_suspicious_equation_limit(bad) is True
    assert is_suspicious_equation_limit(good) is False
    assert apply_corrected_equation_limit(bad, good, "4") == good
    # Disagreeing digit must reject
    assert apply_corrected_equation_limit(bad, good, "5") == bad
    # Operator macro difference alone is tolerated while preserving original macro
    bad_op = r"\mathrm{Top}(x) + \}_{k=4}^{=4}"
    good_op = r"\operatorname{Top}(x) + \}_{k=4}^{4}"
    assert apply_corrected_equation_limit(bad_op, good_op, "4") == r"\mathrm{Top}(x) + \}_{k=4}^{4}"

    chars = [
        {"char": "}", "bbox": (10.0, 10.0, 15.0, 20.0), "origin": (10.0, 18.0), "rotation": 0.0, "writing_angle": 0.0},
        {"char": "4", "bbox": (15.5, 6.0, 20.0, 13.0), "origin": (15.5, 11.0), "rotation": 0.0, "writing_angle": 0.0},
    ]
    assert extract_native_upper_digit(chars) == "4"

    class _FakeRender:
        def __init__(self, img: Image.Image) -> None:
            self.pil_image = img

    class _FakePage:
        rotation = 0
        size = (72.0, 72.0)

        def get_chars(self) -> list[dict[str, Any]]:
            return chars

    class _FakePDF:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def __getitem__(self, _idx: int) -> _FakePage:
            return _FakePage()

        def render_page(self, _idx: int, **_kw: Any) -> _FakeRender:
            return _FakeRender(Image.new("RGB", (400, 400), (255, 255, 255)))

        def close(self) -> None:
            pass

    class _FakePredictor:
        def batch_extract_with_layout(self, **_kw: Any) -> list[list[dict[str, Any]]]:
            return [[{"type": "equation", "content": good}]]

        async def aio_batch_extract_with_layout(self, **_kw: Any) -> list[list[dict[str, Any]]]:
            return [[{"type": "equation", "content": good}]]

    import mineru.backend.analysis.pdf.equation_retry as eq_mod

    monkeypatch.setattr(eq_mod, "PDFDocument", _FakePDF)
    base_img = Image.new("RGB", (200, 200), (255, 255, 255))

    sync_batch = [[{"type": "equation", "bbox": [0.0, 0.0, 1.0, 1.0], "content": bad}]]
    assert retry_suspicious_equation_limits(b"%PDF", 0, [0], sync_batch, [base_img], _FakePredictor()) == 1
    assert sync_batch[0][0]["content"] == good

    async_batch = [[{"type": "equation", "bbox": [0.0, 0.0, 1.0, 1.0], "content": bad}]]
    assert asyncio.run(aio_retry_suspicious_equation_limits(b"%PDF", 0, [0], async_batch, [base_img], _FakePredictor())) == 1
    assert async_batch[0][0]["content"] == good

    monkeypatch.setenv("MINERU_HYBRID_EQUATION_RETRY", "0")
    disabled_batch = [[{"type": "equation", "bbox": [0.0, 0.0, 1.0, 1.0], "content": bad}]]
    assert retry_suspicious_equation_limits(b"%PDF", 0, [0], disabled_batch, [base_img], _FakePredictor()) == 0
    assert disabled_batch[0][0]["content"] == bad


def test_aio_doc_analyze_forwards_hybrid_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    from mineru.backend import analyze as analyze_mod
    from mineru.backend.analysis.contracts import AnalysisResult

    captured: dict[str, Any] = {}

    async def _fake_aio_analyze_pdf(*_a: Any, **_kw: Any) -> AnalysisResult:
        return AnalysisResult(
            model_list=[[]],
            effort="hybrid",
            parse_mode="txt",
            elapsed=0.1,
            page_containers={0: [[0.1, 0.1, 0.5, 0.5]]},
        )

    async def _fake_aio_m2m(model_json: Any, **kwargs: Any) -> Any:
        captured["model_json"] = model_json
        captured.update(kwargs)
        return SimpleNamespace(pages=[])

    monkeypatch.setattr("mineru.model.vlm.client.uses_native_async_vlm", lambda _cfg=None: True)
    monkeypatch.setattr("mineru.backend.analysis.pdf.pipeline.aio_analyze_pdf", _fake_aio_analyze_pdf)
    monkeypatch.setattr("mineru.backend.postprocess.document.aio_model_json_to_middle_json", _fake_aio_m2m)
    monkeypatch.setattr(analyze_mod, "_resolve_pdf_audit", lambda *_a, **_kw: None)
    monkeypatch.setattr("docvortex.export.attach_pdf_asset_manifest", lambda _mj: None)
    monkeypatch.setattr(
        analyze_mod,
        "read_source_properties",
        lambda *_a, **_kw: SimpleNamespace(model_copy=lambda deep=True: {}),
    )
    monkeypatch.setattr(
        analyze_mod,
        "_build_model_json",
        lambda *_a, **_kw: SimpleNamespace(metadata=SimpleNamespace(file_suffix="pdf")),
    )

    meta: dict[str, object] = {}
    asyncio.run(
        analyze_mod.aio_doc_analyze(
            b"%PDF-fake",
            effort="hybrid",
            parse_mode="txt",
            page_index_map=[3],
            pipeline_metadata=meta,
        )
    )
    assert captured["effort"] == "hybrid"
    assert captured["page_containers"] == {3: [[0.1, 0.1, 0.5, 0.5]]}
    assert captured["pipeline_metadata"] is meta
    assert captured["pdf_bytes"] == b"%PDF-fake"


def test_production_packages_have_zero_lab_imports() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    roots = [
        repo_root / "mineru",
        repo_root.parent / "DocVortex" / "src" / "docvortex",
    ]
    forbidden: list[str] = []
    for root in roots:
        for py_file in sorted(root.rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        if top in {"experiment", "benchmark"}:
                            forbidden.append(f"{py_file}:{node.lineno}: import {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    top = node.module.split(".")[0]
                    if top in {"experiment", "benchmark"}:
                        forbidden.append(f"{py_file}:{node.lineno}: from {node.module}")
    assert not forbidden, "Forbidden lab imports in production:\n" + "\n".join(forbidden)
