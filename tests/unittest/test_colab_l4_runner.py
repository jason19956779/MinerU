"""Unit tests for the local Colab L4 runner and remote driver config/bundle logic."""

from __future__ import annotations

import json
import py_compile
import tarfile
from pathlib import Path

import pytest

from tools.colab_l4_runner import VALID_GPUS, build_bundle, parse_colab_usage, render_remote_launcher, to_wsl_path
from tools.colab_remote_driver import (
    DEFAULT_DEV6_CASES,
    load_driver_config,
    parse_dev6_cases,
    parse_profile,
    parse_stages,
)


def test_to_wsl_path_converts_windows_and_preserves_posix() -> None:
    assert to_wsl_path(r"C:\Users\alice\work\MinerU\tools\colab_l4_runner.py") == (
        "/mnt/c/Users/alice/work/MinerU/tools/colab_l4_runner.py"
    )
    assert to_wsl_path("D:/data/bundle.tar.gz") == "/mnt/d/data/bundle.tar.gz"
    assert to_wsl_path("/content/mineru_bundle.tar.gz") == "/content/mineru_bundle.tar.gz"


def test_driver_compiles_and_validates_config() -> None:
    driver_path = Path(__file__).resolve().parents[2] / "tools" / "colab_remote_driver.py"
    py_compile.compile(str(driver_path), doraise=True)

    assert parse_profile("FULL") == "full"
    assert parse_profile("torch-llama") == "torch-llama"
    assert parse_stages("unit, dev6, unit") == ["unit", "dev6"]
    assert parse_stages("g18, unit") == ["g18", "unit"]
    assert parse_dev6_cases("native,math,native") == ["native", "math"]

    cfg = load_driver_config(
        {
            "COLAB_PROFILE": "onnx-llama",
            "COLAB_STAGES": "unit,entrypoints",
            "COLAB_DEV6_CASES": "native,notes",
            "COLAB_DEV6_BATCHES": "1",
            "COLAB_DEV6_ITERS": "2",
        }
    )
    assert cfg["profile"] == "onnx-llama"
    assert cfg["stages"] == ["unit", "entrypoints"]
    assert cfg["dev6_cases"] == ["native", "notes"]
    assert cfg["dev6_batches"] == 1
    assert cfg["dev6_iters"] == 2

    with pytest.raises(ValueError, match="Unsupported COLAB_PROFILE"):
        parse_profile("invalid-profile")
    with pytest.raises(ValueError, match="Unsupported stage"):
        parse_stages("unit,bogus")
    with pytest.raises(ValueError, match="Unknown dev6 case"):
        parse_dev6_cases("native,unknown")
    with pytest.raises(ValueError, match="must be >= 1"):
        load_driver_config({"COLAB_DEV6_BATCHES": "0"})


def test_render_remote_launcher_embeds_env_and_driver() -> None:
    source = render_remote_launcher({"COLAB_PROFILE": "full", "COLAB_STAGES": "unit"}, "/content/colab_remote_driver.py")
    compile(source, "<launcher>", "exec")
    assert "COLAB_PROFILE" in source
    assert "/content/colab_remote_driver.py" in source

    chunked = render_remote_launcher(
        {"COLAB_PROFILE": "full"},
        "/content/colab_remote_driver.py",
        reassemble_target="/content/mineru_bundle.tar.gz",
        chunk_paths=["/content/mineru_bundle.tar.gz.part000", "/content/mineru_bundle.tar.gz.part001"],
        expected_sha256="a" * 64,
    )
    compile(chunked, "<launcher_chunked>", "exec")
    assert "part000" in chunked and "part001" in chunked and ("a" * 64) in chunked
    assert "Bundle SHA-256 mismatch" in chunked


def _make_synthetic_roots(tmp_path: Path) -> tuple[Path, Path]:
    """Create minimal synthetic MinerU/DocVortex trees so bundle tests do not depend on benchmark/archive."""
    docvortex_root = tmp_path / "DocVortex"
    mineru_root = tmp_path / "MinerU"

    def _touch(path: Path, text: str = "x\n") -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def _touch_bytes(path: Path, data: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    # DocVortex tree + noise dirs/fixtures that must be excluded.
    _touch(docvortex_root / "pyproject.toml", "[project]\nname='docvortex'\n")
    _touch(docvortex_root / "src" / "docvortex" / "postprocess" / "hybrid" / "refinement.py")
    _touch(docvortex_root / "src" / "docvortex" / "__pycache__" / "junk.pyc")
    _touch(docvortex_root / "schemas" / "middle.json", "{}")
    _touch(docvortex_root / "tools" / "helper.py")
    _touch(docvortex_root / "tests" / "test_sample.py")
    _touch(docvortex_root / "tests" / "fixtures" / "baige_text_list_continuation.json", "{}")
    _touch(docvortex_root / "tests" / "fixtures" / "extra_fixture.json", "{}")
    _touch(docvortex_root / "tests" / "benchmarks" / "bench.py")

    # MinerU tree + noise dirs that must be excluded.
    for rel in (
        "pyproject.toml",
        "downstream/compatibility.toml",
        "scripts/ci/install_docvortex_from_manifest.py",
        "tools/step5_prod_qual.py",
        "tools/colab_remote_driver.py",
        "tools/hybrid_series/__init__.py",
        "tools/hybrid_series/score_assignment_review.py",
        "mineru/backend/analyze.py",
        "tests/test_mineru.py",
        "experiment/secret_exp.py",
        ".git/HEAD",
        ".venv/bin/python",
    ):
        _touch(mineru_root / rel)
    _touch(mineru_root / "mineru" / "__pycache__" / "cached.pyc")

    # Synthetic dev6 PDFs.
    dev6_dir = mineru_root / "benchmark" / "archive" / "rc2-final01" / "input"
    for case in DEFAULT_DEV6_CASES:
        _touch_bytes(dev6_dir / f"{case}.pdf", f"%PDF-1.4 {case}\n".encode("ascii"))

    # Synthetic g18 plan + 27 PDFs.
    g18_src = tmp_path / "g18_pdfs"
    jobs: list[dict[str, str]] = []
    for idx in range(27):
        sha12 = f"{idx:012x}"
        pdf_path = g18_src / f"{sha12}.pdf"
        _touch_bytes(pdf_path, f"%PDF-1.4 g18-{idx}\n".encode("ascii"))
        jobs.append(
            {
                "sha12": sha12,
                "sha256": f"{sha12}{'0' * 52}",
                "suite": "g18",
                "path": str(pdf_path),
            }
        )
    g18_plan_path = mineru_root / "benchmark" / "archive" / "rc2-g18-01" / "g18_plan.json"
    _touch(g18_plan_path, json.dumps({"jobs": jobs}))
    return mineru_root, docvortex_root


def test_build_bundle_dev6_contents_and_exclusions(tmp_path: Path) -> None:
    mineru_root, docvortex_root = _make_synthetic_roots(tmp_path)
    bundle_path = tmp_path / "mineru_dev6.tar.gz"

    summary = build_bundle(
        bundle_path,
        mineru_root=mineru_root,
        docvortex_root=docvortex_root,
        include_dev6=True,
    )
    assert bundle_path.is_file()
    assert summary["corpora"] == ["dev6"]
    assert summary["file_count"] > 0
    assert len(summary["sha256"]) == 64

    with tarfile.open(bundle_path, "r:gz") as tf:
        names = set(tf.getnames())
        for required in (
            "DocVortex/src/docvortex/postprocess/hybrid/refinement.py",
            "MinerU/mineru/backend/analyze.py",
            "MinerU/downstream/compatibility.toml",
            "MinerU/tools/colab_remote_driver.py",
            "data/manifest.json",
            *(f"data/dev6/{case}.pdf" for case in DEFAULT_DEV6_CASES),
        ):
            assert required in names, f"Missing {required} in bundle"

        for name in names:
            parts = name.split("/")
            assert ".git" not in parts, f".git leaked: {name}"
            assert ".venv" not in parts, f".venv leaked: {name}"
            assert "__pycache__" not in parts, f"__pycache__ leaked: {name}"
            assert not name.startswith("MinerU/experiment/"), f"experiment leaked: {name}"
            if name.startswith("DocVortex/tests/fixtures/"):
                assert name == "DocVortex/tests/fixtures/baige_text_list_continuation.json", f"extra fixture leaked: {name}"

        manifest_member = tf.extractfile("data/manifest.json")
        assert manifest_member is not None
        manifest = json.loads(manifest_member.read().decode("utf-8"))
        assert manifest["corpora"] == ["dev6"]
        for rel in manifest["dev6"].values():
            assert rel.startswith("data/")
            assert ":" not in rel and "\\" not in rel


def test_parse_colab_usage_extracts_numeric_fields() -> None:
    assert "G4" in VALID_GPUS
    sample = "Current balance: 198.42 compute units\nUsage rate: 4.52/hr\nActive assignments: 1\n"
    parsed = parse_colab_usage(sample)
    assert parsed["balance_cu"] == 198.42
    assert parsed["usage_rate_cu_per_hr"] == 4.52
    assert parsed["active_assignments"] == 1


def test_build_bundle_g18_includes_all_27_pdfs(tmp_path: Path) -> None:
    mineru_root, docvortex_root = _make_synthetic_roots(tmp_path)
    bundle_path = tmp_path / "mineru_g18.tar.gz"

    summary = build_bundle(
        bundle_path,
        mineru_root=mineru_root,
        docvortex_root=docvortex_root,
        include_g18=True,
    )
    assert summary["corpora"] == ["g18"]
    with tarfile.open(bundle_path, "r:gz") as tf:
        manifest_member = tf.extractfile("data/manifest.json")
        assert manifest_member is not None
        manifest = json.loads(manifest_member.read().decode("utf-8"))
        jobs = manifest["g18"]["jobs"]
        assert len(jobs) == 27
        names = set(tf.getnames())
        for job in jobs:
            rel = job["path"]
            assert rel.startswith("data/g18/") and ":" not in rel and "\\" not in rel
            assert rel in names


def test_build_bundle_no_tests_excludes_test_trees(tmp_path: Path) -> None:
    mineru_root, docvortex_root = _make_synthetic_roots(tmp_path)
    bundle_path = tmp_path / "mineru_notests.tar.gz"

    summary = build_bundle(
        bundle_path,
        mineru_root=mineru_root,
        docvortex_root=docvortex_root,
        include_tests=False,
    )
    assert summary["file_count"] > 0
    with tarfile.open(bundle_path, "r:gz") as tf:
        names = set(tf.getnames())
        assert "DocVortex/src/docvortex/postprocess/hybrid/refinement.py" in names
        assert "MinerU/mineru/backend/analyze.py" in names
        assert not any(n.startswith("DocVortex/tests/") for n in names)
        assert not any(n.startswith("DocVortex/tools/") for n in names)
        assert not any(n.startswith("MinerU/tests/") for n in names)
