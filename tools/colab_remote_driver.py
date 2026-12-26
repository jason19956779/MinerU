"""Remote test driver executed inside a Google Colab Linux VM (stdlib bootstrap only)."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
import tomllib
import urllib.request
from collections.abc import Mapping
from importlib.metadata import distributions
from pathlib import Path
from typing import Any

VALID_PROFILES: tuple[str, ...] = ("full", "torch-llama", "onnx-llama", "cpu")
VALID_STAGES: tuple[str, ...] = ("unit", "entrypoints", "dev6", "g18")
DEFAULT_DEV6_CASES: tuple[str, ...] = ("native", "notes", "mixed", "spanning", "scan", "math")

DOCVORTEX_UNIT_TESTS: tuple[str, ...] = (
    "tests/test_hybrid_refinement.py",
    "tests/test_hybrid_headings.py",
    "tests/test_replay_pdf_stage1b.py",
    "tests/test_replay_pdf_roles.py",
    "tests/test_replay_pdf_paragraphs.py",
    "tests/test_replay_pdf_integrated.py",
    "tests/test_pdf_classify_page_loading.py",
    "tests/test_text_list_continuation.py",
    "tests/unittest/test_pdf_classify.py",
    "tests/unittest/test_text_boundary_rules.py",
)

MINERU_UNIT_TESTS: tuple[str, ...] = (
    "tests/unittest/test_hybrid_v2_promotion.py",
    "tests/unittest/test_hybrid_v2_integration.py",
    "tests/unittest/test_production_hybrid_backend.py",
    "tests/unittest/test_nextgen_txt_optimizations.py",
    "tests/unittest/test_hybrid_layout_rescue.py",
    "tests/unittest/test_native_pdf_table_pipeline.py",
    "tests/unittest/test_backend_architecture.py",
    "tests/unittest/test_model_backend_selection.py",
    "tests/unittest/test_vlm_config.py",
    "tests/unittest/test_vlm_shared_lifecycle.py",
)

G19_OCR_NEEDLES: tuple[str, ...] = (
    "Procedure III",
    "will be generated",
    "requires it",
    "specified",
    "depend",
    "^{31}",
)


def parse_profile(raw: str) -> str:
    """Validate and normalize the requested dependency profile."""
    value = raw.strip().lower()
    if value not in VALID_PROFILES:
        raise ValueError(f"Unsupported COLAB_PROFILE={raw!r}. Expected one of: {', '.join(VALID_PROFILES)}")
    return value


def parse_stages(raw: str) -> list[str]:
    """Validate and deduplicate comma-separated stage names while preserving order."""
    items = [part.strip().lower() for part in raw.split(",") if part.strip()]
    if not items:
        raise ValueError(f"COLAB_STAGES must specify at least one of: {', '.join(VALID_STAGES)}")
    seen: list[str] = []
    for item in items:
        if item not in VALID_STAGES:
            raise ValueError(f"Unsupported stage {item!r} in COLAB_STAGES. Expected subset of: {', '.join(VALID_STAGES)}")
        if item not in seen:
            seen.append(item)
    return seen


def parse_dev6_cases(raw: str) -> list[str]:
    """Validate comma-separated dev6 case names."""
    items = [part.strip().lower() for part in raw.split(",") if part.strip()]
    if not items:
        raise ValueError("COLAB_DEV6_CASES must contain at least one case name")
    seen: list[str] = []
    for item in items:
        if item not in DEFAULT_DEV6_CASES:
            raise ValueError(f"Unknown dev6 case {item!r}. Expected subset of: {', '.join(DEFAULT_DEV6_CASES)}")
        if item not in seen:
            seen.append(item)
    return seen


def _parse_positive_int(raw: str, name: str) -> int:
    value = int(raw.strip())
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")
    return value


def load_driver_config(env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Read and validate driver settings from environment variables."""
    source = os.environ if env is None else env
    profile = parse_profile(source.get("COLAB_PROFILE", "full"))
    stages = parse_stages(source.get("COLAB_STAGES", "unit,entrypoints,dev6"))
    dev6_cases = parse_dev6_cases(source.get("COLAB_DEV6_CASES", ",".join(DEFAULT_DEV6_CASES)))
    dev6_batches = _parse_positive_int(source.get("COLAB_DEV6_BATCHES", "2"), "COLAB_DEV6_BATCHES")
    dev6_iters = _parse_positive_int(source.get("COLAB_DEV6_ITERS", "5"), "COLAB_DEV6_ITERS")
    drive_cache = source.get("COLAB_DRIVE_CACHE", "").strip()
    return {
        "profile": profile,
        "stages": stages,
        "dev6_cases": dev6_cases,
        "dev6_batches": dev6_batches,
        "dev6_iters": dev6_iters,
        "drive_cache": drive_cache,
        "bundle_path": Path(source.get("COLAB_BUNDLE_PATH", "/content/mineru_bundle.tar.gz")),
        "work_dir": Path(source.get("COLAB_WORK_DIR", "/content/work")),
        "results_dir": Path(source.get("COLAB_RESULTS_DIR", "/content/results")),
        "venv_dir": Path(source.get("COLAB_VENV_DIR", "/content/venv")),
        "wheels_dir": Path(source.get("COLAB_WHEELS_DIR", "/content/wheels")),
        "results_archive": Path(source.get("COLAB_RESULTS_ARCHIVE", "/content/results.tar.gz")),
    }


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _encode(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _run_cmd(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    check: bool = True,
    log_path: Path | None = None,
) -> int:
    print(f"[driver] $ {' '.join(cmd)}", flush=True)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as log_file:
            proc = subprocess.Popen(
                cmd,
                cwd=str(cwd) if cwd else None,
                env=dict(env) if env is not None else None,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                log_file.write(line)
                print(line, end="", flush=True)
            rc = proc.wait()
    else:
        proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=dict(env) if env is not None else None)
        rc = proc.returncode
    if check and rc != 0:
        raise RuntimeError(f"Command failed (exit {rc}): {' '.join(cmd)}")
    return rc


def _capture_host_info(results_dir: Path) -> dict[str, Any]:
    def _try_cmd(cmd: list[str]) -> str:
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            return (res.stdout or res.stderr).strip()
        except Exception as exc:
            return f"<error: {exc}>"

    meminfo = ""
    mem_path = Path("/proc/meminfo")
    if mem_path.exists():
        meminfo = "\n".join(mem_path.read_text(encoding="utf-8", errors="replace").splitlines()[:6])

    info: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version,
        "cpu_count": os.cpu_count(),
        "nvidia_smi": _try_cmd(["nvidia-smi"]),
        "vulkaninfo_summary": _try_cmd(["vulkaninfo", "--summary"]),
        "lscpu": _try_cmd(["lscpu"]),
        "meminfo_head": meminfo,
        "df_h": _try_cmd(["df", "-h", "/content"]),
    }
    _write_json(results_dir / "host_info.json", info)
    return info


def _extract_bundle(bundle_path: Path, work_dir: Path) -> None:
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Bundle not found: {bundle_path}")
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    print(f"[driver] Extracting {bundle_path} -> {work_dir}", flush=True)
    with tarfile.open(bundle_path, "r:gz") as tf:
        tf.extractall(path=work_dir, filter="data")


def _configure_drive_cache(drive_cache: str, base_env: dict[str, str]) -> None:
    if not drive_cache:
        return
    cache_root = Path(drive_cache)
    subdirs = {
        "HF_HOME": cache_root / "hf",
        "MODELSCOPE_CACHE": cache_root / "modelscope",
        "XDG_CACHE_HOME": cache_root / "xdg",
        "UV_CACHE_DIR": cache_root / "uv",
    }
    for env_key, subdir in subdirs.items():
        subdir.mkdir(parents=True, exist_ok=True)
        base_env[env_key] = str(subdir)
    print(f"[driver] Drive cache configured under {cache_root}", flush=True)


def _ensure_uv(base_env: dict[str, str]) -> str:
    uv_bin = shutil.which("uv")
    if uv_bin:
        return uv_bin
    local_uv = Path.home() / ".local" / "bin" / "uv"
    if local_uv.is_file():
        return str(local_uv)
    _run_cmd([sys.executable, "-m", "pip", "install", "-q", "uv"], env=base_env)
    uv_bin = shutil.which("uv") or str(local_uv)
    if not Path(uv_bin).is_file():
        raise RuntimeError("Failed to locate uv after pip install")
    return uv_bin


def _create_venv(uv_bin: str, venv_dir: Path, base_env: dict[str, str]) -> Path:
    if venv_dir.exists():
        shutil.rmtree(venv_dir)
    rc = _run_cmd([uv_bin, "venv", "--python", "3.12", str(venv_dir)], env=base_env, check=False)
    if rc != 0:
        print("[driver] Python 3.12 unavailable for uv venv; falling back to sys.executable", flush=True)
        _run_cmd([uv_bin, "venv", "--python", sys.executable, str(venv_dir)], env=base_env, check=True)
    venv_python = venv_dir / "bin" / "python"
    if not venv_python.is_file():
        raise RuntimeError(f"Expected venv python missing: {venv_python}")
    return venv_python


def _install_docvortex_and_mineru(
    *,
    uv_bin: str,
    venv_dir: Path,
    venv_python: Path,
    work_dir: Path,
    wheels_dir: Path,
    profile: str,
    base_env: dict[str, str],
) -> dict[str, Any]:
    manifest_path = work_dir / "MinerU" / "downstream" / "compatibility.toml"
    manifest = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    wheel_cfg = manifest["docvortex"]["wheels"]["manylinux_x86_64"]
    filename = str(wheel_cfg["filename"])
    expected_sha = str(wheel_cfg["sha256"]).lower()
    url = str(wheel_cfg["url"])

    wheels_dir.mkdir(parents=True, exist_ok=True)
    wheel_path = wheels_dir / filename
    if not wheel_path.is_file() or _sha256_file(wheel_path) != expected_sha:
        print(f"[driver] Downloading DocVortex wheel: {url}", flush=True)
        urllib.request.urlretrieve(url, str(wheel_path))
    actual_sha = _sha256_file(wheel_path)
    if actual_sha != expected_sha:
        raise RuntimeError(f"DocVortex wheel SHA-256 mismatch: expected {expected_sha}, got {actual_sha}")
    print(f"[driver] Verified DocVortex wheel SHA-256: {actual_sha}", flush=True)

    _run_cmd(
        [uv_bin, "pip", "install", "--python", str(venv_python), str(wheel_path)],
        env=base_env,
        check=True,
    )

    so_matches = sorted((venv_dir / "lib").glob("python*/site-packages/docvortex/_native*.so"))
    if not so_matches:
        raise RuntimeError(f"Compiled docvortex._native*.so not found in {venv_dir}")
    dv_src_pkg = work_dir / "DocVortex" / "src" / "docvortex"
    copied_so: list[str] = []
    for so_file in so_matches:
        dest = dv_src_pkg / so_file.name
        shutil.copy2(so_file, dest)
        copied_so.append(dest.name)
    print(f"[driver] Copied native extension(s) into working tree: {copied_so}", flush=True)

    mineru_dir = work_dir / "MinerU"
    if profile == "full":
        target = f"{mineru_dir}[full,test]"
    elif profile == "torch-llama":
        target = f"{mineru_dir}[torch,test]"
    else:
        target = f"{mineru_dir}[test]"

    _run_cmd(
        [
            uv_bin,
            "pip",
            "install",
            "--python",
            str(venv_python),
            "--find-links",
            str(wheels_dir),
            "-e",
            target,
        ],
        env=base_env,
        check=True,
    )
    return {
        "wheel_filename": filename,
        "wheel_sha256": actual_sha,
        "copied_native_extensions": copied_so,
        "mineru_target": target,
    }


def _download_hybrid_models(
    *,
    venv_python: Path,
    work_dir: Path,
    profile: str,
    base_env: dict[str, str],
) -> dict[str, Any]:
    small_backend = "torch" if profile in {"full", "torch-llama"} else "onnx"
    vlm_engine = "vllm" if profile == "full" else "llama-cpp"
    cmd = [
        str(venv_python),
        "-B",
        "-u",
        "-m",
        "mineru.kit.main",
        "models",
        "download",
        "--tier",
        "hybrid",
        "--small-backend",
        small_backend,
        "--vlm-engine",
        vlm_engine,
        "--source",
        "huggingface",
    ]
    dl_env = dict(base_env)
    dl_env["PYTHONPATH"] = f"{work_dir / 'DocVortex' / 'src'}{os.pathsep}{work_dir / 'MinerU'}"
    t0 = time.perf_counter()
    _run_cmd(cmd, cwd=work_dir / "MinerU", env=dl_env, check=True)
    return {
        "small_backend": small_backend,
        "vlm_engine": vlm_engine,
        "source": "huggingface",
        "seconds": round(time.perf_counter() - t0, 2),
    }


def _assert_prod_imports(work_dir: Path) -> tuple[Any, Any]:
    import docvortex
    import mineru

    dv_root = (work_dir / "DocVortex" / "src").resolve()
    mu_root = (work_dir / "MinerU" / "mineru").resolve()
    dv_file = Path(docvortex.__file__).resolve()
    mu_file = Path(mineru.__file__).resolve()
    if not dv_file.is_relative_to(dv_root):
        raise RuntimeError(f"docvortex loaded outside working tree: {dv_file}")
    if not mu_file.is_relative_to(mu_root):
        raise RuntimeError(f"mineru loaded outside working tree: {mu_file}")
    for mod_name in list(sys.modules):
        top = mod_name.split(".")[0]
        if top in {"experiment", "benchmark"}:
            raise RuntimeError(f"Lab module leaked into production run: {mod_name}")
    return mineru, docvortex


def _save_outputs(out_dir: Path, parsed: Any) -> dict[str, str]:
    from docvortex.export import materialize_middle, validate_materialized_assets
    from mineru.parser.base import ParseResult
    from mineru.render.contracts import RenderMode

    out_dir.mkdir(parents=True, exist_ok=True)
    middle, assets = materialize_middle(parsed.middle_json)
    payloads = dict(assets.items())
    validate_materialized_assets(middle, payloads)
    canonical_middle = _encode(middle.model_dump(mode="json", by_alias=True, exclude_none=True))
    materialized_result = ParseResult(middle, pipeline_metadata=parsed.pipeline_metadata)
    default_md = materialized_result.markdown(mode=RenderMode.DEFAULT).encode("utf-8")
    full_md = materialized_result.markdown(mode=RenderMode.FULL).encode("utf-8")
    if b"data:image/" in default_md or b"data:image/" in full_md:
        raise RuntimeError(f"Unexpected data:image/ URI leak in rendered Markdown under {out_dir}")
    assets_json = _encode({k: _sha256_bytes(v) for k, v in payloads.items()})
    files = {
        "default.md": default_md,
        "full.md": full_md,
        "middle.json": canonical_middle,
        "assets.json": assets_json,
    }
    for name, blob in files.items():
        (out_dir / name).write_bytes(blob)
    return {name: _sha256_bytes(blob) for name, blob in files.items()}


def _extract_distance(text: str, index: int) -> str | None:
    anchor = ("averaged scaling for ", "the ones for ")[index]
    if text.count(anchor) != 1:
        raise ValueError(f"Unexpected distance anchor count for index={index}")
    equation = text.partition(anchor)[2]
    match = re.match(r"\$D_\{([a-z]+)\}\s*=\s*([0-9]+(?:\.[0-9]+)?)\\mathrm\{([a-z]+)\}\$", equation)
    if not match or match[1] != ("sim", "screen")[index]:
        return None
    return match[2] + match[3]


def _run_entrypoints_mode(work_dir: Path, results_dir: Path) -> None:
    mineru, docvortex = _assert_prod_imports(work_dir)
    from mineru.config import get_config
    from mineru.model.runtime.device_state import cached_runtime_device
    from mineru.model.vlm.selector import resolve_vlm_engine
    from mineru.parser import MinerUParser, parse, parse_async
    from mineru.parser.writer import FileBasedDataWriter

    if get_config().model.vlm.server_url:
        raise RuntimeError("Unexpected remote VLM server_url configured")

    data_root = work_dir / "data"
    manifest = json.loads((data_root / "manifest.json").read_text(encoding="utf-8"))
    ep_dir = results_dir / "entrypoints"
    ep_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "mineru_file": mineru.__file__,
        "docvortex_file": docvortex.__file__,
        "docvortex_version": docvortex.__version__,
        "python": sys.version,
        "platform": platform.platform(),
        "vlm_engine": resolve_vlm_engine(),
    }

    dev6_map: dict[str, str] = manifest.get("dev6", {})
    if "native" not in dev6_map or "notes" not in dev6_map:
        raise RuntimeError("entrypoints stage requires native.pdf and notes.pdf in data/manifest.json")
    native_pdf = work_dir / dev6_map["native"]
    notes_pdf = work_dir / dev6_map["notes"]

    t0 = time.perf_counter()
    res_sync = parse(native_pdf, tier="hybrid", ocr_mode="auto", image_analysis=False)
    sync_s = time.perf_counter() - t0
    h_sync = _save_outputs(ep_dir / "parity_sync_native", res_sync)

    t0 = time.perf_counter()
    res_async = asyncio.run(parse_async(native_pdf, tier="hybrid", ocr_mode="auto", image_analysis=False))
    async_s = time.perf_counter() - t0
    h_async = _save_outputs(ep_dir / "parity_async_native", res_async)

    parser = MinerUParser(tier="hybrid", parse_mode="auto", image_analysis=False)
    t0 = time.perf_counter()
    batch_res = parser.parse_batch([native_pdf, notes_pdf])
    batch_s = time.perf_counter() - t0
    h_batch_native = _save_outputs(ep_dir / "parity_batch_native", batch_res[0])
    h_batch_notes = _save_outputs(ep_dir / "parity_batch_notes", batch_res[1])

    with tempfile.TemporaryDirectory() as tmp:
        writer = FileBasedDataWriter(tmp)
        res_sync.save(writer)
        save_files = sorted(p.relative_to(tmp).as_posix() for p in Path(tmp).rglob("*") if p.is_file())
        assert "markdown.md" in save_files and "middle_json.json" in save_files and "structured_content.json" in save_files

    assert h_sync == h_async == h_batch_native, f"Sync/Async/Batch mismatch: {h_sync} vs {h_async} vs {h_batch_native}"
    report["parity"] = {
        "sync_eq_async_eq_batch_native": True,
        "hashes_native": h_sync,
        "hashes_batch_notes": h_batch_notes,
        "save_roundtrip_files": save_files,
        "seconds": {"sync": round(sync_s, 2), "async": round(async_s, 2), "batch_2": round(batch_s, 2)},
        "pipeline_metadata_native": res_sync.pipeline_metadata,
    }
    print("[entrypoints] PARITY OK: sync == async == batch_native", flush=True)

    g19_map: dict[str, dict[str, str]] = manifest.get("g19", {})
    g19_ref_map: dict[str, str] = manifest.get("g19_ref", {})
    g19_checks: dict[str, Any] = {}
    for slug, info in g19_map.items():
        pdf_path = work_dir / info["path"]
        page_range = info["page_range"]
        res = parse(pdf_path, tier="hybrid", ocr_mode="auto", image_analysis=False, page_range=page_range)
        hashes = _save_outputs(ep_dir / f"g19_{slug}", res)
        d_txt = (ep_dir / f"g19_{slug}" / "default.md").read_text(encoding="utf-8")
        f_txt = (ep_dir / f"g19_{slug}" / "full.md").read_text(encoding="utf-8")
        mid = json.loads((ep_dir / f"g19_{slug}" / "middle.json").read_bytes())
        entry: dict[str, Any] = {
            "page_range": page_range,
            "hashes": hashes,
            "refinements": res.pipeline_metadata.get("hybrid_refinements"),
        }
        if slug == "f081ff737602":
            assert d_txt.count("\t") == 0 and f_txt.count("\t") == 0, "Tabs leaked into f081ff737602"
            entry["tabs_default"] = 0
            entry["tabs_full"] = 0
        elif slug in ("83be74f34bad", "b137953efa1b"):
            bold_c = tot_c = 0
            for page in mid["pages"]:
                for block in page["blocks"]:
                    if block["type"] == "text":
                        for span in block.get("content", []):
                            if isinstance(span, dict) and span.get("type") == "text":
                                length = len(span.get("content", "").strip())
                                tot_c += length
                                if "bold" in (span.get("styles") or []):
                                    bold_c += length
            assert bold_c == 0, f"Bold prose remained in {slug}: {bold_c}/{tot_c}"
            entry["bold_chars"] = f"{bold_c}/{tot_c}"
            if slug == "b137953efa1b":
                assert "<br>\u00b7 May check" in d_txt and "researcher\u2019s" in d_txt and "&#x27;" not in d_txt
                entry["table_br_dot_and_curly_ok"] = True
        elif slug == "f1d318b0dd76":
            ref_d_rel = g19_ref_map.get("f1d318b0dd76_default")
            ref_f_rel = g19_ref_map.get("f1d318b0dd76_full")
            if ref_d_rel and ref_f_rel:
                rel_d = (work_dir / ref_d_rel).read_text(encoding="utf-8")
                rel_f = (work_dir / ref_f_rel).read_text(encoding="utf-8")
                entry["eq_frozen_release"] = (d_txt == rel_d and f_txt == rel_f)
            for needle in G19_OCR_NEEDLES:
                assert needle in d_txt, f"Missing {needle!r} in f1d318b0dd76"
            entry["needles_ok"] = True
        g19_checks[slug] = entry
        print(f"[entrypoints] G19 {slug} ({page_range}) OK", flush=True)
    report["g19_checks"] = g19_checks

    gold_map: dict[str, str] = manifest.get("gold", {})
    gold_checks: dict[str, Any] = {}
    for slug, rel_path in gold_map.items():
        res = parse(work_dir / rel_path, tier="hybrid", ocr_mode="auto", image_analysis=False)
        hashes = _save_outputs(ep_dir / f"gold_{slug}", res)
        d_txt = (ep_dir / f"gold_{slug}" / "default.md").read_text(encoding="utf-8")
        f_txt = (ep_dir / f"gold_{slug}" / "full.md").read_text(encoding="utf-8")
        entry = {"hashes": hashes, "refinements": res.pipeline_metadata.get("hybrid_refinements")}
        if slug == "b1c1338f9ecb":
            assert "19.4 ( $\\pm$ 7.1)" in d_txt and "19.4 ( $\\pm$ 7.1)" in f_txt
            assert "2.06 ( $\\pm$ 2.05)" in d_txt and "2.06 ( $\\pm$ 2.05)" in f_txt
            assert res.pipeline_metadata["hybrid_refinements"]["table_decimal_repair"] == 40
            entry["case13_and_p9_ok"] = True
        elif slug == "c21128ceb5fa":
            assert _extract_distance(d_txt, 0) == "2.5m" and _extract_distance(d_txt, 1) == "1.5m"
            assert _extract_distance(f_txt, 0) == "2.5m" and _extract_distance(f_txt, 1) == "1.5m"
            entry["distances_ok"] = True
        elif slug == "3d67d1ae3971":
            assert "| Main fields | Fields of education | Frequency | Percentage |" in d_txt
            assert "|  | Linguistics | 15 | 11.00 |" in d_txt
            assert "4. Literature analysis" in d_txt
            entry["column_split_and_p9_ok"] = True
        elif slug == "16501a6a6f77":
            assert "Locke, K. 1996" in d_txt and "Locke, K. 1996" in f_txt
            entry["locke_joined_ok"] = True
            entry["eds_count"] = d_txt.count("(eds.)")
        gold_checks[slug] = entry
        print(f"[entrypoints] GOLD {slug} OK", flush=True)
    report["gold_checks"] = gold_checks
    report["device"] = str(cached_runtime_device())
    _write_json(ep_dir / "entrypoints_report.json", report)


def _nvidia_smi_mem_used_mb() -> float | None:
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if res.returncode != 0:
            return None
        first = (res.stdout or "").strip().splitlines()
        if not first:
            return None
        return float(first[0].strip())
    except Exception:
        return None


def _collect_runtime_info(mineru: Any, docvortex: Any) -> dict[str, Any]:
    from importlib.metadata import PackageNotFoundError, version as pkg_version

    from mineru.model.runtime.device import resolve_small_model_backend
    from mineru.model.vlm.selector import resolve_vlm_engine

    def _opt_ver(name: str) -> str | None:
        try:
            return pkg_version(name)
        except PackageNotFoundError:
            return None

    torch_cuda: dict[str, Any] = {"installed": False}
    try:
        import torch

        avail = bool(torch.cuda.is_available())
        torch_cuda = {
            "installed": True,
            "version": str(torch.__version__),
            "cuda_available": avail,
            "device_name": str(torch.cuda.get_device_name(0)) if avail else None,
            "total_vram_mb": round(torch.cuda.get_device_properties(0).total_memory / (1024 * 1024), 1) if avail else None,
        }
    except Exception as exc:
        torch_cuda["error"] = f"{type(exc).__name__}: {exc}"

    return {
        "python": sys.version,
        "platform": platform.platform(),
        "mineru_file": mineru.__file__,
        "docvortex_file": docvortex.__file__,
        "docvortex_version": docvortex.__version__,
        "vlm_engine": resolve_vlm_engine(),
        "small_backend": resolve_small_model_backend(),
        "vllm_version": _opt_ver("vllm"),
        "mineru_llama_cpp_version": _opt_ver("mineru-llama-cpp"),
        "torch_cuda": torch_cuda,
        "packages": {d.name: d.version for d in distributions() if d.name},
    }


def _run_g18_mode(work_dir: Path, results_dir: Path) -> None:
    mineru, docvortex = _assert_prod_imports(work_dir)
    from mineru.config import get_config
    from mineru.model.runtime.device_state import cached_runtime_device
    from mineru.model.vlm.selector import resolve_vlm_engine
    from mineru.parser import parse

    if get_config().model.vlm.server_url:
        raise RuntimeError("Unexpected remote VLM server_url configured")

    manifest = json.loads((work_dir / "data" / "manifest.json").read_text(encoding="utf-8"))
    jobs: list[dict[str, str]] = manifest.get("g18", {}).get("jobs", [])
    if not jobs:
        raise RuntimeError("No G18 jobs found in data/manifest.json")

    runtime_info = _collect_runtime_info(mineru, docvortex)
    torch_mod: Any = None
    has_cuda = False
    try:
        import torch

        if torch.cuda.is_available():
            torch_mod = torch
            has_cuda = True
    except Exception:
        pass

    g18_dir = results_dir / "g18"
    runs_dir = g18_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    _write_json(g18_dir / "environment.json", runtime_info)

    records: list[dict[str, Any]] = []
    refinement_totals: dict[str, int] = {}
    by_mode: dict[str, dict[str, Any]] = {}
    total_pages = 0
    total_parse_s = 0.0
    completed = 0
    failed = 0
    devices: set[str] = set()
    vlm_engines: set[str] = set()
    peak_vram_max: float | None = None

    for idx, job in enumerate(jobs):
        sha12 = str(job["sha12"])
        pdf_path = work_dir / job["path"]
        run_dir = runs_dir / sha12
        run_dir.mkdir(parents=True, exist_ok=True)

        if has_cuda:
            torch_mod.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        try:
            parsed = parse(pdf_path, tier="hybrid", ocr_mode="auto", image_analysis=False)
            elapsed_s = time.perf_counter() - t0
            hashes = _save_outputs(run_dir, parsed)
            page_count = len(parsed.middle_json.pages)
            ext_mineru = (parsed.middle_json.extensions or {}).get("mineru")
            if isinstance(ext_mineru, dict):
                parse_mode = str(ext_mineru.get("parse_mode", "unknown"))
            elif ext_mineru is not None and hasattr(ext_mineru, "parse_mode"):
                parse_mode = str(ext_mineru.parse_mode)
            else:
                parse_mode = "unknown"
            device = str(cached_runtime_device())
            vlm_engine = resolve_vlm_engine()
            torch_peak_mb = round(torch_mod.cuda.max_memory_allocated() / (1024 * 1024), 1) if has_cuda else None
            smi_used_mb = _nvidia_smi_mem_used_mb()
            cand_vram = torch_peak_mb if torch_peak_mb is not None else smi_used_mb
            if cand_vram is not None:
                peak_vram_max = cand_vram if peak_vram_max is None else max(peak_vram_max, cand_vram)

            pipe_meta = parsed.pipeline_metadata or {}
            refs = pipe_meta.get("hybrid_refinements") or {}
            if isinstance(refs, dict):
                for key, val in refs.items():
                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                        refinement_totals[str(key)] = refinement_totals.get(str(key), 0) + int(val)

            rec: dict[str, Any] = {
                "index": idx,
                "sha12": sha12,
                "sha256": str(job["sha256"]),
                "suite": str(job.get("suite", "g18")),
                "status": "ok",
                "elapsed_s": round(elapsed_s, 4),
                "page_count": page_count,
                "parse_mode": parse_mode,
                "device": device,
                "vlm_engine": vlm_engine,
                "torch_peak_vram_mb": torch_peak_mb,
                "nvidia_smi_mem_used_mb": smi_used_mb,
                "pipeline_metadata": pipe_meta,
                "hashes": hashes,
            }
            _write_json(run_dir / "result.json", rec)
            records.append(rec)
            completed += 1
            total_pages += page_count
            total_parse_s += elapsed_s
            devices.add(device)
            vlm_engines.add(vlm_engine)
            mode_bucket = by_mode.setdefault(parse_mode, {"docs": 0, "pages": 0, "total_s": 0.0})
            mode_bucket["docs"] += 1
            mode_bucket["pages"] += page_count
            mode_bucket["total_s"] += elapsed_s
            print(
                f"[g18] {idx + 1}/{len(jobs)} {sha12} pages={page_count} mode={parse_mode} "
                f"{elapsed_s:.2f}s {hashes['default.md'][:12]}",
                flush=True,
            )
        except Exception as exc:
            elapsed_s = time.perf_counter() - t0
            failed += 1
            err_rec = {
                "index": idx,
                "sha12": sha12,
                "sha256": str(job["sha256"]),
                "suite": str(job.get("suite", "g18")),
                "status": "error",
                "elapsed_s": round(elapsed_s, 4),
                "error": f"{type(exc).__name__}: {exc}",
            }
            _write_json(run_dir / "result.json", err_rec)
            records.append(err_rec)
            print(f"[g18] {idx + 1}/{len(jobs)} {sha12} ERROR after {elapsed_s:.2f}s: {exc}", flush=True)

    for bucket in by_mode.values():
        sec = float(bucket["total_s"])
        bucket["total_s"] = round(sec, 2)
        bucket["pages_per_second"] = round(float(bucket["pages"]) / sec, 3) if sec > 0 else 0.0

    ok_recs = [r for r in records if r["status"] == "ok"]
    cold_s = float(ok_recs[0]["elapsed_s"]) if ok_recs else None
    warm_times = [float(r["elapsed_s"]) for r in ok_recs[1:]]
    summary: dict[str, Any] = {
        "ok": failed == 0,
        "jobs_total": len(jobs),
        "jobs_completed": completed,
        "jobs_failed": failed,
        "total_pages": total_pages,
        "total_parse_seconds": round(total_parse_s, 2),
        "cold_first_pdf_seconds": round(cold_s, 2) if cold_s is not None else None,
        "warm_median_s": round(statistics.median(warm_times), 2) if warm_times else None,
        "warm_p95_s": round(_p95(warm_times), 2) if warm_times else None,
        "pages_per_second": round(total_pages / total_parse_s, 3) if total_parse_s > 0 else 0.0,
        "by_parse_mode": by_mode,
        "devices": sorted(devices),
        "vlm_engines": sorted(vlm_engines),
        "small_backend": runtime_info["small_backend"],
        "peak_vram_mb_max": peak_vram_max,
        "refinement_totals": dict(sorted(refinement_totals.items())),
        "runtime_info": {k: v for k, v in runtime_info.items() if k != "packages"},
        "jobs": records,
    }
    _write_json(g18_dir / "g18_run_summary.json", summary)


def _dev6_worker_mode(work_dir: Path, results_dir: Path, case: str, batch: int, iters: int) -> None:
    mineru, docvortex = _assert_prod_imports(work_dir)
    from mineru.model.runtime.device_state import cached_runtime_device
    from mineru.model.vlm.selector import resolve_vlm_engine
    from mineru.parser import parse

    manifest = json.loads((work_dir / "data" / "manifest.json").read_text(encoding="utf-8"))
    pdf_path = work_dir / manifest["dev6"][case]
    batch_dir = results_dir / "dev6" / case / str(batch)
    env_payload = {
        "pid": os.getpid(),
        "python": sys.version,
        "platform": platform.platform(),
        "vlm": resolve_vlm_engine(),
        "mineru": mineru.__file__,
        "docvortex": docvortex.__file__,
        "version": docvortex.__version__,
        "dependencies": {d.name: d.version for d in distributions() if d.name},
    }
    (batch_dir / "environment.json").write_bytes(_encode(env_payload))

    for idx in range(iters):
        run_dir = batch_dir / str(idx)
        run_dir.mkdir(parents=True, exist_ok=False)
        t0 = time.perf_counter()
        parsed = parse(pdf_path, tier="hybrid", ocr_mode="auto", image_analysis=False)
        elapsed = time.perf_counter() - t0
        hashes = _save_outputs(run_dir, parsed)
        rec = {
            "case": case,
            "batch": batch,
            "index": idx,
            "seconds": elapsed,
            "device": str(cached_runtime_device()),
            "vlm": resolve_vlm_engine(),
            "pipeline": parsed.pipeline_metadata,
            "hashes": hashes,
        }
        (run_dir / "result.json").write_bytes(_encode(rec))
        print("DONE", case, batch, idx, round(elapsed, 2), hashes["default.md"][:12], flush=True)


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round(0.95 * (len(ordered) - 1)))))
    return ordered[idx]


def _run_unit_stage(venv_python: Path, work_dir: Path, results_dir: Path, base_env: dict[str, str]) -> dict[str, Any]:
    dv_env = dict(base_env)
    dv_env["PYTHONPATH"] = str(work_dir / "DocVortex" / "src")
    mu_env = dict(base_env)
    mu_env["PYTHONPATH"] = f"{work_dir / 'DocVortex' / 'src'}{os.pathsep}{work_dir / 'MinerU'}"

    unit_dir = results_dir / "unit"
    dv_rc = _run_cmd(
        [str(venv_python), "-B", "-m", "pytest", "-o", "addopts=", *DOCVORTEX_UNIT_TESTS],
        cwd=work_dir / "DocVortex",
        env=dv_env,
        check=False,
        log_path=unit_dir / "docvortex_pytest.log",
    )
    mu_rc = _run_cmd(
        [str(venv_python), "-B", "-m", "pytest", "-o", "addopts=", *MINERU_UNIT_TESTS],
        cwd=work_dir / "MinerU",
        env=mu_env,
        check=False,
        log_path=unit_dir / "mineru_pytest.log",
    )
    status = {
        "docvortex_exit_code": dv_rc,
        "mineru_exit_code": mu_rc,
        "ok": dv_rc == 0 and mu_rc == 0,
    }
    _write_json(unit_dir / "unit_summary.json", status)
    if not status["ok"]:
        raise RuntimeError(f"Unit stage failed: docvortex={dv_rc}, mineru={mu_rc}")
    return status


def _run_dev6_stage(
    *,
    venv_python: Path,
    work_dir: Path,
    results_dir: Path,
    base_env: dict[str, str],
    cases: list[str],
    batches: int,
    iters: int,
) -> dict[str, Any]:
    manifest = json.loads((work_dir / "data" / "manifest.json").read_text(encoding="utf-8"))
    dev6_manifest = manifest.get("dev6", {})
    missing = [case for case in cases if case not in dev6_manifest]
    if missing:
        raise RuntimeError(f"Missing dev6 PDF(s) in data/manifest.json: {missing}")

    worker_env = dict(base_env)
    worker_env["PYTHONPATH"] = f"{work_dir / 'DocVortex' / 'src'}{os.pathsep}{work_dir / 'MinerU'}"
    driver_script = work_dir / "MinerU" / "tools" / "colab_remote_driver.py"

    for batch in range(batches):
        for case in cases:
            batch_dir = results_dir / "dev6" / case / str(batch)
            batch_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                str(venv_python),
                "-B",
                "-u",
                str(driver_script),
                "--mode",
                "dev6-worker",
                "--work-dir",
                str(work_dir),
                "--results-dir",
                str(results_dir),
                "--case",
                case,
                "--batch",
                str(batch),
                "--iters",
                str(iters),
            ]
            print(f"[dev6] Starting {case} batch={batch} iters={iters}", flush=True)
            _run_cmd(cmd, cwd=work_dir / "MinerU", env=worker_env, check=True, log_path=batch_dir / "log.txt")
            (batch_dir / "complete").write_bytes(_encode(cmd))

    keys = ("default.md", "full.md", "middle.json", "assets.json")
    case_summaries: dict[str, Any] = {}
    all_ok = True
    for case in cases:
        recs: list[dict[str, Any]] = []
        for batch in range(batches):
            for idx in range(iters):
                rec_path = results_dir / "dev6" / case / str(batch) / str(idx) / "result.json"
                recs.append(json.loads(rec_path.read_text(encoding="utf-8")))
        unique_counts = [len({rec["hashes"][k] for rec in recs}) for k in keys]
        cold = [float(rec["seconds"]) for rec in recs if rec["index"] == 0]
        warm = [float(rec["seconds"]) for rec in recs if rec["index"] > 0]
        devices = sorted({str(rec["device"]) for rec in recs})
        vlms = sorted({str(rec["vlm"]) for rec in recs})
        case_ok = unique_counts == [1, 1, 1, 1]
        all_ok = all_ok and case_ok
        case_summaries[case] = {
            "runs": len(recs),
            "unique_counts": dict(zip(keys, unique_counts)),
            "unique_list": unique_counts,
            "repeatable": case_ok,
            "cold_seconds": [round(v, 2) for v in cold],
            "warm_median_s": round(statistics.median(warm), 2) if warm else None,
            "warm_p95_s": round(_p95(warm), 2) if warm else None,
            "devices": devices,
            "vlm_engines": vlms,
        }

    summary = {"ok": all_ok, "batches": batches, "iters": iters, "cases": case_summaries}
    _write_json(results_dir / "dev6" / "dev6_summary.json", summary)
    if not all_ok:
        raise RuntimeError(f"dev6 repeatability gate failed: {case_summaries}")
    return summary


def _archive_results(results_dir: Path, archive_path: Path) -> None:
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "w:gz") as tf:
        tf.add(results_dir, arcname="results")
    print(f"[driver] Archived results to {archive_path} ({archive_path.stat().st_size / 1048576:.2f} MB)", flush=True)


def _run_orchestrator(cfg: dict[str, Any]) -> int:
    work_dir: Path = cfg["work_dir"]
    results_dir: Path = cfg["results_dir"]
    venv_dir: Path = cfg["venv_dir"]
    wheels_dir: Path = cfg["wheels_dir"]
    results_archive: Path = cfg["results_archive"]

    if results_dir.exists():
        shutil.rmtree(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "profile": cfg["profile"],
        "stages_requested": cfg["stages"],
        "stages": {},
        "ok": False,
    }
    base_env = dict(os.environ)
    base_env["PYTHONUNBUFFERED"] = "1"
    if cfg["profile"] == "cpu":
        base_env["MINERU_DEVICE_MODE"] = "cpu"

    t_start = time.perf_counter()
    try:
        _capture_host_info(results_dir)
        _extract_bundle(cfg["bundle_path"], work_dir)
        _configure_drive_cache(cfg["drive_cache"], base_env)
        uv_bin = _ensure_uv(base_env)
        venv_python = _create_venv(uv_bin, venv_dir, base_env)
        summary["install"] = _install_docvortex_and_mineru(
            uv_bin=uv_bin,
            venv_dir=venv_dir,
            venv_python=venv_python,
            work_dir=work_dir,
            wheels_dir=wheels_dir,
            profile=cfg["profile"],
            base_env=base_env,
        )
        summary["setup_seconds"] = round(time.perf_counter() - t_start, 2)
        if any(stage in cfg["stages"] for stage in ("entrypoints", "dev6", "g18")):
            summary["model_download"] = _download_hybrid_models(
                venv_python=venv_python,
                work_dir=work_dir,
                profile=cfg["profile"],
                base_env=base_env,
            )
            summary["model_download_seconds"] = summary["model_download"]["seconds"]
        else:
            summary["model_download_seconds"] = 0.0

        driver_script = work_dir / "MinerU" / "tools" / "colab_remote_driver.py"
        mu_env = dict(base_env)
        mu_env["PYTHONPATH"] = f"{work_dir / 'DocVortex' / 'src'}{os.pathsep}{work_dir / 'MinerU'}"

        for stage in cfg["stages"]:
            st0 = time.perf_counter()
            try:
                if stage == "unit":
                    detail = _run_unit_stage(venv_python, work_dir, results_dir, base_env)
                elif stage == "entrypoints":
                    _run_cmd(
                        [
                            str(venv_python),
                            "-B",
                            "-u",
                            str(driver_script),
                            "--mode",
                            "entrypoints",
                            "--work-dir",
                            str(work_dir),
                            "--results-dir",
                            str(results_dir),
                        ],
                        cwd=work_dir / "MinerU",
                        env=mu_env,
                        check=True,
                        log_path=results_dir / "entrypoints" / "log.txt",
                    )
                    detail = json.loads((results_dir / "entrypoints" / "entrypoints_report.json").read_text(encoding="utf-8"))
                elif stage == "g18":
                    _run_cmd(
                        [
                            str(venv_python),
                            "-B",
                            "-u",
                            str(driver_script),
                            "--mode",
                            "g18",
                            "--work-dir",
                            str(work_dir),
                            "--results-dir",
                            str(results_dir),
                        ],
                        cwd=work_dir / "MinerU",
                        env=mu_env,
                        check=True,
                        log_path=results_dir / "g18" / "log.txt",
                    )
                    detail = json.loads((results_dir / "g18" / "g18_run_summary.json").read_text(encoding="utf-8"))
                    if detail.get("jobs_failed", 0) > 0:
                        raise RuntimeError(f"g18 stage had {detail['jobs_failed']} failed PDF(s)")
                else:
                    detail = _run_dev6_stage(
                        venv_python=venv_python,
                        work_dir=work_dir,
                        results_dir=results_dir,
                        base_env=base_env,
                        cases=cfg["dev6_cases"],
                        batches=cfg["dev6_batches"],
                        iters=cfg["dev6_iters"],
                    )
                summary["stages"][stage] = {
                    "ok": True,
                    "seconds": round(time.perf_counter() - st0, 2),
                    "detail": detail,
                }
            except Exception as exc:
                summary["stages"][stage] = {
                    "ok": False,
                    "seconds": round(time.perf_counter() - st0, 2),
                    "error": f"{type(exc).__name__}: {exc}",
                }
                print(f"[driver] Stage {stage!r} FAILED: {exc}", flush=True)

        summary["ok"] = all(entry["ok"] for entry in summary["stages"].values()) and len(summary["stages"]) == len(
            cfg["stages"]
        )
    except Exception as exc:
        summary["fatal_error"] = f"{type(exc).__name__}: {exc}"
        print(f"[driver] FATAL: {exc}", flush=True)
    finally:
        summary["total_seconds"] = round(time.perf_counter() - t_start, 2)
        _write_json(results_dir / "summary.json", summary)
        _archive_results(results_dir, results_archive)
    return 0 if summary["ok"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("orchestrate", "entrypoints", "dev6-worker", "g18"), default="orchestrate")
    parser.add_argument("--work-dir", type=Path, default=Path("/content/work"))
    parser.add_argument("--results-dir", type=Path, default=Path("/content/results"))
    parser.add_argument("--case", default="")
    parser.add_argument("--batch", type=int, default=0)
    parser.add_argument("--iters", type=int, default=5)
    args = parser.parse_args(argv)

    if args.mode == "entrypoints":
        _run_entrypoints_mode(args.work_dir.resolve(), args.results_dir.resolve())
        return 0
    if args.mode == "g18":
        _run_g18_mode(args.work_dir.resolve(), args.results_dir.resolve())
        return 0
    if args.mode == "dev6-worker":
        _dev6_worker_mode(args.work_dir.resolve(), args.results_dir.resolve(), args.case, args.batch, args.iters)
        return 0
    cfg = load_driver_config()
    return _run_orchestrator(cfg)


if __name__ == "__main__":
    raise SystemExit(main())
