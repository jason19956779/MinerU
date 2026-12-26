"""Local orchestrator to bundle code/data and execute MinerU Hybrid v2 qualification on Google Colab."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from tools.colab_remote_driver import DEFAULT_DEV6_CASES, VALID_PROFILES, parse_dev6_cases, parse_profile, parse_stages

DEFAULT_COLAB_BIN = os.environ.get("COLAB_CLI_BIN", "colab")
DEFAULT_WSL_DISTRO = os.environ.get("COLAB_WSL_DISTRO", "Ubuntu")
VALID_GPUS: tuple[str, ...] = ("CPU", "T4", "L4", "G4", "A100", "H100")

G19_TARGETS: tuple[tuple[str, str], ...] = (
    ("f081ff737602", "2,5"),
    ("83be74f34bad", "6,8"),
    ("b137953efa1b", "8,12"),
    ("f1d318b0dd76", "60,176"),
)
GOLD_TARGETS: tuple[str, ...] = ("b1c1338f9ecb", "c21128ceb5fa", "3d67d1ae3971", "16501a6a6f77")

_WIN_DRIVE_RE = re.compile(r"^([A-Za-z]):[\\/](.*)$")
_BALANCE_RE = re.compile(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)\s*compute units", re.IGNORECASE)
_RATE_RE = re.compile(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)\s*/hr", re.IGNORECASE)
_ACTIVE_RE = re.compile(r"Active assignments:\s*([0-9]+)", re.IGNORECASE)


def parse_colab_usage(text: str) -> dict[str, Any]:
    """Parse `colab usage` output into structured numeric fields."""
    bal_m = _BALANCE_RE.search(text)
    rate_m = _RATE_RE.search(text)
    act_m = _ACTIVE_RE.search(text)
    return {
        "raw": text.strip(),
        "balance_cu": float(bal_m.group(1)) if bal_m else None,
        "usage_rate_cu_per_hr": float(rate_m.group(1)) if rate_m else None,
        "active_assignments": int(act_m.group(1)) if act_m else None,
    }


def to_wsl_path(path: str | Path) -> str:
    """Convert a Windows drive path (e.g. C:\\Users\\...) into a WSL /mnt/<drive>/... path."""
    raw = str(path)
    match = _WIN_DRIVE_RE.match(raw)
    if match:
        drive = match.group(1).lower()
        rest = match.group(2).replace("\\", "/")
        return f"/mnt/{drive}/{rest}"
    return raw


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_colab_cmd(
    args: Sequence[str],
    *,
    wsl_distro: str = DEFAULT_WSL_DISTRO,
    colab_bin: str = DEFAULT_COLAB_BIN,
    check: bool = True,
    capture_output: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Execute google-colab-cli via WSL on Windows or directly on POSIX."""
    if os.name == "nt":
        cmd = [
            "wsl",
            "-d",
            wsl_distro,
            "--",
            "python3",
            "-c",
            (
                "import os, sys; "
                "os.environ['PATH']=os.path.expanduser('~/.local/bin')+os.pathsep+os.environ.get('PATH',''); "
                "os.execvp(sys.argv[1], sys.argv[1:])"
            ),
            colab_bin,
            *args,
        ]
    else:
        resolved = shutil.which("colab") or colab_bin
        cmd = [resolved, *args]
    return subprocess.run(cmd, check=check, capture_output=capture_output, text=True)


def _should_skip_rel(rel_parts: tuple[str, ...], *, skip_dirs: set[str]) -> bool:
    for part in rel_parts:
        if part in skip_dirs or part.endswith(".egg-info"):
            return True
    return False


def _add_tree(
    tf: tarfile.TarFile,
    src_dir: Path,
    arc_prefix: str,
    *,
    skip_dirs: set[str],
    skip_top_subdirs: set[str] | None = None,
) -> int:
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Expected directory missing for bundle: {src_dir}")
    count = 0
    for root, dirs, files in os.walk(src_dir):
        root_path = Path(root)
        rel_dir = root_path.relative_to(src_dir)
        rel_parts = rel_dir.parts
        dirs[:] = sorted(
            d
            for d in dirs
            if d not in skip_dirs
            and not d.endswith(".egg-info")
            and not (skip_top_subdirs and not rel_parts and d in skip_top_subdirs)
        )
        for name in sorted(files):
            if name.endswith((".pyc", ".pyo")):
                continue
            file_path = root_path / name
            rel_file = file_path.relative_to(src_dir)
            if _should_skip_rel(rel_file.parts, skip_dirs=skip_dirs):
                continue
            arcname = f"{arc_prefix}/{rel_file.as_posix()}"
            tf.add(file_path, arcname=arcname, recursive=False)
            count += 1
    return count


def _add_file(tf: tarfile.TarFile, src_file: Path, arcname: str) -> int:
    if not src_file.is_file():
        raise FileNotFoundError(f"Expected file missing for bundle: {src_file}")
    tf.add(src_file, arcname=arcname, recursive=False)
    return 1


def _add_bytes(tf: tarfile.TarFile, data: bytes, arcname: str) -> int:
    import io

    info = tarfile.TarInfo(name=arcname)
    info.size = len(data)
    tf.addfile(info, io.BytesIO(data))
    return 1


def build_bundle(
    output_path: Path,
    *,
    mineru_root: Path,
    docvortex_root: Path,
    include_dev6: bool = False,
    include_entrypoints: bool = False,
    include_g18: bool = False,
    include_tests: bool = True,
) -> dict[str, Any]:
    """Package DocVortex, MinerU, and opt-in corpora into a reproducible tar.gz bundle."""
    mineru_root = mineru_root.resolve()
    docvortex_root = docvortex_root.resolve()
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    common_skip = {"__pycache__", ".pytest_cache", ".ruff_cache", ".git", ".venv", ".mypy_cache"}
    file_count = 0
    corpora: list[str] = []
    manifest: dict[str, Any] = {"corpora": corpora}

    with tarfile.open(output_path, "w:gz") as tf:
        # DocVortex (pure Python source; tests/tools included only when include_tests=True)
        file_count += _add_file(tf, docvortex_root / "pyproject.toml", "DocVortex/pyproject.toml")
        file_count += _add_tree(tf, docvortex_root / "src", "DocVortex/src", skip_dirs=common_skip)
        file_count += _add_tree(tf, docvortex_root / "schemas", "DocVortex/schemas", skip_dirs=common_skip)
        if include_tests:
            file_count += _add_tree(tf, docvortex_root / "tools", "DocVortex/tools", skip_dirs=common_skip)
            file_count += _add_tree(
                tf,
                docvortex_root / "tests",
                "DocVortex/tests",
                skip_dirs=common_skip,
                skip_top_subdirs={"fixtures", "benchmarks"},
            )
            # Required by tests/test_text_list_continuation.py
            baige_fixture = docvortex_root / "tests" / "fixtures" / "baige_text_list_continuation.json"
            if baige_fixture.is_file():
                file_count += _add_file(
                    tf,
                    baige_fixture,
                    "DocVortex/tests/fixtures/baige_text_list_continuation.json",
                )

        # MinerU (production package + manifest installer + remote driver; zero .venv/.git/experiment/benchmark)
        for rel in (
            "pyproject.toml",
            "downstream/compatibility.toml",
            "scripts/ci/install_docvortex_from_manifest.py",
            "tools/step5_prod_qual.py",
            "tools/colab_remote_driver.py",
            "tools/hybrid_series/__init__.py",
            "tools/hybrid_series/score_assignment_review.py",
        ):
            file_count += _add_file(tf, mineru_root / rel, f"MinerU/{rel}")
        file_count += _add_tree(tf, mineru_root / "mineru", "MinerU/mineru", skip_dirs=common_skip)
        if include_tests:
            file_count += _add_tree(tf, mineru_root / "tests", "MinerU/tests", skip_dirs=common_skip)

        archive = mineru_root / "benchmark" / "archive"
        if include_dev6:
            dev6_dir = archive / "rc2-final01" / "input"
            dev6_entries: dict[str, str] = {}
            for case in DEFAULT_DEV6_CASES:
                pdf_path = dev6_dir / f"{case}.pdf"
                arc = f"data/dev6/{case}.pdf"
                file_count += _add_file(tf, pdf_path, arc)
                dev6_entries[case] = arc
            manifest["dev6"] = dev6_entries
            corpora.append("dev6")

        if include_entrypoints:
            intake = json.loads((archive / "step4-intake01" / "intake_manifest.json").read_text(encoding="utf-8"))
            pdf_dir = Path(intake["pdf_dir"])
            by_slug = {doc["sha256"][:12]: pdf_dir / doc["relative_path"] for doc in intake["documents"]}
            g19_entries: dict[str, dict[str, str]] = {}
            for slug, page_range in G19_TARGETS:
                arc = f"data/g19/{slug}.pdf"
                file_count += _add_file(tf, by_slug[slug], arc)
                g19_entries[slug] = {"path": arc, "page_range": page_range}
            manifest["g19"] = g19_entries

            g19_ref_entries: dict[str, str] = {}
            for mode in ("default", "full"):
                ref_file = archive / "step4-preds01" / "runs" / "f1d318b0dd76" / "release" / f"{mode}.md"
                arc = f"data/g19_ref/f1d318b0dd76_release_{mode}.md"
                file_count += _add_file(tf, ref_file, arc)
                g19_ref_entries[f"f1d318b0dd76_{mode}"] = arc
            manifest["g19_ref"] = g19_ref_entries

            g18_plan = json.loads((archive / "rc2-g18-01" / "g18_plan.json").read_text(encoding="utf-8"))
            g18_paths = {job["sha12"]: Path(job["path"]) for job in g18_plan["jobs"]}
            gold_entries: dict[str, str] = {}
            for slug in GOLD_TARGETS:
                arc = f"data/gold/{slug}.pdf"
                file_count += _add_file(tf, g18_paths[slug], arc)
                gold_entries[slug] = arc
            manifest["gold"] = gold_entries
            corpora.append("entrypoints")

        if include_g18:
            g18_plan = json.loads((archive / "rc2-g18-01" / "g18_plan.json").read_text(encoding="utf-8"))
            jobs_out: list[dict[str, str]] = []
            for job in g18_plan["jobs"]:
                sha12 = str(job["sha12"])
                arc = f"data/g18/{sha12}.pdf"
                file_count += _add_file(tf, Path(job["path"]), arc)
                jobs_out.append(
                    {
                        "sha12": sha12,
                        "sha256": str(job["sha256"]),
                        "suite": str(job.get("suite", "g18")),
                        "path": arc,
                    }
                )
            manifest["g18"] = {"jobs": jobs_out}
            corpora.append("g18")

        manifest_bytes = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")
        file_count += _add_bytes(tf, manifest_bytes, "data/manifest.json")

    size_bytes = output_path.stat().st_size
    return {
        "bundle_path": str(output_path),
        "size_mb": round(size_bytes / 1048576, 2),
        "size_bytes": size_bytes,
        "file_count": file_count,
        "sha256": _sha256_file(output_path),
        "corpora": corpora,
    }


def upload_file_chunked(
    local_path: Path,
    remote_path: str,
    *,
    session: str,
    chunk_bytes: int = 8 * 1024 * 1024,
    max_retries: int = 3,
) -> list[str]:
    """Upload a file directly or in fixed-size chunks with per-chunk retry."""
    local_path = local_path.resolve()
    total_size = local_path.stat().st_size

    def _upload_with_retry(src: Path, dst: str) -> None:
        last_err: Exception | None = None
        for attempt in range(1, max_retries + 1):
            try:
                run_colab_cmd(["upload", "-s", session, to_wsl_path(src), dst], check=True)
                return
            except Exception as exc:
                last_err = exc
                print(f"[runner] Upload attempt {attempt}/{max_retries} failed for {dst}: {exc}", flush=True)
                if attempt < max_retries:
                    time.sleep(2.0)
        assert last_err is not None
        raise last_err

    if total_size <= chunk_bytes:
        _upload_with_retry(local_path, remote_path)
        return []

    total_chunks = (total_size + chunk_bytes - 1) // chunk_bytes
    chunk_paths: list[str] = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        with local_path.open("rb") as src_stream:
            for idx in range(total_chunks):
                data = src_stream.read(chunk_bytes)
                part_local = tmp_dir / f"part{idx:03d}"
                part_local.write_bytes(data)
                part_remote = f"{remote_path}.part{idx:03d}"
                _upload_with_retry(part_local, part_remote)
                chunk_paths.append(part_remote)
                print(f"[runner] Uploaded chunk {idx + 1}/{total_chunks} ({len(data) / 1048576:.2f} MB)", flush=True)
    return chunk_paths


def render_remote_launcher(
    env_overrides: Mapping[str, str],
    driver_remote_path: str,
    *,
    reassemble_target: str | None = None,
    chunk_paths: Sequence[str] = (),
    expected_sha256: str | None = None,
) -> str:
    """Generate a Python launcher executed inside the Colab kernel via `colab exec -f`."""
    env_literal = json.dumps(dict(env_overrides), sort_keys=True)
    driver_literal = json.dumps(driver_remote_path)
    reassemble_block = ""
    if chunk_paths:
        if not reassemble_target:
            raise ValueError("reassemble_target is required when chunk_paths is non-empty")
        chunks_literal = json.dumps(list(chunk_paths))
        target_literal = json.dumps(reassemble_target)
        sha_literal = json.dumps(expected_sha256)
        reassemble_block = (
            "import hashlib\n"
            f"_chunks = {chunks_literal}\n"
            f"_target = {target_literal}\n"
            f"_expected_sha = {sha_literal}\n"
            "with open(_target, 'wb') as _out:\n"
            "    for _cp in _chunks:\n"
            "        with open(_cp, 'rb') as _in:\n"
            "            while True:\n"
            "                _buf = _in.read(1024 * 1024)\n"
            "                if not _buf:\n"
            "                    break\n"
            "                _out.write(_buf)\n"
            "        os.remove(_cp)\n"
            "if _expected_sha:\n"
            "    _h = hashlib.sha256()\n"
            "    with open(_target, 'rb') as _chk:\n"
            "        for _buf in iter(lambda: _chk.read(1024 * 1024), b''):\n"
            "            _h.update(_buf)\n"
            "    _actual = _h.hexdigest()\n"
            "    if _actual != _expected_sha:\n"
            "        raise RuntimeError(f'Bundle SHA-256 mismatch: expected {_expected_sha}, got {_actual}')\n"
            "print(f'[launcher] Reassembled {len(_chunks)} chunks into {_target}', flush=True)\n"
        )
    return (
        "import json, os, subprocess, sys\n"
        f"{reassemble_block}"
        f"env = dict(os.environ)\n"
        f"env.update(json.loads({env_literal!r}))\n"
        f"driver = {driver_literal}\n"
        "proc = subprocess.Popen(\n"
        "    [sys.executable, '-u', driver],\n"
        "    env=env,\n"
        "    stdout=subprocess.PIPE,\n"
        "    stderr=subprocess.STDOUT,\n"
        "    text=True,\n"
        "    errors='replace',\n"
        ")\n"
        "assert proc.stdout is not None\n"
        "for line in proc.stdout:\n"
        "    print(line, end='', flush=True)\n"
        "rc = proc.wait()\n"
        "print(f'[launcher] remote driver exit code: {rc}', flush=True)\n"
        "if rc != 0:\n"
        "    raise SystemExit(rc)\n"
    )


def _cmd_check() -> int:
    print("=== colab usage ===", flush=True)
    run_colab_cmd(["usage"], check=True)
    print("=== colab sessions ===", flush=True)
    run_colab_cmd(["sessions"], check=True)
    return 0


def _cmd_bundle(args: argparse.Namespace) -> int:
    mineru_root = args.mineru_root.resolve()
    docvortex_root = args.docvortex_root.resolve()
    summary = build_bundle(
        args.output,
        mineru_root=mineru_root,
        docvortex_root=docvortex_root,
        include_dev6=args.include_dev6,
        include_entrypoints=args.include_entrypoints,
        include_g18=args.include_g18,
        include_tests=not args.no_tests,
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    profile = parse_profile(args.profile)
    stages = parse_stages(args.stages)
    dev6_cases = parse_dev6_cases(args.dev6_cases)
    gpu = args.gpu.strip().upper()
    if gpu not in VALID_GPUS:
        raise ValueError(f"Unsupported --gpu {args.gpu!r}. Expected one of: {', '.join(VALID_GPUS)}")

    out_dir: Path = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    mineru_root = args.mineru_root.resolve()
    docvortex_root = args.docvortex_root.resolve()
    driver_local = mineru_root / "tools" / "colab_remote_driver.py"

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        if args.bundle is not None:
            bundle_local = args.bundle.resolve()
            if not bundle_local.is_file():
                raise FileNotFoundError(f"Bundle not found: {bundle_local}")
        else:
            bundle_local = tmp_dir / "mineru_bundle.tar.gz"
            info = build_bundle(
                bundle_local,
                mineru_root=mineru_root,
                docvortex_root=docvortex_root,
                include_dev6=args.include_dev6 or ("dev6" in stages) or ("entrypoints" in stages),
                include_entrypoints=args.include_entrypoints or ("entrypoints" in stages),
                include_g18=args.include_g18 or ("g18" in stages),
                include_tests=("unit" in stages) and not args.no_tests,
            )
            print(f"[runner] Built bundle: {json.dumps(info)}", flush=True)

        bundle_sha256 = _sha256_file(bundle_local)
        env_overrides = {
            "COLAB_PROFILE": profile,
            "COLAB_STAGES": ",".join(stages),
            "COLAB_DEV6_CASES": ",".join(dev6_cases),
            "COLAB_DEV6_BATCHES": str(args.dev6_batches),
            "COLAB_DEV6_ITERS": str(args.dev6_iters),
            "COLAB_BUNDLE_PATH": "/content/mineru_bundle.tar.gz",
            "COLAB_WORK_DIR": "/content/work",
            "COLAB_RESULTS_DIR": "/content/results",
            "COLAB_RESULTS_ARCHIVE": "/content/results.tar.gz",
        }
        if args.drive_cache:
            env_overrides["COLAB_DRIVE_CACHE"] = args.drive_cache

        session = args.session
        ledger: dict[str, Any] = {
            "session": session,
            "gpu": gpu,
            "profile": profile,
            "stages": stages,
            "timestamps": {},
        }
        before_proc = run_colab_cmd(["usage"], check=True, capture_output=True)
        print(before_proc.stdout, end="", flush=True)
        ledger["usage_before"] = parse_colab_usage((before_proc.stdout or "") + "\n" + (before_proc.stderr or ""))

        t_new_start = time.time()
        new_args = ["new", "-s", session]
        if gpu != "CPU":
            new_args.extend(["--gpu", gpu])
        run_colab_cmd(new_args, check=True)
        t_provisioned = time.time()
        ledger["timestamps"]["t_new_start"] = round(t_new_start, 3)
        ledger["timestamps"]["t_provisioned"] = round(t_provisioned, 3)

        after_new_proc = run_colab_cmd(["usage"], check=False, capture_output=True)
        print(after_new_proc.stdout, end="", flush=True)
        ledger["usage_after_new"] = parse_colab_usage((after_new_proc.stdout or "") + "\n" + (after_new_proc.stderr or ""))

        exec_rc = 1
        try:
            chunk_paths = upload_file_chunked(
                bundle_local,
                "/content/mineru_bundle.tar.gz",
                session=session,
            )
            upload_file_chunked(
                driver_local,
                "/content/colab_remote_driver.py",
                session=session,
            )
            ledger["timestamps"]["t_upload_done"] = round(time.time(), 3)
            if args.drive_cache:
                run_colab_cmd(["drivemount", "-s", session], check=True)

            launcher_local = tmp_dir / "launch_driver.py"
            launcher_local.write_text(
                render_remote_launcher(
                    env_overrides,
                    "/content/colab_remote_driver.py",
                    reassemble_target="/content/mineru_bundle.tar.gz",
                    chunk_paths=chunk_paths,
                    expected_sha256=bundle_sha256,
                ),
                encoding="utf-8",
            )

            ledger["timestamps"]["t_exec_start"] = round(time.time(), 3)
            exec_proc = run_colab_cmd(
                ["exec", "-s", session, "--timeout", "0", "-f", to_wsl_path(launcher_local)],
                check=False,
            )
            ledger["timestamps"]["t_exec_end"] = round(time.time(), 3)
            exec_rc = exec_proc.returncode

            archive_local = out_dir / "results.tar.gz"
            dl_proc = run_colab_cmd(
                ["download", "-s", session, "/content/results.tar.gz", to_wsl_path(archive_local)],
                check=False,
            )
            ledger["timestamps"]["t_download_done"] = round(time.time(), 3)
            if dl_proc.returncode == 0 and archive_local.is_file():
                with tarfile.open(archive_local, "r:gz") as tf:
                    tf.extractall(path=out_dir, filter="data")
                print(f"[runner] Results extracted to {out_dir}", flush=True)
            else:
                print(f"[runner] Warning: failed to download /content/results.tar.gz (exit {dl_proc.returncode})", flush=True)
        finally:
            if not args.keep_session:
                run_colab_cmd(["stop", "-s", session], check=False)
            t_stop_done = time.time()
            ledger["timestamps"]["t_stop_done"] = round(t_stop_done, 3)
            ledger["elapsed_session_seconds"] = round(t_stop_done - t_provisioned, 2)
            after_stop_proc = run_colab_cmd(["usage"], check=False, capture_output=True)
            print(after_stop_proc.stdout, end="", flush=True)
            ledger["usage_after_stop"] = parse_colab_usage(
                (after_stop_proc.stdout or "") + "\n" + (after_stop_proc.stderr or "")
            )
            bal_before = ledger["usage_before"].get("balance_cu")
            bal_after = ledger["usage_after_stop"].get("balance_cu")
            if isinstance(bal_before, float) and isinstance(bal_after, float):
                ledger["measured_cu_delta"] = round(bal_before - bal_after, 4)
            else:
                ledger["measured_cu_delta"] = None
            ledger["exec_exit_code"] = exec_rc
            (out_dir / "cu_ledger.json").write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")

    return exec_rc


def _build_parser() -> argparse.ArgumentParser:
    default_mineru = Path(__file__).resolve().parents[1]
    default_docvortex = default_mineru.parent / "DocVortex"

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("check", help="Check Colab CU balance and active sessions")

    bundle_p = sub.add_parser("bundle", help="Build a tar.gz bundle for Colab upload")
    bundle_p.add_argument("-o", "--output", type=Path, required=True)
    bundle_p.add_argument("--mineru-root", type=Path, default=default_mineru)
    bundle_p.add_argument("--docvortex-root", type=Path, default=default_docvortex)
    bundle_p.add_argument("--include-dev6", action="store_true")
    bundle_p.add_argument("--include-entrypoints", action="store_true")
    bundle_p.add_argument("--include-g18", action="store_true")
    bundle_p.add_argument("--no-tests", action="store_true")

    run_p = sub.add_parser("run", help="Provision Colab runtime, upload bundle, run driver, fetch results, stop runtime")
    run_p.add_argument("--bundle", type=Path, default=None)
    run_p.add_argument("--out-dir", type=Path, required=True)
    run_p.add_argument("--gpu", default="L4", help=f"One of: {', '.join(VALID_GPUS)}")
    run_p.add_argument("--profile", default="full", help=f"One of: {', '.join(VALID_PROFILES)}")
    run_p.add_argument("--stages", default="unit,entrypoints,dev6")
    run_p.add_argument("--dev6-cases", default=",".join(DEFAULT_DEV6_CASES))
    run_p.add_argument("--dev6-batches", type=int, default=2)
    run_p.add_argument("--dev6-iters", type=int, default=5)
    run_p.add_argument("--session", default="mineru-l4-qual")
    run_p.add_argument("--drive-cache", default="")
    run_p.add_argument("--keep-session", action="store_true")
    run_p.add_argument("--include-dev6", action="store_true")
    run_p.add_argument("--include-entrypoints", action="store_true")
    run_p.add_argument("--include-g18", action="store_true")
    run_p.add_argument("--no-tests", action="store_true")
    run_p.add_argument("--mineru-root", type=Path, default=default_mineru)
    run_p.add_argument("--docvortex-root", type=Path, default=default_docvortex)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.cmd == "check":
        return _cmd_check()
    if args.cmd == "bundle":
        return _cmd_bundle(args)
    return _cmd_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
