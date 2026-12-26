# Copyright (c) Opendatalab. All rights reserved.
"""Shared paths, provenance, hashing, and JSON helpers for the Hybrid experiment series."""

from __future__ import annotations

import hashlib
import json
import platform
import re
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
DOCVORTEX_ROOT: Path = REPO_ROOT.parent / "DocVortex"
REVIEW_ROOT = REPO_ROOT / "benchmark/work/review"
BENCHPDF_DIR: Path = REVIEW_ROOT / "benchpdf"
BENCHPDF_HYBRID_DIR: Path = REVIEW_ROOT / "benchpdf-hybrid"
SERIES_ROOT: Path = REVIEW_ROOT / "hybrid_series"

GOLD_VERIFICATION_ROOT = SERIES_ROOT / "gold_verification"
DEFAULT_SPLITS_PATH: Path = SERIES_ROOT / "E00_corpus_and_oracles" / "reports" / "splits_110.json"
DEFAULT_INVENTORY_PATH: Path = SERIES_ROOT / "E00_corpus_and_oracles" / "reports" / "corpus_inventory_110.json"
DEFAULT_DUPLICATES_PATH: Path = SERIES_ROOT / "E00_corpus_and_oracles" / "reports" / "duplicates_135.json"
DEFAULT_MANIFEST_PATH: Path = SERIES_ROOT / "E00_corpus_and_oracles" / "reports" / "manifest_110.json"
DEFAULT_BASELINE_ORACLE_PATH: Path = SERIES_ROOT / "E00_corpus_and_oracles" / "reports" / "baseline_oracle_55.json"

_SAFE_TAG_RE = re.compile(r"[^A-Za-z0-9_-]+")


def sha256_bytes(data: bytes) -> str:
    """Return the lowercase hexadecimal SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Return the lowercase hexadecimal SHA-256 digest of a file streamed in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def slug_for_pdf(pdf_path: Path, digest: str) -> str:
    """Generate a stable, short ASCII directory slug matching tools/capture_hybrid_corpus.py."""
    doc_match = re.match(r"^\[?(DOC-\d+)\]?", pdf_path.stem, re.IGNORECASE)
    if doc_match:
        return doc_match.group(1).lower()
    cleaned = re.sub(r"[^A-Za-z0-9]+", "-", pdf_path.stem.lower()).strip("-")
    prefix = cleaned[:40].rstrip("-") or "doc"
    return f"{prefix}-{digest[:8]}"


def _safe_package_version(dist_name: str) -> str | None:
    """Return an installed distribution version or None if unavailable."""
    try:
        return version(dist_name)
    except PackageNotFoundError:
        return None


def _run_git(repo_dir: Path, args: list[str]) -> str | None:
    """Run a read-only git command inside repo_dir and return stripped stdout or None."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_dir), *args],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def git_revision(repo_dir: Path) -> dict[str, Any]:
    """Capture commit hash, branch name, and dirty status for a git repository."""
    if not (repo_dir / ".git").exists():
        return {"exists": False, "path": str(repo_dir), "commit": None, "branch": None, "dirty": None}
    commit = _run_git(repo_dir, ["rev-parse", "HEAD"])
    branch = _run_git(repo_dir, ["rev-parse", "--abbrev-ref", "HEAD"])
    status = _run_git(repo_dir, ["status", "--porcelain"])
    return {
        "exists": True,
        "path": str(repo_dir),
        "commit": commit,
        "branch": branch,
        "dirty": bool(status) if status is not None else None,
    }


def collect_provenance() -> dict[str, Any]:
    """Collect reproducible runtime, repository, and dependency provenance metadata."""
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "mineru_git": git_revision(REPO_ROOT),
        "docvortex_version": _safe_package_version("docvortex"),
        "docvortex_sibling_git": git_revision(DOCVORTEX_ROOT) if DOCVORTEX_ROOT.is_dir() else {"exists": False},
        "pypdfium2_version": _safe_package_version("pypdfium2"),
        "onnxruntime_version": _safe_package_version("onnxruntime"),
        "pypdf_version": _safe_package_version("pypdf"),
        "mineru_version": _safe_package_version("mineru"),
    }


def create_run_dir(exp_dir: Path, tag: str = "") -> Path:
    """Create and return a unique timestamped run directory under exp_dir/runs/."""
    utc_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    short_id = uuid.uuid4().hex[:8]
    clean_tag = _SAFE_TAG_RE.sub("-", tag.strip()).strip("-_")[:32]
    suffix = f"_{clean_tag}" if clean_tag else ""
    run_dir = exp_dir / "runs" / f"{utc_stamp}_{short_id}{suffix}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def write_json(path: Path, payload: Any) -> None:
    """Write a JSON payload encoded as UTF-8 with deterministic readable formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_json(path: Path) -> Any:
    """Read and parse a UTF-8 JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def load_corpus_splits(splits_path: Path | None = None) -> dict[str, Any]:
    """Load the frozen stratified 110-PDF corpus splits."""
    target = splits_path or DEFAULT_SPLITS_PATH
    if not target.is_file():
        raise FileNotFoundError(f"Missing splits file: {target}. See benchmark/README.md for checkout instructions.")
    data = read_json(target)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {target}")
    if target == DEFAULT_SPLITS_PATH:
        for split in ("dev", "locked_test", "smoke", "short_slice_suite"):
            for row in data.get(split, []):
                row["path"] = str(BENCHPDF_DIR / row["canonical_filename"])
    return data


def find_existing_captures(hybrid_dir: Path = BENCHPDF_HYBRID_DIR) -> dict[str, dict[str, Any]]:
    """Index existing ModelJson captures in hybrid_dir by source PDF SHA-256."""
    captures: dict[str, dict[str, Any]] = {}
    if not hybrid_dir.is_dir():
        return captures
    for meta_path in sorted(hybrid_dir.glob("*/capture_meta.json")):
        try:
            meta = read_json(meta_path)
        except (OSError, ValueError):
            continue
        if not isinstance(meta, dict):
            continue
        digest = meta.get("sha256")
        model_path = meta_path.parent / "model.json"
        if not isinstance(digest, str) or not digest or not model_path.is_file():
            continue
        existing = captures.get(digest)
        pages = meta.get("pages") or meta.get("requested_pages") or []
        candidate: dict[str, Any] = {
            "slug": meta.get("slug") or meta_path.parent.name,
            "source_pdf": meta.get("source_pdf"),
            "model_json_path": str(model_path),
            "capture_meta_path": str(meta_path),
            "pages": list(pages) if isinstance(pages, list) else [],
            "resolved_mode": meta.get("resolved_mode"),
            "seconds": meta.get("seconds"),
            "error": meta.get("error"),
        }
        # Prefer an error-free capture with more captured pages if duplicates exist.
        if existing is None or (
            (existing.get("error") is not None and candidate["error"] is None)
            or (
                (existing.get("error") is None) == (candidate["error"] is None)
                and len(candidate["pages"]) > len(existing["pages"])
            )
        ):
            captures[digest] = candidate
    return captures


def select_split_records(
    splits: dict[str, Any],
    split_name: str,
    *,
    allow_locked_test: bool = False,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Resolve requested split records while enforcing locked_test access discipline."""
    if split_name not in {"dev", "locked_test", "all", "smoke"}:
        raise ValueError(f"Unsupported split: {split_name!r}")
    if split_name in {"locked_test", "all"} and not allow_locked_test:
        raise PermissionError(f"Split {split_name!r} includes locked_test. Pass --allow-locked-test only for final evaluation.")
    if split_name == "all":
        records = list(splits.get("dev", [])) + list(splits.get("locked_test", []))
    else:
        records = list(splits.get(split_name, []))
    if limit is not None:
        if limit < 0:
            raise ValueError(f"limit must be non-negative, got {limit}")
        records = records[:limit]
    return records


def require_locked_test_guard(split_name: str, allow_locked_test: bool) -> None:
    """Validate locked_test guard before performing any experiment work."""
    if split_name in {"locked_test", "all"} and not allow_locked_test:
        raise PermissionError(f"Split {split_name!r} includes locked_test. Pass --allow-locked-test only for final evaluation.")


__all__ = [
    "BENCHPDF_DIR",
    "BENCHPDF_HYBRID_DIR",
    "DEFAULT_BASELINE_ORACLE_PATH",
    "DEFAULT_DUPLICATES_PATH",
    "DEFAULT_INVENTORY_PATH",
    "DEFAULT_MANIFEST_PATH",
    "DEFAULT_SPLITS_PATH",
    "DOCVORTEX_ROOT",
    "REPO_ROOT",
    "SERIES_ROOT",
    "collect_provenance",
    "create_run_dir",
    "find_existing_captures",
    "git_revision",
    "load_corpus_splits",
    "read_json",
    "require_locked_test_guard",
    "select_split_records",
    "sha256_bytes",
    "sha256_file",
    "slug_for_pdf",
    "write_json",
]
