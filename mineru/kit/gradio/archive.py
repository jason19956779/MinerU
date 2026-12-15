"""Persistent WebUI scan names, archived originals and checksums."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from dataclasses import replace
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import TYPE_CHECKING, Any

from ...parser.base import ParseResult
from ...utils.atomic_file import atomic_output_path
from ...version import __version__

if TYPE_CHECKING:
    from .artifacts import RunArtifacts


_manifest_lock = Lock()


def article_title(result: ParseResult, source: Path) -> str:
    document = result.middle_json.metadata.document
    title = (document.title or "").strip() if document else ""
    if title and title.casefold() not in {"untitled", "document", "unknown"}:
        return title
    if result.pages and result.pages[0].page_idx == 0:
        for block in result.pages[0].blocks:
            if block.type == "doc_title":
                title = "".join(span.content for span in block.content if span.type == "text").strip()
                if title:
                    return title
    return source.stem


def safe_title(title: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', " ", title)
    normalized = " ".join(cleaned.split()).strip(" .")
    return normalized.encode("utf-8")[:210].decode("utf-8", errors="ignore").rstrip(" .") or "document"


def create_scan_folder(output_root: Path, title: str) -> Path:
    name = f"{datetime.now():%Y-%m-%d-%H-%M} {safe_title(title)}"
    index = 1
    while True:
        root = output_root / (name if index == 1 else f"{name} ({index})")
        try:
            root.mkdir()
            return root
        except FileExistsError:
            index += 1


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _archive_source(source: Path, directory: Path, title: str, digest: str) -> Path:
    directory.mkdir(exist_ok=True)
    if directory.resolve() != directory:
        raise ValueError("The sources directory must be inside the output root")
    # Publish a complete copy exclusively. Concurrent scans may reuse identical bytes.
    copy = None
    try:
        for length in range(7, 65):
            target = directory / f"{safe_title(title)} - {digest[:length]}{source.suffix.lower()}"
            if target.is_symlink():
                raise ValueError("Archived sources must not be symlinks")
            if not target.exists():
                if copy is None:
                    with NamedTemporaryFile(dir=directory, delete=False) as stream:
                        copy = Path(stream.name)
                        with source.open("rb") as data:
                            shutil.copyfileobj(data, stream)
                    if _sha256(copy) != digest:
                        raise ValueError("Source changed during archiving")
                try:
                    if os.name == "nt":
                        # Windows rename refuses existing targets, including on non-NTFS drives.
                        copy.rename(target)
                        copy = None
                    else:
                        os.link(copy, target)
                    return target
                except FileExistsError:
                    pass
            if target.is_file() and _sha256(target) == digest:
                return target
    finally:
        if copy is not None:
            copy.unlink(missing_ok=True)
    raise FileExistsError("No unique archive name available")


def _write_manifest(path: Path, metadata: dict[str, Any]) -> None:
    with atomic_output_path(path) as temporary:
        temporary.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def finalize_scan(artifacts: RunArtifacts, result: ParseResult, upload: Path, *, page_range: str, scan_level: str) -> None:
    """Commit a durable preview and inventory after all conversion outputs are ready."""
    root = artifacts.root
    prepared = artifacts.prepared_source
    title = article_title(result, upload)
    source = prepared.source_path if prepared else upload
    digest = _sha256(source)
    original = {"original_name": upload.name, "sha256": digest}
    if prepared:
        archived = _archive_source(source, root.parent / "sources", title, digest)
        original["filename"] = archived.name
        original["path"] = archived.relative_to(root.parent).as_posix()
        preview = artifacts.paginated_pdf_path
        if not preview.exists() and prepared.parse_path != source:
            shutil.copyfile(prepared.parse_path, preview)
        if not preview.exists():
            preview = archived
        artifacts.prepared_source = replace(
            prepared, root=archived.parent, source_path=archived, parse_path=preview, preview_pdf_path=preview
        )
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError("Unsafe scan artifact")
        if path.is_file() and path != root / "metadata.json":
            files[path.relative_to(root).as_posix()] = _sha256(path)
    middle = result.middle_json
    producer = middle.metadata.producer
    mineru = middle.extensions.get("mineru")
    _write_manifest(
        root / "metadata.json",
        {
            "title": title,
            "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "mineru_version": producer.version if producer.name.lower() == "mineru" else __version__,
            "docvortex_version": result.pipeline_metadata.get("docvortex_version", version("docvortex")),
            "pipeline": result.pipeline_metadata,
            "scan_level": scan_level,
            "parse_mode": mineru.get("parse_mode") if isinstance(mineru, dict) else None,
            "page_range": page_range or "all",
            "pages": [page.page_idx + 1 for page in result.pages],
            "source": original,
            "hash_algorithm": "sha256",
            "files": files,
        },
    )


def record_download(root: Path, path: Path) -> None:
    manifest = root / "metadata.json"
    if not manifest.exists():
        return
    if path.resolve().parent != root or manifest.is_symlink():
        raise ValueError("Unsafe download path")
    with _manifest_lock:
        metadata = json.loads(manifest.read_text(encoding="utf-8"))
        metadata["files"][path.name] = _sha256(path)
        _write_manifest(manifest, metadata)
