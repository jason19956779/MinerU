"""Exercise durable scan archives through the real WebUI conversion service."""

import asyncio
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

from docvortex.schema import DocumentProperties

from mineru.kit.gradio.archive import _archive_source
from mineru.kit.gradio.artifacts import render_download
from mineru.kit.gradio.conversion import ConversionInput, ConversionRun, ConversionSuccess
from mineru.kit.gradio.conversion_service import ConversionService
from mineru.parser.base import ParseResult
from mineru.version import __version__
from tests.unittest.test_kit_gradio import _middle_json, _pdf_bytes


def test_complete_scan_archive_and_downloads(tmp_path: Path) -> None:
    source = tmp_path / "id-123.pdf"
    source.write_bytes(_pdf_bytes(2))
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    root = tmp_path / "custom"
    result = ParseResult(_middle_json(page_indices=(1,)))
    result.middle_json.metadata.document = DocumentProperties(title="A Study: Tables / Figures")
    service = ConversionService(
        SimpleNamespace(parse_file=AsyncMock(return_value=result)),
        output_root=root,
        tier_choices=("flash",),
        max_pages=None,
        slot=None,
    )

    async def scan() -> list[Path]:
        folders = []
        for index in range(2):
            outcome = await service.execute(
                ConversionRun(str(index)), ConversionInput(str(source), 0, "2", session_id="s"), public_base_url="http://test"
            )
            assert isinstance(outcome, ConversionSuccess)
            artifacts = outcome.output.artifacts
            folders.append(artifacts.root)
            assert outcome.output.preview.pdf_path == root / "sources" / f"A Study Tables Figures - {digest[:7]}.pdf"
            manifest = artifacts.root / "metadata.json"
            before = json.loads(manifest.read_bytes())
            if index == 0:
                with ThreadPoolExecutor(max_workers=2) as pool:
                    paths = list(pool.map(lambda fmt: render_download(artifacts.as_state(), fmt), ["markdown", "json"]))
                assert all(Path(path).parent == artifacts.root for path in paths)
                assert not (artifacts.root / "downloads").exists()
            info = json.loads(manifest.read_bytes())
            assert info["finished_at"] == before["finished_at"]
            assert datetime.fromisoformat(info["finished_at"]).utcoffset() is not None
            assert info["mineru_version"] == __version__ and info["docvortex_version"] == version("docvortex")
            assert info["scan_level"] == "flash" and info["parse_mode"] == "txt" and info["pages"] == [2]
            assert info["source"]["sha256"] == digest
            assert root / info["source"]["path"] == outcome.output.preview.pdf_path
            assert info["files"] == {
                p.relative_to(artifacts.root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in artifacts.root.rglob("*")
                if p.is_file() and p != manifest
            }
            assert any(name.startswith("images/") for name in info["files"])
        await service.sources.retire("s")
        return folders

    first, second = asyncio.run(scan())
    assert re.fullmatch(r"\d{4}-\d\d-\d\d-\d\d-\d\d A Study Tables Figures", first.name)
    assert first != second and (first.name[:16] != second.name[:16] or second.name == first.name + " (2)")
    assert set(root.iterdir()) == {first, second, root / "sources"}
    (archived,) = (root / "sources").iterdir()
    assert archived.read_bytes() == source.read_bytes()


def test_source_prefix_collision_never_overwrites_a_different_file(tmp_path: Path) -> None:
    original = tmp_path / "upload.pdf"
    original.write_bytes(_pdf_bytes())
    digest = hashlib.sha256(original.read_bytes()).hexdigest()
    directory = tmp_path / "sources"
    directory.mkdir()
    occupied = directory / f"Study - {digest[:7]}.pdf"
    occupied.write_bytes(b"different")
    with ThreadPoolExecutor(max_workers=2) as pool:
        paths = list(pool.map(lambda _: _archive_source(original, directory, "Study", digest), range(2)))
    assert paths[0] == paths[1] == directory / f"Study - {digest[:8]}.pdf"
    assert paths[0].read_bytes() == original.read_bytes()
    assert occupied.read_bytes() == b"different"
