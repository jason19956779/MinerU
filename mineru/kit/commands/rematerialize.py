"""Lazy-loaded `mineru-kit rematerialize` subcommand."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from ...utils.i18n import t
from ..errors import exit_with_message
from ..output import print_success


def rematerialize_cmd(
    pdf: str = typer.Argument(..., help=t("Source PDF file path")),
    middle_json: str = typer.Argument(..., help=t("Materialized middle_json.json file path")),
    output: str = typer.Option(..., "-o", "--output", help=t("Output directory for regenerated images")),
    verify: bool = typer.Option(
        True,
        "--verify/--no-verify",
        help=t("Verify regenerated assets against docvortex_asset_manifest"),
    ),
) -> None:
    """Re-materialize PDF visual assets from a source PDF and materialized middle JSON."""
    pdf_path = Path(pdf).expanduser()
    middle_path = Path(middle_json).expanduser()
    output_dir = Path(output).expanduser()

    if not pdf_path.exists():
        exit_with_message("file_not_found", t("File not found: {path}", path=pdf_path), "pdf")
    if not pdf_path.is_file():
        exit_with_message("invalid_request", t("Source PDF path is not a file: {path}", path=pdf_path), "pdf")
    if not middle_path.exists():
        exit_with_message("file_not_found", t("File not found: {path}", path=middle_path), "middle_json")
    if not middle_path.is_file():
        exit_with_message(
            "invalid_request",
            t("Middle JSON path is not a file: {path}", path=middle_path),
            "middle_json",
        )
    if output_dir.exists() and not output_dir.is_dir():
        exit_with_message(
            "invalid_request",
            t("Output path must be a directory: {path}", path=output_dir),
            "output",
        )

    from docvortex.assets import validate_image_sidecar_path
    from docvortex.export import AssetIntegrityError, rematerialize_pdf_assets
    from docvortex.schema import MiddleJson

    from ...parser.writer import FileBasedDataWriter

    try:
        pdf_bytes = pdf_path.read_bytes()
        parsed_middle = MiddleJson.from_json(middle_path.read_text(encoding="utf-8"))
        assets = rematerialize_pdf_assets(pdf_bytes, parsed_middle, verify_manifest=verify)
    except AssetIntegrityError as exc:
        exit_with_message("asset_integrity_error", str(exc))
    except (ValueError, json.JSONDecodeError) as exc:
        exit_with_message("invalid_request", str(exc))

    output_dir.mkdir(parents=True, exist_ok=True)
    writer = FileBasedDataWriter(str(output_dir))
    for rel_path, payload in sorted(assets.items()):
        writer.write(validate_image_sidecar_path(rel_path), payload)

    print_success(t("Rematerialized {count} asset(s) into {output}.", count=len(assets), output=output_dir))


__all__ = ["rematerialize_cmd"]
