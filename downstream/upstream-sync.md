# Downstream Fork & Upstream Sync Record

## Fork Pair & Reviewed Upstream Bases

| Repository | Personal fork (`origin`) | Branch | Upstream (`upstream`) | Reviewed upstream base |
| --- | --- | --- | --- | --- |
| MinerU | `git@github.com:jason19956779/MinerU.git` | `personal/main` | `https://github.com/opendatalab/MinerU.git` | `9ea76b9faec641f2b8adbfe59f711f3b14e2e959` (`mineru-4.4.3-released-1-g9ea76b9f`) |
| DocVortex | `git@github.com:jason19956779/DocVortex.git` | `personal/main` | `https://github.com/myhloli/DocVortex.git` | `499921d7ae0d18bda55cce95f6ac2c848903d0d6` (`v0.8.6`) |

## Ownership Boundaries

- **DocVortex** owns native document parsing, basic PDF access/classification, shared `MiddleJson` schema (`schemas/middle-2.0.json`, `src/docvortex/schema.py`), deterministic post-processing (`pages.py`, `paragraphs.py`, `pdf_figures.py`, `pdf_footnotes.py`), general renderers (Markdown, HTML, LaTeX, DOCX, EPUB, PDF, Structured Content), and export bundles.
- **MinerU** owns OCR/VLM/Hybrid inference (`mineru/backend/analysis/pdf/`), model lifecycle, product configuration, Content List V1/V2 (`mineru/render/_internal/content_list/`), Doclib (`mineru/doclib/`), Gradio/CLI/API entry points, and LLM augmentation.

## Local Customizations on `personal/main`

### DocVortex (`7040d7a4bec564b69d61f54ebf51ea2ea8a57140`)

- Added figure and footnote post-processing modules (`src/docvortex/postprocess/pdf_figures.py`, `src/docvortex/postprocess/pdf_footnotes.py`).
- Updated page/paragraph post-processing, schema (`schemas/middle-2.0.json`, `src/docvortex/schema.py`, `docs/JSON_PROTOCOL.md`), planner, and EPUB/Structured Content renderers.
- Added unit tests (`tests/unittest/test_fragment_continuation.py`, `tests/unittest/test_postprocess_pages.py`, `tests/unittest/test_postprocess_paragraphs.py`).

### MinerU

- PDF layout/page-note restoration and adjacent figure caption splitting (`mineru/backend/analysis/pdf/`, `tests/unittest/test_pdf_adjacent_captions.py`, `tests/unittest/test_pdf_page_note_types.py`, `tests/unittest/test_pdf_inline_vlm_window.py`).
- Content List V1/V2 figure/footnote rendering preservation (`mineru/render/_internal/content_list/`, `tests/unittest/test_content_list_render.py`, `tests/unittest/test_content_list_v2_render.py`).
- Doclib cache artifact semantics and Windows Gradio URL assertion fix (`mineru/doclib/`, `tests/unittest/test_doclib_cache_semantics.py`, `tests/unittest/test_kit_gradio_conversion.py`).
- Experiment scripts, patches, and withheld-data inventory (`experiment/`).

## Inherited Workflow Audit

- **MinerU `.github/workflows/cli.yml`**: `changes` and `ci-result` jobs already gate on `github.repository == 'opendatalab/MinerU'`. Install steps now route through `scripts/ci/install_docvortex_from_manifest.py`.
- **MinerU `.github/workflows/python-package.yml`**: `validate-source` and `publish` already gate on `github.repository == 'opendatalab/MinerU'`. `check-install` uses `scripts/ci/install_docvortex_from_manifest.py` so custom DocVortex wheels can be verified once published.
- **DocVortex `.github/workflows/publish.yml`**: `gate` and `pypa/gh-action-pypi-publish@release/v1` are gated on `github.repository == 'myhloli/DocVortex'` so personal fork releases never run upstream's `origin/main` gate or attempt PyPI publication.
- **DocVortex `.github/workflows/fork-release.yml`**: Manual `workflow_dispatch` workflow for `jason19956779/DocVortex` that validates `src/docvortex/version.py`, refuses to overwrite an existing tag/release, invokes `native-wheels.yml` (Rust `1.98.1` + `cibuildwheel`), and publishes all five platform wheels + `SHA256SUMS.txt` + `release-metadata.json` to a GitHub Release.

## Development & Release Workflow (CI Releases + Local Dev Repack)

- **Public fork experiment policy:** Because GitHub does not allow converting a public fork into a private repository, `experiment/` binaries, PDFs, wheels, logs, and derived paper outputs stay local and ignored via `experiment/.gitignore`; only scripts, patches, and non-content metadata (`experiment/inventory.json`, `run.json`) are committed.
- **Local pure-Python DocVortex iteration:** When `rust/`, `Cargo.toml`, `Cargo.lock`, and `setup.py` have not changed relative to your base wheel, use `../DocVortex/scripts/repack-dev-wheel.sh --base-wheel <wheel> --install-venv .venv` to dynamically pack `src/docvortex/**` onto the base wheel's `_native` extension under a `+mineru.dev` version. Never publish or pin a repacked dev wheel.
- **Releasing and pinning `0.8.6+mineru.9`+:**
  1. Push reviewed `DocVortex` changes (with bumped `src/docvortex/version.py`) to `jason19956779/DocVortex` `personal/main`.
  2. Run **Actions → Fork Release → Run workflow** on `personal/main` to build multi-platform native wheels and create the GitHub Release.
  3. Copy the exact `scripts/update-docvortex.sh ... --pin` command from the GitHub Release notes, run `scripts/verify-integration.sh`, and commit/push `MinerU`.

## Installing with Plain `pip` or `uv`

While `pinned = false` (`interim-repacked` status), Windows environments with the local interim wheel install both packages in a single command so PyPI does not overwrite `0.8.6+mineru.8`:

```bash
# Using the manifest helper (recommended; verifies SHA-256)
python scripts/ci/install_docvortex_from_manifest.py --installer uv --manifest downstream/compatibility.toml --target '.[test]'

# Plain pip equivalent (when using the local verified Windows wheel)
python -m pip install experiment/review/docvortex-0.8.6+mineru.8-cp311-abi3-win_amd64.whl '.[test]'
```

Once `0.8.6+mineru.9` wheels are built from source (Rust 1.98.1 + `uv build --wheel`), published to a GitHub Release on `jason19956779/DocVortex`, and pinned via `scripts/update-docvortex.sh --pin`:

```bash
# Plain pip from pinned GitHub Release wheel URL (replace <wheel-url> with the manifest URL for your platform)
python -m pip install "<wheel-url>" .
```

## Upstream Sync Review Log

| Date (UTC) | Repository | Upstream Ref / Commit | Decision | Notes |
| --- | --- | --- | --- | --- |
| 2026-12-13 | MinerU | `9ea76b9f` (`mineru-4.4.3-released-1-g9ea76b9f`) | Initial fork base | Upstream tags up to `mineru-4.4.6-released` fetched for future review |
| 2026-12-13 | DocVortex | `499921d7` (`v0.8.6`) | Initial fork base | Upstream tags `v0.8.7`, `v0.8.8` fetched for future review |
