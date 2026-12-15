# Downstream Fork & Upstream Sync Record

## Fork Pair & Reviewed Upstream Bases

| Repository | Personal fork (`origin`) | Branch | Upstream (`upstream`) | Reviewed upstream base |
| --- | --- | --- | --- | --- |
| MinerU | `git@github.com:jason19956779/MinerU.git` | `personal/main` | `https://github.com/opendatalab/MinerU.git` | `9ea76b9faec641f2b8adbfe59f711f3b14e2e959` (`mineru-4.4.3-released-1-g9ea76b9f`) |
| DocVortex | `git@github.com:jason19956779/DocVortex.git` | `personal/main` | `https://github.com/myhloli/DocVortex.git` | `499921d7ae0d18bda55cce95f6ac2c848903d0d6` (`v0.8.6`) |

## Ownership Boundaries

- **DocVortex** owns native document parsing, basic PDF access/classification, shared `MiddleJson` schema (`schemas/middle-2.0.json`, `src/docvortex/schema.py`), deterministic post-processing (`pages.py`, `paragraphs.py`, `pdf_figures.py`, `pdf_footnotes.py`, `src/docvortex/postprocess/hybrid/`), general renderers (Markdown, HTML, LaTeX, DOCX, EPUB, PDF, Structured Content), and export bundles.
- **MinerU** owns OCR/VLM/Hybrid inference (`mineru/backend/analysis/pdf/`, `mineru/backend/postprocess/paragraph_continuation.py`), model lifecycle (`SAT_REPOS`), product configuration, Content List V1/V2 (`mineru/render/_internal/content_list/`), Doclib (`mineru/doclib/`), Gradio/CLI/API entry points, and LLM augmentation.

## Local Customizations on `personal/main`

### DocVortex (`e0e2530d6987f7913c4ab48c60b38cec8b03b070`, `0.8.6+mineru.10`)

- Exposed deterministic Hybrid PDF reconstruction in `src/docvortex/postprocess/hybrid/` (`views`, `roles`, `segmentation`, `stage1b`, `paragraphs`, `projection`) and `project_hybrid_middle_json` / `ContinuationResolver` via `docvortex.postprocess` and `docvortex.public_api`.
- (`7040d7a4bec564b69d61f54ebf51ea2ea8a57140`, `0.8.6+mineru.9`): Added figure and footnote post-processing modules (`src/docvortex/postprocess/pdf_figures.py`, `src/docvortex/postprocess/pdf_footnotes.py`), updated page/paragraph post-processing, schema (`continues_from` in `schemas/middle-2.0.json`, `src/docvortex/schema.py`, `docs/JSON_PROTOCOL.md`), planner, EPUB/Structured Content renderers, and unit tests.

### MinerU (`4.4.3+jason.2`)

- **Production Hybrid PDF tier (`183c44c6`, `593b3461`)**: Added 5th `hybrid` PDF-only tier across `mineru.types`, `backend/analyze.py`, `parser/`, `api_server.py`, `doclib/`, `cli/`, and Gradio (`hybrid_candidate.py`, `layout_rescue.py` borderline text rescue, `paragraph_continuation.py` `SaTOnnxResolver`).
- **Pinned offline SaT ONNX assets & Gradio workspace (`183c44c6`)**: Pinned `sat-3l-sm` and `sat-xlm-roberta-base` SHA-256-verified Hugging Face repos (`mineru/model/registry.py`, `mineru-kit models download/verify --tier hybrid`); added Gradio scan history, workspace provenance archive (`mineru/kit/gradio/archive.py`), and embedded Base64 Markdown export.
- **Academic PDF replay & math recovery tools (`740bbdb0`, `a47f9147`)**: Tracked benchmark, review, and offline math-recovery scripts (`tools/`, `docs/proposals/`); kept private PDFs and outputs local.
- **Base fork customizations (`9a857256`–`c5e75c2f`)**: PDF layout/page-note restoration, adjacent figure caption splitting, Content List V1/V2 figure/footnote preservation, and Doclib cache artifact semantics.

## Windows development and CI

Run from Git Bash in the MinerU root with uv installed.

```bash
bash scripts/dev-setup.sh --from-manifest --python 3.12
bash scripts/verify-integration.sh
bash scripts/run-regression.sh --case all
bash scripts/check-upstream.sh --no-fetch
```

The last command needs a sibling DocVortex checkout. Omit --no-fetch to refresh upstream references.
For pip, install the matching wheel URL from compatibility.toml with its #sha256= digest alongside the MinerU checkout.

The read-only Downstream Windows workflow targets personal/main pushes and pull requests. It verifies the pinned install, extras, rendering, cache behavior, CLI, isolated packaging and regression report. It requires no private papers, model hardware or publishing credentials. Keep inherited publishing gates restricted to upstream.

WSL and Linux runtime fixes and CI are deferred. The shared Windows checkout may select Windows Python under WSL and fail to resolve /mnt paths. Use Git Bash for now. Keep both x64 wheels in the release manifest.

## Release and rollback

The current release pair is **MinerU `4.4.3+jason.2`** (`personal/main`) paired with **DocVortex `0.8.6+mineru.10`** (commit `e0e2530d6987f7913c4ab48c60b38cec8b03b070`, tag/source tag `v0.8.6+mineru.10` in `downstream/compatibility.toml`).

The previous rollback pair is **MinerU `4.4.3+jason.1`** (tag `personal/v4.4.3+jason.1`) paired with **DocVortex `0.8.6+mineru.9`** (source tag `build/docvortex-0.8.6+mineru.9`; historical asset tag `v0.8.6+mineru.9` points to `c526cf07` with metadata recording `e8e03774` after two workflow-only commits — preserve the old tag for existing downloads).

For subsequent releases run the DocVortex Fork Release workflow manually on the selected commit. It verifies the source tag before publishing Windows and Linux x64 wheels. Run the generated update-docvortex.sh command with --dry-run first, review both hashes, then repeat without --dry-run. Run the checks above before tagging the MinerU commit. To roll back, check out the previous personal tag in a separate worktree and install its manifest in a new environment with a separate Doclib data directory.

Doclib stores batches under a processing revision inside each tier. Unversioned and earlier batches remain on disk. Reparse documents when the cache is stale. Increase PROCESSING_REVISION in mineru/doclib/core/parse_artifacts.py for incompatible processing changes independently of the shared JSON schema. Preserve the legacy reader for compatible files.

## Upstream Sync Review Log

| Date (UTC) | Repository | Upstream Ref / Commit | Decision | Notes |
| --- | --- | --- | --- | --- |
| 2026-12-13 | MinerU | `9ea76b9f` (`mineru-4.4.3-released-1-g9ea76b9f`) | Initial fork base | Upstream tags up to `mineru-4.4.6-released` fetched for future review |
| 2026-12-13 | DocVortex | `499921d7` (`v0.8.6`) | Initial fork base | Upstream tags `v0.8.7`, `v0.8.8` fetched for future review |
