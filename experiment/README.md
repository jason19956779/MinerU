# Experiment Data and Regression Tracking

This directory organizes MinerU downstream experiments, verification scripts, patches, and regression runs.

## Layout

```text
experiment/
  README.md
  .gitignore
  inventory.json              # Metadata & SHA-256 inventory of local inputs/runs/wheels
  inputs/                     # Source PDFs and other input files (withheld on public fork)
  runs/<run-id>/              # Per-run configuration, run.json metadata, logs, and artifacts
  regression/<case-id>/       # Expected behavior and reference outputs
```

Legacy experiment directories (`doc25-advanced-corrected/`, `layout-experiment-1211-161544/`, `paperorchestrator/`, `reimagining-1211-233051/`, `review/`) are preserved in place so existing relative script paths continue to work.

## Public Fork Publication Hold

Both `jason19956779/MinerU` and `jason19956779/DocVortex` are currently **public** GitHub forks. Until repository visibility or redistribution rights are resolved, only scripts, patches, and non-content metadata (`inventory.json`, `run.json`, `expectation.json`, `README.md`) are committed to Git:

- **Withheld locally (ignored / untracked):**
  - Root input PDFs (`2026_scifig_towards_automating_editable_figure_2809747c.pdf`, `PaperOrchestrator ...pdf`, `Reimagining ...pdf`) and duplicated Gradio copies under `webui*/gradio/sources/`
  - Historical custom DocVortex wheels (`docvortex-0.8.6+mineru.1` through `0.8.6+mineru.8`, including `experiment/review/docvortex-0.8.6+mineru.8-cp311-abi3-win_amd64.whl`, SHA-256 `7bfd38981d27bedf6b404a6826ed1492f6f72a055b0ad4b23bfd1c14576fa0d5`)
  - Binary outputs (`.zip`, `.png`, `.log`) and derived document text/JSON outputs (`doc25-advanced-corrected/`, `*-pages.json`, `source-*.txt`, etc.)
  - Temporary test environments and caches (`paperorchestrator/test-site/`, `review/testdeps/`, `review/tmp*/`, `review/temp-legacy/`, `__pycache__/`)

See `experiment/inventory.json` for the complete file-level size and SHA-256 inventory and duplicate checksum groups.

## Required Metadata per Run (`runs/<run-id>/run.json`)

Every regression or experiment run recorded by `scripts/run-regression.sh` captures:

- `run_id` and UTC timestamp
- Source PDF path and SHA-256 checksum (for PDF runs)
- MinerU Git commit (plus `mineru.patch` if the working tree has uncommitted changes)
- DocVortex Git commit (sibling checkout), installed version, and wheel SHA-256 checksum
- Model/backend, device, tier, parse mode, page range, configuration, command, outcome, and expected differences
