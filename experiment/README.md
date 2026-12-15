# Private experiments

## Hybrid in the WebUI

Prepare the models with `mineru-kit models download --tier hybrid --source huggingface` and verify them with `mineru-kit models verify --tier hybrid`. Run `mineru-kit webui`, select Hybrid and upload a PDF. Use Force OCR to exercise raster caption checks. Try SciFig page 5 to compare the two chart captions.

Hybrid uses the installed DocVortex wheel and the local SaT resolver. The WebUI archives model revisions, timing and link counts in `metadata.json`. The older comparative replay tools may require the sibling DocVortex repository.

Keep all research inputs, inventories, result files, logs and run reports local. Existing scripts and source patches remain tracked. Back up the data separately. Never upload private run directories as public CI artifacts.

Preserve experiment scripts, including earlier variants and one-off probes. Keep reusable runners under `tools/` so the private data ignore rules do not hide them. Store each new run separately. The [academic PDF design](../docs/proposals/academic-pdf-reconstruction.md) describes the replay commands for layout, ownership, segmentation and visual interpretation.

Run `bash scripts/run-regression.sh --case all` for both repository test suites. Select `reimagining-cli`, `paperorchestrator-check` or `layout-verify` explicitly for local documents. These require the corresponding root PDFs, models and, for layout, the original candidate ZIPs. Each case writes under its own new run directory. A failed comparison fails the run.

The report distinguishes the platform-specific expected digest from the installed archive digest. Null means the installer did not record that digest or the device was unknown. A sibling checkout can differ from the installed package. The patch includes staged and unstaged tracked changes. Preserve untracked files listed in untracked.txt separately.
