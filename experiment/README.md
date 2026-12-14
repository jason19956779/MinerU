# Private experiments

Keep all research inputs, inventories, result files, logs and run reports local. Existing scripts and source patches remain tracked. Back up the data separately. Never upload private run directories as public CI artifacts.

Run `bash scripts/run-regression.sh --case all` for both repository test suites. Select `reimagining-cli`, `paperorchestrator-check` or `layout-verify` explicitly for local documents. These require the corresponding root PDFs, models and, for layout, the original candidate ZIPs. Each case writes under its own new run directory. A failed comparison fails the run.

The report distinguishes the platform-specific expected digest from the installed archive digest. Null means the installer did not record that digest or the device was unknown. A sibling checkout can differ from the installed package. The patch includes staged and unstaged tracked changes. Preserve untracked files listed in untracked.txt separately.
