# Hybrid v2 P0/P1 Fixes — Overnight Verification Report (2026-12-27)

## Executive Summary

All approved P0/P1 fixes across `DocVortex` and `MinerU` were implemented, unit-tested, and evaluated against live **Colab T4 `vllm` FP16** runs (`dev6 × 10`, `PaperOrchestrator × 3`, `G18` 27-PDF corpus, and `15752cd0ca6b` p.16 400-DPI table diagnostic; total spend **`1.73 CU`**, **`197.27 CU`** remaining, **`Active assignments: 0`**).

Key outcomes:
1. **Repeatability proven on Linux CUDA `vllm` FP16:** `dev6` achieved **10/10 byte-identical outputs across all 6 PDFs × all 4 artifacts** (`default.md`, `full.md`, `middle.json`, `assets.json`) across process restarts (`2 batches × 5 iters`), and `PaperOrchestrator` achieved **3/3 byte-identical outputs** with Eq. 14 intact.
2. **Critical inline-prompt regression caught and reverted:** Although `B_eq_prompt` (`batch_extract_with_layout(..., [{"type": "equation"}])`) beat `batch_recognize_text` on 5 pages of `PaperOrchestrator` in local Experiment M1v2, the live **27-PDF G18** run proved that `MinerU2.5-Pro`'s `equation` prompt emits UniMERNet-style token-spaced LaTeX and drops/corrupts tokens across **all 13 inline-math G18 PDFs** (breaking `gold_c21128ceb5fa` and degrading 183 lines of `1e6501c5b33a`). Per `AGENTS.md` §1, unconditional `equation`-prompt inline dispatch was **reverted back to `batch_recognize_text` / `aio_batch_recognize_text`**.
3. **Hidden `/v1/tasks` default-tier bug found and fixed:** `POST /v1/tasks` ignored `app.state.default_tier` (`"hybrid"`) because `mineru/parser/task_backend.py` called `resolve_task_tier()` without forwarding it; fixed in both `task_backend.py` and `tasks/service.py`.
4. **Stage 1B margin guard refined from G18 evidence:** `_in_margin_zone` restored 4 falsely-deleted mid-page blocks on `d1a211b2503b`, and exposed 1 long journal citation footer (`173/Administrative Science Quarterly, 49 (2004): 173–208` at `y0=0.896`) on `16501a6a6f77`; `_band_1line_corroborated` was tuned to corroborate `"#"`-bearing extreme-margin lines up to 72 chars (excluding sentence-ending `.?!`) with a regression test.
5. **Hypothesis E1 (`15752cd0ca6b` p.16 400-DPI table) CONFIRMED WIN:** 200 DPI dropped both `L` and `S` sub-headers under `Screen Size` (`<td colspan="2"></td>`), while 400 DPI restored `<td>L</td><td>S</td>` across all 14 data rows (`0.98` intact in both; `0.08` absent in both).
6. **Zero remote pushes or tags:** Both repositories remain uncommitted on local working trees (`DocVortex @ feea6fe`, `MinerU @ a8c670ef`). `DOWNSTREAM_PLAN.md` and `experiment/` remain untouched/uncommitted.

---

## Modified Files & Local Verification

### `DocVortex` (`personal/main @ feea6fe`, uncommitted, zero pushes)
- **Source (6):**
  - [stage1b.py](file:///C:/Users/Jason/Documents/DocVortex/src/docvortex/postprocess/hybrid/stage1b.py) — `_in_margin_zone`, `_band_1line_corroborated` (extreme-margin `"#"` up to 72 chars without trailing `.?!`), `_is_narrow_top_badge` (`Option 2B`).
  - [refinement.py](file:///C:/Users/Jason/Documents/DocVortex/src/docvortex/postprocess/hybrid/refinement.py) — `0.{digits}` in `_unique_decimal_candidate`; trailing `footer`/`page_number` preservation in `_gallery`; safe `)` append in `_repair_marks`; HTML tag/`<eq>` isolation in `sync_table_apostrophes`.
  - [inline.py](file:///C:/Users/Jason/Documents/DocVortex/src/docvortex/render/_internal/markdown/inline.py) — space between consecutive `EquationInlineSpan`s with identical delimiters.
  - [headings.py](file:///C:/Users/Jason/Documents/DocVortex/src/docvortex/postprocess/hybrid/headings.py) — NFKC + Unicode word matching; `has_roman_sections` requires `>= 2`.
  - [planner.py](file:///C:/Users/Jason/Documents/DocVortex/src/docvortex/render/_internal/common/planner.py) — preserve 3-block `continues_from` + `continues_prev` chains.
  - [content.py](file:///C:/Users/Jason/Documents/DocVortex/src/docvortex/content/table/content.py) — preserve `previous_table_block` `TABLE_FOOTNOTE` children when continuation has none.
  - *(Intentionally deferred: `format_embedded_html`, because `tests/unittest/test_render_html_table.py:221` asserts `"$x<y$"`.)*
- **Tests (4):** `tests/test_hybrid_headings.py`, `tests/test_hybrid_refinement.py`, `tests/test_replay_pdf_stage1b.py` (incl. `173/ASQ` extreme-margin footer + mid-page `Annals.org`/`Example` guard), `tests/unittest/test_table_merge.py`.
- **Verification:**
  - Targeted suites (`11` hybrid/table/classify suites + `*markdown*.py` + `*planner*.py`): **`267 passed in 3.69s`** (`exit 0`). Earlier Step 1 run: `447 passed in 3.25s`.
  - `uvx ruff check --select C,E,F,W,ANN --ignore C901,ANN204,ANN401 --line-length 128` on all 10 modified files: **`All checks passed!`**.
  - *Note on full-repo run (`task-2133`):* running the entire `DocVortex` test suite (ignoring 4 files needing `markdown`/`jsonschema`) hit `E`/`F` clusters at 0%, 5%, 23%, 46%, 56% and stalled at 80% (~2h elapsed); canceled cleanly. Those failures/stall were not triaged against `feea6fe` baseline.

### `MinerU` (`personal/main @ a8c670ef`, uncommitted, zero pushes)
- **Production (9):**
  - [hybrid_candidate.py](file:///C:/Users/Jason/Documents/MinerU/mineru/backend/analysis/pdf/hybrid_candidate.py) — kept `_aio_ocr_segment` (`aio_batch_extract_with_layout`), `aio_retry_suspicious_equation_limits`, and snapshot char reuse in `_apply_window_layout_rescue`; **reverted** inline VLM back to `batch_recognize_text` / `aio_batch_recognize_text` (removed `_inline()`).
  - [equation_retry.py](file:///C:/Users/Jason/Documents/MinerU/mineru/backend/analysis/pdf/equation_retry.py) — proportional `target_scale` capped at `5000px` max edge; async `run_sync` offload for `PDFDocument`/crop/close.
  - [window.py](file:///C:/Users/Jason/Documents/MinerU/mineru/backend/analysis/pdf/window.py) — `_prepare_locked_window` forwards `capture_raw_layout_preds` and `layout_batch_size`.
  - [llama_device.py](file:///C:/Users/Jason/Documents/MinerU/mineru/model/runtime/llama_device.py) & [runtime.py](file:///C:/Users/Jason/Documents/MinerU/mineru/model/vlm/runtime.py) — `verify_llama_vulkan_availability(selection)` (Linux `vulkan` fail-fast; `auto` warns + CPU fallback with uncapped threads).
  - [app.py](file:///C:/Users/Jason/Documents/MinerU/mineru/kit/gradio/app.py) — `preferred_tier` (fixed `resolved_preferred_tier` on line 479).
  - [api_server.py](file:///C:/Users/Jason/Documents/MinerU/mineru/parser/api_server.py), [task_backend.py](file:///C:/Users/Jason/Documents/MinerU/mineru/parser/task_backend.py), [service.py](file:///C:/Users/Jason/Documents/MinerU/mineru/tasks/service.py) — `default_tier` threaded through `create_app` -> `ApiTaskBackend.validate` -> `resolve_task_tier`.
- **Tools & Docs (4):**
  - [g18_parallel_compare.py](file:///C:/Users/Jason/Documents/MinerU/tools/g18_parallel_compare.py) — `_page_by_idx`, `"image_path"` stripping, `reference_substring_present`, and order-sensitive **line-level** `SequenceMatcher.ratio()` (fixed O(n²) hang; 27-PDF analyze now runs in **`1.16s`**).
  - [review_gold_gui.py](file:///C:/Users/Jason/Documents/MinerU/tools/hybrid_series/review_gold_gui.py) — blind-mode leak suppression + `missing_predictions` tracking / `TN`/`FP` exclusion rules.
  - [md_table_render.py](file:///C:/Users/Jason/Documents/MinerU/tools/hybrid_series/md_table_render.py) — preserve `\` on unknown LaTeX commands and flag unbalanced `{`/`}`.
  - [AGENTS.md](file:///C:/Users/Jason/Documents/MinerU/AGENTS.md#L257) — updated async hybrid dispatch note.
- **Tests (7):** `test_colab_l4_runner.py` (synthetic `tmp_path` fixtures), `test_hybrid_gold_review.py`, `test_hybrid_v2_integration.py` (removed `_ocr_segment` monkeypatches; added `_aio_ocr_segment` 2-figure caption split test and sync/async `batch_recognize_text` inline dispatch test), `test_hybrid_v2_promotion.py` (ported `test_hybrid_limits.py` negative controls), `test_kit_gradio.py`, `test_llama_device_policy.py`, `test_server_tiers.py` (updated stale `TIERS_BY_SERVER_TIER` / `require_sat_files` assertions).
- **Verification:**
  - 13 targeted pytest suites (with `PYTHONPATH=C:\Users\Jason\Documents\DocVortex\src`): **`549 passed in 216.93s`** (`exit 0`).
  - `uvx ruff check` on all modified files: zero errors on edited lines; 4 pre-existing untouched `E501`s (`api_server.py:2260`, `md_table_render.py:746,1101`, `review_gold_gui.py:402`).
  - `tools.g18_parallel_compare analyze --run-root <scratch>\g18_cmp_v2_vs_v3`: **`CMP_EXIT=0` in `1.16s`**.

---

## Local Empirical Experiments (M1v2, M2, M2b, M3)

| Experiment | Setup | Result | Decision |
| --- | --- | --- | --- |
| **M1v2** ([m1v2_results.json](file:///C:/Users/Jason/.gemini/antigravity-cli/brain/6df4b094-95f6-47c9-8f22-e6ae0b876768/scratch/m1v2_results.json)) | `PaperOrchestrator` p.4–8, fresh subprocesses, `inline_calls=1, inline_crops=56` | `A_text_current`: `35.98s` (`20,928` B), regressed `stage2`/`stage3`/`stage4`/`sec3_2`/`sec3_5`. `B_eq_prompt`: `35.77s` (`21,222` B), restored those 5 checks. `C_text_gated_eq`: `36.95s` (`eq_fallbacks=6`), still regressed `stage2`/`sec3_2`/`sec3_5`/Eq. 14. | Superseded by G18 27-PDF evidence below -> **REVERT `B_eq_prompt` to `batch_recognize_text`**. |
| **M2** ([m2_results.json](file:///C:/Users/Jason/.gemini/antigravity-cli/brain/6df4b094-95f6-47c9-8f22-e6ae0b876768/scratch/m2_results.json)) | `PaperOrchestrator` p.1–8, Win11 Radeon 760M `mineru-llama-cpp 0.2.3` Vulkan | **7/7 distinct `default.md` SHA-256 hashes** (`w=8`: 1/3 Eq. 14 OK; `w=1`: 1/2 OK; `w=64`: 1/2 OK). | Root cause is Vulkan runtime non-determinism, independent of `window_size`. |
| **M2b** ([m2b_results.json](file:///C:/Users/Jason/.gemini/antigravity-cli/brain/6df4b094-95f6-47c9-8f22-e6ae0b876768/scratch/m2b_results.json)) | `GGML_VK_SERIALIZE_SUBMISSIONS=1` × 3 | **3/3 distinct hashes** (1/3 Eq. 14 OK), slower **`~39s -> ~58s`**. | Do NOT enable `GGML_VK_SERIALIZE_SUBMISSIONS=1` on AMD Vulkan. |
| **M3** ([m3_results.json](file:///C:/Users/Jason/.gemini/antigravity-cli/brain/6df4b094-95f6-47c9-8f22-e6ae0b876768/scratch/m3_results.json)) | `MINERU_NATIVE_OCR_DET_BYPASS=0` vs `=1` across 5 PDFs | `bypass=1` faster on **5/5** PDFs (`paper_orch 73.89s vs 76.02s`, `native 11.98s vs 14.24s`, `mixed 41.97s vs 44.41s`, `spanning 50.63s vs 52.21s`, `math 122.45s vs 131.74s`); `bypass=0` dropped affiliation `1`, curly apostrophes, drop-cap `T`, and `<sup>3..5</sup>`. | **KEEP `MINERU_NATIVE_OCR_DET_BYPASS=True`.** |

---

## Colab T4 `vllm` Qualification & Diagnostics

- **Environment:** `Tesla T4` (`14,912.7 MB`), `vllm 0.30.0`, `torch 2.13.0+cu130`, `DocVortex 0.8.6+mineru.12` (bundled edited `src/`).
- **CU Accounting:** Start `199.00 CU` -> post-Step-2 `197.38 CU` (`1.62 CU`) -> post-Step-3 `197.27 CU` (`0.11 CU`). Total **`1.73 CU`**, rate `0.00/hr`, **`Active assignments: 0`**.

### 1. `dev6 × 10` Repeatability (`2 batches × 5 iters`, [dev6_summary.json](file:///C:/Users/Jason/.gemini/antigravity-cli/brain/6df4b094-95f6-47c9-8f22-e6ae0b876768/scratch/colab_t4_v3_qual/results/dev6/dev6_summary.json))

| Case | Runs | Unique Hashes (`default`, `full`, `middle`, `assets`) | Cold (s) | Warm Median (s) | Warm p95 (s) |
| --- | ---: | --- | --- | ---: | ---: |
| `native` | 10 | `[1, 1, 1, 1]` | `87.76, 80.19` | `4.59` | `5.54` |
| `notes` | 10 | `[1, 1, 1, 1]` | `88.26, 83.89` | `9.23` | `9.94` |
| `mixed` | 10 | `[1, 1, 1, 1]` | `114.82, 105.90` | `26.64` | `28.03` |
| `spanning` | 10 | `[1, 1, 1, 1]` | `108.86, 104.89` | `26.76` | `27.87` |
| `scan` | 10 | `[1, 1, 1, 1]` | `96.92, 263.56` | `12.22` | `15.06` |
| `math` | 10 | `[1, 1, 1, 1]` | `136.18, 134.04` | `50.20` | `51.46` |

### 2. `entrypoints` & `unit` Stages
- **`entrypoints`:** `PARITY OK` (`sync == async == batch_native`), G19 `4/4 OK`, `gold_b1c1338f9ecb OK` (`table_decimal_repair == 40`), **`gold_c21128ceb5fa` FAILED** `_extract_distance` (caught the `equation`-prompt regression described below).
- **`unit` bundle gap (minor tooling item):** `tools/colab_remote_driver.py` does not bundle `DocVortex/demo/pdfs/` (caused 19 `FileNotFoundError`s in `test_pdf_classify.py`) or `MinerU/scripts/check_transformers5_dependencies.py` (collection error in `test_model_backend_selection.py`). All bundled `DocVortex` hybrid/headings/stage1b tests passed on Linux (`149 passed`).

### 3. `G18` 27-PDF Run vs Baseline (`g18-3way-prod01/colab_t4_vllm`)
- **Throughput & Reliability:** `27/27 OK` (`0` failed), `526` pages in **`1206.38s`** (`0.436 p/s`, warm median `29.19s`, p95 `107.02s`, cold first PDF `118.67s`; OCR `99p` @ `0.261 p/s`, TXT `427p` @ `0.516 p/s`; peak PyTorch VRAM `636.7 MB`, `nvidia-smi` max `6793 MB`). Baseline (`docvortex 0.8.6+mineru.11`): `1523.61s` (`0.345 p/s`, warm median `30.29s`, p95 `107.45s`, cold first PDF `395.56s` — lower cold time in candidate reflects prior `entrypoints` Triton warmup).
- **Refinement Totals:** Baseline `decimal_repair=1` -> Candidate `decimal_repair=0` (`table_decimal_repair=40`, `geometry_repairs=8`, `header_newline_cleanup=5`, `table_quote_sync=6` unchanged).
- **12/27 PDFs byte-identical; 15/27 changed:**
  - **13/15 inline-math regressions caused by unconditional `equation` prompt (`mfr_fallback=0`):**
    - `c21128ceb5fa` (**GOLD FAIL**): `$D_{sim} = 2.5\mathrm{m}$` -> `$D _ {s i m} = 2$ .5m`; `$(F(4,88) = 14.223,\mathrm{p} < 0.0001$` -> `$(F (4, 8 8) = 1 4. 2 2 3, p < 0. 0 0 0 1$`.
    - `d87d1375b75a`: `$(IR_{sim})$` -> `$(R _ {s i m})$` (dropped `I`).
    - `4b069992f1b3`: dropped `(` from `$(0.69 < d < 0.86)$`.
    - `c054b850b21c`: dropped `)` from `$5 / 6 = 83.3\%)$`, wrapped `©The Author(s) 2010` in math mode.
    - `b1c1338f9ecb`: mangled quotes into `$^ \prime \bar {E} H + D$` and `${^ {\prime \prime} E H + C f e l t}$`.
    - `35f145eef301`: `VR"` -> `$\text {VR}$` (dropped closing quote).
    - `5fd3f9d32c75`: plain `AOIs,` -> `$\text {AOIs},$`.
    - `a232ec11853c`: `$S_1,...,S_{n_{cal}}$` -> `$s _ {1}, \dots , s _ {n _ {c a l}}$` (lowercased `S -> s`).
    - `1e6501c5b33a` (183 lines changed), `5015ab13be69`, `91c3b33d4423`, `a45954fa1be8`, `cedc8260e3b0`: pervasive token-spaced LaTeX degradation.
    - *(Action taken: reverted `hybrid_candidate.py` to `batch_recognize_text` / `aio_batch_recognize_text`.)*
  - **2/15 Stage 1B changes (`full_same=True`):**
    - `d1a211b2503b`: restored 4 mid-page blocks (`Annals.org` at `y=0.362`, 3× `Example` incl. `y=0.778`).
    - `16501a6a6f77`: exposed `173/Administrative Science Quarterly, 49 (2004): 173–208` at `y0=0.896..0.911` (fixed in `stage1b.py` via extreme-margin `"#"` corroboration up to 72 chars).

### 4. `PaperOrchestrator × 3` & `15752cd0ca6b` p.16 400-DPI Diagnostic ([summary.json](file:///C:/Users/Jason/.gemini/antigravity-cli/brain/6df4b094-95f6-47c9-8f22-e6ae0b876768/scratch/colab_t4_v3_extra/extra_diag/summary.json))
- **`PaperOrchestrator × 3` (`vllm` FP16):** **3/3 byte-identical** across all 4 artifacts (`default.md` `66d50b2ebd2a`, `full.md` `90c20259c63b`, `middle.json` `5a82f6da2801`, `assets.json` `08efef7d4fd8`); `125.03s` cold, `35.35s` / `35.39s` warm. Eq. 14 (`\text {max\_tokens}`) and `Match(Λ, v)` were exact; even under `equation` prompt, `sec3_5` still emitted `\ell \in \{\text {en}$ , zh}` and `stage3` flattened `|s<sub>i</sub> |tok`.
- **`15752cd0ca6b` p.16 (`page_idx=15`, Hypothesis E1):**
  - 200 DPI baseline header: `<tr><td colspan="2"></td><td>M</td><td>F Interaction</td></tr>` (dropped `L` and `S` sub-headers under `Screen Size`, causing 102 cell-index shifts).
  - 400 DPI crop (`table_0_400dpi.png`): `<tr><td>L</td><td>S</td><td>M</td><td>F Interaction</td></tr>` — **restored both sub-headers with 100% alignment across all 14 data rows**. (`0.98` count = `1` in both; `0.08` count = `0` in both.)

---

## Remaining Risks & Recommended Next Steps (Awaiting User Approval)

1. **Optional post-reversion Colab confirmation (~`0.4 CU`):** Re-run `entrypoints` + `g18` on T4 `vllm` to verify `gold_c21128ceb5fa` returns to green, all 13 inline-math PDFs match baseline, and `16501a6a6f77`'s footer is hidden cleanly.
2. **Release sequence:** After confirmation, bump/commit/tag/push `DocVortex 0.8.6+mineru.13` and `MinerU 4.4.3+jason.5` (and optionally bundle `demo/pdfs` + `scripts/check_transformers5_dependencies.py` in `tools/colab_l4_runner.py` so Colab `unit` stage goes green).
3. **Hybrid v3 experiments:**
   - **E1:** Design a targeted 400-DPI table retry trigger (e.g., empty header cells beneath `colspan`) and benchmark on G18 + `H3-Eval-Holdout`.
   - **Selective inline math routing:** Replace unconditional `equation`-prompt switching with a targeted mechanism that preserves `batch_recognize_text`'s clean prose-math formatting while catching dense notation failures in `PaperOrchestrator`.
4. **Full `DocVortex` suite triage:** Check why full-repo `pytest` (outside the 267 passing targeted tests) hit errors/stall when run under `MinerU\.venv`.
