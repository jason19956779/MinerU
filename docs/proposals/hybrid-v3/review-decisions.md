# Open Questions for Review (Hybrid v2 Audit -> Hybrid v3 Plan)

These decisions require product/priority direction before making code edits, changing default behaviors, sourcing new evaluation PDFs, or spending Colab Compute Units. Full technical evidence and citations live in [hybrid_v2_full_audit_and_v3_roadmap.md](file:///C:/Users/Jason/.gemini/antigravity-cli/brain/6df4b094-95f6-47c9-8f22-e6ae0b876768/hybrid_v2_full_audit_and_v3_roadmap.md).

---

## Q1. Release cadence for the 6 verified P0 bugs: immediate hotfix vs fold into Hybrid v3?

- **Context:** `MinerU 4.4.3+jason.4` (`a8c670ef`) + `DocVortex 0.8.6+mineru.12` are already tagged/pushed with 6 verified P0 defects: (1) `PaperOrchestrator` inline math regression, (2) `stage1b.py` silent deletion of mid-page/1-line/top-shaded text in `default.md`, (3) `repair_table_decimals` 10× numerical flip (`0.{digits}` omitted), (4) `format_embedded_html` swallowing `<...>` math in complex HTML tables, (5) `inline_recognition.py:176` hard crash on empty MFR fallback, and (6) `mineru-llama-cpp` silent CPU fallback without Vulkan ICD.
- **Options:**
  - **A (Recommended):** Ship a focused hotfix (`DocVortex 0.8.6+mineru.13` + `MinerU 4.4.3+jason.5`) addressing only P0-1 through P0-6 + stale `AGENTS.md:257`, before starting Hybrid v3 research.
  - **B:** Leave `4.4.3+jason.4` as-is and fold all fixes into the broader Hybrid v3 release.
- **Trade-off:** Option A stops silent corruption/crashes immediately and creates a clean baseline for `H3-Bench`, at the cost of one extra DocVortex wheel build + MinerU pin cycle.
- **Decision:** B — Leave `4.4.3+jason.4` as-is; fold fixes into the Hybrid v3 release.

---

## Q2. Inline formula prompt fix: immediate revert vs controlled A/B experiment?

- **Context:** Commit `a8c670ef` deleted `_inline()` (VLM `equation` prompt + strict `\[...\]` gate) and switched Hybrid inline crops to `batch_recognize_text` (`types="text"`), which caused 5 of the 6 `PaperOrchestrator` math regressions (`\mathcal{I}.` → `\mathcal{I}_i`, flattened `|·|char`, broken brace closure, dropped `;`, dropped `\mathcal{}`). Note that `standard` has used `types="text"` since commit `11569312`, and `equation` prompt previously had occasional non-math-crop quirks (e.g., isolated `Θ` → `Ⓗ` in `docs/proposals/hybrid-math-recovery.md`).
- **Options:**
  - **A (Recommended):** In the hotfix, restore `_inline()` (`equation` prompt + strict delimiter gate + MFR fallback) for `hybrid` **only**, then run controlled Experiment M1 (`equation` vs delimiter-gated `text` vs length/content-routed hybrid) across `standard` and `hybrid` on `H3-Bench` + `PaperOrchestrator`.
  - **B:** Keep `types="text"` everywhere and only tighten `normalize_inline_text()` to require `\(...\)` delimiters (falling back to MFR on plain-text output).
  - **C:** Hold all inline prompt changes until Experiment M1 completes.
- **Decision:** C — Hold inline prompt changes until controlled experiments complete. (Note: `PaperOrchestrator` body text cutoffs investigated — caused by WebUI running `standard` instead of `hybrid`; `0` cutoffs observed in `po_hybrid_now.md` and `po_colab_t4`.)

---

## Q3. `--tier hybrid` default selection semantics (WebUI, API server, and SDK)

- **Context:** `mineru-webui --tier hybrid` and `mineru-api --tier hybrid` advertise `("flash", "basic", "standard", "hybrid")`, but `DEFAULT_TASK_TIER_SELECTION_ORDER` puts `"hybrid"` last (`types.py:155`), so launching with `--tier hybrid` still initializes the UI/API default to `"standard"`. `mineru.parser.parse()` also defaults to `tier="standard"`.
- **Options:**
  - **A (Recommended):** When an operator explicitly passes `--tier hybrid` to `webui`/`api-server`, set the initial UI/API default (and WebUI Reset target) to `"hybrid"`, while leaving `--tier auto`, `--tier standard`, and `parse()` default unchanged until Hybrid v3 finishes independent `H3-Eval-Holdout` qualification.
  - **B:** Add a separate `--default-tier` flag and keep `--tier` strictly as a capability ceiling.
  - **C:** Switch the global default across `webui`, `api-server`, and `parse()` to `"hybrid"` immediately (not recommended before `H3-Bench` and P0 fixes).
- **Decision:** C — Switch global default across `webui`, `api-server`, and `parse()` to `"hybrid"` (queued for next step after pause).

---

## Q4. Pruning dormant experimental code & overfitted `refinement.py` passes

- **Context:** ~1,280 LOC of disabled-by-default code (`dual_tier_ocr.py`, SLANet, vector-banded table code) remain embedded in production `mineru/`. In `DocVortex/refinement.py`, 3 passes are cosmetic or harmful (`sync_table_apostrophes` mutates raw HTML/URLs/`<eq>`, `project_operator_macros` turns `Top-1` into math minus, `apply_statistical_clause_formatting` turns `. ` into `, ` with no PDF check), and 4 others fired on `0–1` PDFs across 59 PDFs.
- **Options:**
  - **A (Recommended):** Delete `slanet_native_tables` and `vector_banded_tables` immediately (superseded by V3-E2 VLM-first verification); remove `sync_table_apostrophes`, `project_operator_macros`, and `apply_statistical_clause_formatting` once `V3-E1`/`V3-E5` confirm parity; gate `dual_tier_ocr.py` on Experiment V3-E7 Arm B (delete immediately if any regression survives). Move `false_bold` upstream to `detect_pdf_text_style_lines`.
  - **B:** Keep all dormant env flags and all 11 `refinement.py` passes intact until Hybrid v3 release.
  - **C:** Delete all dormant code (`dual_tier_ocr.py`, SLANet, vector-banded) immediately without running V3-E7 Arm B.
- **Decision:** Any codebase edit or pruning must be based on a golden-reviewer-marked baseline, to confirm zero quality decay.

---

## Q5. `H3-Eval-Holdout` (`G20`) corpus sourcing & human review scope

- **Context:** All `136` archived PDFs (+ `PaperOrchestrator`) are exposed regression material (`0` untouched holdouts, `0` CJK, `0` landscape, `0/418` CER metrics). The proposed `H3-Eval-Holdout` has `60` unseen PDFs across `10` strata (`S1–S10`, `180` detector-independent pages): `G20-CER` (`60` pages verbatim CER + 7-category MCER) + `G20-Pairwise-Structured` (`120` pages mandatory-note A/B), plus a `20`-PDF `H3-Eval-Reserve`.
- **Options:**
  - **A (Recommended):** Approve full `60`-PDF / `180`-page specification (`60` CER + `120` pairwise) and specify where to place/source the new unseen PDFs (especially CJK/bilingual `S7`, degraded scans `S6`, and landscape/financial `S9–S10`).
  - **B:** Start with a smaller Phase 1 holdout (`30` PDFs, `3` per stratum: `30` CER + `60` pairwise) to reduce human annotation burden.
  - **C:** Exclude CJK (`S7`) or degraded scans (`S6`) from Hybrid v3 scope (list explicitly which strata to defer).
- **Notes (local dir or source constraints for new unseen PDFs):** 
- **Decision:** B, and exclude CJK (`S7`).

---

## Q6. Colab T4 `vllm` certification & Compute Unit budget

- **Context:** `199.00 CU` remain (~`$0.10/CU`). Linux CUDA `vllm` (`colab_t4_vllm`) has zero `10×` repeatability data yet (`step5-prod01` tested Win11 760M DML only). In `g18-3way-prod01`, T4 `vllm` was `4.05–4.85×` faster on warm OCR (`~$0.01/100p`) and fixed 3 non-target outputs over GGUF, while showing 3 minor LaTeX quirks (`\theta^O`→`0`, detached `\tag{2.2}`, `\mathcal{C}`→`C`).
- **Options:**
  - **A (Recommended):** Approve spending `~0.55 CU` for immediate `dev6 × 10` Linux CUDA `vllm` repeatability baseline, plus `~4.40 CU` per full Hybrid v3 qualification cycle (`G18` + `H3-Eval-Holdout` + `rep10` `10×`), and treat Linux CUDA `vllm` as a **co-equal** release baseline alongside Win11 760M DML.
  - **B:** Keep Win11 760M DML as the sole primary release gate; use Colab T4 `vllm` only for speed sweeps and spot checks (`<1.5 CU` per cycle).
- **Decision:** A — Linux CUDA `vllm` treated as co-equal release baseline.

---

## Q7. HITL review-tool & oracle fixes as a mandatory gate before collecting new gold

- **Context:** The audit found pixel-baked system labels and metadata/verdict leaks under `--blind` (`prepare_gold_tasks.py`, `review_gold_gui.py`, `web_review_gui.py`), silent hiding of unbalanced `{}` / unknown LaTeX macros in `md_table_render.py`, silent dropping of missing predictions in `compute_pack_confusion_matrix`, and 4 bugs in `g18_parallel_compare.py` (incl. `quick_ratio()` order-insensitivity and `"path"` vs `"image_path"`).
- **Options:**
  - **A (Recommended):** Fix all blind-leakage, renderer-masking, confusion-matrix, `oracles.py`, and `g18_parallel_compare.py` defects **before** generating any `G20` gold review packs.
  - **B:** Fix only blind-review leakage and `compute_pack_confusion_matrix` now; defer `oracles.py` and `md_table_render.py` cleanup.
- **Decision:** Pending — user requested a plain-language explanation of this issue.

---

## Q8. Re-homing the 9 excluded `experiment.hybrid_v2` tests & decoupling `test_colab_l4_runner.py`

- **Context:** Excluding the 9 `experiment.hybrid_v2`-dependent tests from `a8c670ef` left `DocVortex/refinement.py` (`1,363` LOC), `MinerU/equation_retry.py`, and 6 committed `tools/hybrid_series/*` scripts under-tested in Git. Meanwhile, `tests/unittest/test_colab_l4_runner.py` reads gitignored `benchmark/archive/` PDFs/plans and fails on clean checkouts.
- **Options:**
  - **A (Recommended):** Port all counterexamples out of `experiment.hybrid_v2` into `DocVortex/tests/test_hybrid_refinement.py`, `tests/unittest/test_hybrid_v2_promotion.py`, and a new `tests/unittest/test_hybrid_scoring_tools.py` (zero `experiment/` imports); decouple `test_colab_l4_runner.py` using synthetic `tmp_path` fixtures; add unmocked ReportLab Hybrid sync/async tests and redirect `test_hybrid_layout_rescue.py` / `test_production_sat_resolver.py` to production `mineru/` modules.
  - **B:** Leave the 9 excluded tests local-only and only decouple `test_colab_l4_runner.py`.
- **Decision:** A — Re-home excluded `experiment.hybrid_v2` tests and decouple `test_colab_l4_runner.py`.

---

## Overnight Empirical Updates (2026-12-27)

Full evidence and exact measurements are recorded in [hybrid_v2_p0_p1_verification_report.md](file:///C:/Users/Jason/.gemini/antigravity-cli/brain/6df4b094-95f6-47c9-8f22-e6ae0b876768/hybrid_v2_p0_p1_verification_report.md). All code edits remain **uncommitted locally** (zero remote pushes/tags); Colab session `mineru-t4-v3-qual` is stopped (`Active assignments: 0`, `197.27 CU` remaining, `1.73 CU` spent).

### Updates to Prior Questions
- **Q1 (P0 hotfix):** All P0/P1 fixes that passed live verification are implemented locally in `DocVortex` and `MinerU` (except `format_embedded_html`, which remains deferred because `test_render_html_table.py:221` explicitly asserts `"$x<y$"`).
- **Q2 (Inline formula prompt — REVISED BY G18 EVIDENCE):** Option A (unconditional `equation` prompt) **failed live G18 27-PDF testing** — `MinerU2.5-Pro`'s `equation` prompt emitted UniMERNet-style token-spaced LaTeX and dropped/corrupted tokens across all 13 inline-math PDFs (failing `gold_c21128ceb5fa`, dropping `I` in `IR_{sim}`, dropping `(` / `)`, degrading 183 lines of `1e6501c5b33a`). Reverted back to `batch_recognize_text` / `aio_batch_recognize_text` per `AGENTS.md` §1.
- **Q3 (`--tier hybrid` default):** Implemented Option A locally (`preferred_tier` in `gradio/app.py`, `default_tier` in `api_server.py`, and fixed a previously hidden bug where `POST /v1/tasks` ignored `app.state.default_tier` inside `mineru/parser/task_backend.py` + `mineru/tasks/service.py`).
- **Q4 (M3 `MINERU_NATIVE_OCR_DET_BYPASS`):** Verified empirically — keep `True` (faster on 5/5 PDFs and prevents dropping affiliation `1`, curly apostrophes, drop-cap `T`, and superscript footnote anchors `<sup>3..5</sup>`).
- **Q6 (Colab T4 `vllm` repeatability):** **Passed 10/10 byte-identical across all 6 `dev6` PDFs × all 4 artifacts (`default.md`, `full.md`, `middle.json`, `assets.json`)** across 2 process restarts, and **3/3 byte-identical on `PaperOrchestrator` (Eq. 14 100% correct)**. By contrast, local Radeon 760M `mineru-llama-cpp 0.2.3` Vulkan gave `7/7` unique hashes in M2 and `3/3` unique hashes even with `GGML_VK_SERIALIZE_SUBMISSIONS=1` in M2b (`~39s -> ~58s`).
- **Q7 / Q8 (HITL tools & tests):** Implemented blind-mode leak fixes, `compute_pack_confusion_matrix` missing-prediction tracking, `md_table_render.py` LaTeX error visibility, `g18_parallel_compare.py` bugs + O(n²) hang fix (`1.16s` runtime), synthetic `tmp_path` fixtures in `test_colab_l4_runner.py`, and ported `test_hybrid_limits.py` negative controls into `test_hybrid_v2_promotion.py`.

### New Decisions Needed Before Next Release
1. **E1 — 400-DPI table retry promotion design:** On `15752cd0ca6b` p.16, 200 DPI dropped the `L` and `S` sub-headers under `Screen Size` (`<td colspan="2"></td>`), while 400 DPI restored `<td>L</td><td>S</td>` across all 14 rows (`0.98` intact in both; `0.08` absent in both). Approve designing a targeted 400-DPI table retry trigger (e.g., empty header cells beneath `colspan` or dense small tables) as a Hybrid v3 experiment?
   - **Decision:** yes
2. **Selective inline math routing (replacing unconditional `equation` prompt):** Since `batch_recognize_text` beats `equation` prompt on 13/13 G18 prose-math PDFs while losing on dense isolated notation in `PaperOrchestrator` (`\mathcal{I}_i\subseteq \mathcal{I}_i`, `|·|char`, `P_{raw}`), should v3 experiment with (a) keeping `batch_recognize_text` + tightening `normalize_inline_text()` / MFR fallback, (b) training/prompting a non-spaced inline mode, or (c) routing only specific high-risk crops?
   - **Decision:** test all 3 (`a`, `b`, `c`) to see which works best.
3. **Commit/release approval & post-reversion check:** Approve (a) optionally running a quick Colab T4 `vllm` confirmation (`entrypoints` + `g18`) after the `equation`-prompt reversion (~`0.4 CU`), then (b) bumping/committing/tagging/pushing `DocVortex 0.8.6+mineru.13` and `MinerU 4.4.3+jason.5`?
   - **Decision:** just (a), then pause.
4. **Stage 1B `Option 2B` residual check:** `stage1b.py` now catches the `173/Administrative Science Quarterly...` footer at `y0=0.896` (`len(masked) <= 72` with `"#"`). Should `d1a211b2503b`'s newly preserved mid-page `"Annals.org"` / `"Example"` labels remain visible `TEXT` (safer recall) or be handled via a separate table/header containment rule?
   - **Decision:** compile this kind of task as a side-by-side pack and call golden reviewer for human review.
