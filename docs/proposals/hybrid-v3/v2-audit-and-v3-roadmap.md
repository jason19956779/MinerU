# Hybrid v2 Full Audit & Hybrid v3 Experiment/Benchmark Roadmap

**Target Snapshot:** `MinerU 4.4.3+jason.4` (`a8c670ef`, tag `personal/v4.4.3+jason.4`) paired with published `docvortex==0.8.6+mineru.12` (installed wheel verified `513/513` `RECORD` matches).
**Audit Basis:** Five independent read-only `Gemini Neon (High)` reviews across MinerU inference, DocVortex post-processing/rendering, benchmark archives, test/HITL review tooling, and experiment history, with P0/P1 claims cross-checked directly against source and archived run artifacts. No tracked repository files were modified during this audit.

---

## Executive Summary

Hybrid v2 (`4.4.3+jason.4` + `docvortex 0.8.6+mineru.12`) preserves `49/50` on the locked `G18 v2` regression suite and `6/6` `[1,1,1,1]` repeatability on `dev6` (Windows 11 Radeon 760M DML), and delivers major gains on `txt` documents (`13–0` over release on `G19`). However, the full audit exposes **six P0 defects**, severe overfitting debt across `refinement.py` and dormant production modules, systematic blind-review leakage in the HITL toolchain, and an **exhausted holdout corpus (`0` untouched PDFs)**.

### Key Cross-Check Findings & Corrections to Prior Notes

1. **Root cause of the 5 `PaperOrchestrator` inline math regressions isolated (introduced in `a8c670ef`):** `hybrid_candidate.py` deleted `_inline()` (which dispatched inline crops with the VLM `equation` prompt and required `\[...\]` delimiters) and switched lines `593` (sync) / `727` (async) to `batch_recognize_text` (`types="text"`), the same prompt `standard` uses. Combined with `inline_recognition.py:98-128, 155` accepting delimiter-free plain text without MFR fallback, math mode and trailing punctuation are silently dropped.
2. **Correction to [NEXT_REVIEW.md](file:///C:/Users/Jason/Documents/MinerU/experiment/hybrid_v2/NEXT_REVIEW.md) on Eq. 14:** `gradio_output/2026-12-26-15-24` (`standard`, `4.4.3+jason.4` + `dv .12`) did **not** regress Eq. 14 — line `203` of its `markdown.md` emits `\neq \text {max\_tokens}` accurately. Only the live `hybrid` run (`po_hybrid_now.md:195`) emitted `\neq \max _ {-} \text {tokens}` on the identical crop hash, isolating the divergence to either `window_size=8` vs `64` batch composition or `mineru-llama-cpp` Vulkan FP16 non-determinism (untested; requires Experiment M2).
3. **Correction to stale [AGENTS.md](file:///C:/Users/Jason/Documents/MinerU/AGENTS.md#L257):** That paragraph still states `aio_doc_analyze` uses `run_sync` for Hybrid (accurate as of `4.4.3+jason.3`). In `a8c670ef`, [analyze.py](file:///C:/Users/Jason/Documents/MinerU/mineru/backend/analyze.py#L134) and [pipeline.py](file:///C:/Users/Jason/Documents/MinerU/mineru/backend/analysis/pdf/pipeline.py#L148-L158) now dispatch `"hybrid"` to `aio_process_hybrid_pdf_pages` whenever `uses_native_async_vlm()` is `True`.
4. **Two independent P0 silent-corruption/deletion hazards exist in `DocVortex 0.8.6+mineru.12`:** `stage1b.py` can delete mid-page body text and non-repeating shaded callouts in `RenderMode.DEFAULT`; `repair_table_decimals` omits `0.{digits}` from its conflict set on a table-wide unsorted stream (enabling 10× numerical flips); and `format_embedded_html` unescapes `<eq>` inside raw HTML `<table>` without re-escaping `<`/`>`/`&`.
5. **Current holdout integrity is zero:** All `136` archived PDFs (`110` `benchpdf` + `26` `G19`) plus `PaperOrchestrator` (`137` total) are exposed regression material, and `0/418` catalog metrics measure full-page CER.

---

## 1. Verified Codebase Flaw Registry (P0–P2)

Paths under `docvortex/` refer to the installed wheel at `.venv/Lib/site-packages/docvortex/`.

### 1.1 P0 — Critical Flaws (Silent Corruption, Silent Deletion, Hard Crash, or Silent 20–30× Degradation)

| ID | Repo | Exact Location | Mechanism | Reader-Visible / Operational Impact | Evidence Status |
|---|---|---|---|---|---|
| **P0-1** | MinerU | [hybrid_candidate.py](file:///C:/Users/Jason/Documents/MinerU/mineru/backend/analysis/pdf/hybrid_candidate.py#L593), [L727](file:///C:/Users/Jason/Documents/MinerU/mineru/backend/analysis/pdf/hybrid_candidate.py#L727); [inline_recognition.py](file:///C:/Users/Jason/Documents/MinerU/mineru/backend/analysis/pdf/inline_recognition.py#L98-L128), [L155](file:///C:/Users/Jason/Documents/MinerU/mineru/backend/analysis/pdf/inline_recognition.py#L155); [content.py](file:///C:/Users/Jason/Documents/MinerU/mineru/backend/analysis/pdf/text/content.py#L570) | Commit `a8c670ef` deleted `_inline()` (`equation` prompt + strict `\[...\]` gate) and switched Hybrid inline formula crops to `batch_recognize_text` (`types="text"`). `normalize_inline_text()` checks balance only for *present* delimiters, accepts delimiter-free plain text as `text_with_inline_math`, and bypasses MFR fallback. | Meaning-changing inline math corruption (`\mathcal{I}.` → `\mathcal{I}_i`), flattened subscripts (`|·|char`, `$\left|s_i\right|$ char`), premature brace closure (`$\ell \in \{\mathrm{en}\}$ , zh}`), dropped `;` and `\mathcal{}` across both `standard` and `hybrid`. | **Proven** via git diff + `MiddleJson` comparison; full-corpus `equation`-vs-`text` trade-off unmeasured (M1). |
| **P0-2** | DocVortex | [stage1b.py](file:///C:/Users/Jason/Documents/MinerU/.venv/Lib/site-packages/docvortex/postprocess/hybrid/stage1b.py#L129-L145), [L208-L255](file:///C:/Users/Jason/Documents/MinerU/.venv/Lib/site-packages/docvortex/postprocess/hybrid/stage1b.py#L208-L255) | Three unguarded reclassifications to `HEADER`/`FOOTER` (permanently dropped in `RenderMode.DEFAULT`): (1) `repeating_band_exact` (`L209`) has **no y-coordinate check**, matching digit-masked 2-page margin strings (`table #`, section running heads) anywhere on a page; (2) `repeating_band_1line` (`L213-L226`) has **no text check**, dropping any 1-line text matching `(x0, y0, y1)` tolerances in the top 12% or bottom 20% (`y0 >= 0.80`); (3) `shaded_container` (`L242-L250`) unconditionally marks any single-page shaded text box with `y1 <= 0.12` as `HEADER`. | Silent deletion of mid-page body text, bottom-of-column 1-line continuations, affiliation lines, and top-of-page `tcolorbox`/theorem/TL;DR callout boxes in `default.md`. | **Proven** in source (cross-checked verbatim). |
| **P0-3** | DocVortex | [refinement.py](file:///C:/Users/Jason/Documents/MinerU/.venv/Lib/site-packages/docvortex/postprocess/hybrid/refinement.py#L157-L175), [L589-L655](file:///C:/Users/Jason/Documents/MinerU/.venv/Lib/site-packages/docvortex/postprocess/hybrid/refinement.py#L589-L655) | `_unique_decimal_candidate()` tests `cand = f"{sd_bad[1]}.{sd_bad[2:]}"` (10× shift) against `placements = {digits, f".{digits}", ...}` **omitting `f"0.{digits}"`**, and matches against `_native_table_stream` (flattened table-wide raw PDF content-stream order, not cell-aligned rows). | Silent **10× numerical corruption**: if Row A is `10.0 (±0.25)` (VLM emits `10.0 (±.25)`) and Row B is `10.0 (±2.5)`, `0.25` is excluded from conflict checking and Row A is silently rewritten to `±2.5`. | **Proven** in source (cross-checked verbatim). |
| **P0-4** | DocVortex | [table.py](file:///C:/Users/Jason/Documents/MinerU/.venv/Lib/site-packages/docvortex/render/_internal/markdown/table.py#L244-L256) | `format_embedded_html()` emits raw HTML for complex tables (`rowspan`/`colspan`, multi-row `thead`) and calls `html.unescape(match.group('latex'))` inside `<td>...</td>` **without re-escaping `<`, `>`, `&`** (unlike `markdown/inline.py:66`, which calls `html.escape(..., quote=False)`). | Any HTML5/CommonMark/Gradio renderer parses `<td> $x<y$ and $z>0$ </td>` or `a<b>c` as HTML tags and **silently deletes the enclosed math tokens** (`$x0$`, swallowed `<b>`). | **Proven** in source (cross-checked verbatim). |
| **P0-5** | MinerU | [inline_recognition.py](file:///C:/Users/Jason/Documents/MinerU/mineru/backend/analysis/pdf/inline_recognition.py#L173-L179) | When VLM returns empty/`[Non-Text]` for a false-positive `inline_formula` detection (rule, bullet, blank margin), MFR fallback runs. If MFR also returns `""` (correct for non-math), `ValueError("Empty inline MFR fallback: ...")` is raised unconditionally. | Entire PDF parse crashes instead of skipping the empty false-positive formula span. | **Proven** in source; wild frequency unknown. |
| **P0-6** | MinerU | [llama_device.py](file:///C:/Users/Jason/Documents/MinerU/mineru/model/runtime/llama_device.py#L45-L48), [L66-L98](file:///C:/Users/Jason/Documents/MinerU/mineru/model/runtime/llama_device.py#L66-L98); [runtime.py](file:///C:/Users/Jason/Documents/MinerU/mineru/model/vlm/runtime.py#L268-L281); [vulkan.py](file:///C:/Users/Jason/Documents/MinerU/mineru/model/runtime/vulkan.py#L160-L218) | `resolve_llama_device()` infers `device="gpu"` solely from Torch CUDA or ONNX GPU state without calling `enumerate_vulkan_devices()` or verifying post-init backend offload. When Vulkan ICD is absent (e.g., Colab T4/L4), `mineru-llama-cpp` silently falls back to CPU while `n_threads` stays capped at `4` and `/v1/health` reports `gpu`. | ~20–30× throughput collapse (`~20–30 s/it` vs `~1.0 s/it`), wasted compute (`0.44 CU` burned before manual abort in `g18-3way-prod01`), and misleading health telemetry. | **Proven** in code and live Colab probe (`colab_t4_llama_vulkan_probe.json`). |

### 1.2 P1 — High-Severity Flaws (Accuracy, Async Correctness, Routing, Multilingual)

| ID | Repo | Exact Location | Mechanism & Impact |
|---|---|---|---|
| **P1-1** | MinerU | [ocr.py](file:///C:/Users/Jason/Documents/MinerU/mineru/backend/analysis/pdf/ocr.py#L343-L346); [window.py](file:///C:/Users/Jason/Documents/MinerU/mineru/backend/analysis/pdf/window.py#L305-L327) | `MINERU_NATIVE_OCR_DET_BYPASS=True` (default ON for both `standard` and `hybrid` TXT) accepts `covered / len(block_chars) >= 0.95` with **no visual-ink check**. Up to 5% of visible chars (raised footnote markers, subscripts) and any drawn/rasterized symbol missed by MFD can be silently omitted. Empirical drop rate unmeasured (Experiment M3). |
| **P1-2** | MinerU | [hybrid_candidate.py](file:///C:/Users/Jason/Documents/MinerU/mineru/backend/analysis/pdf/hybrid_candidate.py#L720-L721) → `_ocr_segment`; [equation_retry.py](file:///C:/Users/Jason/Documents/MinerU/mineru/backend/analysis/pdf/equation_retry.py#L177), [L183](file:///C:/Users/Jason/Documents/MinerU/mineru/backend/analysis/pdf/equation_retry.py#L183); [window.py](file:///C:/Users/Jason/Documents/MinerU/mineru/backend/analysis/pdf/window.py#L934-L954) | In `aio_process_hybrid_pdf_pages`: (1) `await run_sync(_ocr_segment, ...)` invokes **sync** `batch_extract_with_layout` in a worker thread, breaking native-async contract and cancellation; (2) `aio_retry_suspicious_equation_limits` opens `PDFDocument` and renders **400 DPI pages synchronously on the event-loop thread** without `run_sync`; (3) `_prepare_locked_window` accepts `capture_raw_layout_preds` / `layout_batch_size` and silently drops them. |
| **P1-3** | MinerU | `po_hybrid_now.md:195` vs `gradio_output/2026-12-26-15-24/markdown.md:203`; [window.py](file:///C:/Users/Jason/Documents/MinerU/mineru/backend/analysis/pdf/window.py#L986) | Display Eq. 14 (`\neq \max _ {-} \text {tokens}` vs `\neq \text {max\_tokens}`) diverged on identical crop bytes (`f7d666d2...`) between `hybrid` (`window_size=8`) and `standard` (`window_size=64`). Candidate causes: batch-composition sensitivity (`n_parallel` / dynamic padding) or Vulkan FP16 non-determinism. Unknown without Experiment M2. |
| **P1-4** | MinerU | [types.py](file:///C:/Users/Jason/Documents/MinerU/mineru/types.py#L131-L137), [L155](file:///C:/Users/Jason/Documents/MinerU/mineru/types.py#L155), [L175-L178](file:///C:/Users/Jason/Documents/MinerU/mineru/types.py#L175-L178); [app.py](file:///C:/Users/Jason/Documents/MinerU/mineru/kit/gradio/app.py#L331-L336); [api_server.py](file:///C:/Users/Jason/Documents/MinerU/mineru/parser/api_server.py#L1974) | `TIERS_BY_SERVER_TIER["hybrid"]` equals `("flash", "basic", "standard", "hybrid")` while `DEFAULT_TASK_TIER_SELECTION_ORDER` puts `"hybrid"` last. Launching `mineru-webui --tier hybrid` or `mineru-api --tier hybrid` silently defaults requests/UI to `"standard"`, losing SaT linking, heading hierarchy, and layout rescue. |
| **P1-5** | DocVortex | [refinement.py](file:///C:/Users/Jason/Documents/MinerU/.venv/Lib/site-packages/docvortex/postprocess/hybrid/refinement.py#L1239-L1251) | `apply_statistical_clause_formatting` unconditionally rewrites `". "` → `", "` between `$p < 0.05$` and `$\eta^2 = 0.14$` with **zero native PDF check**, fusing independent sentences. |
| **P1-6** | DocVortex | `foundation/_text.py:29-31, 108-137` | Static 11-prefix `_COMPOUND_PREFIXES` (`pre`, `co`, `non`, `open`, `multi`, ...) causes ordinary wrapped words to retain spurious hyphens (`pre-pared` in `PaperOrchestrator`) while stripping hyphens from genuine compounds (`generalpurpose`, `interannotator`, `knowledgeintensive`, `sectionspecific`, `submissionready`, `qualitycontrol` — all 6 observed in `PaperOrchestrator`). |
| **P1-7** | DocVortex | `postprocess/hybrid/headings.py:13-17, 33-35, 51-65, 174-199, 250-291` | `_NON_ALNUM_RE = r"[^a-z0-9]+"` strips **all non-ASCII/CJK** characters (collapsing unnumbered CJK/Cyrillic/Greek headings to flat `H2` or colliding on shared ASCII tokens like `"llm"`). Also misclassifies decimal measurements (`2.5 GHz Antenna` → `H3`), triggers `has_roman_sections` globally from a single `I.`/`V.`/`X.` heading, mis-levels partial `page_range` outlines, and triggers `use_allcaps` on acronym headings (`BERT`). |
| **P1-8** | DocVortex | `postprocess/hybrid/paragraphs.py:170-171, 486, 553, 688-693, 720`; `postprocess/pages.py:139`; `render/_internal/common/planner.py:165-168`; `postprocess/pdf_footnotes.py:48` | (1) Cross-page Stage 1B isolated blocks permanently break paragraph continuation (`_same_page_isolated_bridge` rejects `page_gap != 0`, `pages.py:139` forbids cross-page `text` `continues_from`); (2) `planner.py:165-168` drops `B -> C` in 3-block chains `A --(continues_from)--> B --(continues_prev)--> C`; (3) `next_first.islower()` excludes CJK, digits (`1.5×`), German nouns, and proper nouns from tail rescue and footnote continuation; (4) `not candidate.previous_ends_sentence` blocks SaT veto of false baseline merges after `.`; (5) 1-line `previous_block` gets `fill_ratio=1.0`. |

### 1.3 P2 — Medium/Low Flaws & Technical Debt

- **Dormant experimental code in production (~1,280 LOC):** `dual_tier_ocr.py` (`534` LOC, `MINERU_DUAL_TIER_OCR=0`), SLANet (`tables.py:1311-1648`, ~`338` LOC), and vector-banded (`tables.py:1657-2065`, ~`409` LOC). Also `tables.py:1194` infers native vs VLM provenance via `"<tbody>" in raw_html.lower()`.
- **Brittle `equation_retry.py`:** Line `116` hardcodes 200-DPI geometry check (silently bypassed when `MINERU_PDF_AUTO_UPSCALE=True` or custom DPI); `_BROKEN_LIMIT_RE` matches only a single `\}_{var=k}^{=k}` with `text.count(r"\}") == 1` and single-digit limit (fired `1/47` in `limit01`, `0/27` on G18); reopens `PDFDocument` per window.
- **Silent deletions & delimiter bugs in DocVortex:**
  - `refinement.py:453-513` (`_gallery`): drops footers/page numbers below `groups[0][0][1]` even in `RenderMode.FULL` and leaves an orphan `manifest_assets` entry.
  - `content/table/content.py:317-325`: cross-page table merge strips Page-1 `TABLE_FOOTNOTE` children and replaces them with Page-2's (losing Page-1-only table notes).
  - `refinement.py:350` (`_repair_marks`): injects closing `)` *inside* `equation_inline` when opening `(` is in plain text.
  - `render/_internal/markdown/inline.py:34-37, 48-50`: adjacent `EquationInlineSpan`s lack separating space (risking `$a$$b$` display-math collision).
  - `refinement.py:652` (`sync_table_apostrophes`): raw-HTML regex can mutate `<a href="...O'Reilly...">` or `<eq>A'B</eq>`.
  - `refinement.py:953` (`project_operator_macros`): `\operatorname{Top-1}` converts text hyphen into math binary minus.
- **Duplicated adjacent-caption splitters:** `_split_adjacent_figure_captions` (`text/content.py:261-334`) vs `_segment` (`hybrid_candidate.py:80-170`, skips styled spans like bold `**Fig. 1**`, re-renders at `scale=1`, omits `"lines"`).
- **Control-char splicer & non-Elsevier fonts:** `text/content.py:496-520` replaces entire span when `ctrl_count / non_ws >= 0.15` or silently strips control char if `SequenceMatcher` expansion exceeds bound; `icon_fonts.py:28` covers only Elsevier/Advent symbol fonts.
- **Efficiency & edge cases:** `_apply_window_layout_rescue` (`hybrid_candidate.py:438-442`) ignores `page_snapshots` and re-reads `get_page_chars()` redundantly; all-guarded `image_analysis=True` pages still make a wasted solo VLM call (`hybrid_candidate.py:486-498`); `parse(docx_path, tier="hybrid")` raises raw `ValueError` instead of `InvalidRequestError` (`mineru_parser.py:219`); `--preload-models` skips `SaTOnnxResolver` (`api_server.py:1833-1840`); `SaTOnnxResolver.score_pair` (`paragraph_continuation.py:150-167`) stops truncating at `len<=64` per side even if `len(ids) > 510`.
- **Stale docs:** [AGENTS.md](file:///C:/Users/Jason/Documents/MinerU/AGENTS.md#L257) says `aio_doc_analyze` uses `run_sync` for Hybrid; `compatibility.toml:34` records `build_method = "unknown"`.

### 1.4 Disposition Matrix for All 11 `DocVortex/refinement.py` Passes

| # | Pass (`refinement.py`) | G18 Hits (`27` PDFs) | Risk / Overfit Assessment | Disposition |
|---|---|---|---|---|
| 1 | `recover_trailing_references` (`168-235`) | `0/27` | Last-page English APA only; misses IEEE/numbered/CJK/mid-doc | **Generalize** (layout/pitch band logic) |
| 2 | `repair_hybrid_geometry` (`238-540`) | `8–9` (`1` PDF) | Bundles 4 disparate hacks; `_gallery` deletes footers & desyncs manifest; `_repair_marks` breaks `)` balance | **Split**: Generalize `_restore_column`; Harden `_repair_marks`; Replace `_gallery` & `_join_authors` |
| 3 | `repair_table_decimals` (`543-623`) | `40` (`1` PDF) | **P0 10× corruption** (omits `0.{digits}`, table-wide stream); `±.XX` only | **Harden & Generalize** (add `0.{digits}`, cell-local sorted rows) |
| 4 | `sync_table_apostrophes` (`626-688`) | `6–8` | Cosmetic ASCII diff-chase; mutates raw HTML URLs/`<eq>` primes | **Replace / Remove** |
| 5 | `clean_prose_tabs` (`691-736`) | `0/27` (`2` G19) | General and safe (skips code/eq/table) | **Keep as-is** (also skip `aside_text`/`page_number`) |
| 6 | `clean_header_footer_newlines` (`739-815`) | `3–5` | General; minor CJK space & hyphen split | **Keep as-is** (minor harden via `resolve_text_line_boundary`) |
| 7 | `strip_false_bold_regular_fonts` (`818-941`) | `0/27` (`3` G19) | Wrong layer; strips CJK/ligatures (`ﬁ`) | **Replace** (move font-weight check into `detect_pdf_text_style_lines`) |
| 8 | `project_operator_macros` (`944-996`) | `0/27` | Overfitted single-hit regex; `Top-1` → math minus | **Replace / Remove** |
| 9 | `recover_dual_index_assignments` (`999-1114`) | `0/27` | Extreme 1-paper overfit (italic ASCII only, end-of-block) | **Replace** (fix dual-script upstream in `scripts.py`/`materialize.py`) |
| 10 | `recover_split_decimal_units` (`1117-1197`) | `1/27` | Hardcoded English units & tight `<=0.08*em`; valid underlying concept | **Generalize** (sorted glyphs, SI thin space, punct/CJK lookahead) |
| 11 | `apply_statistical_clause_formatting` (`1200-1256`) | `0–7` (`0` on `vllm`) | **P1 `. `→`, ` corruption**; masks GGUF jitter only | **Replace / Remove** |

---

## 2. Test Suite & HITL Review/Scoring Toolchain Flaws

| Severity | Area & Location | Concrete Flaw / Risk |
|---|---|---|
| **Critical** | Masked async `_ocr_segment` ([test_hybrid_v2_integration.py](file:///C:/Users/Jason/Documents/MinerU/tests/unittest/test_hybrid_v2_integration.py#L302), [L493](file:///C:/Users/Jason/Documents/MinerU/tests/unittest/test_hybrid_v2_integration.py#L493); [test_vlm_remote.py](file:///C:/Users/Jason/Documents/MinerU/tests/unittest/test_vlm_remote.py#L463); `step5_prod_qual.py:100-108`; `colab_remote_driver.py:471-478`) | `_ocr_segment` is monkeypatched to a no-op; `test_vlm_remote.py` omits `"hybrid"`; `parse_async` qualification runs only on `native.pdf` (TXT), never OCR `notes.pdf`. |
| **Critical** | Coverage lost by excluding 9 `experiment.hybrid_v2` tests from `a8c670ef` | 1,363-LOC `refinement.py` has only 4 tests in `DocVortex/tests/test_hybrid_refinement.py`; `equation_retry.py` lost all negative controls (`test_hybrid_limits.py`); 6 committed `tools/hybrid_series/*` scripts (incl. `score_transcription.py`) have zero Git unit tests. |
| **Critical** | Blind-review leakage (`tools/hybrid_series/prepare_gold_tasks.py:517-1342`; `review_gold_gui.py:356-360, 473-486`; `web_review_gui.py:813-825`) | Pixel-baked labels (`S1B->...`, `bottom_note_cue`, `TABLE(low_numeric_recall)`), visible `Tier 1 (Priority)`/`subtask`/`evidence_summary` metadata, and post-save `Proposal was X -> AGREED/OVERRIDDEN` messages violate `REVIEW_DESIGN.md` Req. 3 even under `--blind`. |
| **Critical** | Over-mocked orchestration & blind oracles (`test_e03/e07/e09`; `tools/hybrid_series/oracles.py:24-26, 124-163, 424-428, 725-735, 986`) | Zero unmocked `process_hybrid_pdf_pages` / `aio_process_hybrid_pdf_pages` tests run real inline math + native text + retry + DocVortex projection. `oracles.py` skips `table_body`, ignores `\left`/`\right`/bare `$`/`^{=4}`, strips `-` and leading `.` in table numbers, counts ASCII-only raw Markdown (blind to CJK/Greek loss), and passes `continuation_resolver=None`. |
| **High** | `compute_pack_confusion_matrix` (`review_gold_gui.py:1244-1315`) | Silently drops missing predictions (`if sid not in predictions: continue`) and buckets `uncertain`/`wrong_region` as negatives (`TN`/`FP`), inflating precision/recall. |
| **High** | `tools/g18_parallel_compare.py:239-243, 474, 513-518, 553` | Four bugs: (1) positional `mid["pages"][page_idx]` instead of matching `page["page_idx"]`; (2) `_strip_asset_paths` checks `"path"` instead of `"image_path"`; (3) compares only to frozen `rc2_1` rather than scoring `standard.jsonl` references; (4) `quick_ratio()` is order-insensitive (reordered columns can score `1.0`). |
| **High** | Tautological Gradio test (`tests/unittest/test_kit_gradio.py:1294, 1309`) | Asserts `default_tier == select_default_task_tier(tiers)` rather than testing the user-facing `webui --tier hybrid` contract. |
| **High** | Testing `tools/` copies instead of `mineru/` (`test_hybrid_layout_rescue.py:13`, `test_hybrid_paragraph_linking.py:15`) | Loads `tools/hybrid_layout_rescue.py` and `tools/paragraph_resolvers.py`; production `mineru/.../layout_rescue.py` and `SaTOnnxResolver` lack direct behavioral tests. |
| **High** | Private data dep & thin Colab unit stage (`test_colab_l4_runner.py:86-159`; `colab_remote_driver.py:42-53, 535-539`) | Reads gitignored `benchmark/archive/` PDFs/plans (fails clean CI checkout); `MINERU_UNIT_TESTS` runs only 10 files; `f1d318b0dd76` equality check is logged without assertion. |
| **High** | Missing tests for partial `page_range`, `vllm` engine utils, Vulkan fallback, and `image_analysis=True` | Zero Hybrid unit tests with non-empty `page_index_map`; `test_llama_device_policy.py` forbids `llama_probe`; qualification scripts hardcode `image_analysis=False`. |
| **Medium** | Reviewer preview hides defects (`md_table_render.py:33, 194, 217-222, 678-765`) | Drops backslashes from unknown LaTeX commands (`\sum` → `sum`), silently discards unbalanced `{`/`}`, rejects space-padded `$ x $`, lacks fenced code blocks. |
| **Medium** | Scorer normalization traps & GUI hardcoding (`score_transcription.py:29-33, 106`; `score.py:13-25`; `oracles.py:640-646`; `review_gold_gui.py:106-138, 249`; `web_review_gui.py:1430, 1554`) | `score_transcription.py` unwraps only `\alpha/\beta/\gamma` and `\footnotemark[1]`, conflates `\$` with `$`, uses exact float bbox equality; `oracles.py` conflates `1°–6°` with radians; GUI hardcodes `G12` overrides and label `1` for `requires_note`. |

### Pre-v3 Test & Tooling Remediation Checklist
1. Migrate `_ocr_segment` to async `_aio_ocr_segment`, remove the no-op monkeypatch, and add `"hybrid"` OCR to `test_vlm_remote.py` and `parse_async` qualification.
2. Port `test_hybrid_{rc1,reference_trial,paper_trial,source_repairs,script_scores}.py` counterexamples into `DocVortex/tests/test_hybrid_refinement.py`, `test_hybrid_limits.py` into `test_hybrid_v2_promotion.py`, and split tool tests into `test_hybrid_scoring_tools.py` (zero `experiment/` imports).
3. Redirect `test_hybrid_layout_rescue.py` and add `test_production_sat_resolver.py` against real `mineru/` modules; add a clean synthetic ReportLab end-to-end Hybrid mini-pipeline test (leaf models faked only, no internal monkeypatches).
4. Add property/fuzz invariants for LaTeX balance, idempotency, HTML roundtrip, `<eq>` immutability, sign preservation, and blind-mode zero-leak assertions.
5. Fix `prepare_gold_tasks.py`, `review_gold_gui.py`, `web_review_gui.py`, `md_table_render.py`, `oracles.py`, and `g18_parallel_compare.py` **before** collecting any Hybrid v3 gold labels.
6. Decouple `test_colab_l4_runner.py` from `benchmark/archive/`, expand `MINERU_UNIT_TESTS`, add `image_analysis=True` + partial `page_range` smoke tests, and add a CI zero-`experiment`-import gate.

---

## 3. Empirical Failure Taxonomy, Benchmark Blind Spots & Experiment Retrospective

### 3.1 Quantitative Failure Taxonomy (`4.4.3+jason.4` / RC2.3)

| ID | Failure Class | Severity | Status | Origin | Exact Counts & Denominators |
|---|---|---|---|---|---|
| **F1** | Inline/display math corruption (`PaperOrchestrator`) | Critical | **OPEN** | New (`a8c670ef` inline; Eq. 14 TBD) | `6` regressions (`2` High, `2` Med, `2` Low) on `1` audited 19p `txt` PDF (`NEXT_REVIEW.md` §1b) |
| **F2** | Table subheader omission & operator fusion (`Screen Size` `L`/`S`, `&gt; 7.47*`) | High | **OPEN** | Inherited | `1/15` G18 table (`1/50` G18 total; `15752cd0ca6b` p.16 OCR) |
| **F3** | Likert questionnaire figure misclassified as `<table>` + drifting/repeated Wilcoxon rows | Critical | **OPEN** | Inherited | `1` confirmed non-target table (`b1c1338f9ecb` p.7 `Figure 9`); prevalence unmeasured |
| **F4** | Cross-provider `vllm` FP16 vs GGUF drift (`\theta^{O}`→`\theta^{0}`, detached `\tag{2.2}`, `\mathcal{C}`→`C`) | Med–High | **OPEN** | Cross-provider | `3` non-target quirks vs `3` improvements across `27` G18 PDFs (`9/27` exact `default.md`, `4/27` exact `middle.json`, `20/27` exact `assets.json`) |
| **F5** | Missing/improper footnote markers in native prose | Medium | **OPEN** | Inherited | `2/52` G19 pages (`2/40` `txt`, `a195597bf053` p.5 & p.10) |
| **F6** | Detached caption & dropped initial char (`ypical...`) | Medium | **OPEN** | Inherited | `1/52` G19 pages (`6c9fdd023104` p.90) |
| **F7** | Undiagnosed OCR page error (`review_note=""`) | Unknown | **OPEN** | Inherited | `1/12` G19 OCR pages (`62b1e6a189f2` p.3) |
| **F8** | Persistent inline math & prose formatting (`split set`, `<sub>`, hyphens, `:`→`;`, `0.O001`) | Low–Med | **OPEN** | Inherited | `PaperOrchestrator`: `5` `<sub>`, `7` hyphen errors, `1` split set, `1` `:`→`;`; `c21128ceb5fa` p.4 `0.O001`; `c9ca3d5789fa` p.5 quote |
| **F9** | Layout overlap duplicating `(eds.)` | Low–Med | **OPEN** (local) | Inherited | `1` scanned PDF (`16501a6a6f77` p.37: `3` vs `2` on local; `2` on `colab_t4_vllm`) |
| **F10** | Operational routing (`--tier hybrid` → `standard`; `llama-cpp` silent CPU fallback) | High | **OPEN** | Inherited / Pkg | `1/1` WebUI check; `1/1` Colab `llama-cpp` arm aborted (`0.44 CU`) |
| **R1–R2** | `dual_tier_ocr` (`0–9` G19 OCR) & SLANet/vector-banded (`6` corrupted RC1 tables) | Critical | **MITIGATED** | Reverted (OFF) | Disabled by default in RC2/RC2.2; restored `6/6` G19 OCR & `6/6` tables |
| **R3–R5** | `±.XX` 10× shift (`40/40`), `\t` (`709→0`) & false bold (`3` G19 pages), `dev6` repeatability | High–Crit | **FIXED** | Inherited → RC2–Step 5 | `dev6` `[1,1,1,1]` `6/6` (`60` runs); **`5/11` passes fired on `n=1` positive PDF across `59` PDFs** |

### 3.2 Seven Benchmark Blind Spots

1. **`0 / 418` catalog metrics measure full-page CER or MCER** (`step4-gold01` switched from CER to 5-way relative preference with `requires_note: []`).
2. **`0` untouched holdout PDFs remain:** All `110` `benchpdf` + `26` `G19` + `PaperOrchestrator` (`137` PDFs) are exposed regression material.
3. **Domain, language, and orientation skew:** `0/136` CJK/non-Latin, `0/136` landscape/rotated; `G19` is `57.7%` social-science/methodology and `19.2%` philosophy with `0` physics/chemistry/pure-math/clinical/finance/CS-LaTeX papers.
4. **`G19` structural poverty:** Only `1/52` pages has display equations, `3/52` have tables, `6/52` have inline equations, `4/52` have charts.
5. **Thin & clean OCR coverage:** `14/110` `benchpdf` scans (`0/10` G18 reading-order items on OCR), `12/52` `G19` scan pages; zero degraded scans (`<150` DPI, skewed, photocopied, bleed-through).
6. **Single-example overfitting (`n=1` PDF):** `5/11` refinement passes (`reference_recovery`, `table_decimal_repair`, `decimal_repair`, `assignment_recovery`, `operator_formatting`) fired on only 1 PDF across 59 archived PDFs.
7. **Incomplete repeatability matrix:** `10×` determinism (`step5-prod01`) ran **only** on Win11 760M DML (`onnx` + `llama-cpp`, sync, `image_analysis=False`). Linux CUDA `vllm`, CPU-only, HTTP async, OCR async, and `image_analysis=True` remain untested for `10×` repeatability.

### 3.3 Experiment History Retrospective

| Series | Result | Root Reason |
|---|---|---|
| **Early Layout/Caption, E01 (`stage1b`), E04 (`headings`), E08 (`paragraphs`)** | **Graduated** | Validated geometry/role/SaT gains (`gold_54` SaT F1 `0.9877`, FP `0`; E04 drove `8/13` G19 `txt` wins). |
| **E00 (`oracles`), E06 (`table_fidelity`)** | **Graduated (limited)** | Automated multiset recall cannot detect cell ownership errors or semantic math changes. |
| **E02 (`classify`), E05 (`layout_rescue`), E07 (`visual_grounding`), E09 (`speed`), N01 (`font_decompiler`)** | **Partially graduated** | Icon fonts, `text`-only rescue, per-block chart guards, `window=8`, layout cache graduated; page-level routing, multi-class rescue, `<details>` grounding, full font decompilation, and E09 route-cut parity remain incomplete. |
| **E03 (`spacing`/`inline_math`)** | **Graduated (regressed in `.4`)** | Tight-spacing gains held; inline prompt change in `a8c670ef` caused `PaperOrchestrator` regressions. |
| **N03 (`native_index`, `ocr_det` bypass)** | **Graduated (risk)** | Fast, but `ocr_det` `0.95` bypass defaults ON across `high` too with no ink check (P1-1). |
| **N02/b/c (`slanet`, `vector_banded`), N05/b/N07 (`dual_tier_ocr`, GID codebook), N04b/c (zero-NN bypass)** | **Reverted / Rejected** | Fundamental modeling/oracle limits: SLANet corrupted 6 G18 tables; zero-NN missed `5/98` VLM pages; GID codebook hit `0.639` F1; `dual_tier_ocr` regressed `0–9` on unseen G19 scans (silently dropped superscripts, Roman numerals, small-caps, diacritics). |
| **`slots01`/`02`, `formula01`, `refs02`, `repair04`, `limit01`, `decimal01`, `rc1`→`rc2.3`** | **Graduated (high debt)** | Cleared `dev6` `[1,1,1,1]` & `G18 v2` `49/50`, but 7/11 `refinement.py` passes + `equation_retry.py` are narrow single-paper patches. |

---

## 4. Next-Generation Benchmark Specification (`H3-Bench` / `G20`)

### 4.1 Corpus Split & Contamination Guard
- **Exclusion registry (`exposed_137.json`):** Reject any candidate PDF matching SHA-256 **or** normalized title/DOI across all `137` exposed PDFs (`110` `splits_110` + `26` `G19` + `PaperOrchestrator`).
- **Three distinct sets:**
  - `H3-Dev-Challenge` (`G20-dev`): Existing regressions + `24`-PDF targeted challenge pack (reusable for tuning; never cited for general accuracy).
  - `H3-Eval-Holdout` (`G20-eval`): **`60` unseen PDFs**, `3` uniformly sampled detector-independent physical pages each (**`180` pages**). Frozen before any Hybrid v3 tuning.
  - `H3-Eval-Reserve`: `20` extra unseen PDFs held back in case a revision demotes `H3-Eval-Holdout`.

### 4.2 Ten-Stratum `H3-Eval-Holdout` Matrix (`60` PDFs, `180` Pages)

| Stratum | PDFs | Pages | Mode / Focus |
|---|---:|---:|---|
| S1. STEM / CS / ML LaTeX (2-col) | 8 | 24 | `txt` — inline/display math, `\mathcal{}`, `\text{...\_...}`, set braces, `\tag{}` |
| S2. Pure Math / Physics / Econometrics | 6 | 18 | `txt` — stacked scripts, limits, `\theta^O` vs `\theta^0`, operator macros |
| S3. Biomedical / Clinical / Psychophysics | 6 | 18 | `txt` — spanning tables, `±` SDs, stats, chart-vs-table (F3) |
| S4. Humanities / Law / Philosophy | 6 | 18 | `txt` — footnotes (F5), heading hierarchy, tabs, false bold, curly quotes |
| S5. Clean Scanned Articles/Books (`200–300` DPI) | 8 | 24 | `ocr` — scanned math/tables, subheaders (F2), `(eds.)` overlap (F9), bib endings |
| S6. Degraded Scans (`<150` DPI, skewed, bleed-through) | 6 | 18 | `ocr` — hallucination, omission, `[UNREADABLE]` flagging |
| S7. CJK & Bilingual (ZH/JA/KO + EN math/tables) | 8 | 24 | `4` `txt` + `4` `ocr` — CJK spacing, outlines, punctuation, inline math |
| S8. Charts, Multi-Panel Figures, Visual Reports | 4 | 12 | `txt`/`ocr` — F3 disambiguation, multi-panel grouping, captions (F6) |
| S9. Landscape, Wide Tables, Slide Decks | 4 | 12 | `txt` — orientation, wide spanning tables, sparse negative controls |
| S10. Business / Financial / Regulatory / Word | 4 | 12 | `txt` — signs, unit headers, dotted leaders, running furniture |

### 4.3 Two-Stage Scoring & Gold Review Protocol
- **Automated Silver Diagnostics (all `180` pages; triage only, never gold):** Wall-clock (cold/warm), VRAM, fallbacks, idempotency, artifact digests; linters for unbalanced `$`/`{}`/`\left`–`\right`, raw `<sub>`/`<sup>`, `\max_{-}`, literal `\t`, `>80%` bold blocks, repeated HTML table rows (F3), empty `colspan` headers, native-char token diff, and cross-arm diffs.
- **`G20-CER` (`60` pages — `1` random page per PDF):** Editable draft pre-filled beside zoomable full-page PDF, verified character-by-character by human reviewer (`[UNREADABLE]` excluded from denominator and tracked separately). Report exact full-page **CER = `(I+D+S)/ref_chars`** (default & full separately) + **MCER** (per `1,000` ref chars and per page) across 7 categories (`omission`, `invention_or_duplication`, `reading_order`, `math_or_numeric_corruption`, `table_ownership`, `caption_or_footnote_anchor`, `classification_error`), with document-clustered bootstrap 95% CIs.
- **`G20-Pairwise-Structured` (remaining `120` pages):** Blinded A/B comparison with **mandatory** structured defect checkboxes + severity tag (`meaning_changing` vs `formatting_only`) whenever any error/preference label is chosen (preventing empty-note cases like F7).

### 4.4 Release Repeatability Matrix (`rep10` = `dev6` + `stem_inline_math`, `cjk_mixed`, `degraded_scan`, `landscape_table`)

| Cell | Host / Engine | Runs | Gate |
|---|---|---|---|
| **M1** | Win11 Radeon 760M DML (`onnx` + `llama-cpp`, sync) | `10 × 10 = 100` | `10/10` exact `default.md`, `full.md`, `middle.json`, `assets.json` |
| **M2** | Colab T4 CUDA (`torch` + `vllm`, sync) | `10 × 10 = 100` | `10/10` exact all 4 artifacts (**currently untested**) |
| **M3** | Async & batch parity (`aio_doc_analyze`, OCR+TXT, `batch=2`) | `4 × 3 = 12`/host | Byte-identical to sync on same host |
| **M4** | CPU-only (`onnx` CPU + `llama-cpp` CPU) | `2 × 10 = 20` | `10/10` exact + latency logged |
| **M5** | WebUI `--tier hybrid` + `image_analysis=True` smoke | `2 × 2 = 4` | Verifies true `hybrid` execution & clean visual output |
| **Cross-provider** | M1 vs M2 on `H3-Eval-Holdout` (`60` PDFs) + `G18 v2` (`27`) | `1×` sweep | `0` new meaning-changing divergences |

### 4.5 Colab T4 / `vllm` Budget (Measured `1.32 CU/hr`, `0.1008 CU/100p`, `0.065 CU` setup)
- One-time VM setup (with `--reuse-session` + persistent `/content/cache`): `~3 min` / `0.065 CU` (`$0.007`).
- `G18 v2` baseline + candidate (`27` PDFs, `526`p × 2): `~50 min` / `1.10 CU` (`$0.11`).
- `H3-Eval-Holdout` sliced (`180`p × 2): `~22 min` / `0.48 CU` (`$0.05`).
- `H3-Eval-Holdout` whole-doc (`60` PDFs, ~`1,200`p): `~60 min` / `1.32 CU` (`$0.13`).
- `M2` Linux CUDA `vllm` `10×` repeatability (`rep10`, ~`1,200`p): `~65 min` / `1.43 CU` (`$0.14`).
- **Total per full Hybrid v3 qualification cycle:** **`~3.3 hr` / `~4.40 CU` (`~$0.44`)** — ~45 full cycles affordable on the remaining `199.00 CU`. Route small `<15p` `txt` PDFs locally (`0 CU`, `1.2–2.0×` faster than 2-vCPU T4).

---

## 5. Prioritized Hybrid v3 Roadmap & Experiment Portfolio

### Wave 0 — Hotfix / Pre-v3 Hygiene & Verification Integrity (Do Before Any V3 Tuning)
1. **Fix the 6 P0 defects + top P1 operational fixes:** Inline math regression (`M1`), `stage1b.py` deletion guards (`D2`), `repair_table_decimals` `0.{digits}` + cell-local check (`D3`), `format_embedded_html` escaping (`D3`), empty MFR fallback graceful skip, `llama_device.py` Vulkan pre-flight & fail-fast (`M4`), `mineru-webui --tier hybrid` default selector (`M6`), async `_aio_ocr_segment` + `run_sync` in `aio_retry_suspicious_equation_limits` + `_prepare_locked_window` forwarding (`M5`), and stale `AGENTS.md:257`.
2. **Fix HITL tooling & re-home tests (Section 2 Checklist)** and freeze `H3-Eval-Holdout` (`exposed_137.json`).
3. **Establish Cloud Repeatability Baseline:** Run `dev6 × 10` on Colab T4 `vllm` (`~0.55 CU`).

### Wave 1 — Highest Reader-Visible Accuracy ROI

| Track | Hypothesis & Scope | Owner | Acceptance Criteria | Abort / Counterexamples | Compute |
|---|---|---|---|---|---|
| **V3-E1** (`M1` + `M2` + `M5` + `D5`) **Inline & Display Math Fidelity** | A/B `equation` prompt vs delimiter-gated `text` prompt + MFR fallback; isolate Eq. 14 (`window_size` 1/8/64 vs Vulkan FP16); glyph-aligned inline crop padding; generalize `equation_retry` (`auto_upscale` DPI fix + `\sum/\prod/\]` + open doc reuse); DocVortex adjacent `$a$$b$` spacing, split-brace coalescing, `TeX`/`LaTeX` logo guard. | MinerU + DocVortex | 6/6 `PaperOrchestrator` math defects fixed; guards (`Θ`, `Λ`, `≠`, `Match(Λ,v)`) preserved; `>=50%` math CER drop on `G20`; `10/10` repeatability; `0` empty-MFR crashes. | Abort on >10% latency hit on `math`, duplicated neighbor words, or false edits on clean eqs. Test dense punct, nested braces, `\tag{2.2}`, `H_2O`, rotated/scanned math. | Local 760M (`$0`) + T4 `vllm` (`~0.5 CU`) |
| **V3-E2** (`D3`) **Hierarchical Table Verification** | Keep VLM-first tables; align HTML cells to native sorted row bands to detect omitted subheaders (`L`/`S` on `15752cd0ca6b` p.16), fused operators, and non-`±` numeric errors; trigger single 400-DPI padded table crop retry accepted only under strict header/ownership improvement. | DocVortex + MinerU | `G18 v2` `49/50` → **`50/50`**; all 6 RC1-corrupted tables intact; net improvement on `G20` table ownership. | Abort on any degraded `rowspan`/`colspan` (`Tablet PC`/`Textbook`) or >15% overhead. Test sparse tables, 3-level headers, landscape, footnote markers, scanned tables. | T4 `vllm` (`<0.15 CU`) + Local 760M |

### Wave 2 — Structural Hallucinations, Routing & Post-Processing Replacement

| Track | Hypothesis & Scope | Owner | Acceptance Criteria | Abort / Counterexamples | Compute |
|---|---|---|---|---|---|
| **V3-E3** **Figure/Chart-vs-Table Disambiguation & General Multi-Panel Grouping** | Pre-VLM dual-evidence check (embedded raster/bar-plot ink + `Figure`/`Fig.` caption or missing tabular grid) demotes misclassified figure-tables (`b1c1338f9ecb` p.7 Fig 9) to `image`/`chart`; replace last-page-only `_gallery` with general Form-XObject/caption grouping on any page. | MinerU + DocVortex | Fig 9 emitted as `image`/`chart` (zero fabricated Wilcoxon rows); Table 2 passes `#13`; `0` real scanned/screenshot tables demoted; `20/20` `math` panels retained; `0` footer drops in `_gallery`. | Abort on any true table falsely demoted. Test scanned PDFs (all tables are raster), inset mini-tables, sparklines, uncaptioned tables, `图 1`/`表 1`. | Local CPU scan + 760M + T4 (`~0.5 CU`) |
| **V3-E4** **Per-Page & Region Native-vs-VLM Routing + `ocr_det` Bypass Audit (`M3`)** | Add DocVortex `classify_pages()` public API for mixed digital+scan PDFs + dual-corroborated control/PUA/font-conflict block fallback; audit `MINERU_NATIVE_OCR_DET_BYPASS` `0.95` vs `1.00` + visual-ink check; move `false_bold` disambiguation upstream into `detect_pdf_text_style_lines` (`D5`). | DocVortex + MinerU | `0` regressions on `G18`/`G19`; clean digital pages `>3×` faster & full recall on scanned pages in mixed PDFs; `0` dropped superscripts/drawn symbols from `ocr_det` bypass; strict `MinerUMetadata` valid. | Abort on any `Tr=3` hidden-OCR page routed to `txt` or cross-page link break at `txt↔ocr` boundary. Test CJK/icon fonts, partial `page_range` across boundary. | Local CPU + 760M + T4 (`~0.4 CU`) |
| **V3-D1** **Document-Lexicon Hyphenation** | Replace hardcoded 11-prefix `_COMPOUND_PREFIXES` with two-pass document-attested `left-right` vs `leftright` lexicon check (`foundation/_text.py`). | DocVortex | `pre-pared` → `prepared`; restores 6 attested compounds on `PaperOrchestrator`; `10/10` determinism. | Zero impact on CJK, URLs, negative signs, code blocks. | Local CPU (`$0`) |

### Wave 3 — Reading Order, Precision Certification, Throughput & Debt Pruning

| Track | Hypothesis & Scope | Owner | Acceptance Criteria | Abort / Counterexamples | Compute |
|---|---|---|---|---|---|
| **V3-E6** (`D4`) **Unicode Headings, Multi-Column Order, Footnotes & Cross-Page Bridging** | Unicode-aware `headings.py` + CJK section patterns + `>=2` Roman guard + partial-range fix; allow `page_gap in (0,1)` `continues_from` across isolated blocks & fix `planner.py:165-168` 3-block chains; `not ch.isupper()` CJK tail/footnote rule; SaT veto on false baseline joins; general repeating-band bibliography recovery; multi-class `layout_rescue` (footnotes/captions); Page-1 table footnote retention. | DocVortex + MinerU | CJK outlines match; 3-block chains merge; `G09` `8/8` + `continues_from`; `G19 a195597bf053` footnote marks improved; `false_merge_rate == 0.0`; `0` dangling links on 1–2p slices. | Abort on leaked running furniture or false cross-column merges. Test sparse final pages, IEEE/CJK refs, `*`/`†` notes, independent per-column notes. | Local CPU + 760M + T4 (`~0.5 CU`) |
| **V3-E5** **Cross-Provider FP16 vs GGUF Precision & Repeatability** | `dev6 × 10` on Colab T4 `vllm`; compare higher-precision GGUF (within 8 GiB UMA) vs `vllm` FP16/BF16 on divergent `G18`/`G20` pages; blind-score deltas (separating `\theta^O`→`0` quirks from `Tablet PC` / `(eds.)` wins). | MinerU | `10/10` `[1,1,1,1]` on Linux CUDA `vllm` (or exact first divergence isolated); blind CER delta measured. | Abort local GGUF upgrade if >8 GiB UMA or >2× slower without significant CER gain. | T4 `vllm` (`~0.55–1.43 CU`) + Local 760M |
| **V3-E7** **Fidelity-Safe OCR Throughput & Dormant Code Pruning (`M6`)** | Arm A: exact-parity benchmark of native async `aio_process_hybrid_pdf_pages` & `window_size` 8 vs 16 on T4 `vllm`. Arm B: test visual superscript/small-caps/diacritic/Roman-numeral pre-rejectors on `dual_tier_ocr` — **if any regression survives, delete `dual_tier_ocr.py`** along with unused SLANet/vector-banded code and replace `"<tbody>"` sniffing. | MinerU | Arm A: `100%` byte-identical parity + `>=15%` T4 warm speedup. Arm B: `0/9` G19 OCR regressions, `0` G20 regressions, `>=1.5×` local speedup (else delete). | Any single dropped superscript, Roman numeral, diacritic, or small-caps corruption aborts Arm B. | T4 `vllm` (`~0.65 CU`) + Local 760M |
