# Hybrid v3 Structural Gap Audit & Pareto Optimization Roadmap

**Design Contract:** [regime-pareto-design.md](regime-pareto-design.md) (`Identify → Route → Conquer`, Principles **A–E**, Objectives **O1–O9**, 5-stage Pareto loop)  
**Sources:** Two independent, non-coordinating `Gemini Neon (High)` audits across `C:\Users\Jason\Documents\DocVortex` and `C:\Users\Jason\Documents\MinerU`:
- **Auditor A** (`45713b9c`): Regime Routing, Identification, Escalation, and Native Text Extraction.
- **Auditor B** (`aa8626e0`): Cross-Modal Oracles, Tables, Visual `ocr` Guards, Post-Processing, Rendering, and Evaluation Tooling.

> [!NOTE]
> **Hard Feasibility Constraints Checked Across Both Repos:**  
> - `DocVortex` zero-ML / `MinerU`-independent: **PASS** (only `onnxruntime` import is `foundation/magika.py:5` for file/code-language sniffing, orthogonal to OCR/VLM/layout/SaT).  
> - `MinerU` relative internal imports: **PASS** (zero absolute `mineru.` imports found).  
> - Schema 2.0 `extra="forbid"`: **PRESERVED** (`MinerUMetadata.parse_mode: Literal["txt", "ocr"]` remains valid; per-page regime routing must not break strict envelope validation).  
> - `Q4` no-pruning rule: **RESPECTED** (`dual_tier_ocr.py` remains dormant and unpruned; only its visual ink-boundary helper is proposed for sharing).

> [!IMPORTANT]
> **Spot-Check Verification:** The highest-severity newly surfaced defects were independently verified directly in source before entering this roadmap: `table_retry.py:17-20` (ASCII `-` only), `stage1b.py:328` (`body_pitch is not None` gate), `text/content.py:534-535` (dead `char.get("visible")` check), `foundation/_text.py:87,122,132,143,154` (ASCII `-` only), `markdown/table.py:253,281` (raw `html.unescape` inside HTML `<td>` and mid-table `<th>` reordering), and `oracles.py:1040` (omits `pdf_document`).

---

## 1. Independent Audit Convergence Matrix

Six structural gaps were flagged **independently by both auditors** (highest confidence); additional deep findings came from each auditor's primary scope.

| Gap Cluster | Auditor A | Auditor B | Convergence | Key Risk |
|---|---|---|---|---|
| **Unconditional native text reads in `ocr` mode** (`table_retry.py`, `equation_retry.py`, `refinement.py`) | GAP-04 | GAP-01, GAP-02, GAP-09 | **Both** | Corrupt embedded OCR layers pollute retry/refinement decisions |
| **Document-only binary `classify()`** (no page-level `txt`/`ocr` routing) | GAP-01 | GAP-05 | **Both** | Mixed PDFs either lose native anchors or downgrade scanned plates to PP-OCRv6 |
| **Over-specialized `equation_retry.py`** (only `\}_{i=4}^{=4}`) | GAP-04 | GAP-02 | **Both** | Dropped signs, swapped digits/Greek, unbalanced braces escape unchecked |
| **Native-as-Detector inline math gaps** (Elsevier-only regex vs math fonts / Unicode / `\|s_i\|_{tok}`) | GAP-02 | GAP-02 | **Both** | MFD misses inline norms, subscripts, and non-Elsevier symbol fonts |
| **Corrupt `txt` downgrade & missing `ocr` visual guards** | GAP-03 | GAP-05 | **Both** | PP-OCRv6 drops/mangles corrupt `txt` spans; `ocr` lacks ink-overhang/visual retry guards |
| **Typographic emphasis asymmetry** (`italic` disabled; retroactive false-bold patching) | GAP-08 | GAP-09 | **Both** | Native `txt` drops *italics*; `bold` heuristics leak or miss captions/lists |
| **Active code defects in `table_retry.py`, `markdown/table.py`, `foundation/_text.py`, `stage1b.py`, `text/content.py`** | GAP-07 | GAP-01, GAP-06, GAP-07, GAP-08 | Deep single-auditor (verified) | Silent sign inversion, HTML DOM truncation, row reordering, Unicode hyphen drops |
| **`oracles.py` replay mismatch & missing blind A/B diff-pack CLI** | — | GAP-11, GAP-12 | Deep Auditor B (verified) | Offline scores & review packs diverge from production (`pdf_document` omitted) |
| **`ocr_det` bypass safety bugs** (`group_text_lines` upward jump, radian/deg mixup, invisible chars) | GAP-05 | — | Deep Auditor A | Multi-column/invisible-layer text can collapse lines and drop chars |
| **Truncated-ligature / icon recovery ownership split** (`pdfium.rs` skips non-symbolic fonts) | GAP-06 | — | Deep Auditor A | Forces repairable native PDFs into slower `ocr` mode |
| **Table Stage-1 gate, `native_index.py`, `formulas.py` `\tag` geometry, multi-col footnotes** | — | GAP-03, GAP-04, GAP-10 | Deep Auditor B | Silent numeric drop, misattached `\tag`, unlinked col-to-col footnotes |

### Items Explicitly Deferred or Rejected (Complexity / `Q4` Discipline)
- **Pruning `dual_tier_ocr.py`, SLANet, or dormant `refinement.py` passes:** **DEFERRED** per `Q4` (no golden-verified baseline confirming zero quality decay).
- **Blindly expanding `layout_rescue.py` to all classes:** **DEFERRED** to Wave 8 opt-in after Wave 5–7 core primitives land (high `O5` header/footer false-trigger risk if rushed).
- **Global mandatory `italic` rendering in `txt` mode:** **GATED behind Golden Reviewer** (Wave 8) because single-letter italic math variables (`x`, `n`, `p`) vs prose italics sit on an irreducible policy frontier.
- **Un-attested compound hyphen dictionaries:** **REJECTED** (violates `AGENTS.md` §4 document-evidence principle; risks turning ordinary soft hyphens into hard hyphens).

---

## 2. Multi-Wave Pareto-Guided Optimization Roadmap

```mermaid
flowchart LR
    W5["Wave 5: Strict-Dominance Bug Fixes & Evaluation Integrity"] --> W6["Wave 6: Cross-Modal Synergy in txt (Oracles, VLM Escalation, Math Detector)"]
    W6 --> W7["Wave 7: Per-Page Regime Routing, Visual ocr Guards & Bypass Safety"]
    W7 --> W8["Wave 8: Policy-Frontier Packs (Italics, Multi-Col Footnotes, Rescue)"]
    W5 -. "Fixes oracle & blind pack before tuning" .-> W6
    W8 -. "Human Golden Review Gate" .-> REL["Release Repeatability Gate (10/10, AGENTS.md §3)"]
```

### Wave 5 — Strict Pareto Dominance Fixes & Evaluation Integrity (Highest ROI, Zero Intentional Trade-Off)

**Goal:** Eliminate confirmed active bugs across `DocVortex`, `MinerU`, and evaluation tooling where fixing the defect strictly dominates the incumbent with negligible false-positive risk.

| ID | Owner & Exact Targets | Target / Non-Regress Axes | Concrete Change & Kill-Switch | Counterexamples & Verification |
|---|---|---|---|---|
| **W5-1** | **MinerU**: [table_retry.py](file:///C:/Users/Jason/Documents/MinerU/mineru/backend/analysis/pdf/table_retry.py) (`L17-20, L120-391`), [equation_retry.py](file:///C:/Users/Jason/Documents/MinerU/mineru/backend/analysis/pdf/equation_retry.py) (`L107, L148, L187`), [hybrid_candidate.py](file:///C:/Users/Jason/Documents/MinerU/mineru/backend/analysis/pdf/hybrid_candidate.py) (`L790-805, L980-995`) | `O2`, `O3`, `O6`, `O7` / `O1`, `O8`, `O9` | (a) Thread `parse_mode` into both retries; disable native text extraction when `parse_mode == "ocr"`. (b) Reuse cached `page_text_geometries` / single `PDFDocument` handle instead of re-opening per batch. (c) Fix `table_retry.py` `_NUM_RE` to normalize `[−–]` (`U+2212`, `U+2013` before digits) to `-`, use geometric gap tokenization instead of `"".join(parts)`, and veto any retry that introduces a sign flip. Existing kill-switches `MINERU_EXP_TABLE_400DPI_RETRY`, `MINERU_HYBRID_EQUATION_RETRY`. | Synthetic `−0.45` (`U+2212`) regression table where retry drops `-` (must reject!); space-less adjacent cells `12.3` / `45.6` (must not glue into `12.345.6`); garbled-ToUnicode `ocr` PDF (must skip native reads). |
| **W5-2** | **DocVortex**: [markdown/table.py](file:///C:/Users/Jason/Documents/DocVortex/src/docvortex/render/_internal/markdown/table.py) (`L231, L253, L281-299, L424-426`), [markdown/inline.py](file:///C:/Users/Jason/Documents/DocVortex/src/docvortex/render/_internal/markdown/inline.py) (`L158-174`) | `O1`, `O2`, `O3`, `O6` / `O4`, `O5`, `O8` | (a) `html.escape(..., quote=False)` inside `format_embedded_html` `<eq>` payloads (matching `inline.py:77`). (b) Apply `escape_conservative_markdown_text` to GFM cell text nodes (`$`, `*`, `_`, `` ` ``, `~`). (c) Only accept `header_index == 0` in `_detect_header_index` (mid-table `<th>` → complex HTML to preserve row order). (d) Fall back to `<strong>`/`<em>` when CommonMark flanking fails. | HTML table `<td><eq>p &lt; \alpha</eq></td>`; GFM table `$10 to $20 (max_val_1)`; mid-table `<th>Group B</th>`; `**Note:**text`. Full 27-PDF G18 render diff check. |
| **W5-3** | **DocVortex**: [foundation/_text.py](file:///C:/Users/Jason/Documents/DocVortex/src/docvortex/foundation/_text.py) (`L37, L82-166`), [planner.py](file:///C:/Users/Jason/Documents/DocVortex/src/docvortex/render/_internal/common/planner.py) (`L124, L187`), [stage1b.py](file:///C:/Users/Jason/Documents/DocVortex/src/docvortex/postprocess/hybrid/stage1b.py) (`L328`) | `O1`, `O5`, `O6` / `O2`, `O4`, `O7` | (a) Treat `("-", "\u2010", "\u2011")` uniformly as hard-hyphen candidates in `collect_attested_hyphen_compounds` and `resolve_text_line_boundary` (keeping `\u00ad` soft hyphen removable). (b) Compute document-wide `attested_compounds` once in `build_render_plan` and thread into `_merge_linked_fragments` / `_merge_continued_text_blocks`. (c) Remove `if body_pitch is not None` guard on `_detect_repeating_margin_bands(pages)`. | `non‐linear` (`U+2010`) preserved vs `algo\u00adrithm` (`\u00ad`) joined; cross-page `high-` / `resolution` preserved; 6-page table-heavy doc (`body_pitch=None`) drops repeating headers cleanly; replay `G01_stage1b_roles` (88 cases). |
| **W5-4** | **MinerU**: [text/content.py](file:///C:/Users/Jason/Documents/MinerU/mineru/backend/analysis/pdf/text/content.py) (`L495, L540`), [text/native.py](file:///C:/Users/Jason/Documents/MinerU/mineru/backend/analysis/pdf/text/native.py) (`L1244-1290`), [ocr.py](file:///C:/Users/Jason/Documents/MinerU/mineru/backend/analysis/pdf/ocr.py) (`L165-171`), [native_index.py](file:///C:/Users/Jason/Documents/MinerU/mineru/backend/analysis/pdf/native_index.py) (`L67-72`), [formulas.py](file:///C:/Users/Jason/Documents/MinerU/mineru/backend/analysis/pdf/formulas.py) (`L78-105`), [inline_recognition.py](file:///C:/Users/Jason/Documents/MinerU/mineru/backend/analysis/pdf/inline_recognition.py) / [window.py](file:///C:/Users/Jason/Documents/MinerU/mineru/backend/analysis/pdf/window.py) (`L1038, L1143`) | `O1`, `O2`, `O4`, `O9` / `O3`, `O7`, `O8` | (a) Shared `_is_char_visible(char)` checking `text_is_visible is not False` and `text_render_mode not in (3, 7)` (fixes dead `char.get("visible")` bug). (b) Keep `base_index` (not `min`) in `_compose_overlapping_spacing_diacritic`. (c) Fix radian→degree modulo 360° in `_char_rotation_deg`. (d) Geometric y-band alignment for `optimize_hybrid_formula_number_blocks` (behind `MINERU_FORMULA_NUM_GEOM_MATCH=1`). (e) Share `arm_c_v2` macro-repair + equation retry helper between `hybrid` and `high`/`xhigh` (eliminates strict-validation mismatch). | Invisible mode-3/7 char rejected from edge/drop-cap recovery; accent-first `Müller` keeps base glyph's origin/tight_bbox; stacked `[eq1, eq2, num1, num2]` attaches `\tag{1}` to `eq1`. |
| **W5-5** | **MinerU Tooling**: [oracles.py](file:///C:/Users/Jason/Documents/MinerU/tools/hybrid_series/oracles.py) (`L18-24, L1039-1046`), [prepare_gold_tasks.py](file:///C:/Users/Jason/Documents/MinerU/tools/hybrid_series/prepare_gold_tasks.py) (`L552, L916, L1285`), [g18_parallel_compare.py](file:///C:/Users/Jason/Documents/MinerU/tools/g18_parallel_compare.py) (`L257-302, L468-485`), new `tools/hybrid_series/build_blind_ab_pack.py` | `O1–O9` (Loop integrity) | (a) Pass `pdf_document=pdf_doc if resolved_mode == "txt" else None` in `oracles.py` (and fresh `prepare_gold_tasks` packs). (b) Add Unicode `−` to `_NUM_TOKEN_RE`, ignore matrices/cases in `_SPACED_DIGIT_RE`, add `compute_pareto_vector()` (reporting `None` for unscored axes) and N-run repeatability checker over `default.md` + `full.md` + canonical `MiddleJson` + `assets.json`. (c) Build reusable CLI `build_blind_ab_pack.py` (block-aligned diffing, deterministic A/B seed, separate hidden `blind_key.json`, guaranteed crop/snippet binding so mismatches like Wave 4 `j4_item_03` cannot recur, and `gold.jsonl` unblinding into `O1–O6` Pareto matrix). | Unit test with synthetic regressions on each axis `O1–O8`, matrix `\begin{pmatrix} 1 0 \end{pmatrix}` non-FP, and snippet-identity invariant check (`needle in crop_block_text`). |

**Wave 5 Validation Batch (Colab T4 `vllm`):** Single warm batch over `27 G18 + PaperOrchestrator + a195597bf053` + mixed-minus/table/formula stress subset, scored with the repaired `oracles.py` Pareto vector + `build_blind_ab_pack.py` + blind `Gemini Helium (XHigh)` judges.

---

### Wave 6 — Cross-Modal Synergy in `txt` (Native-as-Oracle, Strong-Recognizer Escalation, Native-as-Detector)

**Goal:** Exploit the native PDF layer systematically as both **detector** and **oracle** inside `txt` mode, and eliminate downgrades to weaker PP-OCRv6. All arms land behind opt-in env flags and run together as orthogonal batched arms in warm Colab T4 `vllm` sessions.

| ID | Owner & Target | Target / Non-Regress Axes | Experiment Design & Kill-Switch | Key Counterexamples |
|---|---|---|---|---|
| **W6-1** | **MinerU**: `equation_retry.py`, `inline_recognition.py`, `hybrid_candidate.py` | `O2`, `O6` / `O1`, `O7`, `O9` | **Generalized `EquationOracle` (`txt` mode):** Compare VLM display/inline LaTeX against clean, non-symbolic native visible invariants (digits, signs `-/+/±`, canonical Greek/operators `U+2200–22FF`, `U+1D400–1D7FF`). Trigger 400-DPI retry on unbalanced `{}`/`\left\right`, empty macros, or verified invariant mismatch; accept only when syntax is valid and discrepancy strictly decreases. Apply same non-regression check when `arm_c_v2` replaces pass-1 inline output. Kill-switch: `MINERU_EQUATION_ORACLE_V2=0`. | Custom math fonts (`CMMI`/`CMSY`/`MTExtra`) with PUA/unmapped glyphs (oracle **must abstain** when block contains PUA/map-error/proprietary symbol fonts); space-less `_collect_inline_native_texts` must be fixed to gap-tokenized text first. |
| **W6-2** | **MinerU**: `tables.py` (`L87, L261-323, L1157, L1477-1532`), `native_index.py` | `O3`, `O4`, `O6` / `O7`, `O9` | **Unified Native Table Gate + Provenance Tag:** Add rectangularity and signed numeric conservation (shared with SLANet / vector-banded gates) to Stage-1 `_native_table_rejection_reason`; replace `"<tbody>" in raw_html.lower()` sniffing with explicit transient provenance metadata. In `native_index.py`, add visible-char/digit recall (`>=0.95`) + internal multi-column gutter check. Kill-switch: `MINERU_NATIVE_TABLE_STRICT_GATE=0`. | Tables where native cells contain PUA/icon fonts (skip numeric gate or rely on icon-font rejection); genuine single-column narrow TOCs with indented subsections (must not trigger false column-gutter reject). |
| **W6-3** | **MinerU**: `hybrid_candidate.py`, `window.py` (`L772-868, L1072-1091`), `text/native.py`, `text/content.py` | `O1`, `O2`, `O4` / `O6`, `O7`, `O8` | **Strong-Recognizer VLM Escalation for Corrupt `txt`:** Pre-VLM block-level triage routes severely corrupted `txt` blocks (PUA runs, `unicode_map_error`, control chars, outlined 0-char captions, or `>65k`-char pages) straight into the active VLM batch (sync & async!). Move residual span-level escalation outside `local_model_stage` to call `vlm_predictor.(aio_)batch_recognize_text` instead of PP-OCRv6 (`_apply_window_post_ocr`), while keeping PP-OCRv6 as fallback for non-VLM tiers. Kill-switch: `MINERU_HYBRID_VLM_ESCALATE_CORRUPT_TXT=0`. | Single stray PUA bullet `\uf0b7` in clean prose (must NOT escalate whole block); blank shaded callouts with `contrast < 0.17` (only escalate low-contrast spans with verified native chars or edge ink); deterministic `(page, block, span)` ordering for sync/async parity. |
| **W6-4** | **DocVortex** (detector primitive) + **MinerU** (routing): `analyzers/native/pdf/inline/scripts.py` (`L415-477`), `text/icon_fonts.py` (`L30-33, L457-592`), `window.py` (`L732-768`) | `O2`, `O6` / `O1`, `O4`, `O7`, `O9` | **General Native-as-Detector Inline Math Discovery:** Expose `complex_script_clusters` from `scripts.py` instead of erasing paired sub+sup roles silently; detect general math/symbolic fonts (`flags & 4` + math glyph evidence), `U+1D400–1D7FF` / `U+2200–22FF` operator runs, and delimiter+script clusters (`\|s_i\|_{tok}`, `\|W_q\|_F`) uncovered by MFD. Route candidates through `InlineRecognitionBatch` + `arm_c_v2`. Kill-switch: `MINERU_NATIVE_MATH_DETECTOR=0`. | **Critical non-CJK counterexamples:** Philosophy Greek words (`λόγος`, `τέλος`), IPA/BNF `\|`, prose arrows `A → B`, chemistry/bio/stats inline formulas (`CO_2`, `H_2O`, `Ca^{2+}`, `μm`, `°C`, `p < 0.05`, `α-helix`), list bullets (`•`, `▪`). Require multi-cue or unambiguous math evidence; exclude isolated units/chemicals/single prose symbols. |

**Wave 6 Batch Design:** Evaluate all 4 orthogonal arms independently AND combined against the Wave 5 frontier on G18 + `PaperOrchestrator` + held-out arXiv CS/ML, physics, chemistry, philosophy, and biomedical PDFs (`O1–O8` vector + blind visual judge).

---

### Wave 7 — Multi-Granularity `txt`/`ocr` Regime Routing, Visual-Only `ocr` Guards & Bypass Safety

**Goal:** Eliminate global whole-document binary classification errors, give `ocr` mode real visual verification primitives, and harden `txt` deterministic speed shortcuts to preserve exact parity.

| ID | Owner & Target | Target / Non-Regress Axes | Experiment Design & Kill-Switch | Key Counterexamples |
|---|---|---|---|---|
| **W7-1** | **DocVortex**: `classify.py`, `classification_visuals.py` (`L118`) + **MinerU**: `pipeline.py` (`L55-59`), `window.py` (`L468-471, L1009-1010`), `hybrid_candidate.py` | `O1`, `O2`, `O4`, `O6`, `O7` / `O3`, `O5`, `O8`, Schema 2.0 | **Per-Page Regime Routing (`classify_pages()`):** Zero-ML per-page `txt`/`ocr` classification reusing the single PDFium pass (handling `0`-char scanned plates, localized `image_backed_ocr`, localized font corruption, localized ASCII-punct appendices). `MinerU` dispatches `txt` and `ocr` pages in separate VLM option groups while keeping `MinerUMetadata.parse_mode` backward-compatible (`Literal["txt", "ocr"]`, `extra="forbid"`). Kill-switch: `MINERU_PER_PAGE_REGIME=0`. | Native full-page figure/title/divider plates with `<50` native chars (must NOT flip to `ocr` unless visual ink/layout text exists without matching visible native text!); 1-page regex/SMILES/code appendix must NOT poison 19 clean prose pages. |
| **W7-2** | **MinerU**: Extract shared visual helper (keeping `dual_tier_ocr.py` intact per `Q4`) into `ocr_guards.py` wired into `table_retry.py`, `equation_retry.py`, `hybrid_candidate.py` | `O1`, `O2`, `O3`, `O4` (`ocr` regime) / `O7`, `O8`, `O9` | **Visual-Only `ocr` Regime Verification:** (a) Reuse `_check_uncovered_ink_guard` luminance/overhang projection to detect clipped ink touching `ocr` text/table/equation crop edges → adaptive padding + VLM re-read. (b) Allow `ocr`-mode 400-DPI equation retry on structural failures (empty, unbalanced `{}`/`\left\right`, n-gram repetition loops). (c) Add visual row-band vs `<tr>` count and ink-density-vs-empty-cell check for `ocr` tables. Kill-switch: `MINERU_OCR_VISUAL_GUARDS=0`. | Watermarks/stamps/border rules touching crop edges must not trigger infinite padding expansion; evaluate on `G07–G09` (`reviewed_ocr`) + synthetic 150-DPI degraded/clipped tables & equations. |
| **W7-3** | **MinerU**: `ocr.py` (`L215-351`) + **DocVortex**: `rust/docvortex-core/src/text_pipeline.rs` (`L74-142`) | `O1`, `O4`, `O7` / `O2`, `O8` | **Harden `ocr_det` Bypass & Snapshot Reuse:** Filter invisible chars (`Tr=3,7` / `text_is_visible=False`) before `group_text_lines`; split lines on upward jumps (`span.bbox[3] < line.bbox[1]`) + cap synthetic line height (`<= 2.5 * median_char_h`); exclude blocks with PUA/control/`unicode_map_error` from bypass; cache materialized `PDFPageTextGeometry` instead of repeating `get_full_snapshot`. Kill-switch: `MINERU_NATIVE_OCR_DET_BYPASS=0`. | Shaded callout boxes/highlights (avoid naive dark-pixel threshold that kills bypass speed on clean callouts); **strict `AGENTS.md §2` parity check** vs `MINERU_NATIVE_OCR_DET_BYPASS=0`. |
| **W7-4** | **DocVortex**: `unicode_fallback.py` (`L187-233`), `rust/docvortex-python/src/pdfium.rs` (`L552-555`), `classify.py` (`L442-546`), `stage1b.py` (`L224-281`) | `O1`, `O5`, `O6`, `O7`, `O9` / `O2`, `O3`, `O8` | (a) Repair verified truncated ligatures (`/fi -> f`) to single-codepoint Unicode ligatures `\ufb00–\ufb06` (preserving 1:1 `char_idx`), update `pdfium.rs` to invoke fallback for fonts flagged repairable, and only trigger `classify.py` `"ocr"` on *unrepairable* truncated ligatures. (b) Migrate icon-font `/Encoding /Differences` parsing (with Form XObject recursion) into `DocVortex`, removing duplicate 7-token scan in `window.py:982`. (c) Add bounded fuzzy clustering (`sim >= 0.85`, `y_spread <= 0.05`) in `stage1b.py` for 1-char OCR-typo running headers. Kill-switch: `DOCVORTEX_REPAIR_TRUNCATED_LIGATURES=0`. | Fonts where `/fi` names a custom symbol (require embedded glyph outline verification + 1:1 `count_chars()` check); body sentences in margin zones that differ by 1 word (`"Table 1..."` vs `"Table 2..."` must not falsely cluster as headers). |

---

### Wave 8 — Preference-Frontier & Long-Tail Policy Workstreams (Human Golden Review Required)

These improvements alter document styling policy or carry precision-vs-recall trade-offs that require blind human preference selection before becoming defaults:

1. **Native Italic Recovery & Modal-Weight Bold Baseline (`DocVortex` `detection.py` + `refinement.py`):**
   - Replace hardcoded `_EXPLICIT_REGULAR_FONT_RE` retroactive cleanup with modal body-font weight baseline in `detection.py` (fixing `NimbusRomNo9L-Regu` at `weight=650`).
   - Implement opt-in native italic recovery (`DOCVORTEX_PDF_ITALIC_STYLES=0` default) excluding math-italic fonts (`cmmi`, `mtmi`) and ambiguous lone variable letters; **add explicit `parse_mode` guard + per-pass kill-switches to `apply_hybrid_refinements`** so PDF-backed passes never touch untrusted `ocr` glyphs.
   - *Exit gate:* Blind side-by-side Golden Reviewer pack across biology (*species/genes*), humanities (*titles/Latin*), CS, and math papers.
2. **Multi-Column & Cross-Page Footnote Continuation Linking (`DocVortex` `pdf_footnotes.py`):**
   - Link same-page column-to-column and cross-page right-col → left-col continuations when syntactic continuation cues hold and no leading note marker exists. Include counterexamples of distinct un-numbered author notes at bottom-left vs bottom-right.
3. **Symmetric Left+Right Clipped-Edge & Unicode Drop-Cap Recovery (`MinerU` `text/content.py`) + Unified Caption Splitter:**
   - Extend clipped-edge recovery to right-edge chars and `>3` chars (still strictly bounded by gutter/adjacent-block exclusion), broaden drop-caps to Unicode `isalpha()`, and consolidate the 3 caption splitters (`_segment`, `_ocr_segment`, `_split_adjacent_figure_captions`).
4. **Extended `layout_rescue.py` Classes (Opt-in):**
   - Test rescuing borderline `footnote`, `paragraph_title`, `caption`, and `ref_text` blocks behind `MINERU_LAYOUT_RESCUE_EXTENDED_CLASSES=0` with strict margin fences (avoiding `O5` header/footer leaks).
5. **Long-Form Books & Unseen Family Holdout:**
   - Expand held-out evaluation beyond journal articles (`≤37p`) to the 5 book-length PDFs (`68p–396p`) in `experiment/unseen_pdf/` (plus new non-CJK unseen families).

---

## 3. Human Review & Decision Gates (Resolved Before Wave 5)

1. **Completed Blind Golden Reviewer Pack (`G20_d1a211b2503b_stage1b` — 4/4 reviewed, 2026-12-27):**
   - `0/10` (`p1` `[**Annals.org**]` shaded right-margin URL badge): **HIDDEN** (`baseline_hidden`, gold_label=1 = Candidate A).
   - `7/35` (`p8` `Example`): **VISIBLE** (`postrev_visible`, gold_label=1 = Candidate A).
   - `14/4` (`p15` `Example`): **VISIBLE** (`postrev_visible`, gold_label=2 = Candidate B).
   - `14/9` (`p15` `Example`): **VISIBLE** (`postrev_visible`, gold_label=2 = Candidate B).
   - Implemented in Wave 5 (`stage1b.py` Signal 3 narrow shaded margin URL badge demotion to `FOOTER`).
2. **Per-Page `"mixed"` Regime Technical Decision (`W7-1`):**
   - **Rationale:** Adding `"mixed"` directly to Schema 2.0 `MinerUMetadata.parse_mode` (`Literal["txt", "ocr"]`, `extra="forbid"`) would be a breaking protocol change for strict validators (`api_server.py`, `doclib`, downstream clients) without improving transcription accuracy. Instead, in Wave 7 `MinerU` will route each page independently (`txt` vs `ocr` per physical page), record `"mixed"` plus exact per-page regime assignments in `ParseResult.pipeline_metadata` (which already owns Hybrid runtime provenance per `AGENTS.md`), and keep `MinerUMetadata.parse_mode` backward-compatible as `Literal["txt", "ocr"]` (dominant mode). Revisit a Schema 2.1 `"mixed"` enum only if downstream API consumers explicitly need it at the document envelope level.
3. **Wave 5 Execution Approved:** Executing Wave 5 across `DocVortex` and `MinerU` plus one warm Colab T4 `vllm` validation batch (~0.6–0.7 CU of `193.80 CU` remaining). **10/10 release repeatability gate and commits/tags/pushes remain deferred.**
4. **Italic Formatting Policy (Wave 8 Preview):** Wave 8 will compile a blind Golden Reviewer pack for italic prose/species/math-variable preference once Waves 5–7 converge.

---

## 4. Wave 5 & Wave 6 Execution Ledger

### Wave 5 (`w5_final`) — ADOPTED (default-ON)
- **Shipped fixes:** All `W5-1..W5-5` fixes plus Wave 5b follow-ups:
  - `35f145eef301:p28` (`table_retry.py`): reject column-width widening when `matched_nums <= old_s["matched_nums"]` and enforce `col_width` / `nonempty_header_cells` guard when `empty_colspan_headers > 0` with equal `matched_nums`.
  - `G20 d1a211b2503b` (**`4/4` human-verified gold**): renamed `_is_shaded_margin_url_badge` → `_is_side_margin_url_badge` outside `if page_rects:` (`0/10` `Annals.org` hidden as `footer`, `7/35`, `14/4`, `14/9` visible as `text`; `0` false positives across the other 28 PDFs).
  - `a45954fa1be8` (`inline.py`): zeroed `prev_char`/`next_char` when adjacent to `HyperlinkSpan` (restored Markdown `**` on `[**S1 Appendix**](...)**. Heatmap correlation.**`).
  - `d87d1375b75a` (`inline.py`): propagated `force_html` across paired same-style `TextSpan`s within `±2` spans (fixed `j5b_07`: `• <strong>Instrumental Factors (</strong>Γ(𝑥)<strong>):</strong>` without leaking `**` or widening `punct+punct`). Local 29-PDF re-render changed **only** `d87d1375b75a` (`28/29` byte-identical).
  - `table_retry.py` / `equation_retry.py`: wired DocVortex Rust `get_lines_from_chars` into `join_char_records_geometrically` (with non-snowballing fixed-anchor fallback) and excluded digit-preceded en-dash ranges (`0–77`) from minus normalization (`W6-2` dry-run rejections dropped `37 → 18 → 7/106` tables).
  - `tables.py`: replaced `"<tbody>"` sniffing with explicit transient `_table_source = "native"` provenance tag popped in `_postprocess_vlm_table_html_for_window`.
- **Verification:** `DocVortex` pytest **`90/90`**, `MinerU` pytest **`94/94`**, `ruff check` **`All checks passed!`**.
- **Repeatability note (`AGENTS.md §3`):** Tesla T4 `vllm` FP16 runs exhibited minor single-token nondeterminism on untouched pages (e.g., `b1c1338f9ecb` ref `[22]` `PErvasive`/`PEvasive`, `35f145eef301` `$p < .001$`/`p < .001`, `d87d1375b75a` `$(\rho)$`/`(ρ)`), plus occasional transient T4 stalls (`35f145eef301` `410.6s` vs `68.3s`, `1e6501c5b33a` `484.1s` vs `147.4s`). Must be isolated during the 10/10 release repeatability gate.

### Wave 6 (`w6_1..w6_4`) — REJECTED FOR PROMOTION (all 4 remain default-OFF)
Evaluated across 4 orthogonal arms on Colab T4 `vllm` (`mineru-t4-wave6`, `18/18` PDF-runs, `errors=0`, `0.55 CU`, `Usage rate: 0.00/hr`, `Active assignments: 0`), diffed against `w5_final`, and scored by 2 parallel strictly blind `Gemini Helium (XHigh)` visual judges (`16/16` verified 200-DPI crops, overall `cand=3, base=12, tie=1`):
- **`w6_1` (`MINERU_EQUATION_ORACLE_V2`):** `0` accepted repairs across 4 math PDFs (114/129 display equations abstained on CMMI/CMSY/PUA; 1 trigger on `1e6501c5b33a` p10 `structural:unescaped_dollar` rejected). Blind score: `cand=1, base=0` (unrelated VLM variance `j6_01`). Keep OFF.
- **`w6_2` (`MINERU_NATIVE_TABLE_STRICT_GATE`):** `0` table diffs across 5 targeted PDFs (including `3d67d1ae3971` p17, `a232ec11853c` p17, `1e6501c5b33a`). Blind score: `cand=0, base=3` (unrelated VLM prose inline-math variance `j6_02..j6_04`). Keep OFF.
- **`w6_3` (`MINERU_HYBRID_VLM_ESCALATE_CORRUPT_TXT`):** `cand=2, base=2, tie=1` — all 11 `outlined_zero_char` hits across 23 `txt` PDFs were publisher promo boxes, decorative dividers, or masthead logos where VLM hallucinated (`▶ Remote access in`, `j6_07`) or leaked truncated editorial metadata (`Received: 17 December 2021 Accept`, `j6_06`). Keep OFF.
- **`w6_4` (`MINERU_NATIVE_MATH_DETECTOR`):** **`cand=0, base=7` (strictly dominated)** — `_expand_symbol_context_box` prose expansion caused mid-word crop slicing, duplicated syllables, and scrambled word order (`GA IA`, `[51] 1]`, `wh here`, `sente ence`, `subm $\text{mission} S. \text{To cap}$ pture`, `represen ntation`, `conte ext`, `and filli before each LLM ng...`). Do **not** retry overlapping prose-expanded synthetic crops for inline math; future inline math rescue must use exact token-tight / character-index replacement and skip already-clean Unicode mathematical italics (`𝜏`, `𝑐`, `𝑅`, `𝑆`, `𝑀`).

### Wave 7 (Unseen-12 Driven, `W7-1..W7-5` + Polish) — ADOPTED (default-ON)
- **Unseen-12 out-of-sample audit (`mineru-t4-unseen12`, 12 held-out non-CJK PDFs: 6 `ocr` + 6 `txt`, 135p, `errors=0`, `0.26 CU`):** Deterministic oracles passed `12/12` on `pua/cid/ctrl/repl/unbalanced_latex/hyphen_space/shattered_smallcaps`, `5/5` tables (`malformed=0, non_rectangular=0`), `0` vertical inversions (`804` pairs), and `0` level-skip violations; two parallel blind `Gemini Helium (XHigh)` auditors reported `0` critical defects, `4` major defects, and dropped native *italics* on **8/12** unseen PDFs.
- **Shipped fixes (all default-ON with kill-switches where applicable):**
  - `W7-1` (`DocVortex` `stage1b.py`): `_unwrap_citation_inline_equations` (unwraps `[32]`, `[40-45]`, `[3, 33]` back to text while preserving math intervals `[0, 1]` and operator-preceded `[1, 2]`), `_VAR_DEF_HEADING_RE` (`^[a-z]\s*=` demotes variable-definition lines from `paragraph_title` → `text`), `_demote_spurious_single_cell_prose_tables` (demotes incomplete `1×1` prose tables without `<br>/<p>/<eq>` and unnumbered captions → `[paragraph_title, text]`).
  - `W7-2` (`DocVortex` `markdown/inline.py`): `_normalize_inline_boundary_spaces` collapses double spaces and removes spaces before `.,;:!?)` adjacent to `EquationInlineSpan` and `superscript` `TextSpan`.
  - `W7-3` (`MinerU` `inline_recognition.py`, `formulas.py`): `despace_display_latex` (`MINERU_DESPACE_DISPLAY_EQUATIONS`, default ON) cleans UniMERNet spacing in display equations while preserving standalone digits in `matrix`/`array`/`cases`.
  - `W7-4` (`MinerU` `tables.py`): `_SPLIT_HEADER_ROW1_RE` rejects Stage-1 native tables splitting a header into lowercase `<br>` row 1 (`split_header_into_row1`).
  - `W7-5` (`MinerU` `text/content.py`): replaces `\u00a0` (NBSP) with `" "` in non-code blocks.
- **Colab verification (`mineru-t4-wave7`, 6 targeted unseen PDFs, `errors=0`, `0.20 CU`):** Strictly blind `Gemini Helium (XHigh)` judges scored **`cand=8, base=0, tie=0, uncertain=0`** (`O1: 2–0, O2: 3–0, O3: 2–0, O4: 1–0`).
- **Wave 7 polish & 29-PDF zero-CU regression check:** Added adjacent-space cleanup (`"  "` → `" "`, `" ."` → `"."`) inside `_unwrap_citation_inline_equations` so unwrapped citations such as `attitudes  [32] .` render cleanly as `attitudes [32].`. Re-running `apply_stage1b_roles` + `render_markdown` over all 29 `w5_final` `middle.json` files updated `17/29` docs (`33` citation brackets unwrapped in `b1c1338f9ecb`, `double_space_eq: 180 -> 38`, `space_before_punct: 369 -> 91`, `0` unexpected non-whitespace diffs, `0` spurious table/heading demotions).

### Wave 8 (Opt-In Native Italic Recovery, `G21_wave8_italics`) — AWAITING HUMAN POLICY REVIEW
- **Implementation (default OFF behind `DOCVORTEX_PDF_ITALIC_STYLES=1`):**
  - `DocVortex` `analyzers/native/pdf/inline/{types,detection,owned_styles,matching}.py`: added `_PDF_ITALIC_FONT_NAME_RE` (`Times-Italic`, `Times-BoldItalic`, `AdvPTimesI`, `LinLibertineTI`, `Helvetica-Oblique`, etc.), `_PDF_MATH_ITALIC_FONT_NAME_RE` exclusion (`LibertineMathMI`, `RMTMI`, `XCharterMathMI`, `CMMI*`, `CMSY*`, etc.), `_filter_pdf_italic_runs` (drops single-char variables and punctuation-only runs), block-type gating (`TEXT`, `REF_TEXT`, `LIST`, `PAGE_FOOTNOTE`, `RAW_CAPTION`, `RAW_FOOTNOTE`), and clean bypass of `detect_owned_style_lines` when opt-in is enabled.
  - Local verification: `DocVortex` targeted pytest **`67/67`**, `MinerU` targeted pytest **`37/37`**, `ruff check --select C,E,F,W,ANN` reported zero `C,E,F,W` issues on all 7 edited/added files (only pre-existing `ANN` warnings on untouched helpers). Note: running full `MinerU\tests\unittest` surfaced pre-existing host/unrelated failures outside the Wave 8 edit surface (zero files in `MinerU` were edited in Waves 7 polish / 8).
- **Colab paired T4 `vllm` batch (`mineru-t4-wave8`, 5 PDFs × 2 arms, `errors=0`, `0.24 CU`, `191.71 CU` remaining, `Usage rate: 0.00/hr`, `Active assignments: 0`):**
  - `0beac4157100` (`txt`, 16p): `89` italic blocks (`165` spans, `81` pure diffs), `unbalanced_em=0`, `unbalanced_latex=0`, `math_italic_leaks=0`.
  - `83be74f34bad` (`txt`, 13p): `59` italic blocks (`73` spans, `59` pure diffs), `unbalanced_em=0`, `unbalanced_latex=0`, `math_italic_leaks=0`.
  - `a232ec11853c` (`txt`, 20p, `LinLibertineTI` + `LibertineMathMI`): `83` italic blocks (`106` spans, `74` pure diffs), `unbalanced_em=0`, `unbalanced_latex=0`, `math_italic_leaks=0`.
  - `c9ca3d5789fa` (`txt`, 15p, `AdvPTimesI`): `44` italic blocks (`60` spans, `34` pure diffs), `unbalanced_em=0`, `unbalanced_latex=0`, `math_italic_leaks=0`.
  - `f2056f8ea23e` (`ocr`, 12p, `HiddenHorzOCR`): `0` italic blocks (cleanly skipped in `ocr` mode).
  - First-run cold stall observed on `w8_base` `c9ca3d5789fa` (`359.763s` vs `16.244s` warm on `w8_italic`), matching prior T4 `vllm` transient stall behavior.
- **Blind Golden Reviewer pack (`G21_wave8_italics`):** `16` pure-italic, block-verified items (`prose_emphasis=4`, `short_term=7`, `ref_title=4`, `footnote=1`), `0` unverified snippets, `0` missing images, randomized `A`/`B` order, hidden `blind_key.json`.
- **Human gold verdict (`16/16` completed) -> ADOPTED (default-ON):** `w8_italic=15, w8_base=1, tie=0, uncertain=0` (`prose_emphasis: 4–0`, `short_term: 7–0`, `footnote: 1–0`, `ref_title: 3–1`; single `w8_base` preference was `0beac4157100:13/14` `*Futures, 43*(2011)`). Flipped `pdf_italic_styles_enabled()` in `DocVortex` `inline/types.py` to default-ON with explicit kill-switch (`DOCVORTEX_PDF_ITALIC_STYLES=0`).

### Wave 8b (SciFig p.5 Regression Fix, `W7-3` Bypass Safety & Surfaced Unit Test Fixes) — ADOPTED (default-ON)
- **SciFig p.5 adjacent figure caption regression (`2809747c`, `image` + `chart` under merged `caption`):**
  - Root cause #1 (`MinerU` `text/content.py:_split_adjacent_figure_captions`): `MINERU_NATIVE_OCR_DET_BYPASS=1` emitted pre-split left/right line spans with zero spans crossing `cut`, causing `if not rows: continue` to skip splitting. Fixed to evaluate `caption_spans` first, require distinct left+right non-crossing spans when `rows` is empty, and check `char_straddles_cut` across all `caption_spans`.
  - Root cause #2 (`MinerU` `hybrid_candidate.py:_segment`): rejected empty `"styles": []` and rejected left-column line-break dehyphenation (`confer-` -> `conference`, 1-hyphen delta). Fixed span key check and allowed hyphen-only delta bounded by `len(proposal["rows"])` while strictly requiring non-hyphen character conservation.
  - Verified live end-to-end on SciFig p.5 (`mineru.parser.parse`, `tier="hybrid"`, `ocr_mode="auto"`, default env): `Figure 3:` attached to `image_caption` (`[0.112, 0.251, 0.5375, 0.324]`, `conference` intact, no `Figure 4`), `Figure 4:` attached to `chart_caption` (`[0.5375, 0.251, 0.883, 0.324]`, `technical` intact, no `Figure 3`), default-ON italics active (`*Basic quality check:*`, `*Visual similarity*`).
- **Formula double-tag & test compatibility fixes:**
  - `MinerU` `formulas.py:optimize_hybrid_formula_number_blocks`: reserved equations paired with a trailing `formula_number` and tracked `tagged_ids` so `[num1, eq, num2]` no longer double-tags `eq` with `\tag{1}\tag{2}`.
  - `MinerU` `hybrid_candidate.py`: replaced bare `inputs.page_text_geometries` lookups with `getattr(inputs, "page_text_geometries", None)` and guarded `_collect_inline_native_char_lists` against mock `Image` objects without `page_index`/`bbox`.
- **`W7-3` `ocr_det` bypass safety hardening (`MinerU` `ocr.py:_partition_native_txt_ocr_det_blocks`):** Filters invisible chars (`Tr=3,7` / `text_is_visible=False`) before `get_lines_from_chars`, routes blocks containing PUA/control/`unicode_map_error` chars to PP-OCR det, and rejects synthetic merged lines with height `> 2.5 * median(char_height)`.
- **Verification:** `DocVortex` targeted pytest **`75/75`**, `MinerU` targeted pytest **`255/255`** (including `test_pdf_adjacent_captions`, `test_e07`, `test_e03`, `test_e09`, `test_pdf_analyze_visual_blocks`, `test_w7_3_ocr_bypass_safety`, `test_hybrid_v2_integration`).

### Wave 9 (Refinement Guard, Fuzzy Headers, Opt-In `W7-2` OCR Guards & 3-Book Holdout Audit)
- **Wave 9A — `DocVortex` hardening (ADOPTED, default-ON):**
  - `refinement.py:apply_hybrid_refinements`: added explicit `parse_mode` guard (plus inference from `extensions/metadata.mineru.parse_mode`) suppressing `pdf_document` for all PDF-backed passes when `parse_mode == "ocr"`, and per-pass kill-switch `DOCVORTEX_HYBRID_REFINE_SKIP`.
  - `stage1b.py:_detect_repeating_margin_bands`: added bounded fuzzy clustering (`sim >= 0.85`, `len >= 12`, `y0/y1_spread <= 0.05`, `x0_spread <= 0.04`, excluding `Table/Fig/Box/Chapter/Section/Appendix/Item #`) for 1-char OCR-typo running headers. Verified `0` false positives across all 29 `w5_final` PDFs.
- **Wave 9B — `MinerU` opt-in `W7-2` visual-only OCR guards (default-OFF behind `MINERU_OCR_VISUAL_GUARDS=1`):**
  - Created `ocr_guards.py` (`has_equation_repetition_loop`, `estimate_visual_table_rows`, `detect_crop_edge_ink` excluding full-span border rules, `expand_box_for_edge_ink`) wired into `equation_retry.py` and `table_retry.py`.
  - Also fixed Windows path-separator bug in `tests/unittest/test_table_atomic_tokens.py:248`.
  - Local verification: `DocVortex` targeted pytest `38/38`, `MinerU` targeted pytest `158/158`, `ruff check` `All checks passed!`.
- **Wave 9C — Colab T4 `vllm` batch (`mineru-t4-wave9`, `errors=0`, `0.24 CU`, `191.47 CU` remaining, `Usage rate: 0.00/hr`, `Active assignments: 0`):**
  - Targets: 3 unseen book slices (`book_cs_tech` p25–36 `txt`, `book_defensible` p10–21 `txt`, `book_glymour1987` p45–59 `ocr` 1987 scan) + 2 OCR unseen journals (`f2056f8ea23e` 12p, `d2436054a743` 9p). Confirmed `italic_default=True` live on T4; cold-start first-run stall reproduced on `book_cs_tech` (`362.5s` vs `10.9s` on `book_defensible`).
  - `W7-2` paired A/B (`w9_base` vs `w9_ocr_guards` across 3 OCR targets, 36p): **`changed=False` (byte-identical `default.md`), `guard_events=0`** -> keep `MINERU_OCR_VISUAL_GUARDS` default-OFF (zero live triggers, zero regressions).
  - Deterministic oracles on all 3 book slices: `pua/ctrl/repl/unbal_latex/spaced_dec/spaced_dig/hyphen_sp/smallcaps = 0` on `3/3`; `d2436054a743` had 1 OCR line-break `hyphen_sp` (`ob- servership`).
  - **Independent `Gemini Helium (XHigh)` visual audit of 6 book-holdout pages (`a0c7e8f6`):** `critical=1` (`book_defensible` p7), `major=2` (`book_cs_tech` p6, `book_defensible` p8), `minor=2` (`book_cs_tech` p5, `book_glymour1987` p10), `clean=1` (`book_glymour1987` p13); `O5` chrome separation **`6/6` clean**.
    - **New P0 finding:** `book_defensible` p7 duplicate garbled OCR bleed mid-sentence (`"bundmg was given comunar conidors on every thd Toor to nouse a "` inside clean text) + severe side-float wraparound mid-word interleaving & image-caption detachment (`book_defensible` p7–p8, `book_cs_tech` p6).
    - **Secondary book findings:** `well-`/`developed` → `welldeveloped`, `well-`/`tended` → `welltended`, `2, 740-unit`, `linkcentre/),building`, dropped bold/italic emphasis on `book_glymour1987` p10 and `book_defensible` p7–p8 captions.

### Wave 10 (Book-Holdout Critical Fixes: Per-Block Bypass Isolation, URL-Comma & Roman Captions) — ADOPTED (default-ON)
- **P0 Critical fix (`MinerU` `ocr.py:_partition_native_txt_ocr_det_blocks`):** Calling `get_lines_from_chars` page-wide merged left-margin caption lines (`Figure I–1: ...`) with right-column body prose (`book_defensible` p7), emitting a phantom clipped span with zero in-block visible chars that fell back to PP-OCRv6 and injected `"bundmg was given comunar conidors on every thd Toor to nouse a "` mid-sentence. Fixed by passing only per-block visible chars to `get_lines_from_chars` and dropping any clipped line containing zero visible non-whitespace chars from that block.
- **`DocVortex` fixes:**
  - `foundation/_text.py:_url_spans_line_boundary`: returns `False` when `stripped_previous` ends with `",", ";", ")", "]", "!", "?"` (fixes `book_cs_tech` p6 `linkcentre/),building` → `linkcentre/), building` while preserving wrapped URL joins).
  - `postprocess/hybrid/stage1b.py:_CAP_STRICT`: broadened figure/table number pattern to `(?:(?:[A-Z]+|[0-9]+)[.\-\u2013])?\d+[a-z]?` so Roman/hyphenated caption leads (`Figure I–1:`, `Table 4.2:`) isolate cleanly.
- **Verification:** Live local `mineru.parser.parse` (`0 CU`, default env, `tier="hybrid"`) on `book_defensible` p7 (`bundmg`/`comunar`/`nouse`/`conidors` all `False`, exact clean sentence `True`) and `book_cs_tech` p6 (`",building"` `False`, `"linkcentre/), building"` `True`). `DocVortex` targeted pytest **`84/84`**, `MinerU` targeted pytest **`109/109`**, `ruff check` clean.

### Wave 11 (Lexicographic Decision Rule & Side-Float Caption/Wraparound Fixes) — ADOPTED (default-ON)
- **`AGENTS.md` §6 update:** Codified the user's lexicographic quality-first rule (highest transcription quality first; speed only as tie-breaker between equally high-quality options) and autonomous decision / Golden Reviewer escalation rule.
- **Atomic side-float figure caption attachment (`DocVortex` `postprocess/pdf_figures.py`):**
  - Broadened `_FIGURE_LABEL` to match Roman/hyphenated/dotted numbers (`(?:(?:[A-Z]+|[0-9]+)[.\-\u2013])?\d+[a-z]?`) and added `_STRICT_ATTACH_FIGURE_LABEL` requiring an explicit `:`, `.`, or `|` delimiter plus non-empty body text.
  - Added `_attach_uncaptioned_visual_captions(blocks)` (called after `repair_split_captions` in `repair_pdf_layout`): (a) promotes a misclassified sole `*_footnote` child matching `_STRICT_ATTACH_FIGURE_LABEL` directly below an uncaptioned visual (catching `Figure I–3:`), and (b) attaches a standalone `text` block matching `_STRICT_ATTACH_FIGURE_LABEL` when uniquely 1 uncaptioned visual satisfies `0.0 <= cbox[1] - vbox[3] <= 0.04` and horizontal bounds within `±0.025`, checked *before* two-column-caption (`other["bbox"][2] <= vbox[2] + 0.025` + `_caption_continues`) and intervening-block overlap guards.
- **Side-float wraparound paragraph bridging (`DocVortex` `postprocess/hybrid/paragraphs.py`, `projection.py`):**
  - Added and exported `link_side_float_wraparound_paragraphs(pages)` (wired right after `resolve_paragraph_continuations` and before `merge_table` / `_sanitize_fragment_links`). Bridges same-page `TEXT` pairs split across side-floated visuals (`SKIP` / `_stage1b_isolated` intervening blocks only; intervening visual or visual side-proximity within `0.12`; `-0.025 <= cur[1] - prev[3] <= 0.06`; shared left/right margin `<= 0.03` with horizontal overlap `>= 0.10`; non-sentence/colon-ending `prev_text`, non-bold/non-list/heading `cur_block`, and `is_hyphen_at_line_end(prev_text)` or `cur_text[:1].islower()`). Sets `continues_prev=True` when adjacent and `_renderer_predecessor` matches, else explicit `continues_from`.
- **Verification:**
  - `DocVortex` targeted pytest **`112/112`** (including new `test_w11_side_float_wraparound.py`, `test_replay_pdf_integrated.py`, `test_replay_pdf_roles.py`, `test_replay_pdf_views.py`, `test_w10_book_fixes.py`, `test_w9`, `test_w8`, `test_w7`), `ruff check` **`All checks passed!`**.
  - Live local `mineru.parser.parse` (`0 CU`, default env, `tier="hybrid"`, `page_range="7-8"`) on `book_defensible_p10_21.pdf`: **`15/15` checks PASS** — all 4 captions (`Figure I–1:`..`Figure I–4:`) attached as `image_caption`, `STANDALONE_FIGS: []`, all 5 mid-word/mid-sentence wraps healed (`community activity`, `disassociated from the units, residents`, `were vandalized, and`, `With social variables constant`, `one found it neat and well maintained`), clean `Each building was given communal corridors` preserved, zero garbled OCR bleed.

### Wave 12 (`W7-1` Per-Page Regime Routing & `W7-5` NBSP Polish) — ADOPTED (default-ON)
- **`DocVortex` per-page classification (`document/pdf/classify.py`, `_document.py`):**
  - Added `classify_pages(pdf_doc, pdf_bytes, *, document_mode=None, page_indices=None)` and cached `PDFDocument.classify_pages(...)` while preserving document-level `classify()` untouched.
  - Fast path when `doc_mode == "txt"` (zero `pypdf` font scan): routes pages `"ocr"` on extreme aspect ratio, `image_backed_ocr`, low-char scanned image plates (`cleaned < 50` & `img_cov >= 0.8`), or severe Unicode errors (`>= 0.15`), keeping low-char native title pages (`img_cov == 0`) as `"txt"`.
  - Conservative path when `doc_mode == "ocr"`: skips `pypdf` when no clean candidates exist; otherwise promotes a page to `"txt"` only if none of the 7 font/quality/script/ASCII-punct signals trigger.
- **`DocVortex` per-page refinement guard (`postprocess/hybrid/refinement.py`, `projection.py`):**
  - Added `ocr_page_indices` so all 7 PDF-backed refinement passes skip OCR pages in mixed PDFs while pure-text passes still run on all pages.
- **`MinerU` per-page window dispatch & NBSP polish (`contracts.py`, `pipeline.py`, `hybrid_candidate.py`, `analyze.py`, `postprocess/document.py`, `text/content.py`):**
  - Added `AnalysisResult.page_modes`, `_per_page_regime_enabled()` (`MINERU_PER_PAGE_REGIME`, default ON), `_build_regime_windows()` splitting contiguous identical-mode runs (sync & async paths), `txt_indices`-scoped `extract_shaded_container_rects`, and `pipeline_metadata["regime"]` (`mode: "mixed" | "txt" | "ocr"`, `document_parse_mode`, `txt_pages`, `ocr_pages`) while keeping Schema 2.0 `extensions["mineru"]["parse_mode"]` backward-compatible (`"txt" | "ocr"`).
  - Added `_normalize_nbsp` collapsing `\u00a0 +| +\u00a0` and replacing remaining `\u00a0` with `" "` in non-code blocks (`text/content.py`).
- **Verification:**
  - `DocVortex` targeted pytest **`38/38`**, `MinerU` targeted pytest **`63/63`** (`101/101` total); `ruff check` clean on all `MinerU` files and both edited/new `DocVortex` files (`refinement.py`, `test_w12_per_page_regime.py`; `_document.py` has only 8 pre-existing `ANN` warnings on untouched methods).
  - Live local `mineru.parser.parse` (`0 CU`, default env, `tier="hybrid"`):
    - `Stebbins` (`page_range="1-3"`): `regime={'mode': 'mixed', 'document_parse_mode': 'ocr', 'txt_pages': [2], 'ocr_pages': [0, 1]}`, `extensions['mineru']['parse_mode']='ocr'`, `page_chars=[119, 1749, 3317]` (`6/6` PASS — scanned cover/title now transcribed, page 3 stays native `txt`).
    - `Ravitch & Riggan` full 293p PDF `classify_pages([0, 1, 2])`: `doc_mode='txt'`, `page_modes=['ocr', 'txt', 'txt']` (low-char native page 2 `'Reason & Rigor\r\n2'` preserved as `'txt'`). On the 3-page slice `page_range="1-3"`, `avg_cleaned=23.7 < 50` yields `doc_mode='ocr'`, so conservative promotion returned `{'mode': 'mixed', 'document_parse_mode': 'ocr', 'txt_pages': [2], 'ocr_pages': [0, 1]}`.
    - `book_cs_tech_p25_36.pdf` (`page_range="5"`): `"Uche M. Mbanaso"` `True`, `"Uche  M."` `False` (`2/2` PASS).

### Wave 13 (Colab T4 `vllm` Multi-Book & Mixed-Regime Validation + Blind Visual Audit) — VERIFIED
- **Colab batch (`mineru-t4-wave13`, 6 PDFs / 85p, default-ON `w13_cand`, `errors=0`, `0.19 CU`, `191.28 CU` remaining, `Usage rate: 0.00/hr`, `Active assignments: 0`):**
  - `italic_default_enabled=True`, `per_page_regime_enabled=True`, `_assert_prod_imports` clean.
  - Timings & regimes: `book_defensible` 12p `txt` `356.684s` (first-run T4 cold stall), `book_cs_tech` 12p `txt` `10.796s`, `book_glymour1987` 15p `ocr` `30.065s`, `book_stebbins` 12p `mixed` (`ocr_pages=[0,1], txt_pages=[2..11]`) `13.493s`, `book_ravitch` 12p `mixed` (`ocr_pages=[0], txt_pages=[1..11]`) `11.619s`, `scifig` 22p `txt` `66.810s`.
- **Deterministic oracles & targeted assertions:**
  - `6/6` PDFs achieved `clean_char_rate=1.0`, `defect_free_block_rate=1.0` (zero deterministic text defects across 85 pages).
  - `5/5` targeted assertion groups `PASS` on T4 `vllm` FP16 (matching Win11 760M DML): all 4 `book_defensible` captions attached & 5 wraps healed; `book_cs_tech` URL-comma & NBSP clean; `book_stebbins` & `book_ravitch` mixed routing verified; `scifig` p5 Figure 3/4 separated.
  - Diffs vs `w9_base`: `book_defensible` (`+8/-20` default, `+9/-21` full), `book_cs_tech` (`+4/-4` both), `book_glymour1987` (`ocr`, **byte-identical `+0/-0`** both).
- **Independent `Gemini Helium (XHigh)` visual audit (`8bf91cb8`, 8 pages at 200 DPI):**
  - Raw counts: `critical=0, major=2, minor=5, clean=1, o5_chrome_clean=8/8`. Note: the 2 `major` flags on `book_defensible_p07` (`commu-\n\nnity`, `vandal-\n\nized`) were caused solely by `prepare_wave13_audit.py` stripping same-page `continues_prev` during single-page rendering (both `"community activity"` and `"were vandalized, and"` are intact in delivered `default.md`).
  - **Adjusted true `default.md` counts:** **`critical=0, major=1, minor=6, clean=1, o5_chrome_clean=8/8`**.
  - Actionable defects surfaced for Wave 14:
    1. `O1 major` (`book_stebbins_p02`): 31-line publisher address / CIP catalog / credits block misclassified as fenced ` ```txt ` `code` block.
    2. `O1 minor` (`scifig_p05`, `book_stebbins_p05`): spurious space after line-ending digit-hyphen (`Qwen3- VL`, `DINOv2- Large`) and line-ending em-dash (`outlook— referred`).
    3. Residual minor/policy items: `welltended` / `pixellevel` compound hyphens, `2, 740-unit`, `Figure I–2` missing period, caption bold/italic styling parity (`p07`/`p08`/`scifig_p05`), `Reason &Rigor`, omitted standalone `OR` on `book_stebbins_p02`.

### Wave 14 (`W14A` Line-Break & Colophon Fixes + `W14B` One-Way Architecture & Docstrings) — ADOPTED (default-ON)
- **`W14A` (`DocVortex` `foundation/_text.py`, `postprocess/hybrid/stage1b.py`):**
  - `resolve_text_line_boundary`: joins line-ending digit+hard-hyphen before alphabetic tokens (`Qwen3-VL`, `DINOv2-Large`, `3-dimensional`) while preserving suspended hyphens (`3- and 4-year cohorts`; broadened `_SUSPENDED_HYPHEN_NEXT_RE` to `[A-Za-z0-9]+`); joins unspaced line-ending em-dashes (`outlook—referred`) while preserving spaced British em-dashes (`outlook — referred`).
  - `_demote_colophon_code_blocks`: demotes `sub_type != "algorithm"` plain-text (`txt`/`text`/`unknown`/empty) `code` blocks lacking code syntax (`{}`, `=>`, ```` ``` ````, `def`/`class`/`import`/`function`/`return`/`SELECT`) when matching `>= 2` of 4 CIP/publisher signal groups to isolated `text` blocks.
- **`W14B` (One-Way Layer Imports & 114 Chinese Docstrings):**
  - Decoupled `mineru/model/vlm/runtime.py` from `mineru/backend/postprocess/paragraph_continuation.py` via `register_shutdown_hook(...)`.
  - Moved `extract_shaded_container_rects` (with `_normalize_container_rect`) and `plan_caption_split` into `docvortex/document/pdf/layout.py` (keeping full re-exports in `stage1b.py`, `segmentation.py`, and `postprocess/hybrid/__init__.py`). Updated `pipeline.py` and `hybrid_candidate.py` to import from `docvortex.document.pdf.layout`, and removed `model_json_to_middle_json` / `ModelJson` / `mineru_version` from `hybrid_candidate.py:_extract`.
  - Added accurate Chinese docstrings (zero logic changes; raw strings for LaTeX docstrings in `inline_recognition.py`) to all **114** flagged definitions across 14 `MinerU` files.
- **Verification (`0 CU`):**
  - `DocVortex` targeted pytest **`68/68`** (incl. `test_w14_linebreak_and_colophon.py`, `test_architecture.py`, `test_replay_pdf_segmentation.py`).
  - `MinerU` targeted pytest **`75/75`** (incl. **`test_backend_architecture.py` `12/12`**, zero `SyntaxWarning`).
  - `ruff check` **`All checks passed!`**.
  - 35-PDF code-block replay (`29 w5_final + 6 w13_cand`): `stebbins_demoted=True`, `legit_checked=23`, **`false_demotions=[]`** (`0/23`).
  - Live local `mineru.parser.parse` (`verify_wave14.py`): **`9/9` PASS** — `scifig` p5 (`Qwen3-VL`, `DINOv2-Large`, Figure 3/4 separated), `book_stebbins` p2 (no code fences, CIP prose intact), `book_stebbins` p5 (`outlook—referred`).

### Release Repeatability Gate (`AGENTS.md §3`, `4.4.3+jason.5` / `0.8.6+mineru.14`)
- **Targets (10 independent end-to-end `parse(..., tier="hybrid")` runs each, zero result cache):** `scifig` (`4-6`, `txt`), `book_stebbins` (`1-3`, `mixed`), `book_glymour1987` (`1-2`, `ocr`).
- **Colab T4 `vllm` FP16 (`mineru-t4-repeat10b`, `0.20 CU`):** **`30/30 PASS`** — byte-identical `default.md`, `full.md`, canonical `middle.json`, and `assets.json` on all 3 PDFs (`10/10` each).
- **Local Win11 760M DML (`mineru-llama-cpp` Vulkan):** `book_stebbins` **`10/10 PASS`** and `book_glymour1987` **`10/10 PASS`** (both byte-identical cross-provider matches with Colab T4); `scifig` **`8/10 vs 2/10`** (`assets.json` 10/10), with runs `r04` and `r09` flipping only `\big (`/`\big)` ↔ `\bigl (`/`\bigr)` inside display Eq. (1). First differing stage is upstream `ggml-vulkan` inference on AMD Radeon 760M (confirmed unaffected by `GGML_VK_SERIALIZE_SUBMISSIONS=1`).
- **Release decision (Option A, user-approved):** Accept Colab T4 `vllm` FP16 `30/30` as the deterministic release gate for `DocVortex 0.8.6+mineru.14` / `MinerU 4.4.3+jason.5`, and document the AMD 760M `ggml-vulkan` single-token tie-margin jitter as a known local backend limitation. `W7-4` (`pdfium.rs` truncated-ligature recovery) is deferred to the next release.

