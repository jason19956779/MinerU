# Selective math recovery for Hybrid PDFs

Proposed 2026-12-16. Scope is the production Hybrid tier. No inference or output behavior changes in this proposal.

## Production baseline

The local run used MinerU at 2ee33117 and the editable DocVortex checkout at 6f39f5c, both with working-tree changes. The DocVortex distribution reports 0.8.6+mineru.9. That version alone does not identify the Hybrid sources. Capture both revisions, local changes, model files and input digest for subsequent comparisons.

The parser now routes Hybrid through `mineru/backend/analysis/pdf/hybrid_candidate.py`. After page assembly, DocVortex projects roles and reading order, proposes paragraph links and calls MinerU's SaT resolver. The resolver can veto existing joins as well as rescue missing ones. A change in boundary text can change link decisions even when all boxes are identical. Keep the linker fixed during the OCR experiment.

The Hybrid APIs are now published through `docvortex.postprocess.hybrid`, pinned at `docvortex==0.8.6+mineru.10` (`e0e2530`), with reconciled tier contract tests and strict offline SaT verification (`require_sat_files()` raises `FileNotFoundError` rather than downloading on first use; prepare local SHA-256-verified assets via `mineru-kit models download --tier hybrid --source huggingface`).

## Reproduction and acceptance examples

Run the production `mineru.parser.parse` on PaperOrchestrator, source digest prefix `349409e`, with `tier="hybrid"`, image interpretation off, automatic mode on pages 2–9 and forced OCR on pages 4, 7–9. The original PDF crops were checked visually. Block indices below are zero-based within the automatic result. Locate examples by page and surrounding text across new scans.

| Page | Block | Native defect | Visible math and forced OCR |
| --- | --- | --- | --- |
| 4 | 13 | U+0003 before “denotes the set” | Θ |
| 7 | 18, 19 | U+0006 in prose about the LaTeX body | Λ twice |
| 8 | 3 | U+0007 immediately followed by an equals sign | ≠ once |
| 9 | 2, 4 | U+0006 inside Match and Complete | Λ twice |

All six were recovered by forced OCR. It also changed the calligraphic T on page 4 into plain T. The page 8 operator is drawn with overlapping characters 145 and 146. Replacing only character 145 with ≠ would leave an extra equals sign. Page 5 has raw mapping errors but no residual example in body text. Existing formula recognition already covers many suspect glyphs. Raw error counts alone cannot decide which pages need OCR.

Preserve links from page 2 to 3 at “Radford et al. / 2019)”, page 4 to 5 at “(2) / Shared Context”, and page 5 to 7 at “approximately / 1.5×”. Keep the figure on page 6 and the table on page 7. Compare link endpoints using the original page and block identities, including false joins on unrelated paragraphs. Run link comparisons on identical page ranges.

## Implementation sequence

1. **Record candidates without editing text.** Preserve the requested mode before `pipeline._prepare_analysis` resolves it. Start with automatic Hybrid scans classified as native text. Keep explicit TXT, forced OCR and other tiers unchanged. Use page snapshots, mapping error indices, character boxes and span ownership in `text/native.py` and `text/content.py`. Cover both accelerated and Python assignment paths. Collect only invalid characters surviving in body text. Exclude valid whitespace, the PDFium U+0002 hyphen placeholder, hidden glyphs, existing recognized math, images, tables, captions, notes and code. Treat private-use glyphs and font names as supporting evidence. Keep existing general OCR fallback thresholds.

2. **Localize the damaged expression.** Retain immutable source indices, tight boxes, owning line and surrounding reliable text before span assembly discards character information. Match a unique occurrence within that line. Group overlapping components of the same operator and preserve adjacent characters, scripts and punctuation. Reject ambiguous alignments. Use native PDF coordinates and a bounded render of the affected line or expression. Reuse the page raster when adequate. Never infer a global control-character substitution from this paper.

3. **Benchmark recovery routes.** Compare original output, a local expression crop, a contextual line crop and the already measured full-page OCR control. Reuse the formula recognizer and Hybrid equation prompt with image interpretation disabled. Batch only suspect crops and retain source identities. Schedule model inference outside the existing local-model critical section in `_process_single_hybrid_page`. One option is to collect candidates during native fill, return pending repairs from the locked stage, and apply validated changes before TXT caption segmentation and model normalization. Keep PDF handles within their owner and close temporary crops on every exit.

4. **Apply a verified replacement.** Require stable surrounding text, one unambiguous target, valid math syntax and corroboration from independent recognition or an already verified matching glyph in this document. Reject extra prose, repeated tokens and conflicting readings. Preserve unaffected text, styling, line geometry and block indices. Reconcile with native script evidence so a later pass cannot overwrite the repair. On uncertainty preserve the original and record the unresolved location. Propagate model and infrastructure failures. Run DocVortex projection and SaT once on the reconciled document.

5. **Evaluate page escalation separately.** Only consider page OCR for widespread unresolved errors after measuring region recovery. Limit retries to the affected page. Prefer OCR as a source of aligned replacements. A full page swap changes reading order, table ownership and evidence for paragraph links. Require independent layout and transcription checks before enabling swaps. Do not add a mixed mode or extra fields to the strict MinerU metadata contract. Keep the resolved base mode and put repair provenance in a separately versioned diagnostic report with original page numbers.

## Rollout checks

- Pass the six positive examples with no duplicate equals sign and preserve the calligraphic T. Confirm that valid Greek symbols, private-use icons, multilingual prose and code stay unchanged. A clean page must make zero additional recognition calls.
- Compare identical runs with recovery disabled and enabled. Review changed text, formula spans, table contents, caption links, original image hashes, page order and all paragraph links. Include cropped ranges, disjoint pages, rotated text, superscripts, and documents with unreadable mappings but no visible glyph.
- Exercise synchronous and asynchronous parsing, managed WebUI and API, forced modes, timeout, cancellation, unavailable models and cleanup. Report attempted, accepted, rejected and unresolved repairs, added calls, latency and memory. Keep diagnostic content local.
- Use a held-out set split by paper and font family. Measure false modifications per clean page, repair precision and recall, and link precision and recall. Review regressions before enabling automatic recovery. The PaperOrchestrator examples establish feasibility only.

Local review artifacts are under `experiment/math-review-*`. The two scans have different page ranges and cannot serve as a speed comparison.

## Offline recognition experiment

Run from the repository root with a matching source PDF and saved Hybrid native MiddleJson. Use a fresh output directory for each run. Add `--preview` to inspect candidates and crops without loading recognition models.

```powershell
.venv/Scripts/python.exe -B -m tools.compare_math_recovery $pdf experiment/math-review-hybrid.json experiment/math-replay-200 --scale 2.77777777777778
```

The replay aligns surviving corrupt text to PDF characters using the block box, mapping errors and nearby text. It cannot distinguish explicit TXT from automatic native extraction in saved metadata. Production routing will need the original request. The tool writes only diagnostics and crops. It does not change parser or WebUI output.

PaperOrchestrator pages 2–9 yielded six localized targets on four pages. Counts below measure correct target symbols out of six. Scales 4 and 6 produced 288 and 319 effective DPI respectively after rounding and the page-size limit.

| Recognition method | 200 DPI | 288 DPI | 319 DPI |
| --- | ---: | ---: | ---: |
| Formula recognizer on glyph | 6 | 6 | 6 |
| PP-OCR on glyph | 6 | 6 | 5 |
| VLM text on glyph | 6 | 6 | 5 |
| VLM equation on glyph | 5 | 5 | 5 |
| Formula result confirmed by PP-OCR line context | 6 | 6 | 6 |

The equation prompt consistently read Θ as Ⓗ. Whole-line recognition sometimes changed nearby text, including the calligraphic T. For the first integration trial, use the 200 DPI glyph formula result only when the corresponding symbol appears uniquely with matching native context in PP-OCR's line. Keep the surrounding source text. Abstain on ambiguous alignment or disagreement.

An in-memory replay at each scale replaced the six source ranges, including both components of ≠. It preserved the calligraphic T and all ten stored continuation flags, including the three cross-page cases. Reversing only the six edits restored the original parsed JSON exactly. This checks edit scope. Paragraph inference still needs a fresh run after integration.

SciFig (22 pages) and Reimagining (18 pages) yielded zero candidates in preview. The six positives cover only three distinct symbols in one paper. Repeated renders test sensitivity to scale and provide no additional independent samples. False-repair rates and recall on other fonts remain unknown.
