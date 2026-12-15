# Academic PDF reconstruction with filtered document views

**Status** · Proposed · 14 December 2026
**Owners** · MinerU inference and product integration, DocVortex deterministic reconstruction
**Basis** · [Architecture audit and paired replay](academic-pdf-audit.md) · [Current protocol](../next/middle-json/README.md)

## Decision and success criteria

Build an internal physical representation of the selected PDF pages. Use filtered views of that representation to infer relationships. Derive a logical article tree from accepted relationships. Project the result into the existing page-based output. Preserve the source of each decision so an incorrect merge can be traced back to its detector, role assignment, predecessor choice or rendering step.

The first deliverable is a shadow comparison of body continuity and caption ownership. Production continues to use the pinned pipeline during this comparison. A public Hybrid tier, new protocol version, learned classifier and persistent graph database are outside this proposal. Each would require evidence that the simpler integration is insufficient.

Acceptance requires fewer incorrect joins and missed joins on held-out papers, preservation of source content and original geometry, and bounded resource use. Measure false suppression separately. A gain in paragraph recall cannot compensate for deleting body text.

## 1. Architecture

```mermaid
flowchart TD
    A[Selected PDF pages and source map] --> B[Materialize page evidence]
    B --> C[Physical regions and role candidates]
    C --> D[Local segmentation and extraction plan]
    D --> E[Extract content and retain compact observations]
    E --> F[Document profiles and ownership decisions]
    F --> G[Body reading order]
    F --> H[Caption, note and table sequences]
    G --> I[Resolve and validate relationships]
    H --> I
    I --> J[Logical article tree and references]
    J --> K[Project to MiddleJson and validate]
    K --> L[Render and verify source mapping]
    I -->|Bounded request for missing evidence| M[MinerU region reanalysis]
    M --> E
```

**Two decision points.** While a window is live, use row geometry, label positions and local layout to prevent irreversible extraction errors. After all requested windows finish, use compact observations to infer recurring roles and link across windows. The second pass can request a bounded new crop if permitted. A document profile learned late cannot retroactively correct an interleaved string without access to earlier evidence.

**Physical tree.** A document owns pages, each page owns observed regions, and regions reference source lines, glyph ranges or raster crops. Overlap is legal. A detector's proposed grouping is evidence. It does not force a unique parent for every overlapping observation.

**Logical tree.** An article owns sections and ordered semantic nodes such as paragraphs, lists, equations, figures, tables and notes. A paragraph can reference many physical fragments in reading order. A figure can own panels and caption fragments. Use a flat ordered root for unresolved section hierarchy. This tree is the AST-like part of the design.

**Additional edges.** A citation, note marker or in-text figure mention can refer to a node elsewhere. Store those references separately from tree ownership. Only containment, reading order and continuation require acyclic traversal. A reference cycle must never cause recursive rendering.

## 2. Internal data contract

The names below describe proposed immutable records. They are internal to a reconstruction run. Keep the [existing MiddleJson envelope](../next/middle-json/envelope.md) and the [MinerU metadata contract](../../mineru/integrations/docvortex.py) as the serialization boundary.

| Record | Minimum fields | Lifetime and invariant |
|---|---|---|
| Document scope | Source digest, pagination-plan identity, ordered original page indices, completeness, unavailable pages, resolved parse mode, processing revision | One request. Preserve mapping to the original source even after page slicing or derived pagination. |
| Observation | Source ID, page, provider and revision, original ordinal, region, rotation transform, source membership, measured or inferred geometry, optional provider score | Immutable. Provider scores retain their own units. Absent evidence is explicit. |
| Region | Region ID, source IDs, ordered line references, normalized box, candidate roles, extraction variants, lineage | A split records parent and ordered children. A union records all inputs. Never overwrite an original region to represent its replacement. |
| Profile | Scope and supporting pages, page dimensions, lanes, body typography distributions, caption patterns, running furniture, uncertainty | Computed from selected pages only. Each signal has a sample count and can be unavailable. |
| Decision | Subject, alternatives, selected role or edge, supporting and opposing observations, status, policy revision, reason, attempt number | A rejected or unresolved candidate remains inspectable. Commit a coherent revision atomically. |
| Logical node | Node ID, type, ordered physical members, child nodes, reference edges | Each emitted text fragment has one primary owner. Multiple references are allowed. |
| Projection map | Region ID to final page, block index and optional child path, plus reason for any omitted alternative | Rebuilt after grouping and indexing. Every displayed fragment must resolve to the intended physical source. |

Assign observation IDs from document scope, original page, provider revision and stable source ordinal. Include a canonical geometry and content fingerprint to detect stale reuse. Derive replacement IDs from ordered input IDs, operation and split ordinal. Use deterministic source ordering before assigning ordinals. Never use a transient object address or a mutable output index as identity. For cross-model evaluation, match predictions to annotations by geometry and text alignment, since provider IDs differ.

Use the displayed, rotation-corrected page as the common coordinate frame. Record the transform from PDF points or crop pixels, including offset, scale and rotation. Compare using unrounded geometry. Normalize to page units for interchange. Keep glyph geometry in the evidence layer and natural-language inline spans free of font and position fields.

### Relationship semantics

| Edge | Direction | Constraint |
|---|---|---|
| `continues_from` | Later fragment → earlier fragment | Compatible role and flow, one predecessor and one successor at most. Source order must advance. |
| `reading_next` | Earlier member → later member | Ordered within one view. Adjacency alone never joins paragraphs. |
| `caption_of` | Caption chain → visual or panel group | One accepted owner per chain. A panel group may cover multiple physical visual blocks. |
| `panel_of` | Panel → composite figure | One parent in the logical tree. Preserve all source crops. |
| `note_ref` | Marker → note | Resolve marker scope and numbering. A note can have several references. Independent of note continuation. |
| `refers_to` | Mention → target | Keep unresolved when the target is outside the selected pages or ambiguous. |
| `contained_in` | Logical child → logical parent | Single parent, no cycles. Do not invent a heading to satisfy a missing level. |

Example from SciFig, using illustrative IDs and human page numbers:

```text
Physical     p14.right.last                     p15.left.first
Text         “… GPT-5.2, and”                   “Qwen3-VL answer questions …”
Body order   p14.right.last  ──reading_next──▶  p15.left.first
Decision     p15.left.first ──continues_from──▶ p14.right.last
Logical      Paragraph P = [p14.right.last, p15.left.first]
Projection   page_idx 14, block 4 has continues_prev = true
Trace        [(page_idx 13, block 5), (page_idx 14, block 4)]
```

The example assumes those output indices still identify the observed blocks. Resolve them from the projection map every time.

## 3. Classification and filtered views

### Build profiles without circular assumptions

1. Bootstrap body lanes from long, repeated text lines with trustworthy geometry. Exclude high-confidence table interiors, large visuals and marginal decorations from the initial estimate. Keep every observation.
2. Estimate robust distributions of left and right edges, line height, spacing and available font sizes per lane. Detect full-width bands that interrupt columns. A spanning figure can end one band and start another.
3. Group comparable pages by dimensions, recurring lane structure and typography. Permit distinct first-page, recto/verso, appendix, landscape and reference profiles. Use local evidence when a group is too small or signals conflict.
4. Compare candidate roles with their own context. A recurring short title alone is insufficient to hide it. Require supporting position, repetition, body separation and role evidence. Distinguish affiliation, running footer and scholarly footnote.
5. Freeze the profile for a decision pass. Recompute only affected profiles after new material evidence arrives. Record membership changes to expose self-reinforcing classifications.

**Confirmed** roles have sufficient independent support for the proposed action. **Probable** roles have a preferred interpretation with a material alternative. **Unresolved** roles lack adequate evidence or have conflicting sources. Confirmation is action-specific. Evidence sufficient to search for a parent may still be too weak to suppress text. Start with explicit rules and reason codes. Calibrate probabilities only on annotated validation data.

### Views are selections with context

Each view returns ordered candidate IDs, skipped IDs and reasons, structural barriers, context references, and unresolved alternatives. Views share one evidence store. Exclusion from a particular search never deletes the content.

| View | Active members | Context and barriers |
|---|---|---|
| Body | Body fragments and accepted list-tail continuations | Skip confirmed furniture, notes and owned visual groups. Retain headings, uncertain text and page gaps as boundaries. Keep equations, lists and code as structural events. |
| Figure | Visual bodies, panels, caption pieces, visual notes | Include spatial neighbors, label sequence and nearby references. A second numbered label challenges a proposed join. |
| Table | Grid, cells, caption, side legend, notes, continuation candidates | Compare column structure, repeated headers, adjacent titles and separators. Protect cell text from body assignment. |
| Footnote | Note fragments and candidate markers | Match page-local markers and typography. A new marker or missing intervening page prevents continuation. |
| Mathematics | Inline spans, displayed equations, numbers | Retain their sentence and baseline context. Keep an equation in the logical flow when it interrupts prose. |
| Furniture | Repeated margin candidates and page numbers | Compare comparable page classes. Protect anchored headings and unique body text. |
| References | Bibliography entries, citations and identifiers | Respect section boundaries, hanging indents and new-entry markers. |

For a probable side caption, evaluate two local alternatives. In the first it owns a table relationship and is transparent to body search. In the second it remains an independent text block. Compare explicit table labels, matching vertical extent, typography and the surrounding text boundary. A fluent body join alone cannot justify moving prose into a caption. If the ambiguity persists, keep the text visible and withhold any join that depends on hiding it.

Logical filtering is the default. Visual masking is an experiment for specific recognition tasks. Compare an original crop, a padded crop with limited context and a masked crop on the same regions. Preserve the original raster, coordinates, labels and formula context. A mask must never become the exported figure asset.

## 4. Resolution and extraction policy

### Prevent loss during extraction

- For digitally generated pages, validate native text through coverage, character plausibility, alignment and duplicate-layer checks. Preserve ligature, Unicode and script provenance. For scans or unusable text layers, use detected lines and recognition results. Missing native typography contributes no negative evidence.
- Before assigning a spanning caption, test for two distinct numbered labels, support from neighboring visuals, and a clear glyph corridor. Try the actual visual gutter even when it differs from the body gutter. Reject a cut through glyphs. Compare line membership before and after. With only a raster, request separate crops if evidence warrants it.
- For diagrams, compare the whole visual with a candidate panel group. Keep the original image, panel sources and generated interpretation distinct. Reject a generated graph that adds unsupported edges or loses labels. Preserve the image if interpretation is uncertain.
- Compare embedded symbols, a specialized recognizer and VLM recognition separately for inline and display mathematics. Check symbol identity, superscripts, signs, equation numbers and structural equivalence. Valid LaTeX can still express the wrong formula.
- Compare native table recovery and model output on the same table boundaries. Check cell occupancy, spans, repeated headings, units and numeric fidelity before selecting a result.

### Decide paragraph links

1. Establish reading order within each lane and band. Enumerate the nearest eligible predecessor in each plausible flow. Keep a record of skipped items. Require known consecutive pages or a complete run of verified body-free figure pages.
2. Reject incompatible roles, explicit competing links, anchored starts, headings, absent pages and uncertain intervening body content. Preserve the existing special handling for tagged structure, reference entries and list tails.
3. Require compatible line direction, widths, leading alignment and a sufficiently full preceding line. A synthetic line box supplies weaker evidence. Test indentation in the local lane.
4. Compare the join with the independent-paragraph alternative. Supporting evidence includes split words with an intact spelling, an open citation, an incomplete grammatical construction and compatible typography. Opposing evidence includes a new numbered item, a role change or an indented start. A trailing word such as “and” alone cannot override a barrier.
5. Commit only a unique, supported choice. On ties, preserve both visible fragments. Validate single-successor and ordered-chain constraints before rendering. Evaluate linguistic inference only for unresolved pairs and measure incremental value over the existing rules.

An independent display equation may connect the surrounding prose semantically. Preserve the ordered sequence of prose, equation and prose. Do not flatten through it when that would move the equation after both fragments.

## 5. Integration and runtime contract

| Responsibility | DocVortex | MinerU |
|---|---|---|
| Evidence | Public, materialized PDF primitives and deterministic geometry operations | Capture local and VLM candidates before normalization, parse-mode provenance, model versions and crop transforms |
| Decisions | Profiles, role alternatives, filtered views, relationship resolution, validation and projection | Choose permitted providers, run inference, enforce budgets and record outcomes |
| Outputs | Build valid MiddleJson independently and maintain shared rendering and export | Optional augmentation, Content List, CLI, Gradio, server, Doclib and experiment orchestration |

Proposed public operations are conceptual signatures for a future DocVortex release. Keep implementation details private to that repository.

```text
plan_regions(page_evidence, candidates, policy) -> RegionPlan
reconstruct(scope, observations, policy) -> Reconstruction
validate(reconstruction) -> Findings
project(reconstruction, model_json) -> MiddleJson + SourceMap
```

DocVortex can return a missing-evidence request with source IDs, region, reason, required evidence and affected decisions. MinerU maps it to an available provider. DocVortex never imports MinerU or owns a model callback. Use a paired release and compatibility manifest when a new public operation is adopted.

### Bounded execution

- Capture compact summaries during window preparation and native assignment. Retain glyph ranges, line metrics, provenance and asset references where useful. Release PDF handles, native owners and PIL images on success, cancellation and failure. Avoid retaining a second raster copy of the document.
- Aggregate page summaries over the request after window completion. Cross-window results should be invariant to window size and async completion order. A partial request uses only selected pages. Missing or broken pages block speculative links.
- For targeted retries, reopen the exact source using its digest and pagination plan, or reuse a materialized crop. Verify transforms. Deduplicate by source, region, task, provider and policy revision. Use the existing model scheduler and PDF runtime locks.
- Initial experimental budget is one additional attempt per disputed region, with a per-document cap on requests, elapsed time and memory set before each run. Disable retries in the first shadow comparison. Stop on exhaustion or repeated evidence. An unavailable source leaves the original candidate and an unresolved finding.
- Accept a replacement only if it corrects the triggering inconsistency, passes all hard constraints and preserves unrelated content. Recompute affected owners, neighboring edges and source paths together. Never publish a partial replacement. Propagate cancellation and required-stage failures. Report optional retry failures separately.

### Projection and compatibility

Keep ModelJson and MiddleJson 2.0 compatible. Store experimental evidence in a private run artifact with its own revision. Keep `PageInfo` limited to `page_idx` and `blocks`, and `extensions.mineru` limited to actual tier and resolved parse mode.

- Translate accepted body links into `continues_prev` only if the existing planner resolves the intended predecessor. Map compatible explicit fragments to `continues_from` after all child indices are final. Emit one representation per continuation.
- If an internal grouping cannot be represented safely, preserve separate physical content and record the limitation. Never introduce a fictitious bounding box to encode a composite owner.
- Validate default Markdown, Gradio HTML source references, Structured Content, Content List V1/V2, FULL mode and original-layout PDF independently. Reflow may join fragments while physical outputs retain source geometry. Round-trip the result after closing the PDF.
- In shadow mode, isolate caches. Before promotion include processing revision, resolved options, model identity and source/selection identity in result compatibility decisions. Verify old cache reads, selection and compaction. Recheck implicit predecessors and trim dangling explicit links across subsets or incompatible batches. Keep legacy conversion at the existing Doclib boundary.

## 6. Evaluation and release gates

### First experiments with available papers

| Experiment | Fixed inputs | Intervention | Primary checks |
|---|---|---|---|
| A. Body view | Same saved page blocks, same paragraph predicate | Current traversal versus explicit skips and barriers with a decision trace | Wrong and missed links, suppressed text, source identity |
| B. Ownership | Same regions and text | Current assignment versus competing side-caption or body interpretations | Correct parent, false capture of prose, downstream paragraph effects |
| C. Segmentation | Same original page, native layer and detector boxes | Current assignment versus alternative gutter candidates | Both caption texts, glyph conservation and correct parents |
| D. Visual interpretation | Same model, page, image settings and recognition budget | Local versus VLM regions, image analysis off/on where supported | Crop coverage, labels, directed edges, unsupported additions and time |
| E. Recognition | Identical labeled regions | Native, OCR, formula recognizer or VLM where applicable | Text, math and table accuracy by region class |
| F. Integrated candidate | Same pages and options | Standard, Advanced and experimental composition, each TXT and forced OCR where meaningful | End-to-end quality, failures, latency and peak memory |

Run A first. Record every changed predecessor and all skipped IDs, including cases where both methods agree. A view that only reproduces existing skips is a compatibility result. Require a measurable benefit before replacing the current traversal. For D, verify that image-analysis requests actually execute on the supplied region type. Mark unsupported combinations explicitly. Test Auto separately for routing accuracy.

| Regression seed | Required positive and negative checks |
|---|---|
| DOC-25 and Relief, pp.1–2 | Keep marginal notes out of body links. Distinguish author credit, scholarly footnote and genuine short final paragraph. Verify default visibility by role. |
| Reimagining | Detect recurring running heads, allow verified figure-page bridges and preserve individual panel boxes. Reject a bridge across an omitted page or a real section title. |
| PaperOrchestrator, pp.6, 13, 15 | Preserve both physical caption boxes and one logical legend. Keep the percentage in the continuing body paragraph. Reject an independent right-column paragraph. |
| SciFig, pp.1–2, 5–7, 14–15 | Check citation and name wraps, two separate captions under unequal visuals, Table 4 ownership, and the versioned-name continuation. Protect an independent heading and a genuine single caption spanning two panels. |

### Reproducing the first shadow comparison

Run the [fixture check](../../tools/check_academic_pdf_views.py) from the MinerU root with the paired environment and the sibling DocVortex checkout containing `tools/replay_pdf_views.py` and `tools/replay_pdf_roles.py`. The command requires the eight local page arrays listed in the check. It prints the path of a new private JSON trace under `experiment/`.

```powershell
.venv/Scripts/python.exe tools/check_academic_pdf_views.py
```

The DocVortex tool takes the raw page array immediately before layout repair. For the older Reimagining capture the equivalent snapshot was taken at paragraph traversal before these repairs existed. Finalized MiddleJson lacks the required lines. For additional captures, run the module `tools.replay_pdf_roles` with the sibling repository on the Python search path, one or more input paths and `--output` pointing at a new file. Its addresses use zero-based page index, block index and optional child position within that run. The source digest identifies the capture file. It does not establish identity across model runs.

Experiment A holds layout repair and paragraph scoring fixed. The filtered traversal omits margin material and visual groups, treats code as a barrier and protects anchored starts. Compare `changed_candidates` separately from `changed_links`. A different predecessor may still fail the paragraph predicate. The fixture check flags any link differences for review.

The initial B probe restores one text block at a time to body search after layout repair moved it into a caption. The visual remains opaque to that search. Compare `ownership_trials` with both original and repaired geometry. This isolates the cost of each assignment. It cannot discover captions missed by both methods or establish the correct parent without independent annotations. Neither probe renders the hypothetical view or changes the production parser.

### Independent ownership experiment

Revision 2 adds a `roles` branch before paragraph traversal. It compares nearby table and figure owners for each top-level text block. The installed layout repair runs separately as the control. Both branches share running-head and crop cleanup, panel-label handling and the linker for existing visual captions. The experimental branch tests numbered side legends, misclassified visual notes and adjacent free caption columns. It retains independent text when evidence is insufficient and blocks traversal through competing accepted owners.

The profile estimates line spacing from repeated multiline text across at least three sampled pages. Normalized line spacing and bold spans provide limited typography evidence. They cannot establish font identity. A free right column requires closer spacing than the estimated body spacing. A pair of free columns also requires a bold numbered lead, compatible spacing and an unfinished phrase. The search examines up to five preceding blocks and the next block. Intervening text can be passed over for ownership only when fully inside a materialized visual. Its content remains separate. A second numbered label within an existing caption produces a segmentation warning without splitting the extracted string.

Inspect `roles.decisions` for candidate owners and rejection reasons, `roles.chains` for ordered source boxes, and `roles.inventory` for the projected child addresses. Compare `roles.changed_links` and `roles.changes` separately. The latter tracks top-level text moved to a caption. A valid page tree and unchanged body joins do not establish correct rendering order for overlapping regions.

Treat the English label patterns, spacing thresholds and page-wide profile as development hypotheses. The fixtures informed their design. Test unfamiliar publication templates, mixed typography, single-page selections and genuine right-column body text on held-out examples before considering integration.

### Native caption segmentation experiment

Run the [segmentation check](../../tools/check_academic_pdf_segmentation.py) from the MinerU root. It needs the original SciFig and PaperOrchestrator PDFs, both saved Standard TXT page arrays, the saved SciFig Standard TXT reference ZIP and the sibling DocVortex tool `tools/replay_pdf_segmentation.py`.

```powershell
.venv/Scripts/python.exe -B -m tools.check_academic_pdf_segmentation
```

The runner reads native glyph geometry from the PDFs and restores visual boxes from the saved arrays. The detector's original line spans were unavailable. Both methods receive the same reconstructed caption rows. The baseline calls MinerU's existing splitter. The alternative projects all non-whitespace ink boxes onto the horizontal axis and enumerates clear gaps near the proposed visual boundary. It keeps a safe visual midpoint where possible. Otherwise it tests the center of each gap. A split requires exactly one supported gap, two distinct numbered figure labels and repeated line starts on both sides.

The runner sends the proposed partition through MinerU native text assignment and DocVortex page assembly. It checks both caption texts against the saved reference, verifies the owner types and geometry, and accounts for each selected glyph ID exactly once. The report under `experiment/` includes text and source geometry. Keep it private.

The SciFig page 5 check includes the saved visual boxes and four simulated offsets of the inner visual edges. The PaperOrchestrator page 15 check combines the two fragments of a single caption into a simulated detector region. A second variant aligns the panels with its text columns to test rejection of an unlabeled continuation. These cases test boundary sensitivity. They do not measure detector accuracy or OCR performance.

Evaluate this method as a fallback for native horizontal text when the current midpoint is unsafe. Preserve existing handling for prefilled content, formulas, rotation and missing geometry. The experiment requires multiline English labels with punctuation and cannot cover all formats accepted by the existing splitter. Before integration, replay captured detector spans and test unrelated references, overlapping figures and one-line captions on held-out papers.

### Visual interpretation experiment

The [visual comparison](../../tools/compare_pdf_visuals.py) requires the installed local models. Run from the MinerU root. Replace the PDF and one-based pages for other documents. Each invocation prints a new private run directory. The local PaperOrchestrator annotations are specific to the source digest.

```powershell
$pdf = Get-Item 'PaperOrchestrator*.pdf'
.venv/Scripts/python.exe -B -m tools.compare_pdf_visuals $pdf.FullName --pages 6 12 15 --probe-groups
.venv/Scripts/python.exe -B -m tools.score_pdf_visuals experiment/paperorchestrator/visual-annotations.json experiment/visuals-<run-id>
```

For each page the runner renders once using the Standard TXT preparation path. It obtains local candidate boxes and a second layout from the VLM with visual extraction disabled. The runner then passes each set of visual regions to the same predictor twice with image analysis off and on. This isolates visual recognition from body text and table processing. Standard disables image analysis in production. Enabling it on local regions is experimental. The VLM replay also differs from a complete Advanced parse because it reuses fixed visual regions and excludes other page content from the extraction request.

The synchronous client trace records requested region indices, prompts, raw responses and processed content. It checks the installed client's batch extraction frame and fails when that trace is unavailable. A skipped request, a response with empty content and an absent region are distinct outcomes. With `--probe-groups`, additional branches remove VLM containers while preserving their children, or submit each container as one standalone image. Compare the original group, children and whole crop before deciding whether any additional calls are justified. Preserve all physical assets independently of generated interpretations.

The [scorer](../../tools/score_pdf_visuals.py) accepts a JSON file with `source` set to the PDF SHA-256 digest and `pages` keyed by one-based page number. Supply either `rows` as arrays of strings including units, or `labels` and `edges` as literal strings and directed pairs of Mermaid identifiers. Numeric rows compare as multisets. Label agreement and correct label-value associations are separate measurements. The checks cover simple pipe tables and selected single-edge Mermaid statements. Review unsupported syntax, alternate node IDs, diagram topology, source contradictions and visually estimated values manually. Durations include tracing overhead and fixed run order. They are diagnostic measurements.

### Fixed-region recognition experiment

Use the [recognition runner](../../tools/compare_pdf_recognition.py), [table runner](../../tools/compare_pdf_tables.py) and [scorer](../../tools/score_pdf_recognition.py) from the MinerU root. The commands below use the private development annotations. Each inference run creates a separate directory under `experiment/`. Local models may be fetched on first use.

```powershell
.venv/Scripts/python.exe -B -m tools.compare_pdf_recognition experiment/recognition-regions.json --preview
.venv/Scripts/python.exe -B -m tools.compare_pdf_recognition experiment/recognition-regions.json
.venv/Scripts/python.exe -B -m tools.compare_pdf_recognition experiment/recognition-regions.json --scale 4.166666666666667
$pdf = Get-Item 'PaperOrchestrator*.pdf'
.venv/Scripts/python.exe -B -m tools.compare_pdf_tables $pdf.FullName experiment/table-regions.json
.venv/Scripts/python.exe -B -m tools.score_pdf_recognition experiment/recognition-review.json
```

The recognition input contains a documents array. Each document specifies a unique relative PDF glob in pattern, sha256, a one-based page, reference raster size and regions. Each region is an array of name, kind (text, inline or display), rectangle in reference pixels and reference text. Preview first to check inclusion of scripts and exclusion of adjacent punctuation. Actual rendered dimensions are recorded because the rasterizer can cap the requested scale. The separate table input uses a PDF digest and an array of tables with one-based page, normalized bbox and a rectangular reference grid of strings.

For each region, the native path receives the page-space rectangle corresponding to the rounded crop. OCR runs recognition on the crop without detection. The VLM text call uses the inline recognition path. Math regions also go to the specialist recognizer and a separate VLM equation request. Each provider runs independently. Timing excludes model loading and page rendering. The native span timer also excludes preparation of page geometry. These are component measurements. They cannot estimate full parsing speed.

Score each new run using a new private review file. Point runs at relative results files with their SHA-256 digests. Supply a Boolean verdict per math region in the provider order native, ocr, vlm_text, mfr, vlm_equation. Compare symbols, operators, grouping, indices, degrees, signs, decimal points and punctuation visually. Ignore equivalent spacing and font commands when they preserve meaning. Record ambiguous references in unresolved with a reason. The scorer replays the installed inline validator separately. It does not execute the automatic fallback. Text comparison collapses whitespace and unwraps simple inline multiplication markup. Table scoring requires flat well-formed HTML and checks cell positions, including numeric strings and units. Keep reviewed digests immutable when rerunning.

### Integrated PDF-to-Markdown experiment

Experiment F uses [one Python worker](../../tools/compare_pdf_pipeline.py) per document, method and mode. The [Windows driver](../../tools/run_pdf_pipeline.ps1) selects PaperOrchestrator page 15 and SciFig pages 5–7 and 21. Start in the MinerU root with the sibling DocVortex checkout, including its four replay tools. The driver sets the Python search path for the worker so the sibling supplies the experiment tools and the installed package supplies the document implementation. Use a fresh output directory each time.

```powershell
$run = "experiment/pipeline-$([guid]::NewGuid().ToString('N'))"
& ./tools/run_pdf_pipeline.ps1 $run
.venv/Scripts/python.exe -B -m tools.score_pdf_pipeline $run --output "$run/report.json"
```

The [scorer](../../tools/score_pdf_pipeline.py) requires the local visual annotations and recognition regions from D and E. It checks document digests, package versions and original page indices. For a partial rerun, supply the new directory followed by the old one. The first existing directory wins for each case. An incomplete new run therefore cannot silently fall back to an old one. Review process logs and exit codes separately. The report measures selected regression cases. It does not give an overall accuracy score.

All methods request image analysis, use one-page inference windows and postprocess the selected pages together. Standard disables visual interpretation internally. Advanced selects VLM regions. Both use their usual synchronous window and deterministic document processing paths. The experiment bypasses automatic mode selection, original-layout export, optional LLM augmentation, caches and front ends. It preserves the original indices across the omitted pages. A candidate is identified in its trace and has no product tier.

The candidate uses local layout, Standard's native table and prose handling in TXT, and visual interpretation on individual regions. It sends isolated inline formula detections to the equation prompt in TXT and leaves invalid results to the existing fallback. Forced OCR uses the ordinary region transcript for inline content. Native caption segmentation checks a residual joined caption against the ink corridor and two independent labels, and requires character conservation. In OCR, two labels in one caption trigger a raster gutter check. Two independent crop transcripts must confirm the labels and closely match the corresponding original text before splitting. The original transcript supplies the words. No native glyphs enter the OCR check. This additional OCR rule was developed on the same SciFig fixture and needs independent evaluation.

DocVortex's experimental projection runs the existing layout repair first, then tries the independent ownership rule on unresolved blocks. A filtered body view can veto an incompatible continuation. It cannot create a new predecessor that the renderer would skip. The trace records competing owners, decisions, physical boxes, paragraph candidates and vetoes. The worker saves ModelJson, schema-validated MiddleJson and Markdown for review. No public tier, protocol or rendering change is required to run this experiment.

Compare elapsed time from PDF read through default Markdown, including model initialization, intermediate tracing and model serialization. Sum document times per condition. Take the larger Python process peak working set across the two runs, measured after writing Markdown. Child processes, device memory and system-wide peaks are outside that measurement. Separate cold-process trials can still share filesystem caches. Repeat and randomize the order before drawing throughput conclusions.

Review both caption ownership and paragraph breaks, exact chart rows and retained images, the four known sentence joins, Table 4's parent, the omitted-page boundary, equation tags, two prose phrases and one inline expression. Equation numbering alone cannot validate the math. Inspect the formulas, unmatched chart rows and visual descriptions against the page before promoting a route.

### When the larger database arrives

1. Inventory PDFs locally by digest, page count, acquisition source, language, text-layer condition, layout, discipline and publication family. Record unreadable and unsupported inputs. Keep document content, traces and run outputs private under the [experiment policy](../../experiment/README.md).
2. Cluster duplicate editions and template families before splitting. Assign whole groups to development, validation or locked test partitions. Keep known repair examples as a separate regression suite. Freeze the split manifest before tuning.
3. Annotate a representative subset plus deliberately hard cases. Record source boxes, roles, exact text, ownership, continuation pairs, explicit non-links, reading order, omitted furniture and alternative valid readings. Have a second reviewer adjudicate disagreements on a sample. Report challenge cases separately from representative estimates.
4. Record code commits, wheel digest when available, model revisions, options, page selection, hardware, cache state, failure stage and artifact digests. Compare paired runs on identical inputs. Separate cold startup, warm throughput, p95 latency, retry rate, peak RAM and device memory.
5. Match regions by source geometry and text, allowing legitimate splits and joins. Score logical links after alignment. Count unmatched references and duplicate predictions. Report per-document and pooled metrics with document-level uncertainty intervals, stratified by template and text-layer quality.

| Quality dimension | Measurement |
|---|---|
| Content preservation | Missing and duplicated source units, false suppression of body regions, normalized character and word errors. Track raw numerals and symbols separately. |
| Roles and flow | Per-role precision and recall, correct parent assignment, pairwise reading-order errors, continuation precision and recall by boundary type |
| Math, tables and diagrams | Symbol and structural equivalence, cell and span correctness, numeric fidelity, panel coverage, node and directed-edge precision and recall |
| Trace and stability | Wrong or dangling source references, cyclic relationships, changes across batch/window sizes, cache and sync/async parity |
| Autonomy | Completion and failure rates over all attempted inputs, unresolved decisions, accepted and harmful retries, compute per corrected error |

Unlabeled anomaly counts are triage signals. They cannot establish accuracy. Predeclare acceptable quality deltas, uncertainty bounds and cost ceilings on development and validation data before opening the held-out test set.

### Promotion and rollback

1. **Replay gate.** Account for every region in the named fixtures. Require correct expected links, no known false suppression, valid schema, exact physical traces and deterministic replay. Preserve a human-readable explanation for each changed decision.
2. **Shadow gate.** Validate complete and partial documents, damaged text layers, contradictory tags, scans, mixed layouts, cache assembly, cancellation and budget exhaustion. Keep candidate artifacts separate from production outputs.
3. **Quality gate.** Require improvement on the declared primary metric with no unacceptable regression in other strata, false suppression or cost. If evidence is inconclusive, retain the baseline for that task.
4. **Integration gate.** Verify paired packages in a clean environment, CLI and Gradio downloads, SDK/server paths, Doclib cold and warm caches and all affected renderers. Promote independently reversible components. Roll back to the previous pinned pair and cache revision if a release gate fails.

The first review should decide whether explicit filtered views improve ambiguous ownership enough to warrant deeper integration. A later decision can address how to expose the measured policy to users. The larger corpus determines which extraction methods earn a default role.
