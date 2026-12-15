# Academic PDF reconstruction architecture audit

**Scope** · MinerU and DocVortex personal forks · 14 December 2026 · Engineering review

The earliest useful intervention depends on what went wrong. A caption assigned to the body stream can be repaired during grouping. Two captions already interleaved into a single string need positioned characters or another extraction pass. A sentence interrupted by a page break needs a decision about continuity even when every region was classified correctly.

**Recommendation.** Preserve a compact record of regions and evidence before text assignment, then resolve relationships over filtered views before finalizing MiddleJson. Evaluate each change independently. The first experiment can run on saved blocks, with a second experiment using the source PDF for segmentation. See the [proposed design and evaluation plan](academic-pdf-reconstruction.md).

## Audited baseline

| Component | Evidence |
|---|---|
| MinerU | Commit `2ee331173f4a51ab60ac27fc28a42ff1ef1bc8f0`, release pair 4.4.3+jason.1. [Manifest](../../downstream/compatibility.toml) and [dependency pin](../../pyproject.toml) |
| DocVortex | Installed `0.8.6+mineru.9`, pinned [source e8e0377](https://github.com/jason19956779/DocVortex/tree/e8e03774b78cce5c5b572993fd247daf388f05ac/src/docvortex). Sibling checkout `6f39f5c` had no source diff against the pin. All 494 Python files under its package matched their installed counterparts after newline normalization. |
| Method | Static tracing of both forks and paired replay of seven saved pre-repair inputs from earlier local experiments. Python source comparison does not verify native binary provenance. No fresh model inference, timing comparison or corpus accuracy estimate was performed for this audit. |

DocVortex paths below are relative to the linked source directory. MinerU links are relative to this repository. The [MiddleJson reference](../next/middle-json/README.md) defines the shared protocol. The fork also implements explicit fragment links. The reference on [continuations](../next/middle-json/current-medium.md) describes implicit links but lacks the fork's explicit link rules. Verify both before changing serialization.

## Current execution path

| Stage | What happens today | Architectural consequence |
|---|---|---|
| Entry and selection | Gradio maps Force OCR to OCR, otherwise Auto. The parser prepares selected pages, tracks retained indices and handles broken pages. Auto resolves via PDF classification. [Gradio](../../mineru/kit/gradio/conversion_service.py), [parser](../../mineru/parser/mineru_parser.py), [PDF preparation](../../mineru/backend/analysis/pdf/pipeline.py) | A selected document can have holes. Source adjacency cannot be inferred from array position. A partial parse has less evidence for document profiles. |
| First layout | Both Standard and Advanced render pages in windows and run PP-DocLayoutV2. Standard supplies local blocks to the VLM. Advanced asks the VLM for layout and extraction, then consults local evidence for selected title, note and image repairs. [Window orchestration](../../mineru/backend/analysis/pdf/window.py), [layout](../../mineru/backend/analysis/pdf/layout.py) | Comparing tiers changes more than one variable. Both sync and async paths share preparation and finalization. Place experiments at those shared boundaries. |
| Specialized recognition | Standard prioritizes eligible native TXT tables, checks table orientation and disables VLM image analysis. Advanced passes through the image-analysis setting and uses VLM table extraction. Both TXT paths skip VLM transcription for listed text roles, detect lines, assign embedded characters and recognize inline math separately. OCR mode uses VLM transcription and local line detection for selected roles. [Role sets](../../mineru/backend/analysis/pdf/constants.py), [OCR](../../mineru/backend/analysis/pdf/ocr.py), [formula crops](../../mineru/backend/analysis/pdf/inline_recognition.py) | An OCR detection event alone says nothing about the source of a recognized string. Track origin per region. Enabling image analysis with local boxes is a useful controlled experiment. |
| Assignment and normalization | TXT can split an adjacent caption pair before assigning characters. Window snapshots and images have finite lifetimes. Normalization removes score, angle and merge hints, can discard invalid text and can substitute one block-sized line. [Text assignment](../../mineru/backend/analysis/pdf/text/content.py), [snapshots](../../mineru/backend/analysis/pdf/snapshots.py), [normalization](../../mineru/backend/analysis/pdf/normalization.py) | ModelJson already contains decisions. Replaying it cannot restore every competing region, original score or dropped character. Record measured versus substituted geometry before cleanup. |
| Page assembly | DocVortex deep-copies model pages. Role fallbacks, visual grouping, list construction and index assignment precede document-level processing. Tagged structure has its own handling. [Page assembly](https://github.com/jason19956779/DocVortex/blob/e8e03774b78cce5c5b572993fd247daf388f05ac/src/docvortex/postprocess/page_blocks.py) | A current block index is an output address. Inserting a caption or moving a child can renumber it. Keep evidence identity independent of this address. |
| Cross-block resolution | With geometry, PDF layout repair precedes paragraph linking, table merging and PDF footnote linking. Structure finishing, fragment sanitation, private-field removal and validation follow. [Page pipeline](https://github.com/jason19956779/DocVortex/blob/e8e03774b78cce5c5b572993fd247daf388f05ac/src/docvortex/postprocess/pages.py) | The ordering already implements a partial body view. A mistaken text role can still attract a continuation. A mistaken auxiliary role can hide body text. |
| Product augmentation | DocVortex constructs MiddleJson independently. MinerU optionally applies LLM title leveling and cross-page table cell merging. [Bridge](../../mineru/backend/postprocess/document.py), [features](../../mineru/backend/postprocess/llm_aided.py) | These options are separate from page VLM inference. Hold them fixed during evaluation. |
| Presentation and reuse | DocVortex builds a logical render plan with source mappings. MinerU Content List has its own explicit-link resolver. Gradio renders source-aware HTML. Doclib selects and compacts stored batches. [Content List](../../mineru/render/_internal/content_list/common.py), [Gradio](../../mineru/kit/gradio/artifacts.py), [cache selection](../../mineru/doclib/core/parse_artifacts.py), [compaction](../../mineru/doclib/background/compaction.py) | A correct Markdown string alone cannot prove correct ownership, source boxes, or behavior after selecting a subset. |

## Existing foundations worth reusing

| Capability | Current implementation | Limit or integration point |
|---|---|---|
| Positioned characters, lines, styles, links, scripts and vectors | DocVortex [public PDF analyzers](https://github.com/jason19956779/DocVortex/blob/e8e03774b78cce5c5b572993fd247daf388f05ac/src/docvortex/analyzers/pdf.py) expose materialized evidence, optional lines, table recovery and layout assessment | Availability varies by page and options. Compute compact summaries while evidence is live. A damaged text layer can look populated. |
| Native layout diagnostics | DocVortex `analyzers/native/pdf/layout_diagnostics.py` and `layout_risk.py` track glyph membership and assess spatial conflicts. MinerU [Flash TXT fallback](../../mineru/backend/analysis/pdf/flash_layout.py) compares local candidates with native output and checks coverage. | Reuse the assessment pattern. Scores designed for native pages need validation on VLM and OCR output. |
| Profiles and tags | DocVortex `analyzers/native/pdf/title_analysis/{body_profile,document_profile}.py` infer body and title characteristics. `document/pdf/structure.py` reads tagged structure and `postprocess/pdf_structure.py` projects it. | Expose reusable summaries through DocVortex public interfaces. Respect tagged ownership and ordering. Native-only internals are unsuitable as MinerU imports. |
| Role-specific traversal | [Paragraph resolver](https://github.com/jason19956779/DocVortex/blob/e8e03774b78cce5c5b572993fd247daf388f05ac/src/docvortex/postprocess/paragraphs.py) skips visuals, code and transparent roles. Titles and equations stop ordinary predecessor search. Lists have special tail handling. A gap can be crossed only through known figure pages. | Transparency admits a candidate but supplies no proof of continuation. Current uppercase exceptions depend on specific textual patterns. |
| Caption and footnote resolution | `postprocess/pdf_figures.py` handles running heads, duplicate crops, panel labels, side captions and split legends. `pdf_footnotes.py` compares the last and first notes on adjacent pages. | Classification, block removal and linking currently share mutable lists. The original alternatives disappear. Cross-page note continuity is distinct from mapping a note marker to a note. |
| Logical projections | [Schema](https://github.com/jason19956779/DocVortex/blob/e8e03774b78cce5c5b572993fd247daf388f05ac/src/docvortex/schema.py) validates explicit targets. [Render planner](https://github.com/jason19956779/DocVortex/blob/e8e03774b78cce5c5b572993fd247daf388f05ac/src/docvortex/render/_internal/common/planner.py) joins logical content while retaining source references. | The planner is an output projection. Reconstructing missing physical evidence there is too late. Check implicit predecessor identity after filtering and cache assembly as well as explicit links. |

## Paired replay

I loaded the saved JSON arrays captured on entry to `repair_pdf_layout` in the private PaperOrchestrator experiment directory. For each input I deep-copied the pages twice. The control passed an empty figure-page set to `merge_para_text_blocks`. The treatment first ran `repair_pdf_layout` and passed its returned set. Both then ran `link_page_footnotes`. An empty set keeps PDF-specific continuation checks active in the control. Results below use human page numbers and original zero-based block indices.

| Saved input | Control | With current layout repair |
|---|---|---|
| PaperOrchestrator p.15, Standard TXT and OCR | Body continuation selected block 6, the right caption fragment | Block 6 became a linked caption. Block 7, beginning with the percentage, continued the body. |
| PaperOrchestrator p.15, Advanced TXT | Block 5 already continued the body. Caption fragments were separate. | Body choice held. The right caption pointed to child 1 of block 2. |
| PaperOrchestrator p.13, same three inputs | No explicit caption continuation | Caption tail linked to child 1 in all three. |
| PaperOrchestrator p.6, Standard and Advanced TXT | Two independent caption children | Child with index 5 linked to child position 1 of image block 3. |
| SciFig p.7, Standard TXT | Text block 8 lacked a continuation | Block 7 became a table caption. Block 8 continued the word split across columns. |
| SciFig p.5, older Standard TXT capture | One caption already contained interleaved columns | Still one caption. The later native character split is upstream of both replay branches. |
| SciFig p.15, Standard TXT | Block 4 continued across the page | Same result. Both branches used the installed versioned-name rule. |

The two SciFig inputs cover different ranges. These seven inputs represent two papers. They isolate the effect of a group of repairs on selected cases. They cannot establish publisher-wide accuracy, model superiority or the effectiveness of pixel masking. Earlier DOC-25, Relief and Reimagining observations are regression leads for the next experiment.

## Priorities and ownership

1. **Protect source content.** Preserve evidence before destructive assignment. Account for a region every time a role changes, a crop disappears or a split moves characters. A false footer can silently remove prose from default Markdown.
2. **Resolve ownership before body continuity.** Give ambiguous roles an explicit state. A body traversal must retain barriers and page-gap information even when it skips confirmed non-body content.
3. **Make the output traceable.** Resolve stable identities to final block paths once. Exercise partial-page selection, implicit links and mixed cache batches. The existing same-batch footnote guard is a useful precedent.
4. **Measure independent changes.** Keep native table priority, image analysis, layout source and recognition source separately identifiable in experiments. Compare costs and errors for the same regions.

MinerU owns inference timing, artifact lifecycle, retry policy and product integrations. DocVortex owns shared evidence types, deterministic decisions and projection. The highest-value first change is an observable, replayable boundary between those owners. The design describes how to introduce it without a release dependency during the initial replay work.
