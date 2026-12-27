# Hybrid PDF-to-Markdown Regime Architecture & Pareto-Guided Optimization Design

**Status:** Proposal / Living Structural Reference  
**Scope:** `DocVortex` (zero-ML PDF access, deterministic analysis, post-processing, rendering) and `MinerU` (ML/VLM/OCR/MFD/SaT inference, Hybrid orchestration, evaluation tooling).  
**Related:** [AGENTS.md](../../../AGENTS.md#pdf-to-markdown-priorities), [tools/REVIEW_DESIGN.md](../../../tools/REVIEW_DESIGN.md), [experiment/README.md](../../../experiment/README.md).

---

## 1. Purpose & Problem Statement

High-accuracy journal-article PDF-to-Markdown transcription cannot be optimized as a single scalar score. A rule or model prompt that improves recall on one defect class (for example, inline formulas or collapsed spanning table headers) frequently introduces false triggers, latency spikes, or silent regressions on another document family.

Moreover, PDF documents do not inhabit a single uniform input regime. Native digital PDFs (`txt`) carry exact character coordinates, font descriptors, `/Encoding` tables, `/ToUnicode` maps, and vector paths — yet fail silently whenever font mappings or layout boxes break. Scanned or rasterized PDFs (`ocr`) carry none of those anchors and fail primarily through visual cropping, resolution limits, and hallucination. Treating all PDFs through one global decision or one set of narrow regex patches forfeits both fidelity and diagnostic clarity.

This document defines the fundamental structural contract for MinerU's Hybrid pipeline:
1. A **constrained multi-objective optimization (MOO)** formulation governed by Pareto dominance.
2. An **Identify → Route → Conquer** architecture spanning document, page, block, and span granularities.
3. A **5-stage Pareto-guided agentic self-improvement loop** with explicit human review gates.

---

## 2. Constrained Multi-Objective Formulation & Pareto Frontier

All candidate changes are evaluated as structured vectors, never as opaque weighted averages.

### 2.1 Hard Feasibility Constraints
A candidate must satisfy every feasibility constraint before entering the Pareto frontier:
- **Protocol validity:** Output conforms to Schema 2.0 (`MiddleJson`, `MinerUMetadata` with `extra="forbid"`, valid asset materialization).
- **Error integrity:** Zero unhandled exceptions and zero silent swallowing of core dependency failures.
- **Architectural ownership:** `DocVortex` remains zero-ML and independent of `MinerU`; internal `MinerU` imports remain strictly relative.
- **Gold non-regression:** Zero unapproved regression on frozen human-verified gold references.
- **Release repeatability:** At release promotion, 10/10 byte-identical Markdown outputs per render mode for each representative PDF and fixed execution configuration ([AGENTS.md §3](../../../AGENTS.md#3-require-repeatable-transcription)).

### 2.2 Primary Fidelity Objective Vector (`O1–O6`)
Tracked independently per content class and document family (missing evidence is reported as unscored, never defaulted to pass):

| ID | Objective | What It Measures |
|---|---|---|
| **O1** | Prose & lexical fidelity | Character/word exactness: spelling, ligatures, diacritics, Unicode mapping, line-break compound hyphenation, edge completeness, and typographic emphasis where faithfully recoverable. |
| **O2** | Math & symbolic fidelity | Inline/display delimiters, symbols, operators, signs, subscripts/superscripts, font/operator styles (`\mathrm` vs italic), spacing, and MFD/native recall of inline expressions. |
| **O3** | Table structural & numerical fidelity | Rectangular HTML/Markdown grid integrity, cell-to-header alignment, multi-row/col spans, and exact numeric conservation. |
| **O4** | Structural ownership & reading order | Zero omitted body/footnotes/endnotes, correct figure/table/caption/footnote ownership, multi-column flow, and cross-page continuation. |
| **O5** | Chrome vs. body separation | Clean exclusion of headers, footers, page numbers, and watermarks in `default.md` while preserving complete document content in `full.md`. |
| **O6** | Cross-family generalization | Stability across unseen journals, publishers, fonts, languages (excluding CJK where scoped out), and native/scan mixes without publisher-specific overfitting. |

### 2.3 Secondary Operational Objective Vector (`O7–O9`)
Used for tie-breaking and efficiency trade-offs strictly after feasibility and primary fidelity constraints hold:

| ID | Objective | What It Measures |
|---|---|---|
| **O7** | Latency & compute cost | Cold start, warm median/p95 seconds per page, peak VRAM, and GPU/compute-unit cost per PDF and per 100 pages. |
| **O8** | Determinism & cross-provider repeatability | Byte-identical stability across repeated runs, sync vs async paths, restarts, and target execution providers. |
| **O9** | Architectural simplicity & reversibility | Fewer special-case rules, unified regime primitives, lower maintenance surface, explicit kill-switches, and zero unverified pruning. |

### 2.4 Pareto Decision Calculus
- **Strictly dominating candidate → adopt:** Feasible, no worse on any axis, and strictly better on at least one axis with zero confirmed regressions and zero unresolved uncertainties. Promote with regression tests and an explicit rollback/kill-switch path.
- **Pareto-dominated candidate → reject:** Regresses a primary fidelity objective without an accepted trade-off, or sacrifices primary fidelity for secondary speed or simplicity. Retain the negative result and counterexamples.
- **Non-dominated technical trade-off → push the frontier before escalating:** When a candidate improves one axis while regressing another (e.g., higher recall on hard math causing false triggers on normal text), neither merge it nor ask a human to pick a lesser evil. Diagnose the counterexamples, tighten gating or document-evidence guards, and re-evaluate to shift the frontier outward.
- **Irreducible Pareto frontier → human preference selection:** Escalate to the human via a blind Golden Reviewer pack only when feasible candidates remain mutually non-dominated due to a genuine preference or policy trade-off (e.g., ambiguous repeating mid-page labels, formatting policy, or accuracy-vs-compute weighting).

---

## 3. Fundamental Architectural Paradigm: Identify → Route → Conquer

Every transcription stage separates **evidence identification** from **routing policy** and **content conquering**.

### Principle A — Multi-Granularity Regime Identification (`txt` vs `ocr`)
Regime identification must operate across four nested granularities rather than a single global coin flip:
1. **Document level:** Fast initial screening for pure scans, uniformly broken encodings, or extreme aspect ratios.
2. **Page level:** Mixed PDFs (e.g., native articles with scanned appendices or plates, or one corrupted page inside an otherwise clean paper) must route each page to its true regime without forcing the entire document into the wrong path.
3. **Block level:** Inside a `txt` page, individual regions (tables, rotated blocks, rasterized diagrams, severely corrupted text blocks, dense formula regions) select their optimal conqueror using local evidence.
4. **Span / crop level:** Individual inline expressions, ligatures, diacritics, icon/symbol font glyphs, and clipped edge characters trigger surgical deterministic repair or targeted model re-reading.

### Principle B — Regime-Specific Conquer Strategies
- **`txt` regime (structure-first):** Exploit deterministic PDF evidence — character coordinates, baselines/origins, tight bounding boxes, font flags (italic/bold/serif/mono/symbolic), `/Encoding` and `/ToUnicode` tables, vector drawing rules, and document self-attestation (e.g., attested compound hyphens). Reserve VLM/MFR inference for visually ambiguous, mathematical, or corrupted regions.
- **`ocr` regime (vision-first):** Assume zero trustworthy native text-layer signals. Rely exclusively on visual ink coverage/overhang, layout-box confidence and geometry, multi-scale (e.g., 400-DPI) re-reads, HTML/grid structural invariants, and scan-jitter-tolerant post-processing.

### Principle C — Cross-Modal Synergy in `txt` (Native-as-Detector & Native-as-Oracle)
Even when a `txt` region is conquered by a vision/language model (VLM, MFR, or layout detector), the native PDF layer remains available as a near-zero-cost second modality:
1. **Native-as-Detector:** Identify candidate regions that visual detectors miss using general, document-evidence font/Unicode/geometry cues — e.g., math/symbol font families, Unicode mathematical operators (`U+2200–22FF`), Mathematical Alphanumeric Symbols (`U+1D400–1D7FF`), delimiter+script clusters (such as `|s_i|_{tok}`), and unmapped symbol encodings — instead of brittle publisher-specific font regexes.
2. **Native-as-Oracle:** Audit VLM/MFR outputs on `txt`-mode tables, display equations, and inline math against native visible digits, signs, operators, subscripts/superscripts, and long-word recall. Trigger targeted retries (e.g., 400-DPI crop or equation-specific VLM prompt) only on verified discrepancies, and accept a retry only when the discrepancy strictly decreases without introducing structural damage.

### Principle D — Strong-Recognizer Escalation & Unified Primitives
- **Escalate to strength, not weakness:** When deterministic recovery fails on a severely corrupted `txt` block (PUA, Unicode map errors, control chars, unreadable icon fonts), escalate to the strongest available recognizer (Hybrid VLM) rather than silently downgrading to a weaker OCR recognizer (e.g., PP-OCRv6) when empirical evidence shows VLM dominance.
- **Generalize narrow patches into regime primitives:** Prefer reusable, self-verifying, document-evidence detectors over single-symptom regexes or hardcoded publisher lists. Every heuristic must expose clear trigger telemetry, explicit fallback behavior, and a reversible kill-switch.

### Principle E — Repository Ownership Boundary
- **`DocVortex` (zero-ML, standalone):** PDF document/page access, per-page/block classification signals, `/ToUnicode` and Type1 ligature recovery, text/script/emphasis/hyphenation analysis, deterministic native table/caption geometry, `stage1b`/refinement/projection (`MiddleJson` Schema 2.0), and format renderers.
- **`MinerU` (ML orchestration & evaluation):** Layout/MFD/OCR/VLM/SaT model lifecycles, Hybrid routing and retry orchestration, strong-recognizer escalation, cross-modal native-vs-VLM verification hooks, experiment runners, automated oracles, and Golden Reviewer tooling.
- `MinerU` consumes `DocVortex` through public interfaces; `DocVortex` never imports `MinerU` or ML weights.

---

## 4. Pareto-Guided Agentic Self-Improvement Loop

1. **Diagnose & hypothesize:** Surface concrete source-vs-Markdown defects from frozen gold checks, automated invariants, cross-modal discrepancy logs, and blind visual audits on held-out PDFs. Before editing, declare the target objective axis (`O1–O9`), explicit non-regression axes, affected regime granularity, and expected operational impact.
2. **Batch orthogonal experiments:** Group independent candidate arms into warm accelerated GPU runs (e.g., remote GPU `vllm` FP16 batches) to amortize startup cost. Keep unvalidated candidates behind opt-in flags; reserve target local-hardware checks for release gates.
3. **Evaluate full diffs across the objective vector:** Diff `default.md`, `full.md`, and `MiddleJson` against the incumbent frontier across both frozen benchmarks and unseen document families. Score every substantive diff with deterministic oracles and strictly blind multimodal visual judges (neutral item IDs, randomized candidate order, hidden keys, high-resolution full-page and crop renders) returning `win`, `loss`, `tie`, or `uncertain`. Report each objective axis separately.
4. **Update the frontier & triage:** Auto-adopt strictly dominating changes with regression tests; auto-reject dominated arms; iterate on non-dominated technical trade-offs to eliminate regressions; compile remaining `uncertain` or irreducible policy trade-offs into a blind side-by-side Golden Reviewer pack with runnable `--stats` and `--gui --blind` commands per [tools/REVIEW_DESIGN.md](../../../tools/REVIEW_DESIGN.md).
5. **Stop only at explicit exit conditions:**
   - **Frontier convergence:** No remaining actionable diffs and no new defects discovered by automated checks or blind visual audits on held-out families.
   - **Human preference selection:** Irreducible non-dominated trade-offs or uncertain diffs compiled in a blind Golden Reviewer pack awaiting human review.
   - **Governance gate:** Actions requiring explicit approval (release repeatability verification, commits/tags/pushes, or pruning dormant code without a golden-verified baseline).

---

## 5. Baseline Reference Map (Current Modules)

| Stage / Capability | Primary Current Modules | Granularity Today |
|---|---|---|
| PDF classification (`txt`/`ocr`) | `DocVortex/src/docvortex/document/pdf/classify.py` | Document-level (up to 10 sampled pages) |
| Font / Unicode / ligature recovery | `DocVortex/src/docvortex/document/pdf/unicode_fallback.py`, `MinerU/mineru/backend/analysis/pdf/text/icon_fonts.py` | Page/font/char-level (`txt`) |
| Borderline layout rescue | `MinerU/mineru/backend/analysis/pdf/layout_rescue.py` | Block-level (`TEXT_CLASS_ID=22` only) |
| Native `txt` prose & `ocr_det` bypass | `MinerU/mineru/backend/analysis/pdf/ocr.py`, `text/native.py`, `text/content.py` | Block/span/char-level (`txt`) |
| Native index / TOC priority | `MinerU/mineru/backend/analysis/pdf/native_index.py` | Block-level (`txt`) |
| Window & Hybrid orchestration | `MinerU/mineru/backend/analysis/pdf/window.py`, `hybrid_candidate.py` | Window/page-level |
| Inline math routing & repair | `MinerU/mineru/backend/analysis/pdf/inline_recognition.py`, `formulas.py`, `text/icon_fonts.py` | Crop-level (`txt`) |
| Display equation retry | `MinerU/mineru/backend/analysis/pdf/equation_retry.py` | Block-level (`txt`, narrow regex) |
| Tables (native + VLM + 400-DPI retry) | `MinerU/mineru/backend/analysis/pdf/tables.py`, `table_retry.py` | Block-level (`txt` + `ocr`) |
| Dormant dual-tier fast OCR | `MinerU/mineru/backend/analysis/pdf/dual_tier_ocr.py` | Block-level (`ocr`, disabled/rejected) |
| Post-processing & projection | `DocVortex/src/docvortex/postprocess/hybrid/{stage1b,refinement,headings}.py` | Document/page/block-level |
| Content / text / inline / render | `DocVortex/src/docvortex/content/`, `DocVortex/src/docvortex/render/` | Span/block/doc-level |
| Oracles & Golden Reviewer tools | `MinerU/tools/hybrid_series/{oracles,review_gold_gui,prepare_gold_tasks}.py` | Eval / HITL |
